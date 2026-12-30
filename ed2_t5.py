"""Train and serve an ED2 sequential recommender with a small T5."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import T5Config, T5ForConditionalGeneration

from dataset_utils import HistoryWindows
from evaluate import get_metrics_results
from t5_beam import CatalogBeam
from t5_copurchase import copurchase_windows
from t5_preferences import build_preferences, preference_batch


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def interactions(folder, dataset):
    raw = read_json(folder / f"{dataset}.inter.json")
    if not raw or any(not isinstance(seq, list) or len(seq) < 3 for seq in raw.values()):
        raise ValueError("Expected chronological item lists with at least three events per user")
    return {user: list(map(str, seq)) for user, seq in raw.items()}


def held_out(sequences, split, max_history):
    end = -2 if split == "valid" else -1
    return [(u, seq[end], seq[end - max_history:end]) for u, seq in sequences.items()]


def check_coverage(sequences, items, users):
    for user, seq in sequences.items():
        if users is not None and user not in users:
            raise ValueError(f"Missing user {user!r} in user data")
        for item in seq:
            if item not in items:
                raise ValueError(f"Missing item {item!r} in item data")


class SIDs:
    """Keep the exported ED2 token strings and their exact T5 vocabulary together."""

    def __init__(self, items, users, vocab, device):
        self.device = device
        self.vocab = vocab

        def encode(table):
            codes = {}
            for key, tokens in table.items():
                if not isinstance(tokens, list) or not tokens:
                    raise ValueError("Each SID must be a nonempty array of tokens")
                for token in tokens:
                    if not isinstance(token, str) or token in ("<pad>", "</s>"):
                        raise ValueError(f"Invalid SID token {token!r}")
                    vocab.setdefault(token, len(vocab))
                codes[key] = [vocab[token] for token in tokens]
            if len(set(map(len, codes.values()))) != 1:
                raise ValueError("Expected nonempty, fixed-length SIDs for each entity type")
            return codes

        self.items = encode(items)
        self.users = encode(users) if users is not None else None
        if len(set(map(tuple, self.items.values()))) != len(items):
            raise ValueError("Duplicate item SIDs. Keep the ED2 collision suffixes.")

    def inputs(self, queries, predict_user=False):
        anchors, entities = (self.items, self.users) if predict_user else (self.users, self.items)
        seqs = [(anchors[key] if anchors is not None else []) + [t for other in hist for t in entities[other]]
                for key, hist in queries]
        width = max(map(len, seqs))
        return torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=self.device)

    def lookup(self, users, items):
        user_ids = torch.tensor([self.users[u] for u in users], device=self.device) if users else None
        item_ids = torch.tensor([self.items[i] for i in items], device=self.device)
        return user_ids, item_ids, 0.

    def batch(self, rows, predict_user=False, task=None):
        if task:
            return preference_batch(task, rows, self.vocab, self.lookup)
        inputs = self.inputs(((key, hist) for key, _, hist in rows), predict_user)
        targets = self.users if predict_user else self.items
        labels = torch.tensor([targets[target] + [1] for _, target, _ in rows], device=self.device)
        return inputs, labels, 0.


def build_model(vocab_size):
    # TIGER section 4. T5 permits an attention projection wider than d_model.
    return T5ForConditionalGeneration(T5Config(
        vocab_size=vocab_size, d_model=128, d_ff=1024, d_kv=64, num_heads=6,
        num_layers=4, num_decoder_layers=4, dropout_rate=0.1, feed_forward_proj="relu",
        pad_token_id=0, decoder_start_token_id=0, eos_token_id=1,
    ))


def run_epoch(model, datasets, encode, batch_size, optimizer=None):
    start = perf_counter()
    training = optimizer is not None
    model.train(training)
    # Interleave homogeneous batches. Only SeqRec contributes to validation.
    loaders = {task: DataLoader(data, batch_size=batch_size, shuffle=training, collate_fn=list)
               for task, data in datasets.items()}
    tasks = [task for task, loader in loaders.items() for _ in range(len(loader))]
    if training:
        np.random.shuffle(tasks)
    batches = {task: iter(loader) for task, loader in loaders.items()}
    count = sum(map(len, datasets.values()))
    total = torch.zeros((), device=model.device)
    bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.set_grad_enabled(training):
        for step, task in enumerate(tasks, 1):
            rows = next(batches[task])
            if training:
                optimizer.zero_grad(set_to_none=True)
            if task in ("seqrec", "copurchase"):
                inputs, labels, auxiliary = encode(rows, predict_user=task == "copurchase")
            else:
                inputs, labels, auxiliary = encode(rows, task=task)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=inputs, attention_mask=inputs.ne(0),
                             labels=labels, use_cache=False).loss + auxiliary
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.)
                optimizer.step()
                if step % 100 == 0:
                    print(f"  step {step}/{len(tasks)}  loss {loss.item():.4f}", flush=True)
            total += loss.detach().float() * len(rows)
    value = total.item() / count
    if not np.isfinite(value):
        raise FloatingPointError("Non-finite loss")
    if training:
        print(f"  {count / (perf_counter() - start):,.1f} training examples/s", flush=True)
    return value


def warmup_indexer(index, epochs, batch_size, lr):
    if not epochs:
        return
    index.train()
    sides = [index.items] if index.users is None else [index.items, index.users]
    optimizer = torch.optim.AdamW(index.parameters(), lr=lr)
    for epoch in range(epochs):
        total = index.items.features.new_zeros(())
        for side in sides:
            order = torch.randperm(len(side.rows), device=side.features.device)
            for batch in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                _, _, loss = side.hvqae(side.features[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(side.parameters(), 1.)
                optimizer.step()
                total += loss.detach() * len(batch)
        value = total.item() / sum(len(side.rows) for side in sides)
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite indexer warm-up loss")
        print(f"Indexer warm-up epoch {epoch + 1}  loss {value:.4f}", flush=True)


def joint_train(args, folder, datasets, single, vocab):
    from t5_index import DualIndex, SingleIndex

    index_type = SingleIndex if args.variant == "single" else DualIndex
    index = index_type(folder, args.dataset, vocab, 128, args.device, args.seed)
    check_coverage(datasets["seqrec"].sequences, index.items.rows,
                   index.users.rows if index.users is not None else None)
    # T5 is instantiated only after the index-only optimizer has finished.
    warmup_indexer(index, args.warmup_epochs, args.batch_size, args.warmup_lr)
    model = build_model(len(vocab)).to(args.device)
    optimizer = torch.optim.AdamW([*model.parameters(), *index.parameters()], lr=args.lr)

    def lookup(users, items):
        return index.lookup(model, users, items, args.beta1, args.beta2)

    def encode(rows, predict_user=False, task=None):
        if task:
            if single is not None:
                return single.batch(task, rows, lookup)
            return preference_batch(task, rows, vocab, lookup)
        return index(model, rows, predict_user=predict_user, beta1=args.beta1, beta2=args.beta2)

    for epoch in range(args.joint_epochs):
        loss = run_epoch(model, datasets, encode, args.batch_size, optimizer)
        print(f"Joint epoch {epoch + 1}  loss {loss:.4f}", flush=True)
    index.eval()
    users = index.users.export() if index.users is not None else None
    return model, index.items.export(suffix=True), users


def train_model(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    folder = args.data_path / args.dataset
    sequences = interactions(folder, args.dataset)
    train = HistoryWindows(sequences, args.max_history, holdout=2)
    if not len(train):
        raise ValueError("Training requires at least one user with four or more interactions")
    valid = held_out(sequences, "valid", args.max_history)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory to avoid mixing checkpoints and indices: {out}")
    out.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "</s>": 1}
    single = None
    if args.variant == "single":
        from t5_single import SingleTasks

        single = SingleTasks(folder, args.dataset, train, vocab, out)
        joint, fixed = single.joint, single.fixed
    else:
        reverse = folder / f"{args.dataset}.inter.user.json"
        copurchase = copurchase_windows(sequences, args.max_history, reverse)
        order = reverse.name if reverse.is_file() else "forward-file order"
        print(f"User Co-Purchase order: {order}")
        preferences = build_preferences(folder / f"{args.dataset}.user.json", sequences,
                                        args.max_history, vocab, out)
        joint = {"seqrec": train}
        if copurchase:
            joint["copurchase"] = copurchase
        joint.update(preferences)
        fixed = joint
    joint_counts = {} if args.index_dir else {task: len(data) for task, data in joint.items()}
    fixed_counts = {task: len(data) for task, data in fixed.items()}
    preference_counts = {k: n for k, n in (joint_counts or fixed_counts).items()
                         if k in ("itemsearch", "query2item", "preferenceobtain", "history2query")}
    print(f"ED2-T5-{args.variant.title()}  joint tasks: {joint_counts}  fixed tasks: {fixed_counts}", flush=True)
    if args.index_dir:
        print("Reusing fixed indices. Warm-up, joint training and m-GTR are disabled.")
        item_file = args.index_dir / "indices.item.json"
        if single is not None and not item_file.is_file():
            item_file = args.index_dir / "indices.json"  # Original ED2-Single export.
        items = read_json(item_file)
        users = None if single is not None else read_json(args.index_dir / "indices.user.json")
    else:
        print(f"Joint m-GTR weights: beta1={args.beta1}, beta2={args.beta2}", flush=True)
        model, items, users = joint_train(args, folder, joint, single, vocab)
    check_coverage(sequences, items, users)
    sids = SIDs(items, users, vocab, args.device)
    if args.index_dir:
        model = build_model(len(vocab)).to(args.device)
    else:
        # Append collision suffixes only after freezing the item codebooks.
        model.resize_token_embeddings(len(vocab))

    write_json(out / "indices.item.json", items)
    if users is not None:
        write_json(out / "indices.user.json", users)
    write_json(out / "sid_vocab.json", vocab)
    print(f"{model.num_parameters():,} T5 parameters, {len(vocab)} tokens, "
          f"{len(valid):,} validation users", flush=True)

    def encode(rows, predict_user=False, task=None):
        if task and single is not None:
            return single.batch(task, rows, sids.lookup)
        return sids.batch(rows, predict_user=predict_user, task=task)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, fixed, encode, args.batch_size, optimizer)
        val = run_epoch(model, {"seqrec": valid}, sids.batch, args.batch_size)
        print(f"Fixed SID epoch {epoch}  train {loss:.4f}  SeqRec valid {val:.4f}", flush=True)
        if val < best:
            best = val
            model.save_pretrained(out)
            write_json(out / "run.json", dict(dataset=args.dataset, variant=args.variant,
                                              max_history=args.max_history, seqrec_windows=len(train),
                                              seed=args.seed, best_epoch=epoch, valid_loss=val,
                                              beta1=0. if args.index_dir else args.beta1,
                                              beta2=0. if args.index_dir else args.beta2,
                                              copurchase_windows=fixed_counts.get("copurchase", 0),
                                              joint_tasks=joint_counts, fixed_tasks=fixed_counts,
                                              preference_examples=preference_counts,
                                              lr=args.lr,
                                              indexer="fixed" if args.index_dir else "HVQAE",
                                              warmup_epochs=0 if args.index_dir else args.warmup_epochs,
                                              warmup_lr=None if args.index_dir or not args.warmup_epochs else args.warmup_lr,
                                              joint_epochs=0 if args.index_dir else args.joint_epochs))
    print(f"Best validation loss {best:.4f}  checkpoint {out}")


def load_checkpoint(folder, device):
    model = T5ForConditionalGeneration.from_pretrained(folder, local_files_only=True).to(device).eval()
    vocab = read_json(folder / "sid_vocab.json")
    run = read_json(folder / "run.json")
    # P0 and P1 checkpoints predate the variant field and always use Dual.
    users = None if run.get("variant", "dual") == "single" else read_json(folder / "indices.user.json")
    sids = SIDs(read_json(folder / "indices.item.json"), users, vocab, device)
    if len(vocab) != model.config.vocab_size:
        raise ValueError("Checkpoint and SID vocabulary do not match")
    return model, sids, run


@torch.inference_mode()
def evaluate(args):
    model, sids, run = load_checkpoint(args.checkpoint, args.device)
    dataset = run["dataset"]
    sequences = interactions(args.data_path / dataset, dataset)
    check_coverage(sequences, sids.items, sids.users)
    examples = held_out(sequences, args.split, run["max_history"])
    if args.num_beams < min(10, len(sids.items)):
        raise ValueError("Use at least 10 beams for Hit@10 and NDCG@10")
    beam = CatalogBeam(sids.items, args.device)
    hits = []
    for rows in DataLoader(examples, batch_size=args.batch_size, collate_fn=list):
        inputs = sids.inputs((u, hist) for u, _, hist in rows)
        predictions = beam.recommend(model, inputs, args.num_beams)
        hits.extend([[int(p == target) for p in ranked]
                     for (_, target, _), ranked in zip(rows, predictions)])
    sums = get_metrics_results(hits, ["hit@1", "hit@5", "hit@10", "ndcg@5", "ndcg@10"])
    result = {name: value / len(examples) for name, value in sums.items()}
    result.update(users=len(examples), num_beams=args.num_beams, split=args.split)
    write_json(args.checkpoint / f"{args.split}_metrics.json", result)
    print(json.dumps(result, indent=2))
    return result


def recommend(args):
    model, sids, run = load_checkpoint(args.checkpoint, args.device)
    if sids.users is not None and args.user_id is None:
        raise ValueError("--user_id is required for ED2-T5-Dual checkpoints")
    history = args.history[-run["max_history"]:]
    check_coverage({args.user_id: history}, sids.items, sids.users)
    inputs = sids.inputs([(args.user_id, history)])
    ranked = CatalogBeam(sids.items, args.device).recommend(model, inputs, args.top_k)[0]
    print(json.dumps(ranked))
    return ranked


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def weight(value):
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite non-negative weight")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def learning_rate(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive learning rate")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Train ED2-T5-Single or ED2-T5-Dual")
    test = commands.add_parser("evaluate", help="Score held-out next items")
    predict = commands.add_parser("recommend", help="Return ranked catalog item IDs")
    for cmd in (train, test, predict):
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for cmd in (train, test):
        cmd.add_argument("--data_path", type=Path, default=Path("data"))
        cmd.add_argument("--batch_size", type=positive, default=128 if cmd is train else 32)
    for cmd in (test, predict):
        cmd.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--dataset", default="Instruments")
    train.add_argument("--variant", choices=["single", "dual"], default="dual",
                       help="Single indexes items. Dual also indexes users (default).")
    train.add_argument("--output_dir", required=True, type=Path)
    train.add_argument("--index_dir", type=Path, help="Reuse item indices and, for Dual, user indices")
    train.add_argument("--max_history", type=positive, default=20)
    train.add_argument("--warmup_epochs", type=nonnegative, default=1, help="Indexer-only epochs (0 to skip)")
    train.add_argument("--warmup_lr", type=learning_rate, default=1e-3)
    train.add_argument("--joint_epochs", type=positive, default=1)
    train.add_argument("--beta1", type=weight, default=0.5, help="Joint m-GTR index weight (default 0.5)")
    train.add_argument("--beta2", type=weight, default=1., help="Joint m-GTR token weight (default 1.0)")
    train.add_argument("--epochs", type=positive, default=10)
    train.add_argument("--lr", type=learning_rate, default=5e-4)
    train.add_argument("--seed", type=int, default=2023)
    train.set_defaults(func=train_model)
    test.add_argument("--split", choices=["valid", "test"], default="test")
    test.add_argument("--num_beams", type=positive, default=10)
    test.set_defaults(func=evaluate)
    predict.add_argument("--user_id", help="Required only for Dual checkpoints")
    predict.add_argument("--history", nargs="+", required=True, help="Oldest to newest item IDs")
    predict.add_argument("--top_k", type=positive, default=10)
    predict.set_defaults(func=recommend)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
