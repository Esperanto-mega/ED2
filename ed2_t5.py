"""Train and serve ED2-T5 with an item index or dual item and user indices."""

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

    def inputs(self, queries):
        seqs = [(self.users[user] if self.users is not None else []) + [t for key in hist for t in self.items[key]]
                for user, hist in queries]
        width = max(map(len, seqs))
        return torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=self.device)

    def batch(self, rows):
        inputs = self.inputs((u, hist) for u, _, hist in rows)
        labels = torch.tensor([self.items[target] + [1] for _, target, _ in rows], device=self.device)
        return inputs, labels, 0.

    def lookup(self, groups):
        keys = list(dict.fromkeys(key for group in groups for key in group))
        ids = torch.tensor([self.items[k] for k in keys], device=self.device)
        return {key: i for i, key in enumerate(keys)}, ids, 0.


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
    loaders = {task: DataLoader(data, batch_size=batch_size, shuffle=training, collate_fn=list)
               for task, data in datasets.items()}
    # Each task visits its own examples once, in homogeneous batches.
    schedule = [task for task, loader in loaders.items() for _ in range(len(loader))]
    if training and len(loaders) > 1:
        np.random.shuffle(schedule)
    batches = {task: iter(loader) for task, loader in loaders.items()}
    count = sum(map(len, datasets.values()))
    total = torch.zeros((), device=model.device)
    bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.set_grad_enabled(training):
        for step, task in enumerate(schedule, 1):
            rows = next(batches[task])
            if training:
                optimizer.zero_grad(set_to_none=True)
            inputs, labels, auxiliary = encode(task, rows)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=inputs, attention_mask=inputs.ne(0),
                             labels=labels, use_cache=False).loss + auxiliary
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.)
                optimizer.step()
                if step % 100 == 0:
                    print(f"  step {step}/{len(schedule)}  loss {loss.item():.4f}", flush=True)
            total += loss.detach().float() * len(rows)
    value = total.item() / count
    if not np.isfinite(value):
        raise FloatingPointError("Non-finite loss")
    if training:
        print(f"  {count / (perf_counter() - start):,.1f} training examples/s", flush=True)
    return value


def joint_train(args, folder, datasets, vocab, single):
    from t5_index import DualIndex, SingleIndex

    index_cls = SingleIndex if single else DualIndex
    index = index_cls(folder, args.dataset, vocab, 128, args.device, args.seed)
    check_coverage(datasets["seqrec"].sequences, index.items.rows, None if single else index.users.rows)
    model = build_model(len(vocab)).to(args.device)
    optimizer = torch.optim.AdamW([*model.parameters(), *index.parameters()], lr=args.lr)

    def encode(task, rows):
        return single.batch(task, rows, index.lookup) if single else index(model, rows)

    for epoch in range(args.joint_epochs):
        loss = run_epoch(model, datasets, encode, args.batch_size, optimizer)
        print(f"Joint epoch {epoch + 1}  loss {loss:.4f}", flush=True)
    index.eval()
    return model, index.items.export(suffix=True), None if single else index.users.export()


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
    items = None
    if args.index_dir:
        item_file = args.index_dir / "indices.item.json"
        if args.variant == "single" and not item_file.is_file():
            item_file = args.index_dir / "indices.json"
        items = read_json(item_file)
        users = None if args.variant == "single" else read_json(args.index_dir / "indices.user.json")
        check_coverage(sequences, items, users)

    single = None
    if args.variant == "single":
        from t5_single import SingleTasks
        single = SingleTasks(folder, args.dataset, train, vocab, out, items)
    joint = single.joint if single else {"seqrec": train}
    fixed = single.fixed if single else {"seqrec": train}
    joint_counts = {} if args.index_dir else {k: len(v) for k, v in joint.items()}
    fixed_counts = {k: len(v) for k, v in fixed.items()}
    if not args.index_dir:
        print(f"Joint training ({args.variant})  {joint_counts}", flush=True)
        model, items, users = joint_train(args, folder, joint, vocab, single)
    sids = SIDs(items, users, vocab, args.device)
    if args.index_dir:
        model = build_model(len(vocab)).to(args.device)
    else:
        # Append collision suffixes only after freezing the item index.
        model.resize_token_embeddings(len(vocab))

    write_json(out / "indices.item.json", items)
    if users is not None:
        write_json(out / "indices.user.json", users)
    write_json(out / "sid_vocab.json", vocab)
    print(f"{model.num_parameters():,} T5 parameters, {len(vocab)} tokens, "
          f"{len(train):,} train windows, {len(valid):,} validation users", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def encode(task, rows):
        if task == "seqrec":
            return sids.batch(rows)
        return single.batch(task, rows, sids.lookup)

    print(f"Fixed-index training  {fixed_counts}", flush=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, fixed, encode, args.batch_size, optimizer)
        val = run_epoch(model, {"seqrec": valid}, encode, args.batch_size)
        print(f"Fixed epoch {epoch}  train {loss:.4f}  SeqRec valid {val:.4f}", flush=True)
        if val < best:
            best = val
            model.save_pretrained(out)
            write_json(out / "run.json", dict(dataset=args.dataset, max_history=args.max_history,
                                              variant=args.variant, indexer="fixed" if args.index_dir else "RQVAE",
                                              joint_tasks=joint_counts, fixed_tasks=fixed_counts,
                                              seed=args.seed, lr=args.lr, best_epoch=epoch, valid_loss=val,
                                              joint_epochs=0 if args.index_dir else args.joint_epochs))
    print(f"Best validation loss {best:.4f}  checkpoint {out}")


def load_checkpoint(folder, device):
    model = T5ForConditionalGeneration.from_pretrained(folder, local_files_only=True).to(device).eval()
    vocab = read_json(folder / "sid_vocab.json")
    run = read_json(folder / "run.json")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Train T5 and its indices, or reuse ED2 indices")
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
    train.add_argument("--variant", choices=["dual", "single"], default="dual")
    train.add_argument("--output_dir", required=True, type=Path)
    train.add_argument("--index_dir", type=Path, help="Reuse item SIDs and, for Dual, user SIDs")
    train.add_argument("--max_history", type=positive, default=20)
    train.add_argument("--joint_epochs", type=positive, default=1)
    train.add_argument("--epochs", type=positive, default=10)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=2023)
    train.set_defaults(func=train_model)
    test.add_argument("--split", choices=["valid", "test"], default="test")
    test.add_argument("--num_beams", type=positive, default=10)
    test.set_defaults(func=evaluate)
    predict.add_argument("--user_id", help="Required for Dual only")
    predict.add_argument("--history", nargs="+", required=True, help="Oldest to newest item IDs")
    predict.add_argument("--top_k", type=positive, default=10)
    predict.set_defaults(func=recommend)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
