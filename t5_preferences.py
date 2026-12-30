"""Training-only preference examples and a local byte-level text vocabulary."""

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from dataset_utils import load_table


def _alternatives(values):
    if not isinstance(values, list):
        return ()
    return tuple(dict.fromkeys(s.strip() for s in values if isinstance(s, str) and s.strip()))


def preference_rows(path, sequences, max_history):
    """Filter complete histories before fitting a tokenizer for either variant."""
    if not path.is_file():
        return []
    data = load_table(path)
    intentions = data.get("user_vague_intention", {}).get("train", {})
    profiles = data.get("user_explicit_preference", {})
    rows = []
    for user, seq in sequences.items():
        train = list(map(str, seq[:-2]))
        profile = _alternatives(profiles.get(user, ()))
        if profile and train:
            # Match ED2's preferenceobtain prefix, keeping a context for short histories.
            rows.append((user, (train[:-1] or train)[-max_history:], profile, None))

        intent = intentions.get(user)
        if not intent or "item" not in intent or not isinstance(intent.get("inters"), list):
            continue
        history = list(map(str, intent["inters"]))
        target = str(intent["item"])
        # Some "train" records actually point at validation or test events.
        # Check the complete ordered prefix before truncating or learning BPE.
        if history + [target] != train[:len(history) + 1]:
            continue
        queries = _alternatives(intent.get("querys", ()))
        if queries:
            rows.append((user, history[-max_history:], queries, target))
    return rows


def encode_texts(groups, vocab, path):
    """Fit one vocabulary and encode groups of text alternatives in bounded batches."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=4096, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator(iter(groups), trainer=trainer)
    tokenizer.enable_truncation(max_length=64)
    tokenizer.save(str(path))
    text_ids = list(range(len(vocab), len(vocab) + tokenizer.get_vocab_size()))
    vocab.update({f"<text-{i}>": token for i, token in enumerate(text_ids)})

    for start in range(0, len(groups), 512):
        batch = groups[start:start + 512]
        encoded = iter(tokenizer.encode_batch([s for texts in batch for s in texts]))
        for texts in batch:
            yield tuple([text_ids[i] for i in next(encoded).ids] for _ in texts)


def build_preferences(path, sequences, max_history, vocab, output_dir):
    """Return (user, history, text alternatives, target item or None) per task."""
    rows = preference_rows(path, sequences, max_history)
    if not rows:
        return {}
    groups = [texts for _, _, texts, _ in rows]
    encoded = encode_texts(groups, vocab, output_dir / "preference_tokenizer.json")
    tasks = {}
    for (user, history, _, target), alternatives in zip(rows, encoded):
        row = (user, history, alternatives, target)
        if target is None:
            tasks.setdefault("preferenceobtain", []).append(row)
        else:
            tasks.setdefault("query2item", []).append(row)
            if history:
                tasks.setdefault("history2query", []).append(row)
    for task in tasks:
        vocab[f"<{task}>"] = len(vocab)
    return tasks


def preference_batch(task, rows, vocab, lookup):
    """Build one homogeneous batch using either dynamic or frozen SID tables."""
    texts = [choices[np.random.randint(len(choices))] for _, _, choices, _ in rows]
    width = max(map(len, texts))
    if task == "query2item":
        users = list(dict.fromkeys(u for u, _, _, _ in rows))
        items = list(dict.fromkeys(target for _, _, _, target in rows))
        user_ids, item_ids, auxiliary = lookup(users, items)
        user_pos = {key: i for i, key in enumerate(users)}
        item_pos = {key: i for i, key in enumerate(items)}
        queries = torch.tensor([s + [0] * (width - len(s)) for s in texts], device=item_ids.device)
        anchors = user_ids[[user_pos[u] for u, _, _, _ in rows]]
        inputs = torch.cat((anchors, queries), dim=1)
        labels = F.pad(item_ids[[item_pos[t] for _, _, _, t in rows]], (0, 1), value=1)
    else:
        # Do not feed the profile-derived user SID to the text generation tasks.
        histories = [history for _, history, _, _ in rows]
        items = list(dict.fromkeys(k for hist in histories for k in hist))
        _, item_ids, auxiliary = lookup([], items)
        item_pos = {key: i for i, key in enumerate(items)}
        length = max(map(len, histories))
        positions = torch.tensor([[item_pos[k] for k in h] + [-1] * (length - len(h))
                                  for h in histories], device=item_ids.device)
        inputs = item_ids[positions].masked_fill(positions[..., None].eq(-1), 0).flatten(1)
        labels = torch.tensor([s + [1] + [-100] * (width - len(s)) for s in texts],
                              device=item_ids.device)
    return F.pad(inputs, (1, 0), value=vocab[f"<{task}>"]), labels, auxiliary
