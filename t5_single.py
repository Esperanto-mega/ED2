"""Text supervision from the ED2-Single Instruments training scripts."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Subset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from dataset_utils import load_table


def _alternatives(values):
    if not isinstance(values, list):
        return ()
    return tuple(dict.fromkeys(s.strip() for s in values if isinstance(s, str) and s.strip()))


def _preference_rows(path, sequences, max_history):
    """Keep only training prefixes before fitting the Single text tokenizer."""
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
        if not history or history + [target] != train[:len(history) + 1]:
            continue
        queries = _alternatives(intent.get("querys", ()))
        if queries:
            rows.append((user, history[-max_history:], queries, target))
    return rows


def _encode_texts(groups, vocab, path):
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


def _pick(values):
    return values[np.random.randint(len(values))]


def _padded(rows, device, pad=0):
    width = max(map(len, rows))
    return torch.tensor([row + [pad] * (width - len(row)) for row in rows], device=device)


class SingleTasks:
    """Share tokenized catalog text and lazy SeqRec windows across both stages."""

    def __init__(self, folder, dataset, train, vocab, output_dir, fixed_items=None):
        self.vocab = vocab
        self.joint = {"seqrec": train}
        self.fixed = {"seqrec": train}
        item_path = folder / f"{dataset}.item.json"
        catalog = load_table(item_path) if item_path.is_file() else {}
        if fixed_items is not None:
            catalog = {k: v for k, v in catalog.items() if k in fixed_items}
        if catalog:
            for seq in train.sequences.values():
                for key in seq[:-2]:
                    if key not in catalog:
                        raise ValueError(f"Missing item {key!r} in item data")
        # The Single search dataset requires a nonempty history, even for query2item.
        user_path = folder / f"{dataset}.user.json"
        rows = _preference_rows(user_path, train.sequences, train.max_length)
        if not catalog and not rows:
            return

        groups = [(v["title"].strip(), v["description"].strip()) for v in catalog.values()]
        if any(not title for title, _ in groups):
            raise ValueError("ED2-T5-Single requires a nonempty title for each catalog item")
        groups.extend(texts for _, _, texts, _ in rows)
        encoded = _encode_texts(groups, vocab, output_dir / "text_tokenizer.json")
        self.items = {key: next(encoded) for key in catalog}
        if catalog:
            keys = list(catalog)
            self.joint.update(item2index=keys, index2item=keys, inters2title=train, intertitles2item=train)
            self.fixed.update(item2index=keys, index2item=keys, fusionseqrec=train)
            # Keep the large history windows lazy and skip empty description labels.
            valid = np.fromiter((bool(self.items[key][1]) for seq in train.sequences.values()
                                 for key in seq[1:-2]), dtype=bool)
            if valid.any():
                self.joint["inters2description"] = train if valid.all() else Subset(train, np.flatnonzero(valid))

        self.profiles = {}
        profiles, searches = [], []
        for (user, history, _, target), texts in zip(rows, encoded):
            if target is None:
                self.profiles[user] = texts
                profiles.append((user, history, texts, None))
            else:
                searches.append((user, history, texts, target))
        if profiles:
            self.joint["preferenceobtain"] = self.fixed["preferenceobtain"] = profiles
        if searches:
            self.joint["itemsearch"] = self.fixed["itemsearch"] = searches
            self.joint["query2item"] = searches
        for name in self.joint:
            if name != "seqrec":
                vocab[f"<{name}>"] = len(vocab)
        vocab["<sep>"] = len(vocab)
        if catalog:
            for field in ("title", "description"):
                vocab[f"<{field}>"] = len(vocab)

    def _titles(self, history):
        # Retain the most recent titles when a sequence exceeds the text budget.
        tokens = []
        for key in reversed(history):
            title = self.items[key][0]
            tokens = title + ([self.vocab["<sep>"]] if tokens else []) + tokens
            if len(tokens) >= 128:
                break
        return tokens[-128:]

    def batch(self, task, rows, lookup):
        """Use only item SIDs. User keys select supervision, never an encoder prefix."""
        if task == "fusionseqrec":
            # The fixed stage mixes the three joint directions in one epoch of windows.
            task = _pick([name for name in ("inters2title", "inters2description", "intertitles2item")
                          if name in self.joint])
        histories, targets, prompts, responses = [], [], [], []
        markers = [self.vocab[f"<{task}>"]] * len(rows) if task != "seqrec" else []
        if task == "seqrec":
            histories = [h for _, _, h in rows]
            targets = [k for _, k, _ in rows]
        elif task in ("item2index", "index2item"):
            fields = [_pick([0, 1]) if self.items[k][1] else 0 for k in rows]
            texts = [self.items[k][field] for k, field in zip(rows, fields)]
            if task == "item2index":
                prompts, targets = texts, rows
            else:
                # Distinguish title and description requests for the same SID.
                prompts = [[self.vocab["<description>" if field else "<title>"]] for field in fields]
                histories, responses = [[k] for k in rows], texts
        elif task == "intertitles2item":
            prompts = [self._titles(h) for _, _, h in rows]
            targets = [k for _, k, _ in rows]
        elif task in ("inters2title", "inters2description"):
            histories = [h for _, _, h in rows]
            for i, (_, key, _) in enumerate(rows):
                title, description = self.items[key]
                if task == "inters2description" and description:
                    responses.append(description)
                else:
                    # A fusionseqrec batch may contain items without a description.
                    markers[i] = self.vocab["<inters2title>"]
                    responses.append(title)
        elif task == "preferenceobtain":
            histories = [h for _, h, _, _ in rows]
            responses = [_pick(texts) for _, _, texts, _ in rows]
        else:  # itemsearch and query2item
            targets = [k for _, _, _, k in rows]
            prompts = [_pick(texts) for _, _, texts, _ in rows]
            if task == "itemsearch":
                histories = [h for _, h, _, _ in rows]
                for i, (user, _, _, _) in enumerate(rows):
                    if user in self.profiles:
                        profile = _pick(self.profiles[user])
                        prompts[i] = _pick([prompts[i], profile, prompts[i] + [self.vocab["<sep>"]] + profile])

        if histories and targets:
            groups = [h + [k] for h, k in zip(histories, targets)]
        else:
            groups = histories or [[k] for k in targets]
        positions, ids, auxiliary = lookup(groups)
        if task == "seqrec":
            inputs = ids.new_empty((len(rows), 0))
        elif prompts:
            # Left-pad text so that the history immediately follows the query.
            width = max(map(len, prompts))
            inputs = torch.tensor([[0] * (width - len(s)) + [m] + s for m, s in zip(markers, prompts)],
                                  device=ids.device)
        else:
            inputs = ids.new_tensor(markers)[:, None]
        if histories:
            index = _padded([[positions[k] for k in h] for h in histories], ids.device, pad=-1)
            history = ids[index].masked_fill(index[..., None].eq(-1), 0)
            inputs = torch.cat((inputs, history.flatten(1)), dim=1)
        if targets:
            labels = F.pad(ids[[positions[k] for k in targets]], (0, 1), value=1)
        else:
            labels = _padded([s + [1] for s in responses], ids.device, pad=-100)
        return inputs, labels, auxiliary
