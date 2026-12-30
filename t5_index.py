"""Item-only and dual indexing for ED2-T5 using local text and SID tokens."""

from collections import Counter
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from t5_hvqae import HVQAE, unit_direction


def _alignment(queries, candidates, weighted):
    # Eqs. (8)-(10) use negative probabilities, with no outer logarithm.
    q, c = unit_direction(queries), unit_direction(candidates)
    scores = (1 + q @ c.T) * 0.5
    positive = scores.diagonal()
    if weighted:
        weights = (1 + q @ q.T) * 0.5
        weights.fill_diagonal_(1.)  # A zero residual still matches itself.
        scores = scores - weights.clamp_min(1e-6).log()
    return -(positive - scores.logsumexp(dim=1)).exp().mean()


def alignment(queries, candidates, weighted=False):
    # Keep all in-batch negatives without retaining M quadratic graphs per branch.
    if len(queries) > 512 and torch.is_grad_enabled():
        return checkpoint(_alignment, queries, candidates, weighted, use_reentrant=False)
    return _alignment(queries, candidates, weighted)


def token_alignment(latent, codes, levels):
    residual = latent
    losses = []
    for m, level in enumerate(levels):
        word = level.embedding(codes[:, m])
        losses.append(alignment(residual, word, weighted=True))
        residual = residual - word
    return torch.stack(losses).mean()


def text_features(texts, width, seed):
    # In Dual, the training-only user profiles share the item feature space.
    matrix = TfidfVectorizer(dtype=np.float32, max_features=20000, sublinear_tf=True,
                             token_pattern=r"(?u)\b\w+\b").fit_transform(texts)
    if matrix.shape[1] > width:
        matrix = TruncatedSVD(n_components=min(width, matrix.shape[0]),
                              random_state=seed).fit_transform(matrix)
    else:
        matrix = matrix.toarray()
    vectors = F.normalize(torch.from_numpy(matrix), dim=1) * width ** 0.5
    return F.pad(vectors, (0, width - vectors.size(1)))


class DynamicIndex(nn.Module):
    def __init__(self, keys, features, prefixes, vocab):
        super().__init__()
        self.rows = {key: i for i, key in enumerate(keys)}
        self.register_buffer("features", features, persistent=False)
        # Leave enough samples per centroid for subsequent residual levels.
        size = min(256, len(keys), max(2, len(keys) // 4))
        self.tokens = [[f"<{prefix}-{i}>" for i in range(size)] for prefix in prefixes]
        offsets = []
        for level in self.tokens:
            offsets.append(len(vocab))
            for token in level:
                vocab[token] = len(vocab)
        self.register_buffer("offsets", features.new_tensor(offsets, dtype=torch.long))
        self.hvqae = HVQAE(features.size(1), size, len(prefixes)).to(features.device)
        # Even the first minibatch can contain fewer unique users than codewords.
        sample = torch.randperm(len(keys), device=features.device)[:4096]
        self.hvqae.initialize(features[sample])

    def forward(self, keys, token_weight=0.):
        feats = self.features[[self.rows[k] for k in keys]]
        latent, codes, loss = self.hvqae(feats)
        if token_weight:
            loss = loss + token_weight * token_alignment(latent, codes, self.hvqae.levels)
        return codes + self.offsets, feats, loss

    @torch.no_grad()
    def export(self, suffix=False):
        counts, result = Counter(), {}
        codes = torch.cat([self.hvqae.get_indices(chunk) for chunk in self.features.split(2048)])
        for key, row in zip(self.rows, codes.tolist()):
            tokens = [level[i] for level, i in zip(self.tokens, row)]
            if suffix:
                tokens.append(f"<p-{counts[tuple(row)]}>")
                counts[tuple(row)] += 1
            result[key] = tokens
        return result


class SingleIndex(nn.Module):
    def __init__(self, data_dir, dataset, vocab, width, device, seed, *, profiles=None):
        super().__init__()
        items = json.loads((data_dir / f"{dataset}.item.json").read_text())
        texts = [v["title"] + " " + v["description"] for v in items.values()]
        if profiles is not None:
            texts.extend(" ".join(profile) for profile in profiles.values())
        with threadpool_limits(limits=1, user_api="blas"):
            features = text_features(texts, width, seed).to(device)
            self.items = DynamicIndex(items, features[:len(items)], "abcd", vocab)
            self.users = None
            if profiles is not None:
                self.users = DynamicIndex(profiles, features[len(items):], "zyxw", vocab)

    def lookup(self, model, users, items, beta1, beta2):
        # Average m-GTR over active branches, so Single uses the full weights.
        branches = [(self.items, items)]
        if users:
            branches.insert(0, (self.users, users))
        outputs = [side(keys, beta2 / len(branches)) for side, keys in branches]
        auxiliary = sum(loss for _, _, loss in outputs)
        if beta1:
            sids = torch.cat([codes for codes, _, _ in outputs])
            hidden = model.encoder(input_ids=sids).last_hidden_state.mean(1)
            parts = hidden.split([len(keys) for _, keys in branches])
            id_loss = sum(alignment(h, text) for h, (_, text, _) in zip(parts, outputs))
            auxiliary = auxiliary + beta1 * id_loss / len(branches)
        return outputs[0][0] if users else None, outputs[-1][0], auxiliary

    def forward(self, model, rows, predict_user=False, beta1=0.5, beta2=1.0):
        anchors = list(dict.fromkeys(key for key, _, _ in rows)) if self.users is not None else []
        entities = list(dict.fromkeys(key for _, target, hist in rows for key in [target, *hist]))
        if predict_user:
            entity_sid, anchor_sid, auxiliary = self.lookup(model, entities, anchors, beta1, beta2)
        else:
            anchor_sid, entity_sid, auxiliary = self.lookup(model, anchors, entities, beta1, beta2)
        device = entity_sid.device
        entity_pos = {key: i for i, key in enumerate(entities)}
        width = max(len(hist) for _, _, hist in rows) + 1
        positions = [[entity_pos[target], *[entity_pos[k] for k in hist], *[-1] * (width - len(hist) - 1)]
                     for _, target, hist in rows]
        positions = torch.tensor(positions, device=device)
        history = entity_sid[positions[:, 1:]].masked_fill(positions[:, 1:, None].eq(-1), 0)
        inputs = history.flatten(1)
        if anchor_sid is not None:
            anchor_pos = {key: i for i, key in enumerate(anchors)}
            prefix = anchor_sid[[anchor_pos[key] for key, _, _ in rows]]
            inputs = torch.cat((prefix, inputs), dim=1)
        labels = F.pad(entity_sid[positions[:, 0]], (0, 1), value=1)

        return inputs, labels, auxiliary


class DualIndex(SingleIndex):
    def __init__(self, data_dir, dataset, vocab, width, device, seed):
        users = json.loads((data_dir / f"{dataset}.user.json").read_text())
        super().__init__(data_dir, dataset, vocab, width, device, seed,
                         profiles=users["user_explicit_preference"])
