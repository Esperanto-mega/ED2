"""Joint user/item indexing for ED2-T5, using only local text and SID tokens."""

from collections import Counter
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from index.models.rqvae import RQVAE


def text_features(texts, width, seed):
    # Fit one shared space for item descriptions and training-only user profiles.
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
        self.rqvae = RQVAE(in_dim=features.size(1), layers=[128, 64], e_dim=32,
                           num_emb_list=[size] * len(prefixes), sk_epsilons=[0.] * len(prefixes),
                           kmeans_init=True, kmeans_iters=20).to(features.device)
        for level in self.rqvae.rq.vq_layers:
            level.use_nearest = True
        # Even the first minibatch can contain fewer unique users than codewords.
        with torch.no_grad():
            sample = torch.randperm(len(keys), device=features.device)[:4096]
            self.rqvae.get_indices(features[sample])

    def forward(self, keys):
        feats = self.features[[self.rows[k] for k in keys]]
        reconstructed, quantization, codes = self.rqvae(feats)
        loss, _ = self.rqvae.compute_loss(reconstructed, quantization, feats)
        return codes + self.offsets, reconstructed, loss

    @torch.no_grad()
    def export(self, suffix=False):
        counts, result = Counter(), {}
        codes = torch.cat([self.rqvae.get_indices(chunk) for chunk in self.features.split(2048)])
        for key, row in zip(self.rows, codes.tolist()):
            tokens = [level[i] for level, i in zip(self.tokens, row)]
            if suffix:
                tokens.append(f"<p-{counts[tuple(row)]}>")
                counts[tuple(row)] += 1
            result[key] = tokens
        return result


class DualIndex(nn.Module):
    def __init__(self, data_dir, dataset, vocab, width, device, seed):
        super().__init__()
        items = json.loads((data_dir / f"{dataset}.item.json").read_text())
        users = json.loads((data_dir / f"{dataset}.user.json").read_text())["user_explicit_preference"]
        texts = [v["title"] + " " + v["description"] for v in items.values()]
        texts.extend(" ".join(profile) for profile in users.values())
        with threadpool_limits(limits=1, user_api="blas"):
            features = text_features(texts, width, seed).to(device)
            self.items = DynamicIndex(items, features[:len(items)], "abcd", vocab)
            self.users = DynamicIndex(users, features[len(items):], "zyxw", vocab)

    def forward(self, model, rows):
        # Quantize each distinct entity once. Column zero holds the target, never history.
        users = list(dict.fromkeys(uid for uid, _, _ in rows))
        items = list(dict.fromkeys(key for _, target, hist in rows for key in [target, *hist]))
        user_sid, user_repr, user_loss = self.users(users)
        item_sid, item_repr, item_loss = self.items(items)
        device = item_sid.device
        user_pos = {key: i for i, key in enumerate(users)}
        item_pos = {key: i for i, key in enumerate(items)}
        width = max(len(hist) for _, _, hist in rows) + 1
        positions = [[item_pos[target], *[item_pos[k] for k in hist], *[-1] * (width - len(hist) - 1)]
                     for _, target, hist in rows]
        positions = torch.tensor(positions, device=device)
        valid = positions.ne(-1)
        history = item_sid[positions[:, 1:]].masked_fill(~valid[:, 1:, None], 0)
        prefix = user_sid[[user_pos[uid] for uid, _, _ in rows]]
        inputs = torch.cat((prefix, history.flatten(1)), dim=1)
        labels = F.pad(item_sid[positions[:, 0]], (0, 1), value=1)

        # Couple the T5 encoder and the two RQ decoders via ED2-style alignment.
        hidden = model.encoder(input_ids=torch.cat((user_sid, item_sid))).last_hidden_state.mean(1)
        user_align = F.mse_loss(hidden[:len(users)].float(), user_repr.float())
        a = F.normalize(hidden[len(users):].float(), dim=1)[positions]
        b = F.normalize(item_repr.float(), dim=1)[positions]
        scores = torch.bmm(a, b.transpose(1, 2)) / 0.1
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        targets = torch.arange(width, device=device).expand_as(positions).masked_fill(~valid, -100)
        item_align = F.cross_entropy(scores.flatten(0, 1), targets.flatten())
        return inputs, labels, user_loss + item_loss + user_align + item_align


class SingleIndex(nn.Module):
    """One baseline RQ-VAE for the item SIDs used by ED2-Single."""

    def __init__(self, data_dir, dataset, vocab, width, device, seed):
        super().__init__()
        items = json.loads((data_dir / f"{dataset}.item.json").read_text())
        texts = [v["title"] + " " + v["description"] for v in items.values()]
        with threadpool_limits(limits=1, user_api="blas"):
            features = text_features(texts, width, seed).to(device)
            self.items = DynamicIndex(items, features, "abcd", vocab)

    def lookup(self, groups):
        # The reference sums per-example RQ-VAE means, then divides by the
        # number of item occurrences. Equal lengths can share one forward pass.
        buckets = {}
        for group in groups:
            buckets.setdefault(len(group), []).extend(group)
        keys, codes, losses = [], [], []
        for length, batch in buckets.items():
            ids, _, loss = self.items(batch)
            keys.extend(batch)
            codes.append(ids)
            losses.append(loss * (len(batch) // length))
        # Nearest-centroid IDs agree for repeated keys, even across examples.
        positions = {key: i for i, key in enumerate(keys)}
        return positions, torch.cat(codes), sum(losses) / len(keys)
