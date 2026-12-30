"""Joint user/item indexing for ED2-T5, using only local text and SID tokens."""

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

from index.models.rqvae import RQVAE


def _direction(x):
    # K-means can exactly reconstruct a row before the last level. Suppress
    # roundoff-sized residuals instead of scaling their gradients by 1 / eps.
    x = x.float()
    norm = x.norm(dim=1, keepdim=True)
    return torch.where(norm > 1e-5, x / norm.clamp_min(1e-5), 0.)


def _alignment(queries, candidates, weighted):
    # Eqs. (8)-(10) use negative probabilities, with no outer logarithm.
    q, c = _direction(queries), _direction(candidates)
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
    # Retrieve actual codewords. The straight-through output of the quantizer
    # would cut the codebook gradient and cancel the next residual's gradient.
    residual = latent
    losses = []
    for m, level in enumerate(levels):
        word = level.embedding(codes[:, m])
        losses.append(alignment(residual, word, weighted=True))
        residual = residual - word
    return torch.stack(losses).mean()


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

    def forward(self, keys, token_weight=0.):
        feats = self.features[[self.rows[k] for k in keys]]
        latent = self.rqvae.encoder(feats)
        quantized, quantization, codes = self.rqvae.rq(latent)
        reconstructed = self.rqvae.decoder(quantized)
        loss, _ = self.rqvae.compute_loss(reconstructed, quantization, feats)
        if token_weight:
            loss = loss + token_weight * token_alignment(latent, codes, self.rqvae.rq.vq_layers)
        return codes + self.offsets, feats, loss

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

    def forward(self, model, rows, predict_user=False, beta1=0.5, beta2=1.0):
        # Swap entity roles for User Co-Purchase. Each branch has its own
        # negative pool of distinct entities, including the prediction targets.
        source, target_index = (self.items, self.users) if predict_user else (self.users, self.items)
        anchors = list(dict.fromkeys(key for key, _, _ in rows))
        entities = list(dict.fromkeys(key for _, target, hist in rows for key in [target, *hist]))
        anchor_sid, anchor_text, anchor_loss = source(anchors, beta2 / 2)
        entity_sid, entity_text, entity_loss = target_index(entities, beta2 / 2)
        device = entity_sid.device
        anchor_pos = {key: i for i, key in enumerate(anchors)}
        entity_pos = {key: i for i, key in enumerate(entities)}
        width = max(len(hist) for _, _, hist in rows) + 1
        positions = [[entity_pos[target], *[entity_pos[k] for k in hist], *[-1] * (width - len(hist) - 1)]
                     for _, target, hist in rows]
        positions = torch.tensor(positions, device=device)
        history = entity_sid[positions[:, 1:]].masked_fill(positions[:, 1:, None].eq(-1), 0)
        prefix = anchor_sid[[anchor_pos[key] for key, _, _ in rows]]
        inputs = torch.cat((prefix, history.flatten(1)), dim=1)
        labels = F.pad(entity_sid[positions[:, 0]], (0, 1), value=1)

        auxiliary = anchor_loss + entity_loss
        if beta1:
            sids = torch.cat((anchor_sid, entity_sid))
            hidden = model.encoder(input_ids=sids).last_hidden_state.mean(1)
            id_loss = (alignment(hidden[:len(anchors)], anchor_text)
                       + alignment(hidden[len(anchors):], entity_text)) / 2
            auxiliary = auxiliary + beta1 * id_loss
        return inputs, labels, auxiliary
