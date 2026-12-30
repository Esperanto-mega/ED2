"""Hierarchical variational quantization for the T5 user and item indexers."""

import torch
from torch import nn
from torch.nn import functional as F

from index.models.layers import MLPLayers, kmeans
from t5_vmf import sample_vmf


def unit_direction(x, fallback=0.):
    # K-means can reconstruct a row exactly. Suppress roundoff-sized residuals
    # and codewords instead of scaling their gradients by 1 / eps.
    x = x.float()
    norm = x.norm(dim=1, keepdim=True)
    return torch.where(norm > 1e-5, x / norm.clamp_min(1e-5), fallback)


class VariationalLevel(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.embedding = nn.Embedding(size, dim)
        self.direction = nn.Linear(dim, dim, bias=False)
        self.concentration = nn.Linear(dim, 1)
        # Start near the residual direction used to fit the initial codebook.
        nn.init.eye_(self.direction.weight)
        nn.init.zeros_(self.concentration.weight)
        nn.init.constant_(self.concentration.bias, 3.)

    def forward(self, residual, sample):
        # vMF needs a unit mean even for an exactly reconstructed residual.
        fallback = residual.new_zeros(residual.size(1))
        fallback[0] = 1.
        mu = unit_direction(self.direction(residual), fallback)
        if sample:
            kappa = residual.size(1) * (F.softplus(self.concentration(residual)) + 1e-4)
            mu = sample_vmf(mu, kappa)

        # Score actual codewords in the same space as the residual K-means fit.
        # Expand -||r * mu - word||², omitting the constant shared by all words.
        words = self.embedding.weight
        radius = residual.norm(dim=1, keepdim=True)
        norm2 = words.square().sum(dim=1)
        logits = 16. * (radius * (mu @ words.T) - 0.5 * norm2) / radius.square().clamp_min(1e-4)
        # No direction remains after exact reconstruction. Choose the smallest
        # available correction in both modes, breaking ties by codebook order.
        other = torch.arange(len(words), device=words.device) != norm2.argmin()
        logits = logits.masked_fill((radius <= 1e-5) & other, -torch.inf)
        if sample:
            # Exact categorical draw in the forward pass, soft gradient in backward.
            assignment = F.gumbel_softmax(logits, hard=True)
            return assignment @ words, assignment.argmax(dim=1)
        codes = logits.argmax(dim=1)
        return self.embedding(codes), codes


class HVQAE(nn.Module):
    def __init__(self, in_dim, size, depth):
        super().__init__()
        self.encoder = MLPLayers([in_dim, 128, 64])
        self.decoder = MLPLayers([64, 128, in_dim])
        self.levels = nn.ModuleList(VariationalLevel(size, 64) for _ in range(depth))

    @torch.no_grad()
    def initialize(self, features):
        residual = self.encoder(features)
        for level in self.levels:
            centers = kmeans(residual, level.embedding.num_embeddings, 20)
            level.embedding.weight.copy_(centers)
            word, _ = level(residual, sample=False)
            residual = residual - word

    @torch.no_grad()
    def get_indices(self, features):
        # Export must be stable even when called during training.
        residual, codes = self.encoder(features), []
        for level in self.levels:
            word, code = level(residual, sample=False)
            residual = residual - word
            codes.append(code)
        return torch.stack(codes, dim=1)

    def forward(self, features):
        latent = self.encoder(features)
        residual = latent
        words, codes, losses = [], [], []
        for level in self.levels:
            word, code = level(residual, sample=self.training)
            losses.append(F.mse_loss(word, residual.detach())
                          + 0.25 * F.mse_loss(word.detach(), residual))
            words.append(word)
            codes.append(code)
            residual = residual - word
        reconstructed = self.decoder(sum(words))
        loss = F.mse_loss(reconstructed, features) + torch.stack(losses).mean()
        return latent, torch.stack(codes, dim=1), loss
