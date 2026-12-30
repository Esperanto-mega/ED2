"""Batched von Mises–Fisher sampling (Wood, 1994, doi:10.1080/03610919408813161)."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def _accepted_beta(kappa, b, p):
    alpha = kappa.new_tensor(p / 2)
    beta = torch.distributions.Beta(alpha, alpha, validate_args=False)
    pending = torch.ones_like(kappa, dtype=torch.bool)
    chosen = torch.zeros_like(kappa)
    # Propose in parallel to avoid a device synchronization per trial.
    for _ in range(8):
        z = beta.sample((len(kappa), 8))
        denom = 1 - z + b * z
        # Algebraically simplified Wood acceptance ratio avoids subtracting
        # nearly identical axial coordinates at large concentrations.
        ratio = 2 * (kappa * b) * (1 - 2 * z) / ((1 + b) * denom)
        ratio += p * ((1 + b) / (2 * denom)).log()
        accepted = ratio >= torch.rand_like(z).log()
        first = accepted.int().argmax(1, keepdim=True)
        chosen = torch.where(pending, z.gather(1, first), chosen)
        pending &= ~accepted.any(1, keepdim=True)
        if not pending.any():
            return chosen
    raise RuntimeError("vMF rejection sampling failed after 64 proposals. Check concentrations.")


def sample_vmf(mu, kappa):
    """Sample around unit directions [N,D] with positive concentrations [N,1].

    The forward pass uses rejection sampling. Gradients through the accepted
    proposal omit the rejection correction, giving a biased pathwise surrogate.
    """
    p = mu.size(1) - 1
    half = kappa.new_tensor(p / 2)
    root = torch.hypot(kappa, half)
    b = (half / root) / (1 + kappa / root)
    z = _accepted_beta(kappa, b, p)
    denom = 1 - z + b * z
    axial = (1 - z - b * z) / denom
    # Equivalent to sqrt(1 - axial**2), including when axial rounds to 1.
    radial = 2 * ((1 - z) * b * z).sqrt() / denom
    noise = torch.randn_like(mu)
    tangent = noise - (noise * mu).sum(dim=1, keepdim=True) * mu
    return axial * mu + radial * F.normalize(tangent, dim=1)
