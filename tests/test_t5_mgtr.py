import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from t5_index import alignment, token_alignment


class MGTRTest(unittest.TestCase):
    def test_paper_ratios_including_reciprocal_weights(self):
        # The diagonal similarity is 1, the off-diagonal similarity is 1/2.
        eye = torch.eye(2)
        ratio = math.exp(-0.5)
        self.assertAlmostEqual(alignment(eye, eye).item(), -1 / (1 + ratio), places=6)
        self.assertAlmostEqual(alignment(eye, eye, True).item(), -1 / (1 + 2 * ratio), places=6)
        # Swap candidates. The numerator must match the entity at the same position.
        self.assertAlmostEqual(alignment(eye, eye.flip(0), True).item(), -ratio / (ratio + 2), places=6)
        for weighted in (False, True):
            self.assertAlmostEqual(alignment(eye[:1], eye[:1], weighted).item(), -1.)
            same = torch.ones(3, 2)
            self.assertAlmostEqual(alignment(same, same, weighted).item(), -1 / 3, places=6)

    def test_exact_residuals_and_gradient_to_every_codebook(self):
        torch.manual_seed(123)
        latent = torch.randn(5, 7, requires_grad=True)
        levels = [nn.Module() for _ in range(4)]
        codes = torch.randint(0, 3, (5, 4))
        words = []
        for m, level in enumerate(levels):
            level.embedding = nn.Embedding(3, 7)
            words.append(level.embedding(codes[:, m]))
        expected = []
        for m, word in enumerate(words):
            residual = latent - sum(words[:m])
            for i in range(len(latent)):
                score = (1 + F.cosine_similarity(residual[i:i+1], word)) / 2
                weight = (1 + F.cosine_similarity(residual[i:i+1], residual)) / 2
                expected.append(-score[i].exp() / (score.exp() / weight).sum())
        actual = token_alignment(latent, codes, levels)
        torch.testing.assert_close(actual, torch.stack(expected).mean())
        actual.backward()
        for param in [latent] + [layer.embedding.weight for layer in levels]:
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm(), 0)

    def test_zero_and_near_zero_vectors_do_not_amplify_gradients(self):
        q = torch.tensor([[0., 0.], [1e-8, 0.], [1., 0.], [0., 1.]], requires_grad=True)
        c = q.detach().clone().requires_grad_()
        alignment(q, c, weighted=True).backward()
        for grad in (q.grad, c.grad):
            self.assertTrue(grad[:2].eq(0).all())
            self.assertGreater(grad[2:].norm(), 0.)

    def test_opposites_and_large_batch(self):
        q = torch.tensor([[0., 0.], [1., 0.], [-1., 0.]], requires_grad=True)
        loss = alignment(q, q.flip(0), weighted=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(q.grad).all())
        # All 513 candidates must remain available above the checkpoint threshold.
        torch.manual_seed(30)
        x = torch.randn(513, 16, requires_grad=True)
        c = torch.randn_like(x, requires_grad=True)
        score = (1 + F.normalize(x) @ F.normalize(c).T) / 2
        weight = (1 + F.normalize(x) @ F.normalize(x).T) / 2
        expected = -(score.diagonal().exp() / (score.exp() / weight).sum(1)).mean()
        actual = alignment(x, c, weighted=True)
        torch.testing.assert_close(actual, expected)
        reference = torch.autograd.grad(expected, (x, c))
        observed = torch.autograd.grad(actual, (x, c))
        for a, b in zip(observed, reference):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-4)
