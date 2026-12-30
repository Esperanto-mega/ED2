import math
import unittest

import torch
from torch.nn import functional as F

from t5_hvqae import HVQAE, VariationalLevel
from t5_vmf import sample_vmf


class VonMisesFisherTest(unittest.TestCase):
    def test_near_zero_centroid_has_bounded_gradient(self):
        torch.manual_seed(57)
        level = VariationalLevel(2, 64)
        with torch.no_grad():
            level.embedding.weight[0].fill_(1e-8)
        words, codes = level(torch.randn(64, 64), sample=True)
        words.sum().backward()
        count = codes.eq(0).sum().item()
        self.assertGreater(count, 0)
        grad = level.embedding.weight.grad[0]
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad.norm(), 0.)
        self.assertLess(grad.abs().max(), 2 * len(words))

    def test_nearest_word_preserves_radius_and_zero_residual(self):
        level = VariationalLevel(4, 64)
        x, y = torch.eye(64)[:2]
        with torch.no_grad():
            level.embedding.weight.copy_(torch.stack([10 * x, x, 2 * y, -0.1 * x]))
        # The first two words have identical directions but distinct radii.
        residual = torch.stack([x, 8 * x, 0.2 * x + 1.8 * y])
        _, codes = level(residual, sample=False)
        self.assertEqual(codes.tolist(), [1, 0, 2])

        for sample in (False, True):
            tiny = torch.stack([0 * x, 1e-7 * x, 1e-5 * y]).requires_grad_()
            words, codes = level(tiny, sample=sample)
            self.assertEqual(codes.tolist(), [3, 3, 3])
            if sample:
                words.sum().backward()
                self.assertTrue(tiny.grad.isfinite().all())
                self.assertTrue(level.embedding.weight.grad.isfinite().all())

        with torch.no_grad():
            level.embedding.weight[2:].zero_()
        for sample in (False, True):
            level.zero_grad(set_to_none=True)
            words, codes = level(torch.zeros(16, 64), sample=sample)
            self.assertTrue(words.eq(0).all())
            self.assertTrue(codes.eq(2).all())
            words.sum().backward()
            grad = level.embedding.weight.grad
            self.assertTrue(grad.isfinite().all())
            self.assertTrue(grad[2].eq(16).all())

    def test_hvqae_samples_in_training_and_exports_by_residual_argmax(self):
        torch.manual_seed(22)
        index = HVQAE(128, 16, 4)
        features = torch.randn(32, 128)
        latent, codes, loss = index(features)
        self.assertFalse(torch.equal(codes, index(features)[1]))
        loss.backward()
        residual = latent.detach()
        expected = []
        for level in index.levels:
            for parameter in (level.direction.weight, level.concentration.weight, level.embedding.weight):
                self.assertTrue(parameter.grad.isfinite().all())
                self.assertGreater(parameter.grad.norm(), 0.)
            # Identity mean heads at initialization. Recompute without the sampler.
            table = level.embedding.weight.detach()
            self.assertEqual(table.shape, (16, 64))
            code = torch.cdist(residual, table).argmin(1)
            expected.append(code)
            residual = residual - table[code]
        expected = torch.stack(expected, dim=1)
        state = torch.get_rng_state()
        torch.testing.assert_close(index.get_indices(features), expected)
        torch.testing.assert_close(index.eval()(features)[1], expected)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_projection_matches_three_dimensional_mean(self):
        torch.manual_seed(42)
        # On S² the expected projection on the mean direction is coth(k) - 1/k.
        mu = F.normalize(torch.tensor([[1., -2., 3.]]), dim=1).expand(8192, -1)
        for k in (0.1, 4.0):
            samples = sample_vmf(mu, torch.full((len(mu), 1), k))
            projection = (samples * mu).sum(1).mean().item()
            self.assertAlmostEqual(projection, 1 / math.tanh(k) - 1 / k, delta=0.025)

    def test_concentration_reproducibility_and_unit_norm(self):
        torch.manual_seed(13)
        mu = F.normalize(torch.randn(2048, 64), dim=1)
        kappa = torch.tensor([1e-7, 1e6]).repeat_interleave(1024).view(-1, 1)
        torch.manual_seed(5)
        samples = sample_vmf(mu, kappa)
        torch.manual_seed(5)
        torch.testing.assert_close(sample_vmf(mu, kappa), samples)
        self.assertFalse(torch.equal(sample_vmf(mu, kappa), samples))
        torch.testing.assert_close(samples.norm(dim=1), torch.ones(len(mu)))
        projections = (samples * mu).sum(1)
        self.assertLess(projections[:1024].mean().abs(), 0.025)
        self.assertGreater(projections[1024:].mean(), 0.999)

    def test_gradients_through_direction_and_concentration(self):
        torch.manual_seed(21)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            raw = torch.randn(4, 64, device=device, requires_grad=True)
            kappa = torch.tensor([[1e-7], [1.], [192.], [1e6]], device=device, requires_grad=True)
            mu = F.normalize(raw, dim=1)
            samples = sample_vmf(mu, kappa)
            self.assertEqual(samples.device, raw.device)
            (samples * torch.randn_like(samples)).sum().backward()
            for grad in (raw.grad, kappa.grad):
                self.assertTrue(grad.isfinite().all())
                self.assertTrue((grad.norm(dim=1) > 0).all())
