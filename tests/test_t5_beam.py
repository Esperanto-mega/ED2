import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

from t5_beam import CatalogBeam


class CatalogBeamTest(unittest.TestCase):
    @torch.no_grad()
    def test_rank_against_teacher_forced_scores(self):
        torch.manual_seed(0)
        model = T5ForConditionalGeneration(T5Config(
            vocab_size=24, d_model=16, d_kv=8, d_ff=32, num_heads=2, num_layers=2,
            pad_token_id=0, decoder_start_token_id=0, eos_token_id=1,
        )).eval()
        catalog = {"b": [2, 5, 9], "a": [2, 5, 8], "z": [2, 6, 8],
                   "x": [2, 7, 8], "c": [2, 5, 10], "y": [2, 7, 9]}
        beam = CatalogBeam(catalog, "cpu")
        inputs = torch.tensor([[11, 2, 7, 9, 0, 0, 0], [13, 2, 7, 8, 2, 5, 9]])
        # Score every item in one teacher-forced pass, then prune prefixes in Python.
        labels = torch.tensor([code + [1] for code in catalog.values()]).repeat(len(inputs), 1)
        expanded = inputs.repeat_interleave(len(catalog), dim=0)
        result = model(input_ids=expanded, attention_mask=expanded.ne(0), labels=labels)
        logp = result.logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        scores = logp.cumsum(1).view(len(inputs), len(catalog), -1)
        codes = [tuple(code) + (1,) for code in catalog.values()]
        items = dict(zip(codes, catalog))
        for k in (1, 2, 4, 6, 10):
            expected = []
            for sample in scores:
                prefixes = [()]
                for i, step in enumerate(sample.T):
                    choices = {code[:i + 1]: value for code, value in zip(codes, step.tolist())
                               if code[:i] in prefixes}
                    prefixes = sorted(choices, key=choices.get, reverse=True)[:k]
                expected.append([items[code] for code in prefixes])
            with self.subTest(beams=k):
                self.assertEqual(beam.recommend(model, inputs, k), expected)

    def test_reject_ambiguous_catalog(self):
        for catalog in ({}, {"a": [2], "b": [2]}, {"a": [2], "b": [3, 4]}):
            with self.assertRaises(ValueError):
                CatalogBeam(catalog, "cpu")


if __name__ == "__main__":
    unittest.main()
