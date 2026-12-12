import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from data_finetune import BaseDataset
from evaluate import build_sid_constraints, generate_topk, get_metrics_results, reduce_metrics


class Tokenizer:
    eos_token_id = 2
    vocab = {"<a-0>": 6, "<a-1>": 7, "<p-0>": 8, "<p-1>": 9}

    def __len__(self):
        return 12

    def get_vocab(self):
        return self.vocab

    def __call__(self, text):
        return {"input_ids": [1, 4, 5] if text == "Response:" else [1, self.vocab[text]]}


class EvaluationTest(unittest.TestCase):
    def test_left_padded_beam_search_matches_prefix_callback(self):
        torch.manual_seed(3)
        tokenizer = Tokenizer()
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=len(tokenizer), num_hidden_layers=1, hidden_size=16,
            intermediate_size=32, num_attention_heads=2, pad_token_id=0,
        )).eval()
        dataset = BaseDataset.__new__(BaseDataset)
        dataset.indices = {"1": ["<a-0>", "<p-0>"], "2": ["<a-1>", "<p-1>"]}
        dataset.allowed_tokens = None
        blocked, items = build_sid_constraints(dataset.indices, tokenizer, "cpu")
        ids = torch.tensor([[0, 0, 1, 4, 5], [1, 4, 5, 4, 5]])
        inputs = {"input_ids": ids, "attention_mask": ids.ne(0).long()}
        reference = model.generate(
            **inputs, max_new_tokens=10, num_beams=4, num_return_sequences=4,
            prefix_allowed_tokens_fn=dataset.get_prefix_allowed_tokens_fn(tokenizer),
            early_stopping=True,
        )
        self.assertTrue(reference[:, -1].eq(tokenizer.eos_token_id).all())
        for filtered in [False, True]:
            for item in items.values():
                expected = []
                for row in reference[:, ids.size(1):-1].reshape(2, 4, 2):
                    labels = [items.get(tuple(code)) for code in row.tolist()]
                    if filtered:
                        labels.sort(key=lambda label: label is None)
                    expected.append([int(label == item) for label in labels])
                actual = generate_topk(model, inputs, [item, item], 4, blocked, items, filtered)
                self.assertEqual(expected, actual)

    @patch("evaluate.dist.is_initialized", return_value=True)
    def test_uneven_and_empty_shards_reduce_once(self, _):
        metrics = ["hit@1", "hit@3", "ndcg@3"]
        for n in [2, 7]:
            rows = [[int(i % 3 == j) for j in range(3)] for i in range(n)]
            expected = get_metrics_results(rows, metrics)
            shards = [rows[rank::3] for rank in range(3)]
            sums = [get_metrics_results(shard, metrics) for shard in shards]

            def add_other_ranks(totals):
                for shard, values in zip(shards[1:], sums[1:]):
                    totals += torch.tensor([len(shard), *values.values()], dtype=torch.float64)

            with patch("evaluate.dist.all_reduce", side_effect=add_other_ranks) as reduce:
                actual = reduce_metrics(sums[0], len(shards[0]), n, "cpu")
                reduce.assert_called_once()
            for name in metrics:
                self.assertAlmostEqual(expected[name] / n, actual[name])


if __name__ == "__main__":
    unittest.main()
