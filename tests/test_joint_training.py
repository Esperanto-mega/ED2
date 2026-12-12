import argparse
import json
import string
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sentencepiece as spm
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from collator import Collator, VanillaCollator
from prompt import all_prompt
from rq_llama import LlamaWithRQ, alignment_loss
from utils import load_datasets, parse_dataset_args, parse_global_args, parse_rqvae_args, parse_train_args


def tiny_batch(root):
    # Exercise the real tokenizer and PEFT wrappers without downloading a checkpoint.
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter([string.printable.strip() + " ？"]), model_prefix=str(root / "tokenizer"),
        model_type="char", vocab_size=128, hard_vocab_limit=False, minloglevel=2,
    )
    config = LlamaConfig(vocab_size=128, hidden_size=16, intermediate_size=32,
                         num_attention_heads=2, num_hidden_layers=1)
    LlamaForCausalLM(config).save_pretrained(root)

    history = {u: list(range(5)) for u in ("0", "1", "2")}
    query = {"item": 2, "inters": [0, 1], "querys": ["music", "guitar"]}
    files = {
        "item": {i: {"title": f"item {i}", "description": "guitar" * (i + 1)} for i in range(5)},
        "inter": history,
        "inter.user": {"0": list(history)},
        "user": {"user_explicit_preference": {u: [f"music {u}"] for u in history},
                 "user_vague_intention": {"train": {u: query for u in history}}},
    }
    (root / "tiny").mkdir()
    for name, rows in files.items():
        (root / "tiny" / f"tiny.{name}.json").write_text(json.dumps(rows))

    parser = argparse.ArgumentParser()
    for parse in (parse_global_args, parse_train_args, parse_dataset_args, parse_rqvae_args):
        parse(parser)
    args = parser.parse_args([
        "--base_model", str(root), "--data_path", str(root), "--dataset", "tiny",
        "--only_train_response", "--model_max_length", "512", "--layers", "8",
        "--e_dim", "4", "--num_emb_list", "4", "4", "4", "4", "--lora_r", "2",
    ])
    args.tasks = ",".join(all_prompt)
    args.train_prompt_sample_num = ",".join(["1"] * len(all_prompt))
    args.train_data_sample_num = ",".join(["0"] * len(all_prompt))
    config.args = vars(args)
    model = LlamaWithRQ(config)
    train, _ = load_datasets(args)
    with patch("data.random.randint", return_value=0):
        rows = [ds[0] if i % 2 else ds[len(ds) - 1] for i, ds in enumerate(train.datasets)]
    return model, VanillaCollator(args, model.tokenizer)(rows)


class JointTrainingTest(unittest.TestCase):
    def test_sid_tokens_match_string_rendering(self):
        with tempfile.TemporaryDirectory() as folder:
            model, _ = tiny_batch(Path(folder))
        tokenizer = model.tokenizer
        codes = ["<a-1><b-2><c-3><d-0>", "<a-2><b-0><c-3><d-1>",
                 "<z-3><y-2><x-0><w-1>", "<z-2><y-3><x-1><w-0>"]
        sids = tokenizer(codes, add_special_tokens=False, return_tensors="pt").input_ids
        with patch.object(model, "_pool") as pool:
            model._encode_sids(sids)
            expected = tokenizer(codes, return_tensors="pt")
            torch.testing.assert_close(pool.call_args.args[0], expected.input_ids)
            torch.testing.assert_close(pool.call_args.args[1], expected.attention_mask)

        prompts = ["{user} saw {inters}:", "{users} clicked {item}. Who else?", "Short:"]
        targets = [p + answer for p, answer in zip(prompts, ["{item}", "{user}", "music"])]
        layouts = [dict(user=[2], inters=[0, 1], item=[1]),
                   dict(item=[0], users=[3, 2], user=[2]), {}]
        rows = []
        for prompt, target, fields in zip(prompts, targets, layouts):
            values = {k: ", ".join(codes[i] for i in indices) for k, indices in fields.items()}
            rows.append(dict(input_ids=prompt.format(**values), labels=target.format(**values)))

        # Also truncate midway through the first response SID.
        for limit in (512, len(tokenizer(rows[0]["input_ids"]).input_ids) + 2):
            tokenizer.model_max_length = limit
            for response_only in (True, False):
                model.args["only_train_response"] = response_only
                reference = Collator(SimpleNamespace(**model.args), tokenizer)(rows)
                actual = model._lm_inputs(prompts, [t + tokenizer.eos_token for t in targets], layouts, sids)
                for key in ("input_ids", "attention_mask", "labels"):
                    torch.testing.assert_close(actual[key], reference[key])

    def test_text_buckets_restore_order_and_pooling(self):
        with tempfile.TemporaryDirectory() as folder:
            model, _ = tiny_batch(Path(folder))
        model.eval()
        model.tokenizer.model_max_length = 48
        entities = [('item', '4'), ('user', '0'), ('item', '1'), ('user', '0')]
        with torch.no_grad():
            individual = torch.cat([model._encode_texts([entity]) for entity in entities])
        with patch.object(model, '_pool', wraps=model._pool) as pool:
            batched = model._encode_texts(entities)
        torch.testing.assert_close(batched, individual)
        self.assertFalse(batched.requires_grad)
        self.assertLess(pool.call_count, len(entities))
        self.assertTrue(all(call.args[0].numel() <= 48 for call in pool.call_args_list))

    def test_alignment_preserves_sample_boundaries_and_weights(self):
        # Two separate histories with the same vectors must not become negatives.
        a = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [2., 2.], [3., 3.], [1., 1.]])
        b = a.clone()
        b[4:] = 0
        groups = [[(slice(0, 2), True), (slice(4, 5), False)],
                  [(slice(2, 4), True)],
                  [(slice(5, 6), False), (slice(6, 7), False)]]
        loss = alignment_loss(a, b, groups)
        expected_cts = torch.log1p(torch.exp(torch.tensor(-10.)))
        torch.testing.assert_close(loss, expected_cts + (4 + 2 * (9 + 1)) / 3)

    def test_mixed_tasks_batched_forward_and_gradients(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            model, batch = tiny_batch(Path(folder))
        self.assertEqual(len(set(batch["task"])), 12)
        calls = []

        def record_call(module, args, kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            calls.append((torch.is_grad_enabled(), ids.shape[0]))

        with model.model.get_decoder().register_forward_pre_hook(record_call, with_kwargs=True):
            loss = model.train()(**batch).loss
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(not grad and size > 1 for grad, size in calls))
        self.assertLess(len(calls), len(batch["task"]))
        loss.backward()
        for group in ("item_rqvae.encoder", "user_rqvae.encoder", "lora_B", "lm_head"):
            grads = [p.grad for name, p in model.named_parameters() if group in name and p.grad is not None]
            self.assertTrue(any(g.abs().sum() > 0 for g in grads), group)
            self.assertTrue(all(g.isfinite().all() for g in grads), group)
