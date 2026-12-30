import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset_utils import HistoryWindows
from ed2_t5 import SIDs, build_model, held_out, interactions, load_checkpoint, main, warmup_indexer
from t5_index import DualIndex, alignment, token_alignment
from t5_preferences import preference_batch


class ED2T5Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "tiny"
        self.data.mkdir()
        self.history = {str(i): [i, 1, "2", 3, 4, 5] for i in range(8)}
        self.history["0"] = [0, "1", 2, 4, 5]
        tables = {
            "inter": self.history,
            "item": {str(i): {"title": f"Instrument {i}", "description": f"product{i}"} for i in range(8)},
            "user": {"user_explicit_preference": {u: [f"preference{u}"] for u in self.history}},
        }
        for name, table in tables.items():
            (self.data / f"tiny.{name}.json").write_text(json.dumps(table))
        self.vocab = {"<pad>": 0, "</s>": 1}

    def test_split_and_whole_history(self):
        seqs = interactions(self.data, "tiny")
        train = HistoryWindows(seqs, 2, holdout=2)
        self.assertEqual(train[1], ("0", "2", ["0", "1"]))
        self.assertEqual(held_out(seqs, "valid", 2)[0], ("0", "4", ["1", "2"]))
        self.assertEqual(held_out(seqs, "test", 2)[0], ("0", "5", ["2", "4"]))
        items = {str(i): [f"<a-{i // 2}>", f"<p-{i % 2}>"] for i in range(8)}
        users = {u: ["<z-0>"] for u in seqs}
        sid = SIDs(items, users, self.vocab, "cpu")
        inputs, labels, _ = sid.batch([train[0], train[1]])
        self.assertEqual(inputs.tolist(), [sid.users["0"] + sid.items["0"] + [0, 0],
                                           sid.users["0"] + sid.items["0"] + sid.items["1"]])
        self.assertEqual(labels.tolist(), [sid.items["1"] + [1], sid.items["2"] + [1]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            SIDs({"0": ["a"], "1": ["a"]}, users, self.vocab, "cpu")

    def test_empty_and_short_histories(self):
        for table in ({}, {"0": [1, 2]}):
            (self.data / "tiny.inter.json").write_text(json.dumps(table))
            with self.assertRaisesRegex(ValueError, "at least three"):
                interactions(self.data, "tiny")

    def test_copurchase_swaps_roles_without_leaking_the_target(self):
        # Anchor and target have the same raw key but come from separate tables.
        rows = [("0", "0", ["1"]), ("1", "2", ["0", "1"])]
        items = {str(i): [f"<a-{i}>", "<p-0>"] for i in range(2)}
        users = {str(i): [f"<z-{i}>"] for i in range(3)}
        sid = SIDs(items, users, self.vocab.copy(), "cpu")
        inputs, labels, _ = sid.batch(rows, predict_user=True)
        self.assertEqual(inputs.tolist(), [sid.items["0"] + sid.users["1"] + [0],
                                           sid.items["1"] + sid.users["0"] + sid.users["1"]])
        self.assertEqual(labels.tolist(), [sid.users["0"] + [1], sid.users["2"] + [1]])
        index = DualIndex(self.data, "tiny", self.vocab, 128, "cpu", 12).eval()
        model = build_model(len(self.vocab))
        with torch.no_grad():
            inputs, labels, _ = index(model, rows, predict_user=True)
            item, _, _ = index.items(["0", "1"])
            user, _, _ = index.users(["0", "1", "2"])
            torch.testing.assert_close(inputs[:, :4], item)
            torch.testing.assert_close(inputs[0, 4:8], user[1])
            torch.testing.assert_close(inputs[1, 4:], user[:2].flatten())
            self.assertTrue(inputs[0, 8:].eq(0).all())
            torch.testing.assert_close(labels[:, :-1], user[[0, 2]])
            self.assertTrue(labels[:, -1].eq(1).all())

    def test_mgtr_independent_weights_and_original_text_targets(self):
        np.random.seed(15)  # K-means uses NumPy's RNG.
        torch.manual_seed(15)
        index = DualIndex(self.data, "tiny", self.vocab, 128, "cpu", 12).eval()
        model = build_model(len(self.vocab)).eval()
        # A pair of users can share a code and give a valid zero contrastive
        # gradient. Include the whole tiny catalog when checking every level.
        keys = list(self.history)
        rows = [(key, key, ["0"]) for key in keys]
        base = index(model, rows, beta1=0, beta2=0)[2]
        index_only = index(model, rows, beta1=1, beta2=0)[2] - base
        token_only = index(model, rows, beta1=0, beta2=1)[2] - base
        mixed = index(model, rows, beta1=0.25, beta2=1.5)[2]
        torch.testing.assert_close(mixed, base + 0.25 * index_only + 1.5 * token_only)

        expected_id, expected_token = 0., 0.
        for side in (index.users, index.items):
            text = side.features[[side.rows[key] for key in keys]]
            latent = side.hvqae.encoder(text)
            codes = side.hvqae.get_indices(text)
            hidden = model.encoder(input_ids=codes + side.offsets).last_hidden_state.mean(1)
            expected_id += alignment(hidden, text) / 2
            expected_token += token_alignment(latent, codes, side.hvqae.levels) / 2
        torch.testing.assert_close(index_only, expected_id)
        torch.testing.assert_close(token_only, expected_token)
        self.assertGreater(torch.autograd.grad(index_only, model.shared.weight)[0].norm(), 0.)
        tables = [q.embedding.weight for side in (index.users, index.items) for q in side.hvqae.levels]
        for grad in torch.autograd.grad(token_only, tables):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm(), 0.)

    def test_joint_gradients_and_stable_export(self):
        torch.manual_seed(1)
        index = DualIndex(self.data, "tiny", self.vocab, 128, "cpu", 12).eval()
        model = build_model(len(self.vocab))
        rows = [("0", "1", ["2"]), ("1", "2", ["0", "1"])]
        with torch.no_grad():
            inputs, labels, _ = index(model, rows)
            users, _, _ = index.users(["0", "1"])
            items, _, _ = index.items(["0", "1", "2"])
            self.assertTrue(torch.equal(inputs[:, :4], users))
            self.assertTrue(torch.equal(inputs[0, 4:8], items[2]))
            self.assertTrue(inputs[0, 8:].eq(0).all())
            self.assertTrue(torch.equal(labels[:, :-1], items[1:]))
        index.train()
        inputs, labels, auxiliary = index(model, rows)
        lm = model(input_ids=inputs, attention_mask=inputs.ne(0), labels=labels, use_cache=False).loss
        (lm + auxiliary).backward()
        self.assertGreater(model.shared.weight.grad.norm(), 0)
        for side in (index.items, index.users):
            self.assertGreater(side.hvqae.encoder.mlp_layers[1].weight.grad.norm(), 0)
            for layer in side.hvqae.levels:
                self.assertTrue(torch.isfinite(layer.embedding.weight.grad).all())
        index.eval()
        self.assertEqual(index.items.export(True), index.items.export(True))
        with torch.no_grad():
            for level in index.items.hvqae.levels:
                level.embedding.weight.zero_()
        colliding = index.items.export(True)
        self.assertEqual([row[-1] for row in colliding.values()], [f"<p-{i}>" for i in range(8)])

    def test_indexer_warmup_and_skip(self):
        torch.manual_seed(41)
        index = DualIndex(self.data, "tiny", self.vocab, 128, "cpu", 12)
        sides = [index.items, index.users]
        before = [side.hvqae.encoder.mlp_layers[1].weight.detach().clone() for side in sides]
        warmup_indexer(index, epochs=0, batch_size=4, lr=1e-3)
        for side, initial in zip(sides, before):
            self.assertTrue(torch.equal(side.hvqae.encoder.mlp_layers[1].weight, initial))
        with patch("ed2_t5.build_model") as build:
            warmup_indexer(index, epochs=1, batch_size=4, lr=1e-3)
            build.assert_not_called()
        for side, initial in zip(sides, before):
            current = side.hvqae.encoder.mlp_layers[1].weight
            self.assertTrue(current.isfinite().all())
            self.assertFalse(torch.equal(current, initial))

    def test_train_reload_recommend_and_reuse_indices(self):
        path = self.data / "tiny.user.json"
        data = json.loads(path.read_text())
        data["user_vague_intention"] = {"train": {
            "0": {"inters": [0, 1], "item": 2, "querys": ["strings"]},
            "1": {"inters": [1, 1, 2], "item": 3, "querys": ["a new guitar"]},
        }}
        path.write_text(json.dumps(data))
        args = ["train", "--device", "cpu", "--data_path", str(self.root), "--dataset", "tiny",
                "--epochs", "1", "--max_history", "2", "--batch_size", "16"]
        out = self.root / "joint"
        with patch.object(DualIndex, "forward", autospec=True, side_effect=DualIndex.forward) as dual, \
                patch("ed2_t5.preference_batch", wraps=preference_batch) as prefs:
            main(args + ["--output_dir", str(out), "--beta1", "0.2", "--beta2", "1.5"])
        expected = {"preferenceobtain": 8, "history2query": 2, "query2item": 2}
        # One batch per task in joint training, one in fixed training, none in validation.
        self.assertCountEqual([c.args[0] for c in prefs.call_args_list], list(expected) * 2)
        self.assertEqual({c.kwargs["predict_user"] for c in dual.call_args_list}, {True, False})
        self.assertTrue(all((c.kwargs["beta1"], c.kwargs["beta2"]) == (0.2, 1.5)
                            for c in dual.call_args_list))
        model, sid, run = load_checkpoint(out, "cpu")
        self.assertEqual(model.config.model_type, "t5")
        self.assertEqual((model.config.num_layers, model.config.num_decoder_layers), (4, 4))
        self.assertEqual(run["joint_epochs"], 1)
        self.assertEqual((run["indexer"], run["warmup_epochs"], run["warmup_lr"]), ("HVQAE", 1, 1e-3))
        self.assertEqual(run["preference_examples"], expected)
        self.assertTrue((out / "preference_tokenizer.json").is_file())
        self.assertEqual((run["beta1"], run["beta2"]), (0.2, 1.5))
        self.assertGreater(run["copurchase_windows"], 0)
        self.assertEqual(len(sid.items["0"]), 5)
        # Neither reusing IDs nor serving a checkpoint requires metadata.
        for suffix in ["item", "user"]:
            (self.data / f"tiny.{suffix}.json").unlink()
        fixed = self.root / "fixed"
        with patch.object(SIDs, "batch", autospec=True, side_effect=SIDs.batch) as batches:
            main(args + ["--index_dir", str(out), "--output_dir", str(fixed)])
        self.assertEqual({c.kwargs["predict_user"] for c in batches.call_args_list}, {True, False})
        self.assertFalse(batches.call_args_list[-1].kwargs["predict_user"])  # validation
        metadata = load_checkpoint(fixed, "cpu")[2]
        self.assertEqual((metadata["joint_epochs"], metadata["beta1"], metadata["beta2"]), (0, 0, 0))
        self.assertEqual((metadata["indexer"], metadata["warmup_epochs"]), ("fixed", 0))
        self.assertEqual(metadata["preference_examples"], {})
        for folder in (out, fixed):
            base = ["--device", "cpu", "--checkpoint", str(folder)]
            result = main(["evaluate", *base, "--data_path", str(self.root), "--batch_size", "3"])
            self.assertEqual(result["users"], 8)
            self.assertEqual(result["hit@10"], 1.)
            self.assertTrue(0. <= result["ndcg@5"] <= 1.)
            query = ["recommend", *base, "--top_k", "3", "--user_id", "0", "--history"]
            ranked = main(query + ["0", "1", "2"])
            self.assertEqual(ranked, main(query + ["1", "2"]))
            self.assertEqual(len(set(ranked)), 3)
            self.assertTrue(set(ranked) <= sid.items.keys())
