import json
import tempfile
import unittest
from pathlib import Path

import torch

from dataset_utils import HistoryWindows
from ed2_t5 import SIDs, build_model, held_out, interactions, load_checkpoint, main
from t5_index import DualIndex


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

    def test_joint_gradients_and_stable_export(self):
        torch.manual_seed(1)
        index = DualIndex(self.data, "tiny", self.vocab, 128, "cpu", 12)
        model = build_model(len(self.vocab))
        rows = [("0", "1", ["2"]), ("1", "2", ["0", "1"])]
        inputs, labels, auxiliary = index(model, rows)
        with torch.no_grad():
            users, _, _ = index.users(["0", "1"])
            items, _, _ = index.items(["0", "1", "2"])
            self.assertTrue(torch.equal(inputs[:, :4], users))
            self.assertTrue(torch.equal(inputs[0, 4:8], items[2]))
            self.assertTrue(inputs[0, 8:].eq(0).all())
            self.assertTrue(torch.equal(labels[:, :-1], items[1:]))
        lm = model(input_ids=inputs, attention_mask=inputs.ne(0), labels=labels, use_cache=False).loss
        (lm + auxiliary).backward()
        self.assertGreater(model.shared.weight.grad.norm(), 0)
        for side in (index.items, index.users):
            self.assertGreater(side.rqvae.encoder.mlp_layers[1].weight.grad.norm(), 0)
            for layer in side.rqvae.rq.vq_layers:
                self.assertTrue(torch.isfinite(layer.embedding.weight.grad).all())
        index.eval()
        self.assertEqual(index.items.export(True), index.items.export(True))
        with torch.no_grad():
            for level in index.items.rqvae.rq.vq_layers:
                level.embedding.weight.zero_()
        colliding = index.items.export(True)
        self.assertEqual([row[-1] for row in colliding.values()], [f"<p-{i}>" for i in range(8)])

    def test_train_reload_recommend_and_reuse_indices(self):
        args = ["train", "--device", "cpu", "--data_path", str(self.root), "--dataset", "tiny",
                "--epochs", "1", "--max_history", "2", "--batch_size", "16"]
        out = self.root / "joint"
        main(args + ["--output_dir", str(out)])
        model, sid, run = load_checkpoint(out, "cpu")
        self.assertEqual(model.config.model_type, "t5")
        self.assertEqual((model.config.num_layers, model.config.num_decoder_layers), (4, 4))
        self.assertEqual(run["joint_epochs"], 1)
        self.assertEqual(len(sid.items["0"]), 5)
        # Neither reusing IDs nor serving a checkpoint requires metadata.
        for suffix in ["item", "user"]:
            (self.data / f"tiny.{suffix}.json").unlink()
        fixed = self.root / "fixed"
        main(args + ["--index_dir", str(out), "--output_dir", str(fixed)])
        self.assertEqual(load_checkpoint(fixed, "cpu")[2]["joint_epochs"], 0)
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
