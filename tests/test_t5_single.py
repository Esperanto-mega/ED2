import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset_utils import HistoryWindows
from ed2_t5 import SIDs, build_model, interactions, load_checkpoint, main
from t5_index import SingleIndex, alignment, token_alignment
from t5_single import SingleTasks


class ED2T5SingleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "tiny"
        self.data.mkdir()
        self.history = {"alice": [0, 1, 2, 3, 4], "bob": [5, 1, 2, 6, 7]}
        (self.data / "tiny.inter.json").write_text(json.dumps(self.history))
        self.train = ["train", "--device", "cpu", "--dataset", "tiny", "--data_path", str(self.root),
                      "--epochs", "1", "--max_history", "2", "--batch_size", "8"]

    def _metadata(self):
        items = {str(i): {"title": f"Item {i}", "description": f"product{i}"} for i in range(8)}
        (self.data / "tiny.item.json").write_text(json.dumps(items))
        users = {
            "user_explicit_preference": {"alice": ["likes guitars"], "bob": ["likes keyboards"]},
            "user_vague_intention": {"train": {
                "alice": {"inters": [0, 1], "item": 2, "querys": ["guitar", "strings"]},
                "bob": {"inters": [5], "item": 1, "querys": ["piano", "keys"]},
            }},
        }
        (self.data / "tiny.user.json").write_text(json.dumps(users))
        return items, users

    def test_joint_item_only_inputs_and_full_mgtr_weights(self):
        items, _ = self._metadata()
        np.random.seed(23)
        torch.manual_seed(23)
        vocab = {"<pad>": 0, "</s>": 1}
        index = SingleIndex(self.data, "tiny", vocab, 128, "cpu", 23).eval()
        self.assertIsNone(index.users)
        self.assertTrue(all(name.startswith("items.") for name, _ in index.named_parameters()))
        model = build_model(len(vocab)).eval()
        rows = [("a", "0", ["1", "2"]), ("b", "3", ["2"])]
        side = index.items
        latent, codes, hvqae = side.hvqae(side.features[:4])
        ids = codes + side.offsets
        hidden = model.encoder(input_ids=ids).last_hidden_state.mean(1)
        id_loss = alignment(hidden, side.features[:4])
        token_loss = token_alignment(latent, codes, side.hvqae.levels)
        for b1, b2 in [(0., 0.), (0., 1.), (1., 0.), (0.3, 1.2)]:
            x, y, aux = index(model, rows, beta1=b1, beta2=b2)
            torch.testing.assert_close(aux, hvqae + b1 * id_loss + b2 * token_loss)
        torch.testing.assert_close(x[0], ids[1:3].flatten())
        torch.testing.assert_close(x[1, :4], ids[2])
        self.assertTrue(x[1, 4:].eq(0).all())
        torch.testing.assert_close(y[:, :-1], ids[[0, 3]])
        self.assertTrue(y[:, -1].eq(1).all())
        self.assertEqual(len(index.items.rows), len(items))

    def test_text_directions_fusion_and_split(self):
        items, users = self._metadata()
        items["1"]["description"] = ""
        (self.data / "tiny.item.json").write_text(json.dumps(items))
        # This intent targets the validation item. Neither search task can use it.
        users["user_vague_intention"]["train"]["bob"].update(inters=[5, 1, 2], item=6)
        (self.data / "tiny.user.json").write_text(json.dumps(users))
        vocab = {"<pad>": 0, "</s>": 1}
        train = HistoryWindows(interactions(self.data, "tiny"), 2, holdout=2)
        tasks = SingleTasks(self.data, "tiny", train, vocab, self.root)
        sid = SIDs({k: [f"<a-{k}>", "<p-0>"] for k in items}, None, vocab, "cpu")
        self.assertEqual(len(tasks.joint["inters2description"]), 2)
        self.assertEqual(len(tasks.joint["query2item"]), 1)
        self.assertIs(tasks.joint["itemsearch"], tasks.fixed["itemsearch"])
        self.assertIs(tasks.joint["inters2title"], train)

        def check(task, rows, source, target, marker=None):
            x, y, _ = tasks.batch(task, rows, sid.lookup)
            self.assertEqual(x.tolist(), [[vocab[f"<{marker or task}>"]] + source])
            self.assertEqual(y.tolist(), [target + [1]])

        a, b, c = [sid.items[k] for k in ("0", "1", "2")]
        title, desc = tasks.items["2"]
        titles = tasks.items["0"][0] + [vocab["<sep>"]] + tasks.items["1"][0]
        check("inters2title", [train[1]], a + b, title)
        check("inters2description", [train[1]], a + b, desc)
        check("intertitles2item", [train[1]], titles, c)
        with patch("t5_single._pick", return_value="inters2description"):
            check("fusionseqrec", [train[1]], a + b, desc, "inters2description")
            check("fusionseqrec", [train[0]], a, tasks.items["1"][0], "inters2title")
        with patch("t5_single._pick", side_effect=lambda choices: choices[0]):
            query = tasks.joint["query2item"][0][2][0]
            check("query2item", tasks.joint["query2item"], query, c)
            check("itemsearch", tasks.joint["itemsearch"], query + a + b, c)
            check("preferenceobtain", tasks.joint["preferenceobtain"][:1], a + b, tasks.profiles["alice"][0])
            check("item2index", ["2"], title, c)
            check("index2item", ["2"], [vocab["<title>"]] + c, title)

    def test_single_train_reload_and_recommend_from_history(self):
        items, _ = self._metadata()
        # Single uses training text but never needs the reverse purchaser table.
        (self.data / "tiny.inter.user.json").write_text("invalid JSON")
        out = self.root / "joint"
        main(self.train + ["--variant", "single", "--output_dir", str(out)])
        _, sids, run = load_checkpoint(out, "cpu")
        self.assertEqual(run["variant"], "single")
        self.assertEqual((run["warmup_epochs"], run["joint_epochs"], run["copurchase_windows"]), (1, 1, 0))
        shared = dict(seqrec=4, itemsearch=2, preferenceobtain=2, item2index=8, index2item=8)
        self.assertEqual(run["joint_tasks"], dict(shared, inters2title=4, inters2description=4,
                                                  intertitles2item=4, query2item=2))
        self.assertEqual(run["fixed_tasks"], dict(shared, fusionseqrec=4))
        self.assertTrue((out / "text_tokenizer.json").is_file())
        self.assertFalse((out / "indices.user.json").exists())
        self.assertIsNone(sids.users)
        self.assertFalse(any(t.startswith(("<z-", "<y-", "<x-", "<w-")) for t in sids.vocab))
        self.assertEqual(set(sids.items), set(items))
        inputs, labels, _ = sids.batch([("alice", "2", ["0", "1"]), ("unknown", "1", ["5"])])
        self.assertEqual(inputs.tolist(), [sids.items["0"] + sids.items["1"],
                                           sids.items["5"] + [0] * len(sids.items["5"])])
        self.assertEqual(labels.tolist(), [sids.items["2"] + [1], sids.items["1"] + [1]])

        # Sequence keys group events only. Unseen user names must work at evaluation.
        renamed = {f"new-{u}": seq for u, seq in self.history.items()}
        (self.data / "tiny.inter.json").write_text(json.dumps(renamed))
        base = ["--device", "cpu", "--checkpoint", str(out)]
        metrics = main(["evaluate", *base, "--data_path", str(self.root)])
        self.assertEqual((metrics["users"], metrics["hit@10"]), (2, 1.))
        query = ["recommend", *base, "--top_k", "3", "--history"]
        ranked = main(query + ["0", "1", "2"])
        self.assertEqual(ranked, main(query + ["1", "2", "--user_id", "unseen"]))
        self.assertEqual(len(set(ranked)), 3)
        self.assertTrue(set(ranked) <= items.keys())

    def test_single_reuses_both_item_index_formats_without_metadata(self):
        items = {str(i): [f"<a-{i // 2}>", f"<p-{i % 2}>"] for i in range(8)}
        for name in ("indices.item.json", "indices.json"):
            with self.subTest(name=name):
                source = self.root / name
                source.mkdir()
                (source / name).write_text(json.dumps(items))
                out = source / "fixed"
                main(self.train + ["--variant", "single", "--index_dir", str(source),
                                   "--output_dir", str(out)])
                _, _, run = load_checkpoint(out, "cpu")
                self.assertEqual((run["warmup_epochs"], run["joint_epochs"]), (0, 0))
                self.assertEqual(run["joint_tasks"], {})
                self.assertEqual(run["fixed_tasks"], {"seqrec": 4})
                self.assertEqual(json.loads((out / "indices.item.json").read_text()), items)
                self.assertFalse((out / "indices.user.json").exists())

    def test_legacy_dual_checkpoint_still_requires_user(self):
        items = {str(i): [f"<a-{i}>"] for i in range(8)}
        users = {u: [f"<z-{i}>"] for i, u in enumerate(self.history)}
        (self.data / "indices.item.json").write_text(json.dumps(items))
        (self.data / "indices.user.json").write_text(json.dumps(users))
        out = self.root / "dual"
        main(self.train + ["--variant", "dual", "--index_dir", str(self.data), "--output_dir", str(out)])
        run = json.loads((out / "run.json").read_text())
        run.pop("variant")
        (out / "run.json").write_text(json.dumps(run))
        query = ["recommend", "--device", "cpu", "--checkpoint", str(out), "--history", "0", "1"]
        with self.assertRaisesRegex(ValueError, "user_id"):
            main(query)
        self.assertTrue(main(query + ["--user_id", "alice"]))
