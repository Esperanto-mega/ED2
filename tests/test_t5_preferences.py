import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tokenizers import Tokenizer

from ed2_t5 import SIDs
from t5_preferences import build_preferences


class PreferencesTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "tiny.user.json"
        self.saved = self.root / "preference_tokenizer.json"
        self.vocab = {"<pad>": 0, "</s>": 1}

    def test_both_directions_profiles_and_token_round_trip(self):
        sequences = {"a": [1, 2, 3, 4, 5, 6], "b": ["1", "2", "3"]}
        self.path.write_text(json.dumps({
            "user_explicit_preference": {"a": ["blue", " ", "red"], "b": ["green"]},
            "user_vague_intention": {"train": {
                "a": {"inters": [1, "2", 3], "item": 4, "querys": ["查找 🎸", "keys"]},
                "b": {"inters": [], "item": 1, "querys": ["guitar"]},
            }},
        }))
        tasks = build_preferences(self.path, sequences, 2, self.vocab, self.root)
        self.assertEqual(set(tasks), {"history2query", "query2item", "preferenceobtain"})
        self.assertEqual(len(tasks["history2query"]), 1)
        query, empty = tasks["query2item"]
        self.assertIs(query, tasks["history2query"][0])
        self.assertEqual((query[0], query[1], query[3]), ("a", ["2", "3"], "4"))
        self.assertEqual((empty[1], empty[3]), ([], "1"))
        profile, short = tasks["preferenceobtain"]
        self.assertEqual((profile[1], profile[3], short[1]), (["2", "3"], None, ["1"]))
        tokenizer = Tokenizer.from_file(str(self.saved))
        self.assertLessEqual(tokenizer.get_vocab_size(), 4096)
        self.assertEqual(sorted(self.vocab.values()), list(range(len(self.vocab))))
        for name in tasks:
            self.assertIn(f"<{name}>", self.vocab)
        for row, texts in [(query, ["查找 🎸", "keys"]), (profile, ["blue", "red"])]:
            self.assertIsInstance(row[2], tuple)
            for ids, text in zip(row[2], texts, strict=True):
                local = tokenizer.encode(text).ids
                self.assertEqual(ids, [self.vocab[f"<text-{i}>"] for i in local])
                self.assertEqual(tokenizer.decode(local), text)

    def test_filter_before_truncation_and_before_learning_vocabulary(self):
        sequences = {uid: ["a", "b", "c", "d", "e"] for uid in ("valid", "test", "bad", "ok")}
        records = {
            "valid": {"inters": ["a", "b", "c"], "item": "d"},
            "test": {"inters": ["a", "b", "c", "d"], "item": "e"},
            "bad": {"inters": ["c", "b"], "item": "c"},
            "unknown": {"inters": ["a", "b"], "item": "c"},
        }
        for record in records.values():
            record["querys"] = ["leakage"]
        rows = {"train": records, "test": {"ok": records["unknown"]}}
        self.path.write_text(json.dumps({"user_vague_intention": rows}))
        self.assertEqual(build_preferences(self.path, sequences, 1, self.vocab, self.root), {})
        self.assertFalse(self.saved.exists())
        self.assertEqual(len(self.vocab), 2)
        records["ok"] = {"inters": ["a", "b"], "item": "c", "querys": ["safe " * 400]}
        self.path.write_text(json.dumps({"user_vague_intention": rows}))
        tasks = build_preferences(self.path, sequences, 1, self.vocab, self.root)
        self.assertEqual([r[0] for r in tasks["query2item"]], ["ok"])
        self.assertEqual(len(tasks["query2item"][0][2][0]), 64)
        self.assertNotIn("<preferenceobtain>", self.vocab)
        self.assertNotIn("leakage", Tokenizer.from_file(str(self.saved)).get_vocab())

    def test_missing_metadata(self):
        self.assertEqual(build_preferences(self.path, {}, 20, self.vocab, self.root), {})
        self.assertEqual(len(self.vocab), 2)
        self.assertFalse(self.saved.exists())

    def test_model_inputs_and_label_padding(self):
        self.vocab.update({"<text-0>": 2, "<text-1>": 3, "<query2item>": 4,
                           "<history2query>": 5, "<preferenceobtain>": 6})
        items = {"a": ["a0", "p0"], "b": ["a0", "p1"], "c": ["a1", "p0"]}
        sid = SIDs(items, {"u": ["z0"], "v": ["z1"]}, self.vocab, "cpu")
        rows = [("u", ["a", "b"], ([2],), "c"), ("v", ["b"], ([2, 3],), "a")]
        x, y, _ = sid.batch(rows, task="query2item")
        self.assertEqual(x.tolist(), [[4] + sid.users["u"] + [2, 0], [4] + sid.users["v"] + [2, 3]])
        self.assertEqual(y.tolist(), [sid.items["c"] + [1], sid.items["a"] + [1]])
        for task in ("history2query", "preferenceobtain"):
            x, y, _ = sid.batch(rows, task=task)
            marker = [self.vocab[f"<{task}>"]]
            self.assertEqual(x.tolist(), [marker + sid.items["a"] + sid.items["b"],
                                          marker + sid.items["b"] + [0, 0]])
            self.assertEqual(y.tolist(), [[2, 1, -100], [2, 3, 1]])
