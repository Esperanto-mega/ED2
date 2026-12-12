import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data import FusionSeqRecDataset, ItemFeatDataset, SeqRecDataset, UserSearchDataset
from data_finetune import FusionSeqRecFinetune, SeqRecFinetune, UserFeatFinetune, UserSearchFinetune
from dataset_utils import HistoryWindows, load_table


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(dataset="tiny", data_path=temp.name, max_his_len=2,
                                    add_prefix=True, his_sep=" / ", index_file=root / "items",
                                    user_index_file=root / "users")
        folder = root / "tiny"
        folder.mkdir()
        rows = {"inter": {"a": [0, 1, 2, 3, 4, 5]}, "inter.user": {"0": ["a", "b", "c", "d"]},
                "item": {i: {"title": f"Item {i}!", "description": f"desc {i}"} for i in range(6)},
                "user": {"user_explicit_preference": {"a": ["jazz"], "b": ["rock"]}}}
        for suffix, table in rows.items():
            (folder / f"tiny.{suffix}.json").write_text(json.dumps(table))
        self.args.index_file.write_text(json.dumps({i: [f"<a-{i}>", "<p-0>"] for i in range(6)}))
        self.args.user_index_file.write_text(json.dumps({u: [f"<z-{u}>", "<x-0>"] for u in "abcd"}))

    def test_offsets_respect_holdout_empty_histories_and_subsampling(self):
        seqs = {"a": [], "b": [1, 2, 3, 4, 5, 6], "c": [1], "d": [7, 8, 9, 10]}
        windows = HistoryWindows(seqs, max_length=2, holdout=2)
        self.assertEqual(list(windows), [("b", "2", [1]), ("b", "3", [1, 2]),
                                         ("b", "4", [2, 3]), ("d", "8", [7])])
        with patch("dataset_utils.np.random.choice", return_value=np.array([3, 0])):
            sampled = HistoryWindows(seqs, max_length=-1, holdout=2, sample_num=2)
            self.assertEqual(list(sampled), [windows[3], windows[0]])

    def test_lazy_rows_and_shared_tables(self):
        train, sft = SeqRecDataset(self.args), SeqRecFinetune(self.args)
        fusion = FusionSeqRecDataset(self.args, task="intertitles2item")
        fusion_sft = FusionSeqRecFinetune(self.args)
        self.assertIs(train.inters, sft.inters)
        self.assertIs(fusion.inters, train.inters)
        self.assertEqual(train[2]["inters"], "1,2")
        self.assertEqual(train[2]["item"], "3")
        self.assertIn('"Item 1" / "Item 2"', fusion[2]["input_ids"])
        self.assertIn("1. <a-1><p-0> / 2. <a-2><p-0>", sft[2]["input_ids"])
        for i, prompt in enumerate(fusion_sft.prompts):
            with patch("random.randint", return_value=i):
                row = fusion_sft[2]
            history = '"Item 2"' if "{inter_titles}" in prompt["instruction"] else "<a-2><p-0>"
            self.assertIn("2. " + history, row["input_ids"])
            self.assertTrue(row["labels"].endswith(prompt["response"].format(
                title="Item 3", description="desc 3", item="<a-3><p-0>")))

    def test_mutating_a_feature_does_not_corrupt_raw_data_or_reuse_stale_ids(self):
        features = ItemFeatDataset(self.args)
        fusion = FusionSeqRecDataset(self.args)
        self.assertIs(features.item_feat, fusion.item_feat)
        self.assertEqual(features.feat_data[0]["title"], "Item 0")
        self.assertEqual(fusion.item_feat["0"]["title"], "Item 0!")
        old = load_table(self.args.index_file)
        self.args.index_file.write_text('{"0": ["<a-7>"]}')
        self.assertEqual(load_table(self.args.index_file)["0"], ["<a-7>"])
        self.assertNotEqual(old["0"], ["<a-7>"])

    def test_user_prompts_render_real_ids_and_responses(self):
        pre = UserSearchDataset(self.args, prompt_sample_num=2)
        self.assertEqual(len(pre), 6)
        self.assertEqual(pre[5]["users"], "b,c")
        search = UserSearchFinetune(self.args)
        for dataset, instruction, response in [
            (search, "<z-a><x-0>", "<z-b><x-0>"),
            (UserFeatFinetune(self.args, "user2pref"), "<z-a><x-0>", "jazz"),
            (UserFeatFinetune(self.args, "pref2user"), "jazz", "<z-a><x-0>"),
        ]:
            for i in range(len(dataset.prompts)):
                with patch("random.randint", return_value=i):
                    row = dataset[0]
                    self.assertNotEqual(row, dataset[1])
                self.assertIn(instruction, row["input_ids"])
                self.assertEqual(row["labels"], row["input_ids"] + response)
        self.assertIn("<z-b><x-0> / <z-c><x-0>", search[2]["input_ids"])
        self.assertIn("<a-0><p-0>", search[2]["input_ids"])
