import json
import tempfile
import unittest
from pathlib import Path

from t5_copurchase import copurchase_windows


class CoPurchaseTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.reverse = Path(folder.name) / "tiny.inter.user.json"
        self.sequences = {
            "1": ["a", "a", "b", "c", "a"],
            "2": ["a", "b", "c", "d"],
            "3": ["a", "e", "f"],
            "4": ["b", "a", "f"],
            "5": ["c", "d", "a"],
        }

    def test_reverse_order_filters_leaks_duplicates_and_unknown_users(self):
        self.reverse.write_text(json.dumps({"a": [4, 5, 99, 3, "3", 1], "d": [2, 5]}))
        windows = copurchase_windows(self.sequences, 2, self.reverse)
        self.assertEqual(windows.sequences, {"a": ["3", "1", "2"], "b": ["1", "2", "4"], "c": ["5"]})
        self.assertEqual(list(windows), [
            ("a", "1", ["3"]), ("a", "2", ["3", "1"]),
            ("b", "2", ["1"]), ("b", "4", ["1", "2"]),
        ])

    def test_no_reverse_uses_forward_order_and_truncates_by_user(self):
        windows = copurchase_windows(self.sequences, 1, self.reverse)
        self.assertEqual(list(windows), [
            ("a", "2", ["1"]), ("a", "3", ["2"]),
            ("b", "2", ["1"]), ("b", "4", ["2"]),
        ])

    def test_no_second_purchaser(self):
        self.assertEqual(len(copurchase_windows({"u": ["a", "a", "b", "c"]}, 20, self.reverse)), 0)
