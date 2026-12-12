import json
import os
from array import array
from bisect import bisect_right
from itertools import accumulate
from weakref import WeakValueDictionary

import numpy as np


class _Table(dict):
    """A weak-referenceable JSON root, owned by the datasets using it."""


_tables = WeakValueDictionary()


def load_table(path):
    """Share read-only source data. Copy a row before changing it for a task."""
    stat = os.stat(path)
    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    table = _tables.get(key)
    if table is None:
        with open(path) as f:
            table = _Table(json.load(f))
        _tables[key] = table
    return table


class HistoryWindows:
    """Index next-entity examples by cumulative counts, slicing histories on demand."""

    def __init__(self, sequences, max_length, holdout, sample_num=-1):
        self.sequences = sequences
        self.max_length = max_length
        self.keys = tuple(sequences)
        counts = (max(0, len(seq) - holdout - 1) for seq in sequences.values())
        self.offsets = array('q', accumulate(counts, initial=0))
        size = self.offsets[-1]
        self.order = np.random.choice(size, sample_num, replace=False) if sample_num > 0 else range(size)

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        row = self.order[index]
        group = bisect_right(self.offsets, row) - 1
        key = self.keys[group]
        seq = self.sequences[key]
        target = row - self.offsets[group] + 1
        start = max(0, target - self.max_length) if self.max_length > 0 else 0
        return key, str(seq[target]), seq[start:target]
