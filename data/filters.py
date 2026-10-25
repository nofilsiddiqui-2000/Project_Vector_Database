"""A small filter language over vector attributes.

A filter is a list of clauses that must ALL hold (logical AND). Each clause is a dict:
    {"attr": "region", "op": "any",   "values": [3, 17]}   vector has at least one of these labels
    {"attr": "tags",   "op": "all",   "values": [5, 9]}    vector has every one of these labels
    {"attr": "u",      "op": "range", "lo": 0.0, "hi": 0.1} lo <= value <= hi
Filters are real predicates on attributes (not hidden id lists), so an index can keep
per-cluster summaries of the attributes and estimate how many vectors a filter matches.
"""

import numpy as np

from data.dataset import Categorical


class FilterEvaluator:
    """Turns filters into boolean masks over the base vectors, using inverted lists for labels."""

    def __init__(self, dataset):
        self.n = dataset.n
        self.attrs = dataset.attrs
        self.postings = {a: v.postings() for a, v in self.attrs.items() if isinstance(v, Categorical)}

    def _label_ids(self, attr, value):
        bounds, ids = self.postings[attr]
        return ids[bounds[value]:bounds[value + 1]]

    def clause_mask(self, c):
        mask = np.zeros(self.n, dtype=bool)
        if c["op"] == "any":
            for v in c["values"]:
                mask[self._label_ids(c["attr"], v)] = True
        elif c["op"] == "all":
            ids = None
            for v in c["values"]:
                v_ids = self._label_ids(c["attr"], v)
                ids = v_ids if ids is None else np.intersect1d(ids, v_ids, assume_unique=True)
            mask[ids] = True
        elif c["op"] == "range":
            x = self.attrs[c["attr"]]
            mask = (x >= c["lo"]) & (x <= c["hi"])
        else:
            raise ValueError(f"unknown op {c['op']}")
        return mask

    def mask(self, flt):
        mask = np.ones(self.n, dtype=bool)
        for c in flt:
            mask &= self.clause_mask(c)
        return mask

    def ids(self, flt):
        return np.flatnonzero(self.mask(flt))
