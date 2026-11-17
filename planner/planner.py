"""Correlation-aware plan selection: pick how to answer one filtered query from two numbers.

  global selectivity  how many vectors in the database match the filter
  local ratio         (matches near the query) / (matches overall): below 1 the matches are far away,
                      around 1 they are spread randomly, above 1 they sit close to the query

The planner is a lookup table learned from recorded benchmark runs: for every (selectivity level, ratio
class) cell it stores the cheapest configuration whose mean recall reaches the target.

Cost control: the per-cluster work covers only the nearest clusters, and when the global selectivity is tiny, pre-filter is always the answer, so the planner stops
after the cheap global estimate and never computes the per-cluster statistics.
"""

import json
import math

import numpy as np

TARGET_RECALL = 0.9
SELECTIVITY_EDGES = [10 ** -3.5, 10 ** -2.5, 10 ** -1.5, 10 ** -0.75]  # five selectivity levels
SKIP_LEVELS = 2          # levels 0 and 1 (global selectivity below about 0.3%) skip the local estimate
RATIO_CUTS = (0.3, 1.4)  # ratio < 0.3: far-like, < 1.4: random-like, otherwise near-like
RATIO_NAMES = ["far", "random", "near"]
NPROBE_ESTIMATE = 10


def selectivity_level(g):
    return int(np.searchsorted(SELECTIVITY_EDGES, max(g, 1e-12), side="right"))


def ratio_class(local, global_sel):
    r = local / max(global_sel, 1e-12)
    return 0 if r < RATIO_CUTS[0] else (1 if r < RATIO_CUTS[1] else 2)


def cell_of(g, ratio=None):
    """Feature cell. Skipped levels have no ratio, so they all share ratio class 0."""
    level = selectivity_level(g)
    return level * 10 + (0 if level < SKIP_LEVELS or ratio is None else ratio)


class Planner:
    def __init__(self, table, default):
        self.table = {int(k): (m, int(p)) for k, (m, p) in table.items()}
        self.default = (default[0], int(default[1]))

    # ------------------------------------------------------------------ learning

    @classmethod
    def fit(cls, df, target=TARGET_RECALL, use_local=True):
        """Learn from the train rows of a benchmark table (columns as written by bench.runner)."""
        df = df[df["split"] == "train"].copy()
        df["cfg"] = list(zip(df["method"], df["param"].astype(int)))
        q = df.drop_duplicates(["workload", "pos"]).set_index(["workload", "pos"])
        ratio = [ratio_class(l, g) for l, g in zip(q["est_fast_local"], q["est_fast_global"])]
        q["cell"] = [cell_of(g, r if use_local else None) for g, r in zip(q["est_fast_global"], ratio)]
        df = df.join(q["cell"], on=["workload", "pos"])

        def best(sub):
            m = sub.groupby("cfg").agg(rec=("recall", "mean"), t=("time", "mean"))
            ok = m[m.rec >= target]
            return (ok.t.idxmin() if len(ok) else m.rec.idxmax())

        return cls({c: best(sub) for c, sub in df.groupby("cell")}, best(df))

    # ------------------------------------------------------------------ planning

    def lookup(self, g, ratio=None):
        return self.table.get(cell_of(g, ratio), self.default)

    def plan(self, index, query, flt):
        """Choose (method, param) for one query. Returns (choice, centroid scores); the scores are None when
        the planner stopped after the cheap global estimate. They can be passed on to the search."""
        g = index.estimate_global_fast(flt)
        if selectivity_level(g) < SKIP_LEVELS:
            return self.lookup(g), None
        scores = index.centroid_scores(query)
        ratio = ratio_class(index.local_selectivity_fast(flt, scores, NPROBE_ESTIMATE), g)
        return self.lookup(g, ratio), scores

    # ------------------------------------------------------------------ saving

    def to_json(self):
        return json.dumps({"default": list(self.default), "table": {str(k): list(v) for k, v in self.table.items()}}, indent=1)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        return cls({int(k): tuple(v) for k, v in d["table"].items()}, tuple(d["default"]))

    def describe(self):
        out = {}
        for c, (m, p) in sorted(self.table.items()):
            level, r = divmod(c, 10)
            out[f"level{level}/{RATIO_NAMES[r] if level >= SKIP_LEVELS else 'any'}"] = f"{m}({p})"
        return out
