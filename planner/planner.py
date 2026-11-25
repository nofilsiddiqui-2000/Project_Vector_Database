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

import numpy as np
import pandas as pd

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


CALIBRATION_MARGIN = 0.05


def calibrate_configs(new, reference, margin=CALIBRATION_MARGIN):
    """Configurations a table learned on other datasets may still use on a new dataset.

    new:       benchmark rows of a few calibration queries on the NEW dataset
    reference: list of the same kind of rows, one per training dataset
    A configuration is kept when its mean recall on the new dataset is at most `margin` below its mean
    recall on the training datasets (or is >= 0.99 anyway).

    Why: the table assumes the index quality of the datasets it was learned on. On a harder dataset
    (YouTube-8M: HNSW reaches only 0.90 recall unfiltered even at efSearch 4096) a cheap graph search that
    was good enough elsewhere falls far short, so it must be ruled out before the table is used.
    """
    def rec(df):
        return df.groupby(["method", "param"]).recall.mean()

    new_rec = rec(new)
    ref = pd.concat([rec(r) for r in reference], axis=1).mean(axis=1).reindex(new_rec.index)
    keep = new_rec[(new_rec >= ref - margin) | (new_rec >= 0.99)].index
    return {(m, int(p)) for m, p in keep}


class Planner:
    def __init__(self, table, default):
        self.table = {int(k): (m, int(p)) for k, (m, p) in table.items()}
        self.default = (default[0], int(default[1]))

    # ------------------------------------------------------------------ learning

    @classmethod
    def fit(cls, df, target=TARGET_RECALL, use_local=True, min_share=None, configs=None):
        """Learn from the train rows of a benchmark table (columns as written by bench.runner).

        min_share: None = a configuration qualifies when its MEAN recall reaches the target; a number
                   (e.g. 0.95) = it qualifies only when at least that share of the cell's queries reach
                   the target on their own (stricter: protects individual queries, costs some speed).
        configs:   only these (method, param) pairs may be chosen (see calibrate_configs), None = all.
        """
        df = df[df["split"] == "train"].copy()
        if configs is not None:
            df = df[[(m, int(p)) in configs for m, p in zip(df["method"], df["param"])]]
        df["cfg"] = list(zip(df["method"], df["param"].astype(int)))
        # One query = (dataset, workload, pos): tables of several datasets share workload names and positions.
        key = ["dataset", "workload", "pos"] if "dataset" in df else ["workload", "pos"]
        q = df.drop_duplicates(key).set_index(key)
        ratio = [ratio_class(loc, g) for loc, g in zip(q["est_fast_local"], q["est_fast_global"])]
        q["cell"] = [cell_of(g, r if use_local else None) for g, r in zip(q["est_fast_global"], ratio)]
        df = df.join(q["cell"], on=key)

        def best(sub):
            m = sub.assign(hit=sub.recall >= target).groupby("cfg").agg(
                rec=("recall", "mean"), share=("hit", "mean"), t=("time", "mean"))
            ok = m[m.rec >= target] if min_share is None else m[(m.rec >= target) & (m.share >= min_share)]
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
