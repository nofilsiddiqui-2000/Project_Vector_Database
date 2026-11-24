"""E10 helpers: the estimator with a chosen nprobe, and the report's summary numbers."""

import numpy as np
import pandas as pd

from data.dataset import Categorical, Dataset
from experiments.index_params import estimate, estimator_quality, ivf_best_ms
from index.ivf_summary import FilterAwareIVF

FILTERS = [
    [{"attr": "tags", "op": "any", "values": [1, 5]}],
    [{"attr": "tags", "op": "all", "values": [2, 3]}],
    [{"attr": "x", "op": "range", "lo": 0.2, "hi": 0.3}],
]


def test_estimate_matches_the_index_for_every_nprobe():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(5000, 8)).astype(np.float32)
    counts = rng.integers(0, 4, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(8, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy_e10", base, base[:3].copy(), {"tags": Categorical(indptr, indices, 8), "x": rng.random(len(base))})
    ivf = FilterAwareIVF(nlist=50, n_bins=16).build(ds)
    q = ds.queries[0]
    for nprobe in (1, 5, 20, 50):
        for flt in FILTERS:
            g, local, tg, tt, ts = estimate(ivf, q, flt, nprobe)
            assert g == ivf.estimate_global_fast(flt)
            assert np.isclose(local, ivf.estimate_local(q, flt, nprobe))
            assert 0 <= tg <= tt and 0 <= ts <= tt


def test_ivf_best_ms_takes_fastest_setting_reaching_target_and_counts_misses():
    rows = []
    for wl, recs in (("a", {1: 0.8, 2: 0.95, 3: 1.0}), ("b", {1: 0.5, 2: 0.6, 3: 0.7})):
        for p, r in recs.items():
            rows.append({"workload": wl, "split": "test", "method": "ivf", "param": p, "recall": r, "time": p * 1e-3})
            rows.append({"workload": wl, "split": "train", "method": "ivf", "param": p, "recall": 1.0, "time": 1e-6})
    out = ivf_best_ms(pd.DataFrame(rows), 0.9)
    assert np.isclose(out["ivf"][0], 2.0) and out["ivf"][1] == 1   # "a": param 2; "b": never reaches 0.9
    assert np.isnan(out["ivf_plain"][0]) and out["ivf_plain"][1] == 0


def test_estimator_quality_uses_only_queries_that_need_the_local_estimate():
    est = pd.DataFrame({
        "est_fast_global": [0.1, 0.1, 1e-5],     # the last one is below the skip levels: ignored
        "est_fast_local": [0.1, 0.5, 1.0],        # ratios 1.0 (random), 5.0 (near), -
        "true_local": [0.12, 0.02, 0.0],          # ratios 1.2 (random), 0.2 (far),  -
        "est_fast_time": [1e-4, 2e-4, 3e-4]})
    q = estimator_quality(est)
    assert q["class_agreement"] == 0.5
    assert np.isclose(q["est_ms"], 0.2)
