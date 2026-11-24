"""Step 6: the measuring helpers, index sizes and the latency summary."""

import numpy as np
import pandas as pd
import pytest

from bench.measure import env_info, peak_rss, rss, timed
from bench.summarize import best_per_workload, per_config, winners
from data.dataset import Categorical, Dataset
from data.workloads import add_generated_attributes
from index.ivf_summary import FilterAwareIVF


def test_timed_runs_repeats_and_returns_first_result_and_median():
    calls = []

    def fn():
        calls.append(1)
        return len(calls)

    result, t = timed(fn, repeats=5)
    assert len(calls) == 5 and result == 1 and t >= 0
    _, t1 = timed(lambda: None, repeats=0)  # at least one call
    assert t1 >= 0


def test_median_ignores_one_slow_call():
    import time

    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] == 1:
            time.sleep(0.2)

    _, t = timed(fn, repeats=3)
    assert t < 0.1


def test_memory_and_env_info():
    assert peak_rss() >= rss() > 0
    info = env_info()
    for key in ("cpu", "ram_gb", "python", "numpy", "faiss", "os"):
        assert info[key]


@pytest.fixture(scope="module")
def ivf():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(5_000, 8)).astype(np.float32)
    counts = rng.integers(0, 3, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(6, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy_bench", base, base[:3].copy(), {"tags": Categorical(indptr, indices, 6), "x": rng.random(len(base))})
    add_generated_attributes(ds, n_regions=20, train_size=5_000)
    return FilterAwareIVF(nlist=25, n_bins=16, seed=0).build(ds)


def test_index_size_parts(ivf):
    parts = ivf.nbytes()
    assert set(parts) == {"centroids", "inverted_lists", "summaries", "cache", "bookkeeping"}
    assert parts["centroids"] == 25 * 8 * 4 + 25 * 4
    assert parts["inverted_lists"] == 5_000 * (8 * 4 + 8)  # every vector + its id
    assert parts["bookkeeping"] > 0 and parts["summaries"] > 0
    # label counts alone: 25 clusters x (6 tags + 20 regions) int32
    assert parts["summaries"] >= 25 * (6 + 20) * 4
    before = parts["cache"]
    ivf.prepare([{"attr": "tags", "op": "all", "values": [1, 2]}])  # builds cached matrices
    assert ivf.nbytes()["cache"] > before


def bench_table():
    rows = []
    for pos in range(100):
        t_fast = 0.001 if pos < 99 else 0.1  # one slow query: shows up in p99, not in p50
        rows += [
            {"mode": "near", "target_selectivity": 0.1, "method": "post", "param": 50, "recall": 1.0, "time": t_fast, "ndis": 100, "pos": pos},
            {"mode": "near", "target_selectivity": 0.1, "method": "prefilter", "param": 0, "recall": 1.0, "time": 0.01, "ndis": 1000, "pos": pos},
            {"mode": "far", "target_selectivity": 0.1, "method": "post", "param": 50, "recall": 0.0, "time": 0.001, "ndis": 100, "pos": pos},
        ]
    return pd.DataFrame(rows)


def test_latency_percentiles():
    cfg = per_config(bench_table()).set_index(["mode", "method"])
    post = cfg.loc[("near", "post")]
    assert post.p50_ms == pytest.approx(1.0)
    assert post.p99_ms > 1.0 and post.p99_ms <= 100.0
    assert post.n_queries == 100
    assert cfg.loc[("near", "prefilter")].p50_ms == pytest.approx(10.0)


def test_winners_pick_fastest_reaching_target():
    cfg = per_config(bench_table())
    best = best_per_workload(cfg).set_index("mode")
    assert best.loc["near", "method"] == "post"
    assert "far" not in best.index  # nothing reaches recall 0.9 there
    assert winners(cfg).loc[0.1, "far"] == "none reaches target"


def test_real_workloads_without_target_are_kept():
    df = bench_table().assign(workload=lambda d: d["mode"] + "_w", selectivity=0.1)
    real = df[df["mode"] == "near"].assign(workload="real_tags", mode="real", target_selectivity=np.nan, selectivity=0.02)
    cfg = per_config(pd.concat([df, real]))
    assert "real_tags" in set(cfg.workload)
    assert "real_tags" in set(best_per_workload(cfg).workload)
    assert "real" not in winners(cfg).columns  # the near/random/far grid only holds generated workloads


def test_split_follows_the_query_vector_not_the_position():
    from data.workloads import split_of

    # A real-label workload that skipped some queries: positions 0..3 hold query ids 0, 3, 4, 7.
    assert list(split_of([0, 3, 4, 7])) == ["train", "test", "train", "test"]
    # The same query id lands on the same side in every workload.
    assert split_of([5])[0] == split_of(5) == "test"
