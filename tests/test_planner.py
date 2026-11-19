"""Checkpoint 5: the cheap global estimate and the plan-selection table."""

import numpy as np
import pandas as pd
import pytest

from data.dataset import Categorical, Dataset
from data.filters import FilterEvaluator
from data.workloads import add_generated_attributes
from index.ivf_summary import FilterAwareIVF
from planner.planner import Planner, cell_of, ratio_class, selectivity_level

FILTERS = [
    [{"attr": "tags", "op": "any", "values": [1, 5]}],
    [{"attr": "tags", "op": "all", "values": [2, 3]}],
    [{"attr": "x", "op": "range", "lo": 0.2, "hi": 0.3}],
    [{"attr": "tags", "op": "any", "values": [4]}, {"attr": "x", "op": "range", "lo": 0.0, "hi": 0.5}],
    [{"attr": "region", "op": "any", "values": [3, 17, 30]}],
]


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(5)
    centers = rng.normal(size=(20, 12)) * 3
    base = (centers[rng.integers(0, 20, 20_000)] + rng.normal(size=(20_000, 12))).astype(np.float32)
    counts = rng.integers(0, 4, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(8, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy_pl", base, base[:5].copy(), {"tags": Categorical(indptr, indices, 8), "x": rng.random(len(base))})
    add_generated_attributes(ds, n_regions=40, train_size=20_000)
    return ds, FilterAwareIVF(nlist=50, n_bins=32, seed=0).build(ds), FilterEvaluator(ds)


@pytest.mark.parametrize("flt", FILTERS)
def test_fast_global_estimate_is_close(built, flt):
    _ds, index, ev = built
    assert abs(index.estimate_global_fast(flt) - ev.mask(flt).mean()) < 0.03


def test_levels_and_cells():
    assert selectivity_level(1e-4) == 0 and selectivity_level(0.001) == 1 and selectivity_level(0.5) == 4
    assert cell_of(1e-4, 2) == 0                      # skipped levels ignore the ratio
    assert cell_of(0.5, 2) == 42 and cell_of(0.5) == 40
    assert [ratio_class(loc, 0.1) for loc in (0.01, 0.1, 0.3)] == [0, 1, 2]


def table(rows):
    out = []
    for pos, (g, local, split) in enumerate(rows):
        for method, param, rec, t in [("prefilter", 0, 1.0, 0.05), ("post", 50, 0.5 if local < 0.1 else 1.0, 0.001)]:
            out.append(dict(workload="w", pos=pos, split=split, method=method, param=param, recall=rec, time=t,
                            est_fast_global=g, est_fast_local=local))
    return pd.DataFrame(out)


def test_planner_learns_cheapest_config_that_reaches_the_target():
    # same selectivity: when matches are near, post-filter is fine; when far, it fails and pre-filter is needed
    df = table([(0.2, 0.05, "train"), (0.2, 0.05, "train"), (0.2, 0.5, "train"), (0.2, 0.5, "train")])
    p = Planner.fit(df, 0.9)
    assert p.lookup(0.2, ratio_class(0.05, 0.2)) == ("prefilter", 0)
    assert p.lookup(0.2, ratio_class(0.5, 0.2)) == ("post", 50)
    assert Planner.from_json(p.to_json()).table == p.table


def test_planner_skips_local_estimate_for_tiny_selectivity(built):
    ds, index, _ev = built
    p = Planner({0: ("prefilter", 0), 10: ("prefilter", 0)}, ("prefilter", 0))
    flt = [{"attr": "x", "op": "range", "lo": 0.0, "hi": 0.0005}]
    choice, scores = p.plan(index, ds.queries[0], flt)
    assert choice == ("prefilter", 0) and scores is None
    _, scores = p.plan(index, ds.queries[0], FILTERS[2])
    assert scores is not None


@pytest.mark.parametrize("flt", FILTERS)
def test_local_estimate_on_nearest_clusters_equals_the_full_one(built, flt):
    ds, index, _ = built
    for q in ds.queries[:3]:
        scores = index.centroid_scores(q)
        full = index.local_selectivity(index.prepare(flt), scores, 5)
        assert index.local_selectivity_fast(flt, scores, 5) == pytest.approx(full)
