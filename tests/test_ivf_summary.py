"""Checkpoint 4: the filter-aware IVF index, its summaries, estimator and filtered search."""

import numpy as np
import pytest

from data.dataset import Categorical, Dataset
from data.filters import FilterEvaluator
from data.workloads import add_generated_attributes
from index.ivf_summary import FilterAwareIVF

FILTERS = [
    [{"attr": "tags", "op": "any", "values": [1, 5]}],
    [{"attr": "tags", "op": "all", "values": [2, 3]}],
    [{"attr": "x", "op": "range", "lo": 0.2, "hi": 0.3}],
    [{"attr": "tags", "op": "any", "values": [4]}, {"attr": "x", "op": "range", "lo": 0.0, "hi": 0.5}],
    [{"attr": "region", "op": "any", "values": [3, 17, 30]}],
]


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(11)
    centers = rng.normal(size=(20, 12)) * 3
    base = (centers[rng.integers(0, 20, 20_000)] + rng.normal(size=(20_000, 12))).astype(np.float32)
    queries = (centers[rng.integers(0, 20, 25)] + rng.normal(size=(25, 12))).astype(np.float32)
    counts = rng.integers(0, 4, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(8, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy_ivf", base, queries, {"tags": Categorical(indptr, indices, 8), "x": rng.random(len(base))})
    add_generated_attributes(ds, n_regions=40, train_size=20_000)
    index = FilterAwareIVF(nlist=50, n_bins=32, seed=0).build(ds)
    return ds, index, FilterEvaluator(ds)


def distances(base, query, ids):
    return np.sort(((base[ids[ids >= 0]] - query) ** 2).sum(axis=1))


def exact_top(base, query, mask, k):
    ids = np.flatnonzero(mask)
    d = ((base[ids] - query) ** 2).sum(axis=1)
    return ids[np.argsort(d)[:k]]


def test_every_vector_is_in_exactly_one_cluster(built):
    ds, index, _ = built
    assert index.sizes.sum() == ds.n
    assert sorted(index.list_ids.tolist()) == list(range(ds.n))


def test_label_summaries_are_exact_counts(built):
    ds, index, _ = built
    tags = ds.attrs["tags"]
    for c in (0, 7, 31):
        members = np.flatnonzero(index.assign == c)
        for v in range(8):
            exact = sum(v in tags.indices[tags.indptr[i]:tags.indptr[i + 1]] for i in members)
            assert index.cat_counts["tags"][c, v] == exact


@pytest.mark.parametrize("flt", FILTERS)
def test_global_estimate_is_close(built, flt):
    _ds, index, ev = built
    true = ev.mask(flt).mean()
    assert abs(index.estimate_global(flt) - true) < 0.03
    assert index.prepare(flt).global_sel == pytest.approx(index.estimate_global(flt))


@pytest.mark.parametrize("flt", FILTERS)
def test_no_cluster_with_a_match_is_estimated_empty(built, flt):
    _ds, index, ev = built
    mask = ev.mask(flt)
    has_match = np.bincount(index.assign[mask], minlength=index.nlist) > 0
    assert (index.prepare(flt).expected[has_match] > 0).all()


@pytest.mark.parametrize("flt", FILTERS)
def test_local_estimate_uses_only_the_nearest_clusters(built, flt):
    ds, index, _ = built
    q = ds.queries[0]
    stats = index.prepare(flt)
    probe = index.nearest_clusters(q, 5)
    expected = stats.expected[probe].sum() / index.sizes[probe].sum()
    assert index.local_selectivity(stats, index.centroid_scores(q), 5) == pytest.approx(expected)
    assert index.estimate_local(q, flt, 5) == pytest.approx(expected)


@pytest.mark.parametrize("flt", FILTERS)
def test_filtered_search_with_everything_is_exact(built, flt):
    ds, index, ev = built
    mask = ev.mask(flt)
    for i in range(6):
        q = ds.queries[i]
        truth = exact_top(ds.base, q, mask, 10)
        for ids, ndis in (index.search_filtered(ds.base, q, mask, flt, 10, budget=1e12),
                          index.search_plain(ds.base, q, mask, 10, nprobe=index.nlist)):
            assert np.allclose(distances(ds.base, q, ids), distances(ds.base, q, truth), rtol=1e-4)
            assert ndis == mask.sum()


def test_budget_controls_how_many_matches_are_visited(built):
    ds, index, ev = built
    flt = [{"attr": "region", "op": "any", "values": [3, 17, 30]}]
    mask, q = ev.mask(flt), ds.queries[0]
    ndis = [index.search_filtered(ds.base, q, mask, flt, 10, budget=b)[1] for b in (5, 50, 500, 5000)]
    assert ndis == sorted(ndis)
    assert 0 < ndis[0] < ndis[-1] <= mask.sum()


def test_filtered_search_reaches_matches_that_are_far_away(built):
    ds, index, ev = built
    flt = [{"attr": "region", "op": "any", "values": [3]}]  # one small region, usually far from the query
    mask = ev.mask(flt)
    q = ds.queries[0]
    _, ndis_aware = index.search_filtered(ds.base, q, mask, flt, 10, budget=50)
    _, ndis_plain = index.search_plain(ds.base, q, mask, 10, nprobe=2)
    assert ndis_aware >= ndis_plain
    assert ndis_aware > 0


def test_shared_stats_give_the_same_answer(built):
    ds, index, ev = built
    flt = FILTERS[3]
    mask, q = ev.mask(flt), ds.queries[1]
    a, _ = index.search_filtered(ds.base, q, mask, flt, 10, budget=300)
    b, _ = index.search_filtered(ds.base, q, mask, flt, 10, budget=300, stats=index.prepare(flt),
                                 scores=index.centroid_scores(q))
    assert np.array_equal(a, b)
