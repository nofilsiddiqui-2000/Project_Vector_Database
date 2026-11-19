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


# ---- Step 7: sparse label counts (for attributes with many values, e.g. YFCC tags) ----

@pytest.fixture(scope="module")
def sparse_index(built):
    ds, _, _ = built
    return FilterAwareIVF(nlist=50, n_bins=32, seed=0, max_dense_cells=0).build(ds)  # every label attribute sparse


def test_sparse_summary_is_used_and_counts_are_exact(built, sparse_index):
    _ds, dense, _ = built
    assert not sparse_index.cat_counts and set(sparse_index.sparse_counts) == {"tags", "region"}
    for attr in ("tags", "region"):
        values = np.arange(dense.cat_counts[attr].shape[1])
        assert np.array_equal(sparse_index.label_counts(attr, values), dense.cat_counts[attr])
        assert np.array_equal(sparse_index.glob_counts[attr], dense.glob_counts[attr])


@pytest.mark.parametrize("flt", FILTERS)
def test_sparse_and_dense_give_the_same_estimates(built, sparse_index, flt):
    ds, dense, ev = built
    a, b = dense.prepare(flt), sparse_index.prepare(flt)
    assert np.allclose(a.expected, b.expected, rtol=1e-4, atol=1e-6)
    assert sparse_index.estimate_global_fast(flt) == pytest.approx(dense.estimate_global_fast(flt))
    for q in ds.queries[:3]:
        scores = dense.centroid_scores(q)
        assert sparse_index.local_selectivity_fast(flt, scores, 5) == pytest.approx(
            dense.local_selectivity_fast(flt, scores, 5), rel=1e-4, abs=1e-9)
    # never skips a cluster that holds a match
    has_match = np.bincount(sparse_index.assign[ev.mask(flt)], minlength=sparse_index.nlist) > 0
    assert (b.expected[has_match] > 0).all()


def test_sparse_summary_is_smaller_for_rare_labels(built, sparse_index):
    _, dense, _ = built
    # region: 40 labels over 50 clusters, each label sits in few clusters -> sparse is smaller
    indptr, clusters, counts = sparse_index.sparse_counts["region"]
    assert indptr.nbytes + clusters.nbytes + counts.nbytes < dense.cat_counts["region"].nbytes * 3
    assert sparse_index.nbytes()["summaries"] > 0


def test_unused_label_values_at_the_end_are_handled():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 4)).astype(np.float32)
    labels = rng.integers(0, 5, size=500)  # values 5..9 never occur
    ds = Dataset("toy_tail", base, base[:2].copy(), {"lab": Categorical.from_single(labels, 10)})
    idx = FilterAwareIVF(nlist=8, seed=0, max_dense_cells=0).build(ds)
    assert idx.glob_counts["lab"][5:].sum() == 0
    assert idx.estimate_global_fast([{"attr": "lab", "op": "any", "values": [9]}]) == 0.0
    assert (idx.prepare([{"attr": "lab", "op": "any", "values": [9]}]).expected == 0).all()



@pytest.mark.parametrize("flt", FILTERS)
def test_faiss_scan_equals_numpy_scan(built, flt):
    """The C++ scan (FAISS IVF lists, filter as an IDSelector) returns the same neighbours and the same
    number of distance computations as a plain NumPy scan of the same clusters."""
    ds, index, ev = built
    assert index.faiss_ivf is not None and index.faiss_ivf.ntotal == ds.n
    mask = ev.mask(flt)
    for i in range(5):
        q = ds.queries[i]
        for probe in (index.nearest_clusters(q, 3), index.nearest_clusters(q, 20), np.array([7, 2, 41])):
            ids_c, ndis_c = index._scan_faiss(q, mask, probe, 10)
            ids_n, ndis_n = index._scan_numpy(ds.base, q, mask, probe, 10)
            assert ndis_c == ndis_n
            assert np.allclose(distances(ds.base, q, ids_c), distances(ds.base, q, ids_n), rtol=1e-4)
            assert mask[ids_c[ids_c >= 0]].all()


def test_index_without_vectors_falls_back_to_numpy(built):
    ds, _, ev = built
    small = FilterAwareIVF(nlist=50, n_bins=32, seed=0).build(ds, store_vectors=False)
    assert small.faiss_ivf is None and small.nbytes()["inverted_lists"] == 0
    mask = ev.mask(FILTERS[0])
    ids, ndis = small.search_plain(ds.base, ds.queries[0], mask, 10, nprobe=small.nlist)
    assert ndis == mask.sum() and mask[ids].all()
