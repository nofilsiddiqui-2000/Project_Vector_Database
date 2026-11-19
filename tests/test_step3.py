"""Checkpoint 3: filters, generated workloads, ground truth, and every prepared dataset."""

import json

import numpy as np
import pytest

from data import dataset as dsmod
from data.dataset import Categorical, Dataset
from data.filters import FilterEvaluator
from data.workloads import (
    SELECTIVITIES,
    add_generated_attributes,
    exact_filtered_knn,
    generated_filters,
    list_workloads,
    load_workload,
)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(7)
    base = rng.random((20_000, 12), dtype=np.float32)
    queries = rng.random((30, 12), dtype=np.float32)
    # Multi-label attribute: each vector gets 0-3 labels out of 8.
    counts = rng.integers(0, 4, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(8, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy", base, queries, {"tags": Categorical(indptr, indices, 8), "x": rng.random(len(base))})
    centroids = add_generated_attributes(ds, n_regions=40, train_size=20_000)
    return ds, centroids


def brute_force_mask(ds, flt):
    """Slow, obviously-correct filter evaluation to check FilterEvaluator against."""
    out = np.ones(ds.n, dtype=bool)
    for c in flt:
        a = ds.attrs[c["attr"]]
        for i in range(ds.n):
            if c["op"] == "range":
                ok = c["lo"] <= a[i] <= c["hi"]
            else:
                labels = set(a.indices[a.indptr[i]:a.indptr[i + 1]].tolist())
                ok = bool(labels & set(c["values"])) if c["op"] == "any" else set(c["values"]) <= labels
            out[i] &= ok
    return out


@pytest.mark.parametrize("flt", [
    [{"attr": "tags", "op": "any", "values": [1, 5]}],
    [{"attr": "tags", "op": "all", "values": [2, 3]}],
    [{"attr": "x", "op": "range", "lo": 0.2, "hi": 0.3}],
    [{"attr": "tags", "op": "all", "values": [0, 6]}, {"attr": "x", "op": "range", "lo": 0.0, "hi": 0.5}],
])
def test_filter_evaluator_matches_brute_force(toy, flt):
    ds, _ = toy
    assert np.array_equal(FilterEvaluator(ds).mask(flt), brute_force_mask(ds, flt))


@pytest.mark.parametrize("mode", ["random", "near", "far"])
@pytest.mark.parametrize("s", SELECTIVITIES[:4])
def test_generated_filters_have_exact_selectivity(toy, mode, s):
    ds, centroids = toy
    ev = FilterEvaluator(ds)
    for f in generated_filters(ds, centroids, mode, s, range(5)):
        assert ev.mask(f).sum() == max(1, round(ds.n * s))


def test_near_matches_closer_than_far(toy):
    ds, centroids = toy
    ev = FilterEvaluator(ds)
    q = 3
    mean_dist = {}
    for mode in ["near", "random", "far"]:
        ids = ev.ids(generated_filters(ds, centroids, mode, 0.05, [q])[0])
        mean_dist[mode] = ((ds.base[ids] - ds.queries[q]) ** 2).sum(axis=1).mean()
    assert mean_dist["near"] < mean_dist["random"] < mean_dist["far"]


def test_exact_knn_matches_numpy(toy):
    ds, centroids = toy
    ev = FilterEvaluator(ds)
    filters = generated_filters(ds, centroids, "far", 0.01, range(10))
    masks = np.stack([ev.mask(f) for f in filters])
    ids, _dists = exact_filtered_knn(ds.base, ds.queries[:10], masks, k=20, chunk=3000)
    for r in range(10):
        valid = np.flatnonzero(masks[r])
        d = ((ds.base[valid].astype(np.float64) - ds.queries[r]) ** 2).sum(axis=1)
        expect = valid[np.lexsort((valid, d))][:20]
        assert np.array_equal(ids[r], expect)


def test_missing_results_are_padded(toy):
    ds, _ = toy
    mask = np.zeros((1, ds.n), dtype=bool)
    mask[0, [5, 9]] = True
    ids, dists = exact_filtered_knn(ds.base, ds.queries[:1], mask, k=10)
    assert set(ids[0, :2]) == {5, 9} and (ids[0, 2:] == -1).all() and np.isinf(dists[0, 2:]).all()


# ---- Checks on the real prepared datasets (skipped until they exist) ----

PREPARED = dsmod.available()


@pytest.mark.skipif(not PREPARED, reason="no prepared datasets yet")
@pytest.mark.parametrize("name", PREPARED)
def test_prepared_dataset(name):
    ds = dsmod.load(name, mmap=True)
    meta = json.loads((ds.dir / "manifest.json").read_text())
    assert ds.base.dtype == np.float32 and ds.base.shape == (meta["n"], meta["dim"])
    assert {"region", "u"} <= set(ds.attrs)
    workloads = list_workloads(ds)
    assert sum(w.startswith("gen_") for w in workloads) == 15

    ev = FilterEvaluator(ds)
    rng = np.random.default_rng(0)
    for wname in workloads:
        w, ids, _dists, n_match = load_workload(ds, wname)
        assert len(w["filters"]) == len(w["query_ids"]) == len(ids)
        assert n_match.min() >= 10, f"{wname}: some query has fewer than 10 matches"
        if w.get("kind") == "generated":
            assert (n_match == max(1, round(ds.n * w["target_selectivity"]))).all()
        # Ground truth must equal plain NumPy brute force (spot-check a few queries per workload).
        for r in rng.choice(len(ids), size=3, replace=False):
            valid = ev.ids(w["filters"][r])
            assert len(valid) == n_match[r]
            q = ds.queries[w["query_ids"][r]].astype(np.float64)
            d = ((np.asarray(ds.base[valid], dtype=np.float64) - q) ** 2).sum(axis=1)
            expect = valid[np.lexsort((valid, d))][:10]
            assert np.array_equal(ids[r, :len(expect)], expect), (wname, r)


def test_tfrecord_reader(tmp_path):
    """Hand-built tf.train.Example records must decode to the original values."""
    import struct

    from data.sources import read_tfrecord

    def varint(x):
        out = b""
        while True:
            b = x & 0x7F
            x >>= 7
            out += bytes([b | (0x80 if x else 0)])
            if not x:
                return out

    def ln(field, payload):
        return varint(field << 3 | 2) + varint(len(payload)) + payload

    def feature(key, kind, payload):
        entry = ln(1, key.encode()) + ln(2, ln(kind, payload))
        return ln(1, entry)

    rgb = np.arange(6, dtype="<f4") / 3
    labels = [3, 300, 70000]
    example = ln(1, feature("mean_rgb", 2, ln(1, rgb.tobytes()))
                 + feature("labels", 3, ln(1, b"".join(varint(v) for v in labels)))
                 + feature("id", 1, ln(1, b"ab")))
    path = tmp_path / "x.tfrecord"
    path.write_bytes((struct.pack("<Q", len(example)) + b"\0" * 4 + example + b"\0" * 4) * 2)
    recs = list(read_tfrecord(path))
    assert len(recs) == 2
    assert np.array_equal(recs[1]["mean_rgb"], rgb) and recs[1]["labels"] == labels and recs[1]["id"] == [b"ab"]
