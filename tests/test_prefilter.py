"""The pre-filter baseline must be exact in both of its ways of scanning."""

import faiss
import numpy as np
import pytest

from baselines.prefilter import PreFilter
from baselines.strategies import bitmap_selector


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    return rng.normal(size=(5_000, 16)).astype(np.float32), rng.normal(size=(10, 16)).astype(np.float32)


def exact(base, q, ids, k):
    d = ((base[ids] - q) ** 2).sum(axis=1)
    return np.sort(d)[:k]


@pytest.mark.parametrize("selectivity", [0.001, 0.05, 0.5])
@pytest.mark.parametrize("scan_fraction", [0.0, 2.0])  # always scan / always gather
def test_prefilter_is_exact(data, selectivity, scan_fraction):
    base, queries = data
    rng = np.random.default_rng(1)
    mask = rng.random(len(base)) < selectivity
    mask[:12] = True  # at least k matches
    ids, sel = np.flatnonzero(mask), bitmap_selector(mask)
    pre = PreFilter(base, scan_fraction=scan_fraction)
    for q in queries:
        found, ndis = pre.search(q, ids, sel, 10)
        assert mask[found].all() and ndis == len(ids)
        assert np.allclose(np.sort(((base[found] - q) ** 2).sum(axis=1)), exact(base, q, ids, 10), rtol=1e-4)
    assert pre.scan_works  # the filtered scan did not fall back to gathering


def test_prefilter_with_no_matches(data):
    base, queries = data
    mask = np.zeros(len(base), dtype=bool)
    found, ndis = PreFilter(base).search(queries[0], np.flatnonzero(mask), bitmap_selector(mask), 10)
    assert (found == -1).all() and ndis == 0


def test_faiss_flat_selector_search_is_available():
    assert hasattr(faiss, "SearchParameters") and hasattr(faiss, "IndexFlatL2")
