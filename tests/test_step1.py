"""Sanity checks for the loaders, filters and ground truth."""

import numpy as np
import pytest

from data.attributes import random_filter_mask
from data.groundtruth import filtered_ground_truth, recall_at_k
from data.loaders import DATASETS_DIR, load_sift1m

has_sift = (DATASETS_DIR / "sift" / "sift_base.fvecs").exists()


@pytest.mark.parametrize("s", [0.5, 0.1, 0.01, 0.001, 0.0001])
def test_filter_hits_exact_selectivity(s):
    mask = random_filter_mask(1_000_000, s)
    assert mask.sum() == round(1_000_000 * s)


def test_ground_truth_matches_numpy_brute_force():
    rng = np.random.default_rng(0)
    base = rng.random((5000, 16), dtype=np.float32)
    queries = rng.random((20, 16), dtype=np.float32)
    mask = random_filter_mask(len(base), 0.05, seed=1)
    gt = filtered_ground_truth(base, queries, mask, 10)
    ids = np.flatnonzero(mask)
    for q, row in zip(queries, gt):
        d = ((base[ids] - q) ** 2).sum(axis=1)
        assert set(row) == set(ids[np.argsort(d)[:10]])
        assert mask[row].all()


def test_recall_counts_missing_results_as_misses():
    truth = np.array([[1, 2, 3, 4]])
    assert recall_at_k(np.array([[1, 2, -1, -1]]), truth, 4) == 0.5


@pytest.mark.skipif(not has_sift, reason="SIFT1M not downloaded")
def test_sift1m_loader_and_unfiltered_ground_truth():
    base, queries, gt = load_sift1m()
    assert base.shape == (1_000_000, 128) and queries.shape == (10_000, 128)
    # With an all-true filter, our ground truth must match the official one.
    ours = filtered_ground_truth(base, queries[:100], np.ones(len(base), bool), 10)
    assert recall_at_k(ours, gt[:100], 10) > 0.99
