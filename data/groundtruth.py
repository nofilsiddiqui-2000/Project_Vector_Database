"""Exact filtered k-NN ground truth."""

import faiss
import numpy as np


def filtered_ground_truth(base, queries, mask, k):
    """Exact top-k among the vectors where mask is True, as ids into the full base."""
    ids = np.flatnonzero(mask)
    index = faiss.IndexFlatL2(base.shape[1])
    index.add(base[ids])
    _, local = index.search(queries, min(k, len(ids)))
    return ids[local]


def recall_at_k(found, truth, k):
    """Mean fraction of the true top-k found. Missing results (id -1) count as misses."""
    hits = sum(len(np.intersect1d(f[:k][f[:k] >= 0], t[:k])) for f, t in zip(found, truth, strict=True))
    return hits / (len(truth) * k)
