"""The three standard filtered-search strategies, built on FAISS.

All search functions take (queries, mask, k, ...) and return (ids [nq x k], n_distance_computations).
Missing results are reported as id -1.
"""

import faiss
import numpy as np


def bitmap_selector(mask):
    """FAISS IDSelectorBitmap expects a little-endian packed bitmap."""
    return bitmap_selector_from_bits(np.packbits(mask, bitorder="little"), len(mask))


def bitmap_selector_from_bits(bits, n):
    """Selector over an already packed (little-endian) bitmap of n ids."""
    sel = faiss.IDSelectorBitmap(n, faiss.swig_ptr(bits))
    sel._bits = bits  # keep the bitmap alive alongside the selector; FAISS doesn't copy it
    return sel


def build_hnsw(base, M=32, ef_construction=200):
    index = faiss.IndexHNSWFlat(base.shape[1], M)
    index.hnsw.efConstruction = ef_construction
    index.add(base)
    return index


def prefilter_search(base, queries, mask, k, ids=None):
    """Exact search over only the matching vectors (always recall 1.0).

    The matching ids come from the filter (as an attribute index would provide them);
    pass them as `ids` to keep that lookup out of the timing. Each query then gathers those
    vectors and scans them. FAISS's IndexFlat + IDSelector is not used here because it
    still walks all n ids, hiding the benefit of a small filter.
    """
    if ids is None:
        ids = np.flatnonzero(mask)
    out = np.full((len(queries), k), -1, dtype=np.int64)
    kk = min(k, len(ids))
    for i, q in enumerate(queries):
        _, local = faiss.knn(q[None, :], base[ids], kk)
        out[i, :kk] = ids[local[0]]
    return out, len(ids) * len(queries)


def hnsw_postfilter_search(index, queries, mask, k, k_prime):
    """Ask HNSW for k_prime candidates, drop the ones that fail the filter, keep the best k."""
    index.hnsw.efSearch = max(k_prime, 16)
    faiss.cvar.hnsw_stats.reset()
    _, cand = index.search(queries, k_prime)
    ndis = faiss.cvar.hnsw_stats.ndis
    out = np.full((len(queries), k), -1, dtype=np.int64)
    for i, row in enumerate(cand):
        row = row[row >= 0]
        keep = row[mask[row]][:k]  # FAISS returns candidates sorted by distance
        out[i, : len(keep)] = keep
    return out, ndis


def hnsw_infilter_search(index, queries, mask, k, ef_search, sel=None):
    """HNSW search with a FAISS IDSelector.

    Note: FAISS still traverses the graph exactly as without a filter (same nodes, same
    distance computations); the selector only keeps non-matching ids out of the results.
    Pass a prebuilt `sel` to keep building the bitmap out of the timing.
    """
    params = faiss.SearchParametersHNSW(sel=sel or bitmap_selector(mask), efSearch=ef_search)
    faiss.cvar.hnsw_stats.reset()
    _, ids = index.search(queries, k, params=params)
    return ids, faiss.cvar.hnsw_stats.ndis
