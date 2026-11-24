"""Pre-filter baseline: exact search over only the vectors that pass the filter.

A real system gets the matching ids (or a bitmap) from an attribute index, so building them is not
counted here. Two ways to scan, chosen by how many vectors match:
  few matches  -> gather those vectors and compare the query against them
  many matches -> scan the whole vector array once, computing a distance only for the matches
                  (this avoids copying hundreds of megabytes of vectors for every query)
"""

import faiss
import numpy as np

SCAN_FRACTION = 0.01  # from this share of matching vectors on, scanning beats gathering


class PreFilter:
    def __init__(self, base, scan_fraction=SCAN_FRACTION, flat=None):
        """`flat`: an existing IndexFlatL2 over the same vectors (e.g. the storage of an HNSW index),
        so the vectors are not copied a second time. Without it, a new flat index is built."""
        self.base = base
        self.n = len(base)
        self.scan_fraction = scan_fraction
        if flat is None:
            flat = faiss.IndexFlatL2(base.shape[1])
            flat.add(np.ascontiguousarray(base, dtype=np.float32))
        assert flat.ntotal == self.n and flat.d == base.shape[1]
        self.flat = flat
        self.scan_works = True

    def search(self, query, ids, selector, k):
        """Returns (ids [k] padded with -1, number of distance computations)."""
        q = np.ascontiguousarray(query[None, :], dtype=np.float32)
        out = np.full(k, -1, dtype=np.int64)
        if len(ids) == 0:
            return out, 0
        if self.scan_works and len(ids) >= self.scan_fraction * self.n:
            try:
                params = faiss.SearchParameters(sel=selector)
                _, found = self.flat.search(q, k, params=params)
                found = found[0]
                out[:] = found
                return out, len(ids)
            except Exception as e:  # noqa: BLE001 -- an unexpected FAISS API difference: fall back, say so once
                self.scan_works = False
                print(f"[PreFilter] filtered scan unavailable ({type(e).__name__}: {e}); gathering instead", flush=True)
        kk = min(k, len(ids))
        _, nearest = faiss.knn(q, np.ascontiguousarray(self.base[ids], dtype=np.float32), kk)
        out[:kk] = ids[nearest[0]]
        return out, len(ids)
