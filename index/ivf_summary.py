"""Filter-aware IVF index: k-means clusters plus a small attribute summary for every cluster.

The summaries let us estimate, for a query and a filter, what fraction of the vectors
NEAR the query (inside its closest clusters) satisfy the filter: the local selectivity.
The global selectivity is the same fraction over the whole database.

Summaries kept per cluster:
  categorical attribute -> how many vectors carry each label value
                           dense  [nlist x n_values] table when it is small enough;
                           sparse (only the labels that occur in a cluster) when the attribute has
                           many values, e.g. the 200K YFCC tags (a dense table would need 200M cells)
  numeric attribute     -> an equal-frequency histogram (counts per value range)

Typical use for one query (the work in `prepare` is done once and shared):
    stats = index.prepare(flt)                      # per-cluster match estimates for this filter
    scores = index.centroid_scores(query)           # which clusters are close to the query
    local = index.local_selectivity(stats, scores, nprobe=10)
    ids, ndis = index.search_filtered(base, query, mask, flt, k, budget, stats, scores)
"""

from dataclasses import dataclass

import faiss
import numpy as np

from data.dataset import Categorical

MAX_DENSE_CELLS = 10_000_000  # nlist * n_values above this -> sparse label counts


@dataclass
class FilterStats:
    """What the summaries say about one filter."""

    frac: np.ndarray       # per cluster: estimated fraction of its vectors that match
    expected: np.ndarray   # per cluster: estimated number of matching vectors
    global_sel: float      # estimated fraction of the whole database that matches


class FilterAwareIVF:
    def __init__(self, nlist=1000, n_bins=64, seed=0, max_dense_cells=MAX_DENSE_CELLS):
        self.nlist = nlist
        self.n_bins = n_bins
        self.seed = seed
        self.max_dense_cells = max_dense_cells

    # ------------------------------------------------------------------ build

    def build(self, ds, train_size=200_000, store_vectors=True):
        """Cluster the base vectors, then summarize every attribute per cluster.

        store_vectors: also keep the vectors in a FAISS IndexIVFFlat (each cluster's vectors stored
        next to each other, scanned in C++), filled with OUR cluster assignment so the inverted lists
        match the summaries exactly. This is how a real IVF index answers queries; without it the
        searches fall back to a slower NumPy scan (fine for small tests).
        """
        base = ds.base
        self.n, d = base.shape

        rng = np.random.default_rng(self.seed)
        sample = base[np.sort(rng.choice(self.n, size=min(train_size, self.n), replace=False))]
        kmeans = faiss.Kmeans(d, self.nlist, niter=10, seed=self.seed, verbose=False)
        kmeans.train(np.ascontiguousarray(sample, dtype=np.float32))
        self.centroids = np.ascontiguousarray(kmeans.centroids, dtype=np.float32)
        self.c2 = (self.centroids ** 2).sum(axis=1)

        # Which cluster does every vector belong to?
        self.assign = np.empty(self.n, dtype=np.int32)
        for c0 in range(0, self.n, 200_000):
            chunk = np.ascontiguousarray(base[c0:c0 + 200_000], dtype=np.float32)
            _, a = kmeans.index.search(chunk, 1)
            self.assign[c0:c0 + len(a)] = a.ravel()
        self.sizes = np.bincount(self.assign, minlength=self.nlist)
        self.sizes_f = self.sizes.astype(np.float64)

        # Inverted lists: the ids of the vectors in cluster c are list_ids[bounds[c]:bounds[c + 1]].
        self.list_ids = np.argsort(self.assign, kind="stable")
        self.list_bounds = np.concatenate([[0], np.cumsum(self.sizes)])

        self.faiss_ivf = None
        if store_vectors:
            self._quantizer = faiss.IndexFlatL2(d)  # kept alive: the IVF index only points to it
            self._quantizer.add(self.centroids)
            self.faiss_ivf = faiss.IndexIVFFlat(self._quantizer, d, self.nlist)
            self.faiss_ivf.is_trained = True
            for c0 in range(0, self.n, 200_000):
                x = np.ascontiguousarray(base[c0:c0 + 200_000], dtype=np.float32)
                ids = np.arange(c0, c0 + len(x), dtype=np.int64)
                lists = np.ascontiguousarray(self.assign[c0:c0 + len(x)], dtype=np.int64)
                self.faiss_ivf.add_core(len(x), faiss.swig_ptr(x), faiss.swig_ptr(ids), faiss.swig_ptr(lists))

        self.cat_counts = {}    # attr -> int array [nlist, n_values]          (dense attributes)
        self.sparse_counts = {} # attr -> (indptr [n_values+1], cluster ids, counts), label-major (sparse)
        self.single_label = {}  # attr -> True if every vector has exactly one label value
        self.num_hist = {}      # attr -> (bin edges [nb+1], cumulative counts [nb+1, nlist])
        self._derived = {}      # lazily built float32 matrices used to answer clauses fast
        self.glob_counts = {}   # attr -> label counts over the whole database (for the cheap global estimate)
        self.glob_cum = {}      # attr -> cumulative histogram counts over the whole database
        for name, attr in ds.attrs.items():
            if isinstance(attr, Categorical):
                self._summarize_categorical(name, attr)
            else:
                self._summarize_numeric(name, np.asarray(attr))
        for name, counts in self.cat_counts.items():
            self.glob_counts[name] = counts.sum(axis=0).astype(np.float64)
        for name, (edges, cum) in self.num_hist.items():
            self.glob_cum[name] = cum.sum(axis=1)
        return self

    def _summarize_categorical(self, name, cat):
        rows = np.repeat(np.arange(len(cat.indptr) - 1), np.diff(cat.indptr))
        self.single_label[name] = bool((np.diff(cat.indptr) == 1).all())
        if self.nlist * cat.n_values <= self.max_dense_cells:
            cell = self.assign[rows].astype(np.int64) * cat.n_values + cat.indices
            counts = np.bincount(cell, minlength=self.nlist * cat.n_values)
            self.cat_counts[name] = counts.reshape(self.nlist, cat.n_values).astype(np.int32)
            return
        # Sparse: one entry per (label, cluster) pair that actually occurs, sorted by label, so the
        # clusters holding label v are clusters[indptr[v]:indptr[v + 1]].
        key = cat.indices.astype(np.int64) * self.nlist + self.assign[rows]
        key, counts = np.unique(key, return_counts=True)
        labels = key // self.nlist
        indptr = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=cat.n_values))]).astype(np.int64)
        self.sparse_counts[name] = (indptr, (key % self.nlist).astype(np.int32), counts.astype(np.int32))
        self.glob_counts[name] = np.bincount(cat.indices, minlength=cat.n_values).astype(np.float64)

    def label_counts(self, attr, values, sl=slice(None)):
        """Per cluster: how many vectors carry each of `values`. float64 array [clusters, len(values)]."""
        if attr in self.cat_counts:
            return self.cat_counts[attr][sl][:, values].astype(np.float64)
        indptr, clusters, counts = self.sparse_counts[attr]
        out = np.zeros((self.nlist, len(values)))
        for j, v in enumerate(values):
            a, b = indptr[v], indptr[v + 1]
            out[clusters[a:b], j] = counts[a:b]
        return out[sl]

    def _summarize_numeric(self, name, x):
        edges = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)))
        nb = len(edges) - 1
        bin_of = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
        cell = self.assign.astype(np.int64) * nb + bin_of
        counts = np.bincount(cell, minlength=self.nlist * nb).reshape(self.nlist, nb)
        cum = np.concatenate([np.zeros((self.nlist, 1)), np.cumsum(counts, axis=1)], axis=1)
        self.num_hist[name] = (edges, np.ascontiguousarray(cum.T))  # one contiguous row per bin edge

    def _matrix(self, attr, kind):
        """float32 [nlist, n_values] matrices, so that one matrix-vector product answers a clause."""
        key = (attr, kind)
        if key not in self._derived:
            counts = self.cat_counts[attr].astype(np.float64)
            p = np.clip(counts / np.maximum(self.sizes_f, 1)[:, None], 0.0, 1.0)
            if kind == "count":
                m = counts
            elif kind == "zero":       # 1 where no vector in the cluster carries the label
                m = (counts == 0).astype(np.float64)
            elif kind == "log1m":      # log(1 - P(label)), for "any of these labels" when labels can co-occur
                m = np.log1p(-np.minimum(p, 1.0 - 1e-12))
            else:                      # "logp": log P(label), for "all of these labels"
                m = np.log(np.maximum(p, 1e-12))
            self._derived[key] = m.astype(np.float32)
        return self._derived[key]

    # ------------------------------------------------------------------ size

    def nbytes(self):
        """Memory used by each part of the index, in bytes.

        centroids       k-means centroids (+ their squared norms)
        inverted_lists  FAISS IVF lists: every vector (float32) and its id, stored cluster by cluster
                        (plain IVF needs exactly this too)
        summaries       our addition: per-cluster label counts and histograms, plus whole-database totals
        cache           float32 matrices derived from the summaries on first use (to answer clauses fast)
        bookkeeping     NumPy copies of the cluster assignment, used for analysis (exact local
                        selectivity) and the NumPy fallback; a production index would not need them
        """
        summaries = sum(c.nbytes for c in self.cat_counts.values())
        summaries += sum(a.nbytes + b.nbytes + c.nbytes for a, b, c in self.sparse_counts.values())
        summaries += sum(e.nbytes + c.nbytes for e, c in self.num_hist.values())
        summaries += sum(c.nbytes for c in self.glob_counts.values())
        summaries += sum(c.nbytes for c in self.glob_cum.values())
        return {
            "centroids": int(self.centroids.nbytes + self.c2.nbytes),
            "inverted_lists": int(self.faiss_ivf.ntotal * (self.faiss_ivf.d * 4 + 8)) if self.faiss_ivf else 0,
            "bookkeeping": int(self.assign.nbytes + self.list_ids.nbytes + self.list_bounds.nbytes
                               + self.sizes.nbytes + self.sizes_f.nbytes),
            "summaries": int(summaries),
            "cache": int(sum(m.nbytes for m in self._derived.values())),
        }

    # --------------------------------------------------------------- estimate

    def prepare(self, flt, rows=None):
        """Per-cluster match estimates for one filter. Do this once and reuse it for every use.

        `rows` restricts the work to some clusters (then the arrays only cover those, and global_sel is NaN).
        """
        sizes = self.sizes_f if rows is None else self.sizes_f[rows]
        frac = np.ones(len(sizes))
        for clause in flt:  # clauses are ANDed; assume they are independent inside a cluster
            frac *= self._clause_fraction(clause, rows)
        expected = frac * sizes
        return FilterStats(frac, expected, float(expected.sum() / self.n) if rows is None else float("nan"))

    def local_selectivity_fast(self, flt, scores, nprobe):
        """Same value as local_selectivity(prepare(flt), ...) but only touches the nprobe nearest clusters."""
        probe = self._nearest(scores, nprobe)
        stats = self.prepare(flt, probe)
        return float(stats.expected.sum() / self.sizes_f[probe].sum())

    def centroid_scores(self, query):
        """Squared distance to every centroid minus the constant |query|^2 (same ordering, cheaper)."""
        return self.c2 - 2.0 * (self.centroids @ np.asarray(query, dtype=np.float32))

    def nearest_clusters(self, query, nprobe):
        """Ids of the nprobe clusters whose centroids are closest to the query."""
        return self._nearest(self.centroid_scores(query), nprobe)

    def _nearest(self, scores, nprobe):
        if nprobe >= self.nlist:
            return np.arange(self.nlist)
        return np.argpartition(scores, nprobe - 1)[:nprobe]

    def local_selectivity(self, stats, scores, nprobe):
        """Estimated fraction of the vectors in the nprobe nearest clusters that match."""
        probe = self._nearest(scores, nprobe)
        return float(stats.expected[probe].sum() / self.sizes_f[probe].sum())

    def estimate_local(self, query, flt, nprobe):
        return self.local_selectivity(self.prepare(flt), self.centroid_scores(query), nprobe)

    def estimate_global(self, flt):
        return self.prepare(flt).global_sel

    def estimate_global_fast(self, flt):
        """Global selectivity from whole-database summaries only: no per-cluster work (microseconds).

        Clauses are assumed independent of each other across the whole database. This is coarser than
        `estimate_global`, which assumes independence only inside each cluster; it is meant for deciding
        whether the more expensive local estimate is needed at all.
        """
        sel = 1.0
        for c in flt:
            attr = c["attr"]
            if c["op"] == "range":
                edges, _ = self.num_hist[attr]
                cum = self.glob_cum[attr]
                sel *= (self._gcdf(edges, cum, c["hi"]) - self._gcdf(edges, cum, c["lo"])) / self.n
            else:
                p = self.glob_counts[attr][c["values"]] / self.n
                if c["op"] == "all":
                    sel *= float(np.prod(p))
                elif self.single_label[attr]:
                    sel *= float(p.sum())
                else:
                    sel *= float(1.0 - np.prod(1.0 - p))
        return float(min(max(sel, 0.0), 1.0))

    @staticmethod
    def _gcdf(edges, cum, v):
        if v <= edges[0]:
            return 0.0
        if v >= edges[-1]:
            return float(cum[-1])
        b = int(np.searchsorted(edges, v, side="right")) - 1
        return float(cum[b] + (v - edges[b]) / (edges[b + 1] - edges[b]) * (cum[b + 1] - cum[b]))

    def _clause_fraction(self, c, rows=None):
        """Per cluster: estimated fraction of its vectors that satisfy one clause."""
        attr = c["attr"]
        sl = slice(None) if rows is None else rows
        sizes = self.sizes_f[sl]
        if c["op"] == "range":
            matches = self._cdf(attr, c["hi"], sl) - self._cdf(attr, c["lo"], sl)
        elif attr in self.sparse_counts:
            # Sparse attribute: read only the columns of the labels the clause names (same rules as below).
            matches = self._column_clause_matches(c, sl, sizes)
        else:
            n_values = self.cat_counts[attr].shape[1]
            indicator = np.zeros(n_values, dtype=np.float32)
            indicator[c["values"]] = 1.0
            if c["op"] == "any":
                if self.single_label[attr]:  # labels exclude each other, so the counts just add up
                    matches = self._matrix(attr, "count")[sl] @ indicator
                else:  # vectors can carry several labels: P(any) = 1 - prod(1 - P(label)), if independent
                    matches = (1.0 - np.exp(self._matrix(attr, "log1m")[sl] @ indicator)) * sizes
            elif c["op"] == "all":
                matches = np.exp(self._matrix(attr, "logp")[sl] @ indicator) * sizes
                matches[(self._matrix(attr, "zero")[sl] @ indicator) > 0] = 0.0  # a missing label: no match possible
            else:
                raise ValueError(f"unknown op {c['op']}")
        return np.clip(matches / np.maximum(sizes, 1), 0.0, 1.0)

    def _column_clause_matches(self, c, sl, sizes):
        """Expected matches per cluster for a label clause, from the columns of the labels it names."""
        values = np.atleast_1d(np.asarray(c["values"], dtype=np.int64))
        counts = self.label_counts(c["attr"], values, sl)
        p = np.clip(counts / np.maximum(sizes, 1)[:, None], 0.0, 1.0)
        if c["op"] == "any":
            if self.single_label[c["attr"]]:
                return counts.sum(axis=1)
            return (1.0 - np.prod(1.0 - p, axis=1)) * sizes
        if c["op"] == "all":
            matches = np.prod(p, axis=1) * sizes
            matches[(counts == 0).any(axis=1)] = 0.0  # a missing label: no match possible
            return matches
        raise ValueError(f"unknown op {c['op']}")

    def _cdf(self, attr, v, sl=slice(None)):
        """Per cluster: estimated number of vectors whose value is <= v."""
        edges, cum = self.num_hist[attr]
        if v <= edges[0]:
            return np.zeros(len(self.sizes_f[sl]))
        if v >= edges[-1]:
            return cum[-1][sl]
        b = np.searchsorted(edges, v, side="right") - 1
        inside = (v - edges[b]) / (edges[b + 1] - edges[b])  # assume values spread evenly in a bin
        return cum[b][sl] + inside * (cum[b + 1][sl] - cum[b][sl])

    # ----------------------------------------------------------------- search

    def search_filtered(self, base, query, mask, flt, k, budget, stats=None, scores=None, sel=None):
        """Filter-aware IVF search. Returns (ids [k], number of distance computations).

        Visit the clusters nearest to the query, but skip those the summaries say hold no matches,
        and stop once about `budget` matching vectors are expected to have been visited. Counting
        matches (not clusters) matters: clusters that overlap the filter only a little would
        otherwise use up the probe slots. Only vectors that pass the filter get a distance computed.
        """
        stats = self.prepare(flt) if stats is None else stats
        scores = self.centroid_scores(query) if scores is None else scores
        order = np.argsort(scores)
        order = order[stats.expected[order] > 0]
        if len(order) == 0:
            return np.full(k, -1, dtype=np.int64), 0
        stop = int(np.searchsorted(np.cumsum(stats.expected[order]), budget)) + 1
        return self._scan(base, query, mask, order[:stop], k, sel)

    def search_plain(self, base, query, mask, k, nprobe, scores=None, sel=None):
        """Standard IVF filtering (no summaries): scan the nprobe nearest clusters, keep matches."""
        scores = self.centroid_scores(query) if scores is None else scores
        return self._scan(base, query, mask, self._nearest(scores, nprobe), k, sel)

    def _scan(self, base, query, mask, probe, k, sel=None):
        """Scan the given clusters, computing distances only for vectors that pass the filter.
        `sel`: a FAISS IDSelector for the filter (built from `mask` if not given)."""
        if self.faiss_ivf is not None:
            return self._scan_faiss(query, mask, probe, k, sel)
        return self._scan_numpy(base, query, mask, probe, k)

    def _scan_faiss(self, query, mask, probe, k, sel=None):
        """FAISS C++ scan of exactly the clusters in `probe`, with the filter as an IDSelector:
        a vector's distance is computed only if it matches. Returns (ids [k], distances computed)."""
        out = np.full((1, k), -1, dtype=np.int64)
        if len(probe) == 0:
            return out[0], 0
        if sel is None:
            bits = np.packbits(mask, bitorder="little")
            sel = faiss.IDSelectorBitmap(len(mask), faiss.swig_ptr(bits))
        q = np.ascontiguousarray(query[None, :], dtype=np.float32)
        lists = np.ascontiguousarray(probe, dtype=np.int64)[None, :]
        dq = np.zeros(lists.shape, dtype=np.float32)  # centroid distances: not used by IndexIVFFlat (L2)
        dist = np.empty((1, k), dtype=np.float32)
        params = faiss.SearchParametersIVF(sel=sel, nprobe=lists.shape[1], max_codes=0)
        faiss.cvar.indexIVF_stats.reset()
        self.faiss_ivf.search_preassigned_c(1, faiss.swig_ptr(q), k, faiss.swig_ptr(lists), faiss.swig_ptr(dq),
                                            faiss.swig_ptr(dist), faiss.swig_ptr(out), False, params)
        return out[0], int(faiss.cvar.indexIVF_stats.ndis)

    def _scan_numpy(self, base, query, mask, probe, k):
        out = np.full(k, -1, dtype=np.int64)
        cand = np.concatenate([self.list_ids[self.list_bounds[c]:self.list_bounds[c + 1]] for c in probe])
        cand = cand[mask[cand]]
        if len(cand) == 0:
            return out, 0
        kk = min(k, len(cand))
        _, nearest = faiss.knn(np.ascontiguousarray(query[None, :], dtype=np.float32),
                               np.ascontiguousarray(base[cand], dtype=np.float32), kk)
        out[:kk] = cand[nearest[0]]
        return out, len(cand)
