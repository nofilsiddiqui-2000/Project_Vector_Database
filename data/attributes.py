"""Synthetic filter attributes.

Two kinds of filters:
- random: matches an exact fraction of the database, unrelated to the query.
- correlated: same fraction, but the matching vectors sit NEAR the query or FAR from it.
  This models real labels that follow the data (e.g. "category = camera" for a camera photo
  query is near; "category = shoes" for that query is far).
"""

import faiss
import numpy as np


def random_filter_mask(n, selectivity, seed=0):
    """Boolean mask over n vectors with exactly round(n * selectivity) True entries."""
    count = max(1, round(n * selectivity))
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, size=count, replace=False)] = True
    return mask


class RegionLabels:
    """Splits the data into k-means regions; a region id acts as a categorical label."""

    def __init__(self, base, n_regions=1000, seed=0):
        kmeans = faiss.Kmeans(base.shape[1], n_regions, niter=10, seed=seed, verbose=False)
        kmeans.train(base)
        self.centroids = kmeans.centroids
        _, assign = kmeans.index.search(base, 1)
        self.assign = assign.ravel()
        self.n = len(base)
        # Members of each region, so a filter can be built without scanning all n labels.
        order = np.argsort(self.assign, kind="stable")
        bounds = np.searchsorted(self.assign[order], np.arange(n_regions + 1))
        self.members = [order[bounds[r]:bounds[r + 1]] for r in range(n_regions)]

    def correlated_filter_ids(self, query, selectivity, mode, seed=0):
        """Ids of exactly round(n * selectivity) vectors, taken region by region.

        mode = "near": regions closest to the query first.
        mode = "far":  regions farthest from the query first.
        The last region is sampled partially so the count is exact.
        """
        count = max(1, round(self.n * selectivity))
        d = ((self.centroids - query) ** 2).sum(axis=1)
        order = np.argsort(d) if mode == "near" else np.argsort(-d)
        rng = np.random.default_rng(seed)
        picked, total = [], 0
        for r in order:
            m = self.members[r]
            if total + len(m) >= count:
                picked.append(rng.choice(m, size=count - total, replace=False))
                break
            picked.append(m)
            total += len(m)
        return np.sort(np.concatenate(picked))


def filter_ids(labels, query, selectivity, mode, seed=0):
    """One entry point for all three filter types; returns sorted matching ids."""
    if mode == "random":
        return np.flatnonzero(random_filter_mask(labels.n, selectivity, seed))
    return labels.correlated_filter_ids(query, selectivity, mode, seed)
