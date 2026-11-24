"""Generated attributes, query workloads and exact filtered ground truth.

A workload = one filter per query + the exact top-k answers under that filter.
"""

import json

import faiss
import numpy as np

from data.dataset import Categorical
from data.filters import FilterEvaluator

SELECTIVITIES = [0.5, 0.1, 0.01, 0.001, 0.0001]
GENERATED_MODES = ["random", "near", "far"]
N_QUERIES = 1000
GT_K = 100


def add_generated_attributes(ds, n_regions=1000, seed=1, train_size=200_000):
    """Adds "region" (k-means label) and "u" (uniform random number) to every base vector.

    The region clustering uses its own seed and size, so it is NOT the clustering of any
    index we evaluate later; otherwise per-cluster label summaries would be trivially exact.
    """
    rng = np.random.default_rng(seed)
    sample = ds.base[np.sort(rng.choice(ds.n, size=min(train_size, ds.n), replace=False))]
    kmeans = faiss.Kmeans(ds.base.shape[1], n_regions, niter=10, seed=seed, verbose=False)
    kmeans.train(np.ascontiguousarray(sample, dtype=np.float32))
    region = np.empty(ds.n, dtype=np.int32)
    for c0 in range(0, ds.n, 200_000):
        _, a = kmeans.index.search(np.ascontiguousarray(ds.base[c0:c0 + 200_000], dtype=np.float32), 1)
        region[c0:c0 + len(a)] = a.ravel()
    ds.attrs["region"] = Categorical.from_single(region, n_regions)
    ds.attrs["u"] = rng.random(ds.n)  # float64: values are distinct, so thresholds give exact counts
    return kmeans.centroids


def generated_filters(ds, centroids, mode, selectivity, query_ids):
    """One filter per query matching exactly round(n * selectivity) vectors.

    random: u <= t
    near:   region IN (regions closest to the query)  AND u <= t
    far:    region IN (regions farthest from the query) AND u <= t
    """
    k = max(1, round(ds.n * selectivity))
    u = ds.attrs["u"]
    if mode == "random":
        t = float(np.partition(u, k - 1)[k - 1])
        return [[{"attr": "u", "op": "range", "lo": 0.0, "hi": t}] for _ in query_ids]

    bounds, members = ds.attrs["region"].postings()
    sizes = np.diff(bounds)
    filters = []
    for qi in query_ids:
        d = ((centroids - ds.queries[qi]) ** 2).sum(axis=1)
        order = np.argsort(d) if mode == "near" else np.argsort(-d)
        m = int(np.searchsorted(np.cumsum(sizes[order]), k)) + 1
        regions = order[:m]
        ids = np.concatenate([members[bounds[r]:bounds[r + 1]] for r in regions])
        t = float(np.partition(u[ids], k - 1)[k - 1])
        filters.append([{"attr": "region", "op": "any", "values": sorted(int(r) for r in regions)},
                        {"attr": "u", "op": "range", "lo": 0.0, "hi": t}])
    return filters


def exact_filtered_knn(base, queries, masks, k=GT_K, chunk=262_144, extra=20):
    """Exact top-k under per-query masks: float32 scan for candidates, float64 re-ranking.

    Returns (ids [nq x k], distances [nq x k]); missing results are id -1 / distance inf.
    """
    nq = len(queries)
    keep = k + extra
    Q = np.ascontiguousarray(queries, dtype=np.float32)
    qn = (Q ** 2).sum(axis=1)
    cand_d = np.full((nq, keep), np.inf, dtype=np.float32)
    cand_i = np.full((nq, keep), -1, dtype=np.int64)
    for c0 in range(0, len(base), chunk):
        X = np.ascontiguousarray(base[c0:c0 + chunk], dtype=np.float32)
        D = qn[:, None] + (X ** 2).sum(axis=1)[None, :] - 2 * (Q @ X.T)
        D[~masks[:, c0:c0 + len(X)]] = np.inf
        kc = min(keep, len(X))
        top_c = np.argpartition(D, kc - 1, axis=1)[:, :kc]
        all_d = np.concatenate([cand_d, np.take_along_axis(D, top_c, axis=1)], axis=1)
        all_i = np.concatenate([cand_i, top_c + c0], axis=1)
        top = np.argpartition(all_d, keep - 1, axis=1)[:, :keep]
        cand_d = np.take_along_axis(all_d, top, axis=1)
        cand_i = np.take_along_axis(all_i, top, axis=1)

    ids = np.full((nq, k), -1, dtype=np.int64)
    dists = np.full((nq, k), np.inf, dtype=np.float32)
    for r in range(nq):
        valid = cand_i[r][np.isfinite(cand_d[r])]
        exact = ((np.asarray(base[valid], dtype=np.float64) - queries[r].astype(np.float64)) ** 2).sum(axis=1)
        order = np.lexsort((valid, exact))[:k]
        ids[r, :len(order)] = valid[order]
        dists[r, :len(order)] = exact[order]
    return ids, dists


def build_workload(ds, name, filters, query_ids, description, extra_meta=None, batch=128):
    """Computes ground truth for a list of filters and saves the workload next to the dataset."""
    evaluator = FilterEvaluator(ds)
    ids = np.empty((len(query_ids), GT_K), dtype=np.int64)
    dists = np.empty((len(query_ids), GT_K), dtype=np.float32)
    n_match = np.empty(len(query_ids), dtype=np.int64)
    for b0 in range(0, len(query_ids), batch):
        qb = query_ids[b0:b0 + batch]
        masks = np.stack([evaluator.mask(f) for f in filters[b0:b0 + batch]])
        n_match[b0:b0 + len(qb)] = masks.sum(axis=1)
        ids[b0:b0 + len(qb)], dists[b0:b0 + len(qb)] = exact_filtered_knn(ds.base, ds.queries[qb], masks)

    out = ds.dir / "workloads"
    out.mkdir(exist_ok=True)
    meta = {"name": name, "description": description, "query_ids": [int(q) for q in query_ids],
            "selectivity_mean": float(n_match.mean() / ds.n), **(extra_meta or {})}
    (out / f"{name}.json").write_text(json.dumps({**meta, "filters": filters}))
    np.savez(out / f"{name}.gt.npz", ids=ids, dists=dists, n_match=n_match)
    print(f"  {name:28s} mean selectivity {n_match.mean() / ds.n:9.5%}   "
          f"min matches {n_match.min():>8d}", flush=True)


def build_generated_workloads(ds, centroids, n_queries=N_QUERIES):
    query_ids = list(range(min(n_queries, len(ds.queries))))
    for mode in GENERATED_MODES:
        for s in SELECTIVITIES:
            filters = generated_filters(ds, centroids, mode, s, query_ids)
            build_workload(ds, f"gen_{mode}_{s:g}", filters, query_ids,
                           f"generated {mode} filter at {s:.2%} selectivity",
                           {"kind": "generated", "mode": mode, "target_selectivity": s})


def split_of(query_ids):
    """Train / test split by QUERY VECTOR: even query ids train, odd ids test (array in, array out).

    Splitting by query id, not by position inside a workload, keeps every query vector on one side in every
    workload. (Real-label workloads skip some queries, so their positions do not follow the query ids.)
    """
    return np.where(np.asarray(query_ids) % 2 == 0, "train", "test")


def load_workload(ds, name):
    w = json.loads((ds.dir / "workloads" / f"{name}.json").read_text())
    gt = np.load(ds.dir / "workloads" / f"{name}.gt.npz")
    return w, gt["ids"], gt["dists"], gt["n_match"]


def list_workloads(ds):
    return sorted(p.stem for p in (ds.dir / "workloads").glob("*.json"))
