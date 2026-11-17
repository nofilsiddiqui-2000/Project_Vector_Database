"""Step 10: benchmark every search method on every query of the generated workloads.

For each workload and query it records, for every method and parameter setting, the
recall@10, the search time and the number of distance computations. It also records the
estimator's outputs (global and local selectivity) and what the estimation cost. The planner
is trained and evaluated from these tables.

Methods:
  prefilter  exact search over the matching vectors only
  post       HNSW search for k' candidates, then drop the ones that fail the filter
  infilter   HNSW search with a FAISS id selector (the weak in-filter baseline)
  ivf_plain  standard IVF filtering: scan the nprobe nearest clusters, keep the matches
  ivf        our filter-aware IVF: skip clusters without matches, stop after `budget` matches

Run from the repo root:
    python -m bench.runner --dataset sift1m --queries 400
    python -m bench.runner --dataset sift1m --queries 400 --methods prefilter ivf ivf_plain
Results go to results/bench/<dataset>/<workload>.csv. A finished workload is skipped when you run
it again, unless you name --methods: then only those methods are re-run and replace their old rows.
"""

import argparse
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from baselines.prefilter import PreFilter
from baselines.strategies import (
    bitmap_selector,
    build_hnsw,
    hnsw_infilter_search,
    hnsw_postfilter_search,
)
from data import dataset as dsmod
from data.filters import FilterEvaluator
from data.workloads import list_workloads, load_workload
from index.ivf_summary import FilterAwareIVF

ROOT = Path(__file__).resolve().parent.parent
K = 10
K_PRIMES = [10, 20, 50, 100, 200, 500, 1000, 2000]
EF_SEARCHES = [16, 32, 64, 128, 256, 512, 1024]
NPROBES = [1, 2, 5, 10, 20, 50, 100, 200]
BUDGETS = [30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]  # matching vectors to visit (ivf)
NPROBE_ESTIMATE = 10  # nearest clusters used to estimate the local selectivity

CONFIGS = ([("prefilter", 0)] + [("post", p) for p in K_PRIMES] + [("infilter", p) for p in EF_SEARCHES]
           + [("ivf_plain", p) for p in NPROBES] + [("ivf", p) for p in BUDGETS])
COMMON = ["est_global", "est_local", "est_time", "prep_time", "est_fast_global", "est_fast_local", "est_fast_g_time", "est_fast_time", "n_match"]


def load_or_build_hnsw(ds):
    path = ROOT / "indexes" / f"{ds.name}_hnsw32.faiss"
    if path.exists():
        return faiss.read_index(str(path))
    print(f"Building HNSW (M=32, efConstruction=200) on {ds.n} vectors ...", flush=True)
    t0 = time.perf_counter()
    index = build_hnsw(np.ascontiguousarray(ds.base, dtype=np.float32))
    print(f"  built in {time.perf_counter() - t0:.1f}s", flush=True)
    path.parent.mkdir(exist_ok=True)
    faiss.write_index(index, str(path))
    return index


def run_method(method, param, ctx, q, mask, ids, sel, flt):
    """Runs one search for one query. Returns (result ids, distance computations)."""
    if method == "prefilter":
        return ctx["pre"].search(q, ids, sel, K)
    if method == "post":
        res, ndis = hnsw_postfilter_search(ctx["hnsw"], q[None, :], mask, K, param)
        return res[0], ndis
    if method == "infilter":
        res, ndis = hnsw_infilter_search(ctx["hnsw"], q[None, :], mask, K, param, sel=sel)
        return res[0], ndis
    if method == "ivf_plain":
        return ctx["ivf"].search_plain(ctx["base"], q, mask, K, param)
    return ctx["ivf"].search_filtered(ctx["base"], q, mask, flt, K, param)  # computes its own filter stats


def run_workload(name, ctx, n_queries, configs):
    ds, ivf = ctx["ds"], ctx["ivf"]
    w, gt_ids, _, n_match = load_workload(ds, name)
    rows = []
    n_queries = min(n_queries, len(w["query_ids"]))
    t_start = time.perf_counter()
    for pos in range(n_queries):
        q = ds.queries[w["query_ids"][pos]]
        flt = w["filters"][pos]
        mask = ctx["evaluator"].mask(flt)       # building the mask / id list is not timed:
        ids = np.flatnonzero(mask)              # an attribute index would provide them
        sel = bitmap_selector(mask)
        truth = gt_ids[pos, :K]
        truth = truth[truth >= 0]

        # What the planner itself pays: a cheap global estimate (always), then, only when that is not tiny,
        # the centroid distances and a local estimate that looks at just the nprobe nearest clusters.
        t0 = time.perf_counter()
        est_fast_global = ivf.estimate_global_fast(flt)
        est_fast_g_time = time.perf_counter() - t0
        fast_scores = ivf.centroid_scores(q)
        est_fast_local = ivf.local_selectivity_fast(flt, fast_scores, NPROBE_ESTIMATE)
        est_fast_time = time.perf_counter() - t0   # total, including the global part
        # The full per-cluster statistics (used by the ivf search and for analysis).
        t0 = time.perf_counter()
        stats = ivf.prepare(flt)
        scores = ivf.centroid_scores(q)
        prep_time = time.perf_counter() - t0
        est_local = ivf.local_selectivity(stats, scores, NPROBE_ESTIMATE)
        est_time = time.perf_counter() - t0

        common = dict(workload=name, mode=w["mode"], target_selectivity=w["target_selectivity"], pos=pos,
                      query_id=w["query_ids"][pos], split="train" if pos % 2 == 0 else "test",
                      n_match=int(n_match[pos]), est_global=stats.global_sel, est_local=est_local,
                      est_time=est_time, prep_time=prep_time,
                      est_fast_global=est_fast_global, est_fast_local=est_fast_local,
                      est_fast_g_time=est_fast_g_time, est_fast_time=est_fast_time)
        for method, param in configs:
            t0 = time.perf_counter()
            res, ndis = run_method(method, param, ctx, q, mask, ids, sel, flt)
            elapsed = time.perf_counter() - t0
            found = res[res >= 0]
            recall = float(np.isin(found, truth).sum() / len(truth)) if len(truth) else 1.0
            rows.append(dict(common, method=method, param=param, recall=recall, time=elapsed, ndis=int(ndis)))
        if (pos + 1) % 50 == 0:
            print(f"    {name}: {pos + 1}/{n_queries} queries, {time.perf_counter() - t_start:.0f}s", flush=True)
    return pd.DataFrame(rows)


def merge(old, new, methods):
    """Replace the rows of `methods` in an old table; refresh the per-query columns from the new run."""
    old = old[~old.method.isin(methods)].drop(columns=[c for c in COMMON if c in old.columns])
    fresh = new.drop_duplicates(["workload", "pos"])[["workload", "pos"] + COMMON]
    return pd.concat([old.merge(fresh, on=["workload", "pos"]), new], ignore_index=True)[list(new.columns)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--queries", type=int, default=400, help="queries per workload (half train, half test)")
    parser.add_argument("--nlist", type=int, default=1000)
    parser.add_argument("--workloads", nargs="*", help="default: all generated workloads")
    parser.add_argument("--methods", nargs="*", choices=sorted({m for m, _ in CONFIGS}),
                        help="only run (and replace) these methods; default: all")
    parser.add_argument("--mmap", action="store_true", help="keep the vectors on disk (for computers with little RAM)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ds = dsmod.load(args.dataset, mmap=args.mmap)
    out_dir = ROOT / "results" / "bench" / ds.name
    out_dir.mkdir(parents=True, exist_ok=True)
    workloads = args.workloads or [w for w in list_workloads(ds) if w.startswith("gen_")]
    methods = set(args.methods) if args.methods else {m for m, _ in CONFIGS}
    configs = [(m, p) for m, p in CONFIGS if m in methods]

    hnsw = load_or_build_hnsw(ds)  # the biggest allocation goes first; building uses all threads
    faiss.omp_set_num_threads(1)   # from here on one thread, so methods are timed under the same conditions
    base = np.ascontiguousarray(ds.base, dtype=np.float32)
    t0 = time.perf_counter()
    ivf = FilterAwareIVF(nlist=args.nlist).build(ds)
    print(f"Built filter-aware IVF in {time.perf_counter() - t0:.1f}s", flush=True)
    ctx = dict(ds=ds, base=base, ivf=ivf, hnsw=hnsw, evaluator=FilterEvaluator(ds),
               pre=PreFilter(base) if "prefilter" in methods else None)

    for name in workloads:
        path = out_dir / f"{name}.csv"
        if path.exists() and not args.force and not args.methods:
            print(f"{name}: already done, skipping", flush=True)
            continue
        print(f"{name}: running {len(configs)} configurations x {args.queries} queries", flush=True)
        table = run_workload(name, ctx, args.queries, configs)
        if path.exists() and args.methods:
            table = merge(pd.read_csv(path), table, methods)
        table.to_csv(path, index=False)
        print(f"{name}: saved {path}", flush=True)


if __name__ == "__main__":
    main()
