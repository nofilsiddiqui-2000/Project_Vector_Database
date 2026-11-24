"""Benchmark every search method on every query of the workloads.

For each workload and query it records, for every method and parameter setting, the
recall@10, the search time (median of --repeats runs) and the number of distance computations.
It also records the estimator's outputs (global and local selectivity) and what the estimation
costs. The planner is trained and evaluated from these tables.

Methods:
  prefilter  exact search over the matching vectors only
  post       HNSW search for k' candidates, then drop the ones that fail the filter
  infilter   HNSW search with a FAISS id selector (the weak in-filter baseline)
  ivf_plain  standard IVF filtering: scan the nprobe nearest clusters, keep the matches
  ivf        our filter-aware IVF: skip clusters without matches, stop after `budget` matches

Timing: one CPU thread for every search. Each configuration runs over the whole query list
(after --warmup untimed queries), and the whole list is repeated --repeats times; the median time
per query is kept. Running other queries in between means a repeat does not simply find the same
vectors still in the CPU cache. Indexes are built with all CPU threads.

Run from the repo root:
    python -m bench.runner --dataset sift1m --queries 400
    python -m bench.runner --dataset sift1m --queries 400 --methods prefilter ivf ivf_plain
Results go to results/bench/<dataset>/:
  <workload>.csv  one row per query x configuration
  build.json      build time and size of every index, memory use of the run
  env.json        machine and library versions
A finished workload is skipped when you run it again, unless you name --methods: then only those
methods are re-run and replace their old rows.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from baselines.prefilter import PreFilter
from baselines.strategies import (
    bitmap_selector_from_bits,
    build_hnsw,
    hnsw_infilter_search,
    hnsw_postfilter_search,
)
from bench.measure import env_info, peak_rss, rss, timed
from data import dataset as dsmod
from data.filters import FilterEvaluator
from data.workloads import list_workloads, load_workload, split_of
from index.ivf_summary import FilterAwareIVF

ROOT = Path(__file__).resolve().parent.parent
K = 10
K_PRIMES = [10, 20, 50, 100, 200, 500, 1000, 2000]
EF_SEARCHES = [16, 32, 64, 128, 256, 512, 1024]
NPROBES = [1, 2, 5, 10, 20, 50, 100, 200]
BUDGETS = [30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]  # matching vectors to visit (ivf)
NPROBE_ESTIMATE = 10  # nearest clusters used to estimate the local selectivity
HNSW_M, HNSW_EF_CONSTRUCTION = 32, 200
# Rule: M=32 unless unfiltered HNSW recall@10 stays well below 0.95 at efSearch 1024. YouTube-8M (1024 dims,
# low distance contrast) reaches only 0.875 there with M=32 (0.90 at 4096); M=64 / efC=500 gives 0.945
# (0.963 at 4096), so the graph baselines get a fair chance there.
HNSW_BY_DATASET = {"yt8m1m": (64, 500)}


def hnsw_settings(name):
    return HNSW_BY_DATASET.get(name, (HNSW_M, HNSW_EF_CONSTRUCTION))

CONFIGS = ([("prefilter", 0)] + [("post", p) for p in K_PRIMES] + [("infilter", p) for p in EF_SEARCHES]
           + [("ivf_plain", p) for p in NPROBES] + [("ivf", p) for p in BUDGETS])
COMMON = ["est_global", "est_local", "est_time", "prep_time", "est_fast_global", "est_fast_local", "est_fast_g_time",
          "est_fast_time", "scores_time", "true_local", "selectivity", "n_match"]
MB = 1e6


def load_or_build_hnsw(ds, rebuild=False):
    """Returns (index, info). The build time is saved next to the cached index so it is not lost."""
    m, efc = hnsw_settings(ds.name)
    path = ROOT / "indexes" / f"{ds.name}_hnsw{m}.faiss"
    meta = path.with_suffix(".json")
    if path.exists() and not rebuild:
        info = json.loads(meta.read_text()) if meta.exists() else {"build_s": None, "build_threads": None}
        index = faiss.read_index(str(path))
    else:
        print(f"Building HNSW (M={m}, efConstruction={efc}) on {ds.n} vectors ...", flush=True)
        t0 = time.perf_counter()
        index = build_hnsw(np.ascontiguousarray(ds.base, dtype=np.float32), M=m, ef_construction=efc)
        info = {"build_s": round(time.perf_counter() - t0, 2), "build_threads": faiss.omp_get_max_threads()}
        print(f"  built in {info['build_s']:.1f}s", flush=True)
        path.parent.mkdir(exist_ok=True)
        faiss.write_index(index, str(path))
        meta.write_text(json.dumps(info, indent=1))
    # The saved file holds the vectors + the graph, the same as the index in memory.
    info = dict(info, M=m, ef_construction=efc, size_mb=round(path.stat().st_size / MB, 2))
    if info["build_s"] is None:
        info["note"] = "cached index built before build times were recorded; use --rebuild-hnsw"
    return index, info


def shared_vectors(hnsw, ds):
    """The HNSW index stores every vector in its own flat index. Returns (that flat index, a NumPy view
    of its vectors, no copy), after checking the view against the loaded vectors. Using the view
    everywhere keeps ONE copy of the vectors in memory (4 GB for YouTube-8M) instead of three."""
    flat = faiss.downcast_index(hnsw.storage)
    view = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * flat.d).reshape(flat.ntotal, flat.d)
    check = np.random.default_rng(0).choice(ds.n, size=min(1000, ds.n), replace=False)
    if view.shape != ds.base.shape or not np.array_equal(view[check], np.asarray(ds.base[check], dtype=np.float32)):
        raise SystemExit(f"the cached HNSW index does not hold {ds.name}'s vectors; rerun with --rebuild-hnsw")
    return flat, view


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
        return ctx["ivf"].search_plain(ctx["base"], q, mask, K, param, sel=sel)
    return ctx["ivf"].search_filtered(ctx["base"], q, mask, flt, K, param, sel=sel)  # computes its own filter stats


def planner_estimate(ivf, q, flt):
    """What the planner itself pays: a cheap global estimate (always), then the centroid distances and
    a local estimate that looks at just the nprobe nearest clusters. Returns the two estimates, the time
    of the global part, of the whole, and of the centroid distances alone (an IVF search the planner
    picks can reuse those distances instead of computing them again)."""
    t0 = time.perf_counter()
    g = ivf.estimate_global_fast(flt)
    t1 = time.perf_counter()
    scores = ivf.centroid_scores(q)
    t2 = time.perf_counter()
    local = ivf.local_selectivity_fast(flt, scores, NPROBE_ESTIMATE)
    return g, local, t1 - t0, time.perf_counter() - t0, t2 - t1


def true_local_selectivity(ivf, mask, scores, nprobe=NPROBE_ESTIMATE):
    """Exact share of matching vectors in the nprobe clusters nearest the query (what the estimate targets)."""
    probe = ivf._nearest(scores, nprobe)
    ids = np.concatenate([ivf.list_ids[ivf.list_bounds[c]:ivf.list_bounds[c + 1]] for c in probe])
    return float(mask[ids].mean()) if len(ids) else 0.0


def run_workload(name, ctx, n_queries, configs, repeats=3, warmup=5):
    """Time every configuration on the whole query list, repeated `repeats` times.

    Order: for each repeat, for each configuration, all queries one after another. So between two
    runs of the same query, every other query runs in between (as in a real query stream), and the
    repeat does not just find the same vectors still in the CPU cache. The median over the repeats
    is kept for every query. Recall and distance counts come from the first repeat (searches are
    deterministic).
    """
    ds, ivf = ctx["ds"], ctx["ivf"]
    w, gt_ids, _, n_match = load_workload(ds, name)
    n_queries = min(n_queries, len(w["query_ids"]))
    repeats = max(1, repeats)
    t_start = time.perf_counter()

    # Per query, kept for the whole run: the query, its filter, and the matching ids as a packed
    # bitmap (n/8 bytes). Evaluating the filter is not timed: an attribute index would provide it.
    queries = [ds.queries[w["query_ids"][pos]] for pos in range(n_queries)]
    filters = [w["filters"][pos] for pos in range(n_queries)]
    bits = [np.packbits(ctx["evaluator"].mask(f), bitorder="little") for f in filters]
    selectors = [bitmap_selector_from_bits(b, ds.n) for b in bits]

    def inputs(pos):
        mask = np.unpackbits(bits[pos], count=ds.n, bitorder="little").view(bool)
        return queries[pos], mask, np.flatnonzero(mask), selectors[pos], filters[pos]

    # The planner's estimator, timed like a configuration.
    est = np.zeros((n_queries, 5))  # global, local, global time, total time, centroid-distance time
    est_times = np.zeros((repeats, n_queries, 3))
    for rep in range(repeats):
        for pos in range(min(warmup, n_queries)) if rep == 0 else ():
            planner_estimate(ivf, queries[pos], filters[pos])
        for pos in range(n_queries):
            g, local, tg, tt, ts = planner_estimate(ivf, queries[pos], filters[pos])
            est_times[rep, pos] = tg, tt, ts
            if rep == 0:
                est[pos, :2] = g, local
    est[:, 2:] = np.median(est_times, axis=0)

    results = {cfg: [None] * n_queries for cfg in configs}
    times = {cfg: np.zeros((repeats, n_queries)) for cfg in configs}
    for rep in range(repeats):
        for cfg in configs:
            # Warm-up (first repeat only): a few untimed queries, so lazily built matrices,
            # caches and the memory allocator are in a steady state for this configuration.
            for pos in range(min(warmup, n_queries)) if rep == 0 else ():
                q, mask, ids, sel, flt = inputs(pos)
                run_method(*cfg, ctx, q, mask, ids, sel, flt)
            for pos in range(n_queries):
                q, mask, ids, sel, flt = inputs(pos)
                out, times[cfg][rep, pos] = timed(partial(run_method, *cfg, ctx, q, mask, ids, sel, flt))
                if rep == 0:
                    results[cfg][pos] = out
        print(f"    {name}: repeat {rep + 1}/{repeats} done, {time.perf_counter() - t_start:.0f}s", flush=True)

    rows = []
    for pos in range(n_queries):
        q, mask, ids, sel, flt = inputs(pos)
        truth = gt_ids[pos, :K]
        truth = truth[truth >= 0]
        # The full per-cluster statistics (for analysis only; timed once).
        t0 = time.perf_counter()
        stats = ivf.prepare(flt)
        scores = ivf.centroid_scores(q)
        prep_time = time.perf_counter() - t0
        est_local = ivf.local_selectivity(stats, scores, NPROBE_ESTIMATE)
        est_time = time.perf_counter() - t0
        # Real-label workloads have no near/random/far mode, and YFCC / YouTube-8M filters have no
        # target selectivity (each query's own share of matches is in `selectivity`).
        common = {"workload": name, "kind": w.get("kind", "generated"), "mode": w.get("mode", "real"),
                      "target_selectivity": w.get("target_selectivity", np.nan), "pos": pos,
                      "query_id": w["query_ids"][pos], "split": str(split_of(w["query_ids"][pos])),
                      "n_match": int(n_match[pos]), "selectivity": int(n_match[pos]) / ds.n,
                      "true_local": true_local_selectivity(ivf, mask, scores),
                      "est_global": stats.global_sel, "est_local": est_local,
                      "est_time": est_time, "prep_time": prep_time,
                      "est_fast_global": est[pos, 0], "est_fast_local": est[pos, 1],
                      "est_fast_g_time": est[pos, 2], "est_fast_time": est[pos, 3], "scores_time": est[pos, 4]}
        for cfg in configs:
            res, ndis = results[cfg][pos]
            found = res[res >= 0]
            recall = float(np.isin(found, truth).sum() / len(truth)) if len(truth) else 1.0
            rows.append(dict(common, method=cfg[0], param=cfg[1], recall=recall,
                             time=float(np.median(times[cfg][:, pos])), ndis=int(ndis)))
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
    parser.add_argument("--workloads", nargs="*", help="default: all workloads (generated + real labels)")
    parser.add_argument("--methods", nargs="*", choices=sorted({m for m, _ in CONFIGS}),
                        help="only run (and replace) these methods; default: all")
    parser.add_argument("--repeats", type=int, default=3, help="time each search this many times, keep the median")
    parser.add_argument("--warmup", type=int, default=5, help="untimed queries per workload before timing")
    parser.add_argument("--rebuild-hnsw", action="store_true", help="rebuild the cached HNSW index (to time it)")
    parser.add_argument("--mmap", action="store_true", help="keep the vectors on disk (for computers with little RAM)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ds = dsmod.load(args.dataset, mmap=args.mmap)
    out_dir = ROOT / "results" / "bench" / ds.name
    out_dir.mkdir(parents=True, exist_ok=True)
    workloads = args.workloads or list_workloads(ds)
    methods = set(args.methods) if args.methods else {m for m, _ in CONFIGS}
    configs = [(m, p) for m, p in CONFIGS if m in methods]
    (out_dir / "env.json").write_text(json.dumps(dict(env_info(ROOT), args=vars(args)), indent=1))

    # Build every index with all CPU threads, recording time, size and memory as we go.
    mem = {"after_load_mb": rss() / MB}
    hnsw, hnsw_info = load_or_build_hnsw(ds, rebuild=args.rebuild_hnsw)  # the biggest allocation goes first
    flat, base = shared_vectors(hnsw, ds)
    ds.base = base  # drop the loaded copy; from here on every method reads HNSW's copy
    mem["after_hnsw_mb"] = rss() / MB
    ivf_threads = faiss.omp_get_max_threads()
    t0 = time.perf_counter()
    ivf = FilterAwareIVF(nlist=args.nlist).build(ds)
    ivf_build_s = time.perf_counter() - t0
    print(f"Built filter-aware IVF in {ivf_build_s:.1f}s", flush=True)
    mem["after_ivf_mb"] = rss() / MB
    pre = PreFilter(base, flat=flat) if "prefilter" in methods else None
    mem["after_prefilter_mb"] = rss() / MB

    def write_build_info():
        parts = {k: round(v / MB, 3) for k, v in ivf.nbytes().items()}
        info = {
            "dataset": ds.name, "n": int(ds.n), "dim": int(ds.base.shape[1]),
            "base_vectors_mb": round(ds.n * ds.base.shape[1] * 4 / MB, 2),
            "hnsw": hnsw_info,
            "ivf": {"nlist": args.nlist, "build_s": round(ivf_build_s, 2), "build_threads": ivf_threads,
                    "size_mb": parts, "plain_ivf_size_mb": round(parts["centroids"] + parts["inverted_lists"], 3),
                    "filter_aware_extra_mb": round(parts["summaries"] + parts["cache"], 3)},
            "prefilter": {"extra_mb": 0.0, "note": "searches the HNSW index's own copy of the vectors"},
            "memory_mb": {k: round(v, 1) for k, v in mem.items()} | {"peak": round(peak_rss() / MB, 1)},
        }
        (out_dir / "build.json").write_text(json.dumps(info, indent=1))

    write_build_info()
    faiss.omp_set_num_threads(1)   # from here on one thread, so methods are timed under the same conditions
    ctx = {"ds": ds, "base": base, "ivf": ivf, "hnsw": hnsw, "evaluator": FilterEvaluator(ds), "pre": pre}

    for name in workloads:
        path = out_dir / f"{name}.csv"
        if path.exists() and not args.force and not args.methods:
            print(f"{name}: already done, skipping", flush=True)
            continue
        print(f"{name}: running {len(configs)} configurations x {args.queries} queries "
              f"(x{args.repeats} repeats)", flush=True)
        table = run_workload(name, ctx, args.queries, configs, repeats=args.repeats, warmup=args.warmup)
        if path.exists() and args.methods:
            table = merge(pd.read_csv(path), table, methods)
        table.to_csv(path, index=False)
        print(f"{name}: saved {path}", flush=True)
        write_build_info()  # refresh peak memory and the size of the lazily built cache
    print(f"Peak memory: {peak_rss() / MB:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
