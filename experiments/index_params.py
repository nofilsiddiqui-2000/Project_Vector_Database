"""E10: how sensitive is our index to its own two parameters?

  nlist    number of k-means clusters (256 / 1000 / 4096). More clusters = finer summaries (a better
           local estimate, fewer wasted vectors per visited cluster) but more centroids to compare the
           query with, and larger summaries.
  nprobe   clusters the planner's local estimate looks at (5 / 10 / 20). Fewer = cheaper and more
           "local", but a noisier estimate.

What is re-run and what is reused:
  - For every nlist the filter-aware IVF is rebuilt and only the two IVF searches (ivf, ivf_plain) are run,
    all in this one process so their times are comparable with each other. HNSW and pre-filter do not
    depend on nlist: their rows are taken from the main run (results/bench/<dataset>/).
  - nprobe changes only the planner's estimate, never a search, so for every (nlist, nprobe) we record
    the estimate, its time and the exact local selectivity, and REPLAY the planners (planner.evaluate)
    with those features. No searches are re-run for nprobe.
  - nlist 1000 is re-run too: comparing its IVF times with the main run shows how much the machine's
    speed drifted between the runs (the HNSW / pre-filter rows come from the main run).

    python -m experiments.index_params run    --datasets sift1m glove100     # ~1-2 h, resumable
    python -m experiments.index_params report --datasets sift1m glove100     # seconds
Saves results/e10/<dataset>/nlist<N>/<workload>.csv, estimator.csv, build.json and
results/reports/index_params.csv / .txt
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from bench.runner import CONFIGS, run_workload, true_local_selectivity
from data import dataset as dsmod
from data.filters import FilterEvaluator
from data.workloads import list_workloads, load_workload, split_of
from index.ivf_summary import FilterAwareIVF
from planner.evaluate import load, replay
from planner.planner import SKIP_LEVELS, ratio_class, selectivity_level

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e10"
NLISTS = [256, 1000, 4096]
NPROBES = [5, 10, 20]
IVF_CONFIGS = [c for c in CONFIGS if c[0] in ("ivf", "ivf_plain")]
MB = 1e6
BUILD_THREADS = faiss.omp_get_max_threads()  # read once: the searches below set FAISS to one thread


# ---------------------------------------------------------------------- run

def estimate(ivf, q, flt, nprobe):
    """The planner's estimator (as bench.runner.planner_estimate) with a chosen nprobe."""
    t0 = time.perf_counter()
    g = ivf.estimate_global_fast(flt)
    t1 = time.perf_counter()
    scores = ivf.centroid_scores(q)
    t2 = time.perf_counter()
    local = ivf.local_selectivity_fast(flt, scores, nprobe)
    return g, local, t1 - t0, time.perf_counter() - t0, t2 - t1


def estimator_table(name, ds, ivf, evaluator, n_queries, nprobes, repeats=3, warmup=5):
    """Per query and nprobe: estimate, exact local selectivity, and the estimator's median time
    (timed in stream order, like the searches)."""
    w, _, _, _ = load_workload(ds, name)
    n_queries = min(n_queries, len(w["query_ids"]))
    queries = [ds.queries[w["query_ids"][p]] for p in range(n_queries)]
    filters = [w["filters"][p] for p in range(n_queries)]
    rows = []
    for nprobe in nprobes:
        for p in range(min(warmup, n_queries)):
            estimate(ivf, queries[p], filters[p], nprobe)
        vals = np.zeros((n_queries, 2))
        times = np.zeros((repeats, n_queries, 3))
        for rep in range(repeats):
            for p in range(n_queries):
                g, local, tg, tt, ts = estimate(ivf, queries[p], filters[p], nprobe)
                times[rep, p] = tg, tt, ts
                vals[p] = g, local
        times = np.median(times, axis=0)
        for p in range(n_queries):
            mask = evaluator.mask(filters[p])
            scores = ivf.centroid_scores(queries[p])
            rows.append({"workload": name, "pos": p, "nprobe": nprobe, "est_fast_global": vals[p, 0], "est_fast_local": vals[p, 1],
                             "est_fast_g_time": times[p, 0], "est_fast_time": times[p, 1], "scores_time": times[p, 2],
                             "true_local": true_local_selectivity(ivf, mask, scores, nprobe),
                             "selectivity": float(mask.mean())})
    return pd.DataFrame(rows)


def run(dataset, nlists, nprobes, n_queries, repeats, warmup):
    ds = dsmod.load(dataset)
    evaluator = FilterEvaluator(ds)
    workloads = list_workloads(ds)
    threads = BUILD_THREADS
    for nlist in nlists:
        out = OUT / dataset / f"nlist{nlist}"
        out.mkdir(parents=True, exist_ok=True)
        faiss.omp_set_num_threads(threads)  # build with all threads, as in the main run
        t0 = time.perf_counter()
        ivf = FilterAwareIVF(nlist=nlist).build(ds)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)        # search and estimate on one thread
        print(f"[{dataset}] nlist {nlist}: built in {build_s:.1f}s", flush=True)
        ctx = {"ds": ds, "base": ds.base, "ivf": ivf, "evaluator": evaluator}
        est_path = out / "estimator.csv"
        est = pd.read_csv(est_path) if est_path.exists() else pd.DataFrame()
        for name in workloads:
            path = out / f"{name}.csv"
            if not path.exists():
                print(f"  {name}: {len(IVF_CONFIGS)} configurations x {n_queries} queries", flush=True)
                run_workload(name, ctx, n_queries, IVF_CONFIGS, repeats=repeats, warmup=warmup).to_csv(path, index=False)
            if est.empty or name not in set(est.workload):
                est = pd.concat([est, estimator_table(name, ds, ivf, evaluator, n_queries, nprobes, repeats, warmup)],
                                ignore_index=True)
                est.to_csv(est_path, index=False)
        sizes = {k: round(v / MB, 3) for k, v in ivf.nbytes().items()}
        (out / "build.json").write_text(json.dumps({"nlist": nlist, "build_s": round(build_s, 2),
                                                    "build_threads": threads, "size_mb": sizes}, indent=1))
        del ivf, ctx


# ---------------------------------------------------------------------- report

def ivf_best_ms(df, target):
    """Mean over workloads of the fastest configuration of each IVF method whose mean recall reaches the
    target on that workload's test queries (NaN when a workload has none: counted separately)."""
    out = {}
    test = df[df.split == "test"]
    for method in ("ivf", "ivf_plain"):
        ms, missed = [], 0
        for _, sub in test[test.method == method].groupby("workload"):
            m = sub.groupby("param").agg(rec=("recall", "mean"), t=("time", "mean"))
            ok = m[m.rec >= target]
            if len(ok):
                ms.append(ok.t.min() * 1e3)
            else:
                missed += 1
        out[method] = (float(np.mean(ms)) if ms else np.nan, missed)
    return out


def estimator_quality(est):
    """On the queries where the planner uses the local estimate (levels >= SKIP_LEVELS):
    how often the estimate puts the query in the same ratio class as the exact local selectivity,
    the median relative error, and the estimator's median time."""
    used = est[[selectivity_level(g) >= SKIP_LEVELS for g in est.est_fast_global]]
    same = [ratio_class(e, g) == ratio_class(t, g)
            for e, t, g in zip(used.est_fast_local, used.true_local, used.est_fast_global)]
    rel = (used.est_fast_local - used.true_local).abs() / used.true_local.clip(lower=1e-9)
    return {"class_agreement": float(np.mean(same)), "median_rel_error": float(rel.median()),
                "est_ms": float(est.est_fast_time.median() * 1e3)}


def report(datasets, nlists, nprobes, target):
    rows, drift = [], []
    for dataset in datasets:
        main = load(dataset)
        graph = main[~main.method.isin(["ivf", "ivf_plain"])]
        main_ivf = main[main.method.isin(["ivf", "ivf_plain"])]
        for nlist in nlists:
            d = OUT / dataset / f"nlist{nlist}"
            ivf_rows = pd.concat([pd.read_csv(f) for f in sorted(d.glob("*.csv")) if f.name != "estimator.csv"],
                                 ignore_index=True).assign(dataset=dataset)
            ivf_rows["split"] = split_of(ivf_rows.query_id)
            build = json.loads((d / "build.json").read_text())
            est_all = pd.read_csv(d / "estimator.csv")
            best = ivf_best_ms(ivf_rows, target)
            if nlist == 1000:  # same configurations, same queries: how much did the machine's speed move?
                key = ["workload", "pos", "method", "param"]
                both = ivf_rows[key + ["time"]].merge(main_ivf[key + ["time"]], on=key, suffixes=("", "_main"))
                drift.append((dataset, float(np.median(both.time / both.time_main))))
            for nprobe in nprobes:
                est = est_all[est_all.nprobe == nprobe].drop(columns="nprobe")
                feats = ["est_fast_global", "est_fast_local", "est_fast_g_time", "est_fast_time", "scores_time"]
                g = graph.drop(columns=feats).merge(est[["workload", "pos"] + feats], on=["workload", "pos"])
                i = ivf_rows.drop(columns=feats).merge(est[["workload", "pos"] + feats], on=["workload", "pos"])
                df = pd.concat([g, i[g.columns]], ignore_index=True)
                s = replay(df, df, target)[0].set_index("planner")
                q = estimator_quality(est)
                rows.append({
                    "dataset": dataset, "nlist": nlist, "nprobe": nprobe, "build_s": build["build_s"],
                    "summaries_mb": build["size_mb"]["summaries"],
                    "est_ms": q["est_ms"], "class_agreement": q["class_agreement"], "median_rel_error": q["median_rel_error"],
                    "ivf_ms": best["ivf"][0], "ivf_missed": best["ivf"][1],
                    "ivf_plain_ms": best["ivf_plain"][0], "ivf_plain_missed": best["ivf_plain"][1],
                    "global_ms": s.loc["global-only planner", "mean_ms"],
                    "global_recall": s.loc["global-only planner", "mean_recall"],
                    "local_ms": s.loc["local-aware planner", "mean_ms"],  # same planner as E6 / table t1
                    "local_recall": s.loc["local-aware planner", "mean_recall"],
                    "local_share": s.loc["local-aware planner", "share_ge_target"],
                    "local_reuse_ms": s.loc["local-aware, reuse distances", "mean_ms"],
                    "wl_best_ms": s.loc["reference: best per workload", "mean_ms"],
                    "oracle_ms": s.loc["reference: per-query oracle", "mean_ms"]})
    return pd.DataFrame(rows), drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "report"])
    ap.add_argument("--datasets", nargs="+", default=["sift1m", "glove100"])
    ap.add_argument("--nlists", nargs="+", type=int, default=NLISTS)
    ap.add_argument("--nprobes", nargs="+", type=int, default=NPROBES)
    ap.add_argument("--queries", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--target", type=float, default=0.9)
    a = ap.parse_args()
    if a.action == "run":
        for d in a.datasets:
            run(d, a.nlists, a.nprobes, a.queries, a.repeats, a.warmup)
        return
    table, drift = report(a.datasets, a.nlists, a.nprobes, a.target)
    table["drift_vs_main"] = table.dataset.map(dict(drift))
    pd.set_option("display.width", 250)
    lines = [f"E10: our index's own parameters (target recall {a.target}; test queries; ms per query)\n",
             "ivf_ms / ivf_plain_ms: mean over workloads of each IVF method's fastest setting reaching the target",
             "  (_missed: workloads where no setting reaches it). class_agreement: estimate and exact local",
             "  selectivity give the same far/random/near class. Planner times include the estimator.",
             "  local_* = local-aware planner (as in E6); local_reuse_ms = the same, reusing centroid distances.\n",
             table.round(3).to_string(index=False)]
    for d, r in drift:
        lines.append(f"\nMachine drift, {d}: nlist-1000 IVF times in this run / main run = {r:.2f} (median per "
                     f"query); HNSW and pre-filter rows come from the main run.")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "results" / "reports" / "index_params.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
