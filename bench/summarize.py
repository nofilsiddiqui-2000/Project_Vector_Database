"""Summarize the benchmark tables: which method is fastest at recall >= 0.9, per workload, with its
latency percentiles; how accurate the selectivity estimates are; build time / size / memory.

Run from the repo root:
    python -m bench.summarize --dataset sift1m
    python -m bench.summarize --dataset sift1m --split test
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from data.workloads import split_of

ROOT = Path(__file__).resolve().parent.parent
MODES = ["near", "random", "far"]
TARGET_RECALL = 0.9
pd.set_option("display.width", 220)


def load(dataset, split=None):
    files = sorted((ROOT / "results" / "bench" / dataset).glob("*.csv"))
    if not files:
        raise SystemExit("no benchmark tables found; run python -m bench.runner first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["split"] = split_of(df.query_id)  # tables written before the split followed the query id
    return df if split is None else df[df.split == split]


def per_config(df):
    """One row per workload / method / parameter: mean recall, QPS, latency percentiles (ms), distances.
    Real-label workloads have mode "real" and (YFCC, YouTube-8M) no target selectivity, so missing
    values must not drop them from the grouping."""
    if "workload" not in df:
        df = df.assign(workload=df["mode"] + "_" + df["target_selectivity"].astype(str))
    if "selectivity" not in df:
        df = df.assign(selectivity=df["target_selectivity"])
    g = df.groupby(["workload", "mode", "target_selectivity", "method", "param"], dropna=False)
    return g.agg(recall=("recall", "mean"), qps=("time", lambda t: len(t) / t.sum()),
                 p50_ms=("time", lambda t: t.quantile(0.50) * 1e3),
                 p95_ms=("time", lambda t: t.quantile(0.95) * 1e3),
                 p99_ms=("time", lambda t: t.quantile(0.99) * 1e3),
                 ndis=("ndis", "mean"), n_queries=("time", "size"),
                 selectivity=("selectivity", "mean")).reset_index()


def best_per_workload(cfg):
    """The fastest configuration (highest QPS) whose mean recall reaches the target, per workload."""
    ok = cfg[cfg.recall >= TARGET_RECALL]
    return ok.loc[ok.groupby("workload").qps.idxmax()]


def winners(cfg):
    """Generated workloads: selectivity x near/random/far grid of the fastest configurations."""
    cfg = cfg[cfg["mode"].isin(MODES)]
    best = best_per_workload(cfg)
    best = best.assign(cell=best.method + "(" + best.param.astype(str) + ") " + best.qps.round().astype(int).astype(str))
    table = best.pivot(index="target_selectivity", columns="mode", values="cell")
    table = table.reindex(index=sorted(cfg.target_selectivity.unique(), reverse=True), columns=MODES)
    return table.astype(object).fillna("none reaches target")


def estimator_accuracy(df):
    """Per workload: estimated vs exact local selectivity (10 nearest clusters), and the global estimate."""
    q = df.drop_duplicates(["workload", "pos"])
    if "true_local" not in q:
        return None

    def stats(g):
        err = (g.est_fast_local - g.true_local).abs()
        varies = g.true_local.std() > 0 and g.est_fast_local.std() > 0
        return pd.Series({"sel_true": g.selectivity.mean(), "global_est": g.est_fast_global.mean(),
                          "local_true": g.true_local.median(), "local_est": g.est_fast_local.median(),
                          "median_abs_err": err.median(), "p90_abs_err": err.quantile(0.9),
                          "corr": g.est_fast_local.corr(g.true_local) if varies else float("nan")})

    cols = ["selectivity", "est_fast_global", "est_fast_local", "true_local"]
    return q.groupby("workload")[cols].apply(stats)


def build_table(dataset):
    path = ROOT / "results" / "bench" / dataset / "build.json"
    if not path.exists():
        return None
    b = json.loads(path.read_text())
    ivf = b["ivf"]
    rows = [
        ("HNSW (vectors + graph)", b["hnsw"].get("build_s"), b["hnsw"]["size_mb"]),
        ("IVF (centroids + lists with the vectors)", ivf["build_s"], ivf["plain_ivf_size_mb"]),
        ("filter-aware IVF: + summaries", None, ivf["size_mb"]["summaries"]),
        ("filter-aware IVF: + cache", None, ivf["size_mb"]["cache"]),
        ("pre-filter (shares HNSW's vectors)", None, b["prefilter"].get("extra_mb", b["prefilter"].get("flat_index_mb"))),
    ]
    t = pd.DataFrame(rows, columns=["structure", "build_s", "size_mb"])
    mem = ", ".join(f"{k} {v:.0f}" for k, v in b["memory_mb"].items())
    return (f"{b['dataset']}: {b['n']} vectors x {b['dim']} dims = {b['base_vectors_mb']:.0f} MB of raw vectors\n"
            + t.to_string(index=False) + f"\nMemory of the run (MB): {mem}\n"
            + "(plain IVF and filter-aware IVF share one clustering; the build time covers both)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--split", choices=["train", "test"])
    args = parser.parse_args()
    df = load(args.dataset, args.split)
    cfg = per_config(df)

    if cfg["mode"].isin(MODES).any():
        print(f"Generated workloads: fastest configuration with mean recall >= {TARGET_RECALL} (QPS after the name)\n")
        print(winners(cfg).to_string())

    print("\nWinners per workload with recall and latency (ms); sel = mean share of matching vectors:\n")
    best = best_per_workload(cfg).sort_values(["mode", "target_selectivity"], ascending=[True, False])
    cols = ["workload", "selectivity", "method", "param", "recall", "qps", "p50_ms", "p95_ms", "p99_ms", "ndis"]
    rounding = {"selectivity": 5, "recall": 3, "qps": 0, "p50_ms": 3, "p95_ms": 3, "p99_ms": 3, "ndis": 0}
    print(best[cols].round(rounding).rename(columns={"selectivity": "sel"}).to_string(index=False))
    missing = sorted(set(cfg.workload) - set(best.workload))
    if missing:
        print(f"(no configuration reaches recall {TARGET_RECALL} on: {', '.join(missing)})")

    print("\nBest QPS reaching the target, per method (blank = never reaches it):\n")
    ok = cfg[cfg.recall >= TARGET_RECALL]
    print(ok.groupby(["workload", "method"]).qps.max().round().astype(int).unstack("method").to_string())

    acc = estimator_accuracy(df)
    if acc is not None:
        print("\nEstimator accuracy (local = share of matches among the vectors of the 10 nearest clusters):\n")
        print(acc.round(5).to_string())

    per_query = df.drop_duplicates(["workload", "pos"])
    est = per_query["est_fast_time"] if "est_fast_time" in per_query else per_query["est_time"]
    print(f"\nPlanner estimator cost per query: mean {est.mean() * 1e3:.3f} ms, "
          f"p99 {est.quantile(0.99) * 1e3:.3f} ms, max {est.max() * 1e3:.3f} ms")

    table = build_table(args.dataset)
    if table:
        print("\nIndex build time and size:\n")
        print(table)


if __name__ == "__main__":
    main()
