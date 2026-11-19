"""Summarize the benchmark tables: which method is fastest at recall >= 0.9, per workload, with its
latency percentiles, plus the build time / size / memory of every index.

Run from the repo root:
    python -m bench.summarize --dataset sift1m
    python -m bench.summarize --dataset sift1m --split test
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODES = ["near", "random", "far"]
TARGET_RECALL = 0.9
pd.set_option("display.width", 220)


def load(dataset, split=None):
    files = sorted((ROOT / "results" / "bench" / dataset).glob("*.csv"))
    if not files:
        raise SystemExit("no benchmark tables found; run python -m bench.runner first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df if split is None else df[df.split == split]


def per_config(df):
    """One row per workload / method / parameter: mean recall, QPS, latency percentiles (ms), distances."""
    g = df.groupby(["mode", "target_selectivity", "method", "param"])
    return g.agg(recall=("recall", "mean"), qps=("time", lambda t: len(t) / t.sum()),
                 p50_ms=("time", lambda t: t.quantile(0.50) * 1e3),
                 p95_ms=("time", lambda t: t.quantile(0.95) * 1e3),
                 p99_ms=("time", lambda t: t.quantile(0.99) * 1e3),
                 ndis=("ndis", "mean"), n_queries=("time", "size")).reset_index()


def best_per_workload(cfg):
    """The fastest configuration (highest QPS) whose mean recall reaches the target, per workload."""
    ok = cfg[cfg.recall >= TARGET_RECALL]
    return ok.loc[ok.groupby(["mode", "target_selectivity"]).qps.idxmax()]


def winners(cfg):
    best = best_per_workload(cfg)
    best = best.assign(cell=best.method + "(" + best.param.astype(str) + ") " + best.qps.round().astype(int).astype(str))
    table = best.pivot(index="target_selectivity", columns="mode", values="cell")
    return table.reindex(columns=MODES).sort_index(ascending=False).astype(object).fillna("none reaches target")


def build_table(dataset):
    path = ROOT / "results" / "bench" / dataset / "build.json"
    if not path.exists():
        return None
    b = json.loads(path.read_text())
    ivf = b["ivf"]
    rows = [
        ("HNSW (vectors + graph)", b["hnsw"].get("build_s"), b["hnsw"]["size_mb"]),
        ("plain IVF (centroids + lists)", ivf["build_s"], ivf["plain_ivf_size_mb"]),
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

    print(f"Fastest configuration with mean recall >= {TARGET_RECALL} (QPS after the name)\n")
    print(winners(cfg).to_string())

    print("\nThe same winners with their recall and latency (ms):\n")
    best = best_per_workload(cfg).sort_values(["target_selectivity", "mode"], ascending=[False, True])
    cols = ["target_selectivity", "mode", "method", "param", "recall", "qps", "p50_ms", "p95_ms", "p99_ms", "ndis"]
    print(best[cols].round({"recall": 3, "qps": 0, "p50_ms": 3, "p95_ms": 3, "p99_ms": 3, "ndis": 0}).to_string(index=False))

    print("\nBest QPS reaching the target, per method (blank = never reaches it):\n")
    ok = cfg[cfg.recall >= TARGET_RECALL]
    by_method = ok.groupby(["mode", "target_selectivity", "method"]).qps.max().round().astype(int).unstack("method")
    print(by_method.reindex(MODES, level="mode").sort_index(level=[0, 1], ascending=[True, False]).to_string())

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
