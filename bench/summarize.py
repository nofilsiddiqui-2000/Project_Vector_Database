"""Summarize the benchmark tables: which method is fastest at recall >= 0.9, per workload.

Run from the repo root:
    python -m bench.summarize --dataset sift1m
    python -m bench.summarize --dataset sift1m --split test
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODES = ["near", "random", "far"]
TARGET_RECALL = 0.9


def load(dataset, split=None):
    files = sorted((ROOT / "results" / "bench" / dataset).glob("*.csv"))
    if not files:
        raise SystemExit("no benchmark tables found; run python -m bench.runner first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df if split is None else df[df.split == split]


def per_config(df):
    """One row per workload / method / parameter: mean recall and queries per second."""
    g = df.groupby(["mode", "target_selectivity", "method", "param"])
    return g.agg(recall=("recall", "mean"), qps=("time", lambda t: len(t) / t.sum()),
                 ndis=("ndis", "mean")).reset_index()


def winners(cfg):
    ok = cfg[cfg.recall >= TARGET_RECALL]
    best = ok.loc[ok.groupby(["mode", "target_selectivity"]).qps.idxmax()]
    best = best.assign(cell=best.method + "(" + best.param.astype(str) + ") " + best.qps.round().astype(int).astype(str))
    table = best.pivot(index="target_selectivity", columns="mode", values="cell")
    return table.reindex(columns=MODES).sort_index(ascending=False).astype(object).fillna("none reaches target")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--split", choices=["train", "test"])
    args = parser.parse_args()
    df = load(args.dataset, args.split)
    cfg = per_config(df)

    print(f"Fastest configuration with mean recall >= {TARGET_RECALL} (QPS after the name)\n")
    print(winners(cfg).to_string())

    print("\nBest QPS reaching the target, per method (blank = never reaches it):\n")
    ok = cfg[cfg.recall >= TARGET_RECALL]
    best = ok.groupby(["mode", "target_selectivity", "method"]).qps.max().round().astype(int).unstack("method")
    print(best.reindex(MODES, level="mode").sort_index(level=[0, 1], ascending=[True, False]).to_string())

    est = df.drop_duplicates(["workload", "pos"]).est_time
    print(f"\nEstimator cost per query: mean {est.mean() * 1e3:.2f} ms, max {est.max() * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
