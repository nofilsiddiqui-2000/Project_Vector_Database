"""Step 1b: does it matter WHERE the matching vectors are, not just how many?

Same global selectivity, three filter types:
  random - matches spread over the whole space
  near   - matches in the k-means regions closest to the query
  far    - matches in the regions farthest from the query
If the best strategy changes between these at the same selectivity, a planner that only
knows global selectivity (like Milvus / AnalyticDB-V) must sometimes pick wrong.

Run from the repo root:
    python -m experiments.correlation_test
"""

import argparse
import time
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines.strategies import (
    bitmap_selector,
    hnsw_infilter_search,
    hnsw_postfilter_search,
    prefilter_search,
)
from data.attributes import RegionLabels, filter_ids
from data.groundtruth import recall_at_k
from data.loaders import load_sift1m
from experiments.smoke_test import (
    EF_SEARCHES,
    K_PRIMES,
    SELECTIVITIES,
    K,
    load_or_build_hnsw,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "correlation"
MODES = ["near", "random", "far"]
COLORS = {"pre-filter": "#444444", "HNSW post-filter": "#d1495b", "HNSW in-filter": "#00798c"}
TARGET_RECALL = 0.9


def run_config(base, index, queries, filters, method, param):
    """Runs one method/parameter over all queries, each with its own filter."""
    n = len(base)
    found = np.full((len(queries), K), -1, dtype=np.int64)
    secs = ndis = 0
    for i, (q, ids) in enumerate(zip(queries, filters, strict=True)):
        q = q[None, :]
        # Filter lookup (mask / selector) stays outside the timed region.
        mask = np.zeros(n, dtype=bool)
        mask[ids] = True
        if method == "pre-filter":
            t0 = time.perf_counter()
            res, d = prefilter_search(base, q, mask, K, ids=ids)
        elif method == "HNSW post-filter":
            t0 = time.perf_counter()
            res, d = hnsw_postfilter_search(index, q, mask, K, param)
        else:
            sel = bitmap_selector(mask)
            t0 = time.perf_counter()
            res, d = hnsw_infilter_search(index, q, mask, K, param, sel=sel)
        secs += time.perf_counter() - t0
        found[i] = res[0]
        ndis += d
    return found, secs, ndis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--regions", type=int, default=1000)
    args = parser.parse_args()

    base, queries, _ = load_sift1m()
    queries = queries[: args.queries]
    nq = len(queries)

    index = load_or_build_hnsw(base)
    print(f"Clustering into {args.regions} regions for the near/far labels ...")
    labels = RegionLabels(base, n_regions=args.regions, seed=0)
    faiss.omp_set_num_threads(1)

    rows = []
    for mode in MODES:
        for s in SELECTIVITIES:
            filters = [filter_ids(labels, q, s, mode, seed=i) for i, q in enumerate(queries)]
            gt = np.stack([ids[faiss.knn(q[None, :], base[ids], K)[1][0]] for q, ids in zip(queries, filters, strict=True)])
            print(f"\n{mode} filter, selectivity {s:.2%}")

            configs = [("pre-filter", None)]
            configs += [("HNSW post-filter", kp) for kp in K_PRIMES]
            configs += [("HNSW in-filter", ef) for ef in EF_SEARCHES]
            for method, param in configs:
                found, secs, ndis = run_config(base, index, queries, filters, method, param)
                rec = recall_at_k(found, gt, K)
                rows.append({"mode": mode, "selectivity": s, "method": method, "param": param, "recall": rec,
                                 "qps": nq / secs, "dist_per_query": ndis / nq})
                label = f"{method} ({param})" if param else method
                print(f"  {label:28s} recall={rec:.3f}  qps={nq / secs:9.1f}  dist/q={ndis / nq:10.0f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sift1m_correlation.csv", index=False)
    winners = winner_table(df)
    winners.to_csv(RESULTS_DIR / "winners.csv")
    print(f"\nFastest method reaching recall >= {TARGET_RECALL} (QPS in brackets):\n")
    print(winners.to_string())
    plot(df)
    print(f"\nResults written to {RESULTS_DIR}")


def winner_table(df):
    ok = df[df.recall >= TARGET_RECALL]
    best = ok.loc[ok.groupby(["mode", "selectivity"]).qps.idxmax()]
    best = best.assign(cell=best.method + " (" + best.qps.round().astype(int).astype(str) + ")")
    table = best.pivot(index="selectivity", columns="mode", values="cell")[MODES]
    return table.sort_index(ascending=False).fillna("none reaches target")


def plot(df):
    # Grid: one row per filter type, one column per selectivity.
    fig, axes = plt.subplots(len(MODES), len(SELECTIVITIES), figsize=(4 * len(SELECTIVITIES), 3.2 * len(MODES)),
                             sharex=True, sharey=True)
    for r, mode in enumerate(MODES):
        for c, s in enumerate(SELECTIVITIES):
            ax = axes[r, c]
            for method, color in COLORS.items():
                d = df[(df["mode"] == mode) & (df.selectivity == s) & (df.method == method)].sort_values("qps")
                ax.plot(d.recall, d.qps, marker="o", ms=4, color=color, label=method)
            ax.set_yscale("log")
            ax.set_xlim(0, 1.02)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(f"selectivity {s:.2%}")
            if r == len(MODES) - 1:
                ax.set_xlabel("Recall@10")
            if c == 0:
                ax.set_ylabel(f"{mode} filter\nQPS (1 thread)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "recall_vs_qps_by_filter_type.png", dpi=150)

    # Best recall reachable, one panel per filter type.
    fig, axes = plt.subplots(1, len(MODES), figsize=(4.2 * len(MODES), 3.6), sharey=True)
    best = df.groupby(["mode", "method", "selectivity"]).recall.max().reset_index()
    for ax, mode in zip(axes, MODES, strict=True):
        for method, color in COLORS.items():
            d = best[(best["mode"] == mode) & (best.method == method)].sort_values("selectivity")
            ax.plot(d.selectivity, d.recall, marker="o", color=color, label=method)
        ax.set_title(f"{mode} filter")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("Filter selectivity")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Best Recall@10 reached")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "best_recall_by_filter_type.png", dpi=150)


if __name__ == "__main__":
    main()
