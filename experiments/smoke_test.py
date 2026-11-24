"""Step 1 smoke test: is filtered search actually a problem on SIFT1M?

Compares pre-filter (exact), HNSW post-filter and HNSW in-filter under a random
filter at several selectivities, and reports recall@10 vs queries per second.

Run from the repo root:
    python -m experiments.smoke_test
"""

import argparse
import time
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import pandas as pd

from baselines.strategies import (
    build_hnsw,
    hnsw_infilter_search,
    hnsw_postfilter_search,
    prefilter_search,
)
from data.attributes import random_filter_mask
from data.groundtruth import filtered_ground_truth, recall_at_k
from data.loaders import load_sift1m

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "smoke"
INDEX_PATH = ROOT / "indexes" / "sift1m_hnsw32.faiss"

SELECTIVITIES = [0.5, 0.1, 0.01, 0.001, 0.0001]
K = 10
K_PRIMES = [10, 20, 50, 100, 200, 500, 1000, 2000]
EF_SEARCHES = [16, 32, 64, 128, 256, 512, 1024]


def load_or_build_hnsw(base):
    if INDEX_PATH.exists():
        return faiss.read_index(str(INDEX_PATH))
    print("Building HNSW (M=32, efConstruction=200) on 1M vectors ...")
    t0 = time.perf_counter()
    index = build_hnsw(base)
    print(f"  built in {time.perf_counter() - t0:.1f}s")
    INDEX_PATH.parent.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    return index


def timed(fn, *args):
    t0 = time.perf_counter()
    ids, ndis = fn(*args)
    return ids, ndis, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=1000)
    args = parser.parse_args()

    base, queries, _ = load_sift1m()
    queries = queries[: args.queries]
    nq = len(queries)

    faiss.omp_set_num_threads(faiss.omp_get_max_threads())  # build with all cores
    index = load_or_build_hnsw(base)
    faiss.omp_set_num_threads(1)  # search single-threaded so timings are comparable

    rows = []
    for s in SELECTIVITIES:
        mask = random_filter_mask(len(base), s, seed=42)
        gt = filtered_ground_truth(base, queries, mask, K)
        print(f"\nselectivity {s:.2%} ({mask.sum()} matching vectors)")

        runs = [("pre-filter", None, prefilter_search, (base, queries, mask, K))]
        runs += [("HNSW post-filter", kp, hnsw_postfilter_search, (index, queries, mask, K, kp)) for kp in K_PRIMES]
        runs += [("HNSW in-filter", ef, hnsw_infilter_search, (index, queries, mask, K, ef)) for ef in EF_SEARCHES]

        for method, param, fn, fn_args in runs:
            ids, ndis, secs = timed(fn, *fn_args)
            rec = recall_at_k(ids, gt, K)
            rows.append({"selectivity": s, "method": method, "param": param, "recall": rec,
                             "qps": nq / secs, "ms_per_query": 1000 * secs / nq, "dist_per_query": ndis / nq})
            label = f"{method} ({param})" if param else method
            print(f"  {label:28s} recall={rec:.3f}  qps={nq / secs:9.1f}  dist/q={ndis / nq:10.0f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sift1m_random_filter.csv", index=False)
    plot(df)
    print(f"\nResults written to {RESULTS_DIR}")


def plot(df):
    colors = {"pre-filter": "#444444", "HNSW post-filter": "#d1495b", "HNSW in-filter": "#00798c"}

    # Recall vs QPS, one panel per selectivity.
    fig, axes = plt.subplots(1, len(SELECTIVITIES), figsize=(4 * len(SELECTIVITIES), 3.6), sharey=True)
    for ax, s in zip(axes, SELECTIVITIES, strict=True):
        for method, color in colors.items():
            d = df[(df.selectivity == s) & (df.method == method)].sort_values("qps")
            ax.plot(d.recall, d.qps, marker="o", ms=4, color=color, label=method)
        ax.set_title(f"selectivity {s:.2%}")
        ax.set_xlabel("Recall@10")
        ax.set_yscale("log")
        ax.set_xlim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Queries per second (1 thread)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "recall_vs_qps.png", dpi=150)

    # Best recall each method can reach, vs selectivity.
    fig, ax = plt.subplots(figsize=(5, 3.6))
    best = df.groupby(["method", "selectivity"]).recall.max().reset_index()
    for method, color in colors.items():
        d = best[best.method == method].sort_values("selectivity")
        ax.plot(d.selectivity, d.recall, marker="o", color=color, label=method)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Filter selectivity (fraction of data that matches)")
    ax.set_ylabel("Best Recall@10 reached")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "best_recall_vs_selectivity.png", dpi=150)


if __name__ == "__main__":
    main()
