"""Does the cluster summary predict how many matches are NEAR the query?

For every workload of a dataset (generated near / random / far AND real-label filters) and every query:
  - the global selectivity: true, and estimated from the summaries (what Milvus-style planners use),
  - the local selectivity: share of matches among the vectors of the query's nprobe nearest clusters,
    estimated from the summaries and counted exactly.
If the local estimate follows the true value, the planner can tell where the matches are.

Note: generated near / far filters are built from the "region" label, and the summary stores the exact
region counts of every cluster, so their local estimate is nearly exact by construction. The real-label
workloads (GloVe frequency range, YFCC tags, YouTube-8M classes) are the honest test.

Run from the repo root:
    python -m experiments.estimator_test --dataset sift1m
    python -m experiments.estimator_test --dataset yfcc1m --queries 500
Per-query results: results/estimator/<dataset>.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import dataset as dsmod
from data.filters import FilterEvaluator
from data.workloads import list_workloads, load_workload
from index.ivf_summary import FilterAwareIVF

ROOT = Path(__file__).resolve().parent.parent


def true_local_selectivity(index, mask, query, nprobe):
    probe = index.nearest_clusters(query, nprobe)
    ids = np.concatenate([index.list_ids[index.list_bounds[c]:index.list_bounds[c + 1]] for c in probe])
    return float(mask[ids].mean()) if len(ids) else 0.0


def summarize(df):
    def stats(g):
        err = (g.local_est - g.local_true).abs()
        varies = g.local_true.std() > 0 and g.local_est.std() > 0
        return pd.Series({
            "queries": len(g),
            "global_true": g.global_true.mean(),
            "global_err": (g.global_est - g.global_true).abs().median(),
            "local_true": g.local_true.median(),
            "local_est": g.local_est.median(),
            "local_err": err.median(),
            "local_err_p90": err.quantile(0.9),
            "rel_err": (err / g.local_true.clip(lower=1e-9)).where(g.local_true > 0).median(),
            "corr": g.local_est.corr(g.local_true) if varies else float("nan"),
        })

    return df.groupby("workload")[["global_true", "global_est", "local_true", "local_est"]].apply(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--nlist", type=int, default=1000)
    parser.add_argument("--nprobe", type=int, default=10)
    parser.add_argument("--queries", type=int, default=200, help="queries per workload")
    parser.add_argument("--workloads", nargs="*", help="default: all workloads")
    args = parser.parse_args()

    ds = dsmod.load(args.dataset, mmap=True)
    t0 = time.perf_counter()
    index = FilterAwareIVF(nlist=args.nlist).build(ds)
    print(f"Built filter-aware IVF (nlist={args.nlist}) in {time.perf_counter() - t0:.1f}s")
    evaluator = FilterEvaluator(ds)

    rows = []
    for wname in args.workloads or list_workloads(ds):
        w, _, _, _ = load_workload(ds, wname)
        for qi, flt in list(zip(w["query_ids"], w["filters"], strict=True))[:args.queries]:
            q = ds.queries[qi]
            mask = evaluator.mask(flt)
            rows.append({"workload": wname, "query_id": qi,
                         "global_true": float(mask.mean()), "global_est": index.estimate_global_fast(flt),
                         "local_true": true_local_selectivity(index, mask, q, args.nprobe),
                         "local_est": index.local_selectivity_fast(flt, index.centroid_scores(q), args.nprobe)})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "estimator" / f"{ds.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    print(f"\n{ds.name}: nprobe={args.nprobe}; medians over up to {args.queries} queries per workload "
          f"(err = |estimate - true|, rel_err = err / true)\n")
    print(summarize(df).round(5).to_string())
    print(f"\nSaved {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
