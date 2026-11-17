"""Step 9: does the cluster summary predict how many matches are NEAR the query?

For each filter type (random / near / far) at the same global selectivity we compare
  - the global selectivity (what Milvus-style planners use),
  - the ESTIMATED local selectivity (from our cluster summaries), and
  - the TRUE local selectivity (counted exactly inside the query's nearest clusters).
If the estimate follows the true value, the planner can tell near from far.

Run from the repo root:
    python -m experiments.estimator_test
"""

import argparse
import time

import numpy as np

from data import dataset as dsmod
from data.filters import FilterEvaluator
from data.workloads import load_workload
from index.ivf_summary import FilterAwareIVF

MODES = ["near", "random", "far"]


def true_local_selectivity(index, mask, query, nprobe):
    probe = index.nearest_clusters(query, nprobe)
    in_probe = np.zeros(index.nlist, dtype=bool)
    in_probe[probe] = True
    return float(mask[in_probe[index.assign]].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--nlist", type=int, default=1000)
    parser.add_argument("--nprobe", type=int, default=10)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--selectivities", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    args = parser.parse_args()

    ds = dsmod.load(args.dataset)
    t0 = time.perf_counter()
    index = FilterAwareIVF(nlist=args.nlist).build(ds)
    print(f"Built filter-aware IVF (nlist={args.nlist}) in {time.perf_counter() - t0:.1f}s")
    evaluator = FilterEvaluator(ds)

    print(f"\nnprobe={args.nprobe}; medians over {args.queries} queries\n")
    print(f"{'filter':>7} {'select.':>8} | {'global est':>10} | {'local est':>10} {'local true':>10} | "
          f"{'median |err|':>12} {'corr':>6}")
    for s in args.selectivities:
        for mode in MODES:
            w, _, _, _ = load_workload(ds, f"gen_{mode}_{s:g}")
            est, true, glob = [], [], []
            for qi, flt in zip(w["query_ids"][:args.queries], w["filters"][:args.queries], strict=True):
                mask = evaluator.mask(flt)
                est.append(index.estimate_local(ds.queries[qi], flt, args.nprobe))
                true.append(true_local_selectivity(index, mask, ds.queries[qi], args.nprobe))
                glob.append(index.estimate_global(flt))
            est, true = np.array(est), np.array(true)
            corr = np.corrcoef(est, true)[0, 1] if est.std() > 0 and true.std() > 0 else float("nan")
            print(f"{mode:>7} {s:>8.4f} | {np.median(glob):>10.5f} | {np.median(est):>10.5f} "
                  f"{np.median(true):>10.5f} | {np.median(np.abs(est - true)):>12.5f} {corr:>6.2f}")
        print()


if __name__ == "__main__":
    main()
