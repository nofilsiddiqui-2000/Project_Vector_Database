"""One command for every figure and table of the report and the talk.

Reads only results/ (nothing is re-run) and writes:
  results/figures/<name>.png (slides) and .pdf (report)
  results/tables/<name>.csv and .txt

    python -m plots.make_all              # everything (about 1 minute)
    python -m plots.make_all --only e6 tables

Needs: results/bench/<dataset>/ for the datasets to show (python scripts/run_pipeline.py ...), and for
the transfer / share-rule / E10 parts results/reports/transfer.csv, planner_rules.csv, index_params.csv
(python -m planner.transfer --save results/reports/transfer.csv; python -m experiments.planner_rules;
python -m experiments.index_params report).
"""

import argparse
import time

from plots import (
    fig_architecture,
    fig_e1_winners,
    fig_e2_recall_qps,
    fig_e3_correlation,
    fig_e4_real,
    fig_e5_estimator,
    fig_e6_planners,
    fig_e10_params,
    fig_implementation,
    tables,
)
from plots.style import FIG_DIR, TABLE_DIR

PARTS = {
    "architecture": fig_architecture.main, "implementation": fig_implementation.main,
    "e1": fig_e1_winners.main, "e2": fig_e2_recall_qps.main, "e3": fig_e3_correlation.main,
    "e4": fig_e4_real.main, "e5": fig_e5_estimator.main, "e6": fig_e6_planners.main,
    "e10": fig_e10_params.main, "tables": tables.main,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(PARTS), help="default: everything")
    names = ap.parse_args().only or list(PARTS)
    for name in names:
        t = time.perf_counter()
        PARTS[name]()
        print(f"{name:<15} done in {time.perf_counter() - t:5.1f} s")
    print(f"figures: {FIG_DIR}\ntables:  {TABLE_DIR}")


if __name__ == "__main__":
    main()
