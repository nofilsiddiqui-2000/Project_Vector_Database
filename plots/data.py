"""Read the saved results once and share them between the figure and table scripts.

Nothing here re-runs a search: everything comes from results/ (bench CSVs, build.json, the E10 and
transfer CSVs). Planner numbers come from the same replay as planner/evaluate.py.

Which queries:
  - method curves / winners / distance counts (E1, E2, E3, E8): all 400 queries of a workload
    (nothing is learned from them, so there is nothing to hold out)
  - planner results (E4, E6): TEST queries only (odd query ids); planners learn on the even ids
"""

from functools import cache

import pandas as pd

from bench.summarize import best_per_workload, per_config
from planner.evaluate import load, replay
from plots.style import DATASETS, ROOT, TARGET


@cache
def bench(dataset):
    return load(dataset)


@cache
def configs(dataset):
    """One row per workload / method / parameter (mean recall, QPS, latency, distance computations)."""
    return per_config(bench(dataset))


def best_per_method(dataset):
    """Per workload and method: the fastest parameter whose mean recall reaches the target."""
    c = configs(dataset)
    ok = c[c.recall >= TARGET]
    return ok.loc[ok.groupby(["workload", "method"]).qps.idxmax()]


def winners(dataset):
    """Per workload: the fastest configuration of any method reaching the target."""
    return best_per_workload(configs(dataset))


@cache
def planners_own(dataset):
    """Planners trained and tested on the dataset (all workloads): (summary, per-workload rows)."""
    df = bench(dataset)
    summary, per_wl, _, _ = replay(df, df, TARGET)
    return summary, per_wl


@cache
def planners_real(dataset):
    """Planners trained on GENERATED workloads only, tested on the real-label workloads (None if none)."""
    df = bench(dataset)
    real = df[df.kind == "real"]
    if not len(real):
        return None
    summary, per_wl, _, _ = replay(real, df[df.kind != "real"], TARGET, same_dataset=False)
    return summary, per_wl


def available():
    return [d for d in DATASETS if any((ROOT / "results" / "bench" / d).glob("*.csv"))]


def report_csv(name):
    path = ROOT / "results" / "reports" / name
    if not path.exists():
        raise SystemExit(f"missing {path}; run the experiment that writes it first")
    return pd.read_csv(path)
