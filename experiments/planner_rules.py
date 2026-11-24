"""How should the planner decide that a configuration is "good enough" for a cell?

  mean          its MEAN recall over the cell's training queries reaches the target (cheapest; but a
                configuration with mean 0.92 typically leaves ~15% of queries below 0.9)
  share>=0.9    at least 90% of the cell's training queries reach the target on their own
  share>=0.95   at least 95% do

Every rule is applied to both planners (global-only and local-aware) and replayed on each dataset's test
queries (no searches are re-run). The per-query oracle is shown as the lower bound on time.

    python -m experiments.planner_rules                       # every dataset in results/bench/
    python -m experiments.planner_rules --datasets sift1m deep1m
Saves results/reports/planner_rules.csv
"""

import argparse

import pandas as pd

from planner.evaluate import ROOT, load, replay

RULES = [None, 0.9, 0.95]


def rules_table(df, target):
    rows = []
    for min_share in RULES:
        s = replay(df, df, target, min_share=min_share)[0].set_index("planner")
        for name, short in (("global-only planner", "global-only"), ("local-aware planner", "local-aware")):
            rows.append({"rule": "mean" if min_share is None else f"share>={min_share}", "planner": short,
                         "mean_recall": s.loc[name, "mean_recall"],
                         "share_ge_target": s.loc[name, "share_ge_target"], "mean_ms": s.loc[name, "mean_ms"]})
    o = s.loc["reference: per-query oracle"]
    rows.append({"rule": "-", "planner": "per-query oracle", "mean_recall": o.mean_recall,
                 "share_ge_target": o.share_ge_target, "mean_ms": o.mean_ms})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", help="default: every dataset with results in results/bench/")
    ap.add_argument("--target", type=float, default=0.9)
    a = ap.parse_args()
    names = a.datasets or sorted(p.name for p in (ROOT / "results" / "bench").iterdir()
                                 if p.is_dir() and any(p.glob("*.csv")))
    table = pd.concat([rules_table(load(d), a.target).assign(dataset=d) for d in names], ignore_index=True)
    table = table[["dataset", "rule", "planner", "mean_recall", "share_ge_target", "mean_ms"]]
    pd.set_option("display.width", 220)
    print(f"Planner rules (target recall {a.target}; test queries; time includes the estimator)\n")
    print(table.round(3).to_string(index=False))
    out = ROOT / "results" / "reports" / "planner_rules.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nSaved {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
