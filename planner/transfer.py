"""Leave-one-dataset-out: does a planner learned on some datasets work on a dataset it never saw?

For every dataset with benchmark results: train the planners on the training queries of all OTHER
datasets, then replay them on the test queries of the held-out dataset. For comparison, the same
planners trained on the held-out dataset's own training queries are shown next to it.

    python -m planner.transfer                                  # every dataset in results/bench/
    python -m planner.transfer --datasets sift1m deep1m glove100 --target 0.9
"""

import argparse

import pandas as pd

from planner.evaluate import ROOT, load, replay

ROWS = ["always pre-filter", "global-only planner", "local-aware planner", "local-aware, reuse distances",
        "reference: per-query oracle"]


def transfer_table(frames, target):
    """frames: {dataset: benchmark table}. Returns one row per (held-out dataset, planner, training data)."""
    out = []
    for held_out, test_df in frames.items():
        others = pd.concat([f for d, f in frames.items() if d != held_out], ignore_index=True)
        for trained_on, train_df, same in (("own dataset", test_df, True), ("other datasets", others, False)):
            summary, _, _, _ = replay(test_df, train_df, target, same_dataset=same)
            for _, r in summary[summary.planner.isin(ROWS)].iterrows():
                if trained_on == "other datasets" and r.planner in ("always pre-filter", "reference: per-query oracle"):
                    continue  # do not depend on the training data; shown once
                out.append({"held_out": held_out, "planner": r.planner, "trained_on": trained_on,
                            "mean_recall": r.mean_recall, "share_ge_target": r.share_ge_target, "mean_ms": r.mean_ms})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", help="default: every dataset with results in results/bench/")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--save", help="CSV path for the table")
    a = ap.parse_args()
    names = a.datasets or sorted(p.name for p in (ROOT / "results" / "bench").iterdir()
                                 if p.is_dir() and any(p.glob("*.csv")))
    if len(names) < 2:
        raise SystemExit("need benchmark results for at least two datasets")
    table = transfer_table({d: load(d) for d in names}, a.target)
    pd.set_option("display.width", 220)
    print(f"Leave-one-dataset-out (target recall {a.target}; test queries of the held-out dataset)\n")
    print(table.round({"mean_recall": 3, "share_ge_target": 3, "mean_ms": 3}).to_string(index=False))
    if a.save:
        table.to_csv(ROOT / a.save, index=False)


if __name__ == "__main__":
    main()
