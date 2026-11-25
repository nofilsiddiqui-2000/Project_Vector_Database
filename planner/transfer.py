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
from planner.planner import calibrate_configs

ROWS = ["always pre-filter", "global-only planner", "local-aware planner", "local-aware, reuse distances",
        "reference: per-query oracle"]


CALIBRATION_WORKLOAD = "gen_random_0.5"  # the least selective workload: closest to unfiltered search
CALIBRATION_QUERIES = 20


def calibration_rows(df):
    """A few TRAINING queries of a dataset (never its test queries), used only to rule out configurations
    that do much worse there than on the datasets the table was learned on (planner.calibrate_configs)."""
    t = df[(df.split == "train") & (df.workload == CALIBRATION_WORKLOAD)]
    return t[t.pos.isin(sorted(t.pos.unique())[:CALIBRATION_QUERIES])]


def transfer_table(frames, target, min_share=None):
    """frames: {dataset: benchmark table}. Returns one row per (held-out dataset, planner, training data).
    "other datasets + calibration" = trained on the other datasets, after ruling out the configurations that
    do much worse on 20 calibration queries of the held-out dataset than on the other datasets."""
    out = []
    for held_out, test_df in frames.items():
        others = pd.concat([f for d, f in frames.items() if d != held_out], ignore_index=True)
        cal = calibration_rows(test_df)
        configs = (calibrate_configs(cal, [calibration_rows(f) for d, f in frames.items() if d != held_out])
                   if len(cal) else None)  # no calibration workload recorded: nothing to rule out
        runs = (("own dataset", test_df, True, None), ("other datasets", others, False, None),
                ("other datasets + calibration", others, False, configs))
        for trained_on, train_df, same, allowed in runs:
            summary, _, _, _ = replay(test_df, train_df, target, same_dataset=same, min_share=min_share,
                                      configs=allowed)
            for _, r in summary[summary.planner.isin(ROWS)].iterrows():
                if trained_on != "own dataset" and r.planner in ("always pre-filter", "reference: per-query oracle"):
                    continue  # do not depend on the training data; shown once
                out.append({"held_out": held_out, "planner": r.planner, "trained_on": trained_on,
                            "configs": "all" if allowed is None else len(allowed),
                            "mean_recall": r.mean_recall, "share_ge_target": r.share_ge_target, "mean_ms": r.mean_ms})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", help="default: every dataset with results in results/bench/")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--min-share", type=float, help="per-query criterion (see Planner.fit); default: mean recall")
    ap.add_argument("--save", help="CSV path for the table")
    a = ap.parse_args()
    names = a.datasets or sorted(p.name for p in (ROOT / "results" / "bench").iterdir()
                                 if p.is_dir() and any(p.glob("*.csv")))
    if len(names) < 2:
        raise SystemExit("need benchmark results for at least two datasets")
    table = transfer_table({d: load(d) for d in names}, a.target, a.min_share)
    pd.set_option("display.width", 220)
    print(f"Leave-one-dataset-out (target recall {a.target}; test queries of the held-out dataset)\n")
    print(table.round({"mean_recall": 3, "share_ge_target": 3, "mean_ms": 3}).to_string(index=False))
    if a.save:
        (ROOT / a.save).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(ROOT / a.save, index=False)


if __name__ == "__main__":
    main()
