"""E6: planners compared on every dataset (test queries, target recall 0.9), and leave-one-dataset-out.

Figure e6_planners: always pre-filter, global-only planner, our local-aware planner, and the two
references (best configuration per workload, per-query oracle). Planner times include their estimator.
Figure e6_transfer: the global-only and local-aware planners learned on the dataset itself, on the
other four datasets, and on the other four after calibration (results/reports/transfer.csv).

    python -m plots.fig_e6_planners
"""

import matplotlib.pyplot as plt

from plots import data, planner_bars
from plots.style import DATASET_LABEL, INK_2, PLANNERS, save

TRAINED_ON = ["own dataset", "other datasets", "other datasets + calibration"]
TRAINED_TITLE = {"own dataset": "learned on the\ndataset itself",
                 "other datasets": "learned on the\nother 4 datasets",
                 "other datasets + calibration": "other 4 datasets\n+ calibration (20 queries)"}


def planners_figure():
    names = data.available()
    summaries = {ds: data.planners_own(ds)[0].set_index("planner") for ds in names}

    def value(ds, p):
        s = summaries[ds]
        return (s.loc[p, "mean_ms"], s.loc[p, "mean_recall"]) if p in s.index else None

    fig, (ax_ms, ax_rec) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, height_ratios=[2.2, 1])
    planner_bars.draw(ax_ms, ax_rec, names, PLANNERS, value,
                      label_planners=("always pre-filter", "global-only planner", "local-aware planner"))
    ax_rec.set_xticks(range(len(names)), [DATASET_LABEL[d] for d in names])
    ax_rec.set_ylim(0.88, 1.01)
    for i, ds in enumerate(names):  # speed-up of ours over global-only, above each group
        s = summaries[ds]
        ratio = s.loc["global-only planner", "mean_ms"] / s.loc["local-aware planner", "mean_ms"]
        ax_ms.text(i, ax_ms.get_ylim()[1], f"{ratio:.2f}x faster\nthan global-only", ha="center", va="top",
                   fontsize=7, color=INK_2)
    planner_bars.legend(fig, PLANNERS, y=-0.08, ncol=3)
    fig.suptitle("Planners on the test queries of every workload of each dataset (15 generated + the real-label "
                 "ones), target recall 0.9", y=1.0, fontsize=9)
    fig.tight_layout()
    return save(fig, "e6_planners")


def transfer_figure():
    t = data.report_csv("transfer.csv")
    names = [d for d in data.available() if d in set(t.held_out)]
    planners = ["global-only planner", "local-aware planner"]
    fig, axes = plt.subplots(2, len(TRAINED_ON), figsize=(7.4, 3.9), sharex=True, sharey="row",
                             height_ratios=[2.2, 1])
    for j, trained in enumerate(TRAINED_ON):
        sub = t[t.trained_on == trained].set_index(["held_out", "planner"])

        def value(ds, p, sub=sub):
            return (sub.loc[(ds, p), "mean_ms"], sub.loc[(ds, p), "mean_recall"]) if (ds, p) in sub.index else None

        planner_bars.draw(axes[0, j], axes[1, j], names, planners, value, label_planners=planners)
        axes[1, j].set_xticks(range(len(names)), [DATASET_LABEL[d] for d in names], rotation=30, ha="right")
        axes[1, j].set_ylim(0.88, 1.01)
        axes[0, j].set_title(TRAINED_TITLE[trained], fontsize=8.5)
        if j:
            axes[0, j].set_ylabel("")
            axes[1, j].set_ylabel("")
    planner_bars.legend(fig, planners, y=-0.06)
    fig.text(0.5, -0.1, "tested on the held-out dataset's test queries; times include the estimator",
             ha="center", fontsize=7.5, color=INK_2)
    fig.suptitle("Leave-one-dataset-out: does the lookup table transfer?", y=1.0)
    fig.tight_layout()
    return save(fig, "e6_transfer")


def main():
    return [planners_figure(), transfer_figure()]


if __name__ == "__main__":
    print(*main(), sep="\n")
