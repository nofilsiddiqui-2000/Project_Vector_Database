"""E4: real-label filters, with planners learned on GENERATED workloads only (an honest test: the real
labels were never seen while the lookup table was filled).

GloVe: word-frequency-rank ranges (5 sizes); YFCC: the official 1-2 tag AND filters; YouTube-8M: the
video's own class, and two classes (AND). Test queries only; times include the estimator.

    python -m plots.fig_e4_real
"""

import matplotlib.pyplot as plt
import pandas as pd

from plots import data, planner_bars
from plots.style import DATASET_LABEL, save, sel_label

PLANNERS = ["always pre-filter", "global-only planner", "local-aware planner", "reference: per-query oracle"]


def workload_label(ds, wl, sel):
    if wl.startswith("real_frequent_"):
        return f"{DATASET_LABEL[ds]}\nrank range\n{sel_label(float(wl.rsplit('_', 1)[1]))}"
    if wl == "real_official":
        return f"{DATASET_LABEL[ds]}\ntags (AND)\n{sel_label(sel)}"
    if wl == "real_own_class":
        return f"YT-8M\nown class\n{sel_label(sel)}"
    if wl == "real_own_two_classes":
        return f"YT-8M\n2 classes\n{sel_label(sel)}"
    return f"{DATASET_LABEL[ds]}\n{wl}"


def rows():
    out = []
    for ds in data.available():
        res = data.planners_real(ds)
        if res is not None:
            out.append(res[1].assign(dataset=ds))
    df = pd.concat(out, ignore_index=True)
    order = df.drop_duplicates(["dataset", "workload"])
    order = order.assign(ds_rank=order.dataset.map({d: i for i, d in enumerate(data.available())}))
    order = order.sort_values(["ds_rank", "sel"], ascending=[True, False])
    return df, list(zip(order.dataset, order.workload, order.sel))


def main():
    df, groups = rows()
    idx = df.set_index(["dataset", "workload", "planner"])

    def value(g, p):
        key = (g[0], g[1], p)
        return (idx.loc[key, "mean_ms"], idx.loc[key, "mean_recall"]) if key in idx.index else None

    fig, (ax_ms, ax_rec) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, height_ratios=[2.2, 1])
    planner_bars.draw(ax_ms, ax_rec, groups, PLANNERS, value,
                      label_planners=("global-only planner", "local-aware planner"))
    ax_rec.set_xticks(range(len(groups)), [workload_label(*g) for g in groups], fontsize=7)
    ax_rec.set_ylim(0.75, 1.02)
    planner_bars.legend(fig, PLANNERS, y=-0.1, ncol=4)
    fig.suptitle("Real-label filters; planners learned on generated filters only (test queries, target 0.9)", y=1.0)
    fig.tight_layout()
    return [save(fig, "e4_real_labels")]


if __name__ == "__main__":
    print(*main(), sep="\n")
