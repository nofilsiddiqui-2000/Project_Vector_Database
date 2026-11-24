"""E10: our index's own parameters (results/reports/index_params.csv, written by experiments.index_params).

Panels 1-2: mean ms per query vs nlist (number of clusters) for the global-only planner, our local-aware
planner and the best-per-workload reference (estimate nprobe = 10). Panels 3-4: what more clusters cost
(build time, summary size). The estimate's nprobe (5 / 10 / 20) changes almost nothing; it is in the
E10 table, not here.

    python -m plots.fig_e10_params
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plots import data
from plots.style import DATASET_LABEL, INK_2, PLANNER_COLOR, PLANNER_LABEL, save

SERIES = [("global_ms", "global-only planner"), ("local_ms", "local-aware planner"),
          ("wl_best_ms", "reference: best per workload")]
DATASET_STYLE = {"sift1m": {"ls": "-", "marker": "o"}, "glove100": {"ls": "--", "marker": "s"}}
NLISTS = [256, 1000, 4096]


def nlist_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(NLISTS, [str(n) for n in NLISTS])
    ax.minorticks_off()
    ax.set_xlabel("nlist (clusters)")


def main():
    t = data.report_csv("index_params.csv")
    t = t[t.nprobe == 10]
    names = list(dict.fromkeys(t.dataset))
    fig, axes = plt.subplots(1, len(names) + 2, figsize=(8.2, 2.5))
    for ax, ds in zip(axes, names):
        d = t[t.dataset == ds].sort_values("nlist")
        for col, planner in SERIES:
            ax.plot(d.nlist, d[col], color=PLANNER_COLOR[planner], marker="o", lw=1.8)
        nlist_axis(ax)
        ax.set_ylim(0, None)
        ax.set_title(f"{DATASET_LABEL[ds]}: ms per query")
        rec = ", ".join(f"{r:.3f}" for r in d.local_recall)
        ax.text(0.03, 0.04, f"ours, recall: {rec}", transform=ax.transAxes, fontsize=6.3, color=INK_2)
    for ax, col, title in ((axes[-2], "build_s", "IVF build time (s)"), (axes[-1], "summaries_mb", "summaries (MB)")):
        for ds in names:
            d = t[t.dataset == ds].sort_values("nlist")
            ax.plot(d.nlist, d[col], color="#6f6e69", **DATASET_STYLE.get(ds, {}))
        nlist_axis(ax)
        ax.set_ylim(0, None)
        ax.set_title(title)
    handles = [Line2D([], [], color=PLANNER_COLOR[p], marker="o", label=PLANNER_LABEL[p]) for _, p in SERIES]
    handles += [Line2D([], [], color="#6f6e69", label=DATASET_LABEL[ds], **DATASET_STYLE.get(ds, {})) for ds in names]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("E10: number of clusters (estimate over the 10 nearest clusters; test queries, target 0.9)", y=1.03)
    fig.tight_layout()
    return [save(fig, "e10_nlist")]


if __name__ == "__main__":
    print(*main(), sep="\n")
