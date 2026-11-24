"""E1 + E3: which method is fastest at recall >= 0.9, for every selectivity x near/random/far cell.

One small grid per dataset. Cell colour = winning method; text = its parameter and QPS.
The point: the winner changes along BOTH axes, so selectivity alone cannot pick the method.

    python -m plots.fig_e1_winners
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from plots import data
from plots.style import (
    DATASET_LABEL,
    INK,
    INK_2,
    METHOD_COLOR,
    METHOD_LABEL,
    METHODS,
    MODES,
    SELECTIVITIES,
    save,
    sel_label,
)

PARAM_NAME = {"prefilter": "", "post": "k' ", "infilter": "ef ", "ivf_plain": "np ", "ivf": "b "}
PARAM_NOTE = ("parameter in the cell: k' = HNSW candidates, ef = efSearch, np = nprobe, "
              "b = budget (expected matches to scan); exact = pre-filter")
DARK_TEXT = {"ivf_plain"}  # yellow fill: dark text reads better


def param_text(method, param):
    if method == "prefilter":
        return "exact"
    p = int(param)
    return PARAM_NAME[method] + (f"{p // 1000}k" if p >= 1000 else str(p))


def main():
    names = data.available()
    fig, axes = plt.subplots(1, len(names), figsize=(2.05 * len(names), 2.9), sharey=True)
    for ax, ds in zip(axes, names):
        w = data.winners(ds)
        w = w[w["mode"].isin(MODES)].set_index(["target_selectivity", "mode"])
        for i, s in enumerate(SELECTIVITIES):
            for j, m in enumerate(MODES):
                if (s, m) not in w.index:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor="white", lw=2))
                    ax.text(j + 0.5, i + 0.5, "none", ha="center", va="center", fontsize=6.5, color=INK)
                    continue
                r = w.loc[(s, m)]
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=METHOD_COLOR[r.method], edgecolor="white", lw=2))
                color = INK if r.method in DARK_TEXT else "white"
                ax.text(j + 0.5, i + 0.38, param_text(r.method, r.param), ha="center", va="center",
                        fontsize=6.3, color=color)
                ax.text(j + 0.5, i + 0.68, f"{r.qps:,.0f}/s", ha="center", va="center", fontsize=6.3, color=color)
        ax.set_xlim(0, 3)
        ax.set_ylim(len(SELECTIVITIES), 0)
        ax.set_xticks([0.5, 1.5, 2.5], MODES)
        ax.set_yticks([i + 0.5 for i in range(len(SELECTIVITIES))], [sel_label(s) for s in SELECTIVITIES])
        ax.tick_params(length=0)
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(DATASET_LABEL[ds])
    axes[0].set_ylabel("share of vectors matching the filter")
    fig.legend(handles=[Patch(color=METHOD_COLOR[m], label=METHOD_LABEL[m]) for m in METHODS],
               loc="lower center", ncol=len(METHODS), bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.1, PARAM_NOTE + "; QPS = queries per second, 1 thread", ha="center", fontsize=7.5, color=INK_2)
    fig.suptitle("Fastest method reaching recall@10 >= 0.9 (where the matches are: near / random / far)",
                 y=1.02, fontsize=10)
    return [save(fig, "e1_winners")]


if __name__ == "__main__":
    print(*main(), sep="\n")
