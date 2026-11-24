"""E3: the same selectivity, different query-filter correlation.

For a 10% filter (top) and a 1% filter (bottom): the best speed each method reaches at recall >= 0.9
when the matches are near the query, spread randomly, or far from it. An x marks a method that never
reaches the target. Same filter size, very different winners: this is why the planner needs a LOCAL
estimate, not only the global selectivity.

    python -m plots.fig_e3_correlation
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from plots import data
from plots.style import (
    DATASET_LABEL,
    INK_2,
    METHOD_COLOR,
    METHOD_LABEL,
    METHODS,
    MODES,
    save,
    sel_label,
)

ROWS = [0.1, 0.01]


def main():
    names = data.available()
    fig, axes = plt.subplots(len(ROWS), len(names), figsize=(2.1 * len(names), 4.6), sharey="row")
    width = 0.8 / len(METHODS)
    for col, ds in enumerate(names):
        best = data.best_per_method(ds).set_index(["target_selectivity", "mode", "method"]).qps
        for row, s in enumerate(ROWS):
            ax = axes[row, col]
            floor = 10
            for k, method in enumerate(METHODS):
                for j, m in enumerate(MODES):
                    x = j - 0.4 + width * (k + 0.5)
                    q = best.get((s, m, method), np.nan)
                    if np.isnan(q):
                        ax.plot(x, floor * 1.6, marker="x", color=METHOD_COLOR[method], ms=4, mew=1.2)
                    else:
                        ax.bar(x, q - floor, bottom=floor, width=width * 0.85, color=METHOD_COLOR[method])
            ax.set_yscale("log")
            ax.set_ylim(floor, None)
            ax.set_xticks(range(len(MODES)), MODES)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(DATASET_LABEL[ds])
            if col == 0:
                ax.set_ylabel(f"{sel_label(s)} match\nbest QPS at recall >= 0.9")
    fig.legend(handles=[Patch(color=METHOD_COLOR[m], label=METHOD_LABEL[m]) for m in METHODS],
               loc="lower center", ncol=len(METHODS), bbox_to_anchor=(0.5, -0.05))
    fig.text(0.5, -0.09, "x = never reaches recall 0.9 with any parameter tried", ha="center", fontsize=8, color=INK_2)
    fig.suptitle("Same filter size, different place of the matches: the best method changes", y=1.0)
    fig.tight_layout()
    return [save(fig, "e3_correlation")]


if __name__ == "__main__":
    print(*main(), sep="\n")
