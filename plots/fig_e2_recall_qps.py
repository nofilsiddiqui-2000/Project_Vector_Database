"""E2: recall vs speed for every method, sweeping its parameter (k', efSearch, nprobe, budget).

One figure per dataset: rows = selectivity (50%, 10%, 1%), columns = near / random / far.
Up and to the right is better; the dashed line is the recall target 0.9. Pre-filter is one point
(exact search, recall 1).

    python -m plots.fig_e2_recall_qps [--datasets sift1m ...]
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plots import data
from plots.style import (
    DATASET_LABEL,
    METHOD_COLOR,
    METHOD_LABEL,
    METHOD_MARKER,
    METHODS,
    MODES,
    MUTED,
    TARGET,
    save,
    sel_label,
)

ROWS = [0.5, 0.1, 0.01]  # below 1% pre-filter wins almost everywhere; the curves add little
COLUMN_TITLE = {"near": "matches near the query", "random": "matches spread randomly",
                "far": "matches far from the query"}


def figure(ds):
    c = data.configs(ds)
    fig, axes = plt.subplots(len(ROWS), len(MODES), figsize=(7.0, 6.2), sharex=True, sharey="row")
    for i, s in enumerate(ROWS):
        for j, m in enumerate(MODES):
            ax = axes[i, j]
            sub = c[(c.target_selectivity == s) & (c["mode"] == m)]
            for method in METHODS:
                r = sub[sub.method == method].sort_values("param")
                ax.plot(r.recall, r.qps, color=METHOD_COLOR[method], marker=METHOD_MARKER[method],
                        lw=1.4 if method != "ivf" else 2.0, ms=4 if method != "prefilter" else 6, zorder=3)
            ax.axvline(TARGET, color=MUTED, ls="--", lw=0.9, zorder=2)
            ax.set_yscale("log")
            ax.set_xlim(-0.02, 1.02)
            if i == 0:
                ax.set_title(COLUMN_TITLE[m])
            if j == 0:
                ax.set_ylabel(f"{sel_label(s)} match\nqueries per second")
            if i == len(ROWS) - 1:
                ax.set_xlabel("recall@10")
    handles = [Line2D([], [], color=METHOD_COLOR[m], marker=METHOD_MARKER[m], label=METHOD_LABEL[m]) for m in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"{DATASET_LABEL[ds]}: recall vs speed, one point per parameter value (1 thread)", y=1.0)
    fig.tight_layout()
    return save(fig, f"e2_recall_qps_{ds}")


def main(datasets=None):
    return [figure(ds) for ds in (datasets or data.available())]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    print(*main(ap.parse_args().datasets), sep="\n")
