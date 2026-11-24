"""Shared drawing for the planner figures (E4, E6): time per query on top, recall underneath.

Two panels on one x axis instead of a second y axis: the top shows mean ms per query (log scale), the
bottom shows mean recall@10 of the same bars with the 0.9 target line, so every time has its recall.
"""

import numpy as np
from matplotlib.patches import Patch

from plots.style import INK_2, MUTED, PLANNER_COLOR, PLANNER_LABEL, TARGET


def draw(ax_ms, ax_rec, groups, planners, value, label_planners=()):
    """groups: x labels; value(group, planner) -> (mean_ms, mean_recall) or None.
    label_planners: planners whose bars get their ms written on top."""
    width = 0.8 / len(planners)
    for k, p in enumerate(planners):
        xs = np.arange(len(groups)) - 0.4 + width * (k + 0.5)
        for x, g in zip(xs, groups):
            v = value(g, p)
            if v is None:
                continue
            ms, rec = v
            ax_ms.bar(x, ms, width=width * 0.85, color=PLANNER_COLOR[p])
            if p in label_planners:
                ax_ms.text(x, ms * 1.08, f"{ms:.2f}" if ms < 10 else f"{ms:.0f}", ha="center", va="bottom",
                           fontsize=6.2, color=INK_2, rotation=90)
            ax_rec.plot(x, rec, marker="o", ms=4.5, color=PLANNER_COLOR[p], mec="white", mew=0.6, ls="none")
    ax_ms.set_yscale("log")
    ax_ms.set_ylabel("mean ms per query\n(log scale, lower is better)")
    ax_ms.grid(axis="x", visible=False)
    ax_ms.margins(y=0.25)
    ax_rec.axhline(TARGET, color=MUTED, ls="--", lw=0.9)
    ax_rec.set_ylabel("mean recall@10")
    ax_rec.set_xticks(range(len(groups)), groups)
    ax_rec.grid(axis="x", visible=False)


def legend(fig, planners, y=-0.02, ncol=None):
    fig.legend(handles=[Patch(color=PLANNER_COLOR[p], label=PLANNER_LABEL[p]) for p in planners],
               loc="lower center", ncol=ncol or len(planners), bbox_to_anchor=(0.5, y))
