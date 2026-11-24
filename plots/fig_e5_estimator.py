"""E5: how good is the local-selectivity estimate from the cluster summaries?

Per query: estimated vs exact share of matches among the vectors of the query's 10 nearest clusters.
Grey = generated workloads, red = real-label workloads. Points on the diagonal are exact.
Only queries where the planner actually uses the local estimate (global selectivity >= ~0.3%).
In each panel: the share of those queries the estimate puts in the SAME far/random/near class as the
exact value (that is all the planner needs), for generated and for real filters.

    python -m plots.fig_e5_estimator
"""

import matplotlib.pyplot as plt
import numpy as np

from planner.planner import SKIP_LEVELS, ratio_class, selectivity_level
from plots import data
from plots.style import DATASET_LABEL, INK_2, MUTED, save

FLOOR = 1e-5  # a share of 0 is drawn at this value (log axes)
KIND_STYLE = {"generated": {"color": "#6f6e69", "label": "generated filters"},
              "real": {"color": "#e34948", "label": "real-label filters"}}


def per_query(ds):
    q = data.bench(ds).drop_duplicates(["workload", "pos"])
    used = np.array([selectivity_level(g) >= SKIP_LEVELS for g in q.est_fast_global])
    q = q[used]
    same = [ratio_class(e, g) == ratio_class(t, g) for e, t, g in zip(q.est_fast_local, q.true_local, q.est_fast_global)]
    return q.assign(same_class=same)


def main():
    names = data.available()
    fig, axes = plt.subplots(1, len(names), figsize=(2.0 * len(names), 2.6), sharex=True, sharey=True)
    for ax, ds in zip(axes, names):
        q = per_query(ds)
        lines = []
        for kind in ("generated", "real"):
            k = q[q.kind == kind]
            if not len(k):
                continue
            ax.scatter(k.true_local.clip(lower=FLOOR), k.est_fast_local.clip(lower=FLOOR), s=5, alpha=0.35,
                       lw=0, **KIND_STYLE[kind])
            lines.append(f"{kind}: {k.same_class.mean():.0%} same class")
        ax.plot([FLOOR, 1], [FLOOR, 1], color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(DATASET_LABEL[ds])
        ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=6.8, color=INK_2)
        ax.set_xlabel("exact local share")
    axes[0].set_ylabel("estimated local share")
    handles = [plt.Line2D([], [], marker="o", ls="none", color=s["color"], label=s["label"]) for s in KIND_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Local selectivity (10 nearest clusters): estimate from the summaries vs exact", y=1.02)
    fig.tight_layout()
    return [save(fig, "e5_estimator")]


if __name__ == "__main__":
    print(*main(), sep="\n")
