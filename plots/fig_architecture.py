"""Architecture figure (report section 3): how one filtered query is answered, and what is built offline.

Top band (offline): k-means clustering -> IVF lists + per-cluster filter summaries; HNSW graph for the
graph methods; timed runs on training queries -> the planner's lookup table.
Bottom band (per query): global estimate -> (if not tiny) local estimate over the 10 nearest clusters ->
lookup-table cell -> one search method -> top-10. Violet = our contribution.

    python -m plots.fig_architecture
"""

from matplotlib.patches import Patch

from plots.diagram import (
    FILL,
    OURS,
    OURS_EDGE,
    arrow,
    bottom,
    box,
    canvas,
    left,
    right,
    top,
)
from plots.style import AXIS, INK_2, METHOD_COLOR, METHOD_LABEL, METHODS, save

W, H = 100, 56
T, B = 7, 6  # title / body font sizes


def b(ax, *args, **kw):
    return box(ax, *args, title_size=T, body_size=B, **kw)


def main():
    fig, ax = canvas(W, H, (7.2, 4.05))

    # ---------------- offline band
    ax.text(1, H - 0.5, "Offline (once per dataset)", fontsize=8, weight="bold", color=INK_2, va="top")
    data = b(ax, 1, 37, 13, 12, "Dataset", "vectors +\nattributes\n(labels, tags,\nnumbers)")
    km = b(ax, 18, 42, 12, 7.5, "k-means", "nlist = 1000\nclusters")
    hnsw = b(ax, 18, 32.5, 12, 7, "HNSW graph", "M = 32\n(YT-8M: 64)")
    ivf = b(ax, 35, 44.5, 22, 7.5, "IVF lists", "vectors grouped by\ncluster (FAISS)")
    summ = b(ax, 35, 33, 22, 9.5, "Per-cluster summaries", "label counts +\n64-bin histograms\n(5-35 MB)",
             fill=OURS, edge=OURS_EDGE)
    table = b(ax, 71, 34, 27.5, 15.5, "Lookup table (planner)",
              "5 selectivity levels\nx 3 ratio classes (far/random/near)\n-> cheapest (method, parameter)\n"
              "with mean recall >= 0.9\non the training queries", fill=OURS, edge=OURS_EDGE)
    arrow(ax, right(data), left(km))
    arrow(ax, (data[0] + data[2], data[1] + 2), left(hnsw))
    arrow(ax, right(km), left(ivf))
    arrow(ax, right(km), left(summ))
    arrow(ax, right(ivf), (table[0], table[1] + 11), ls="--")
    arrow(ax, right(summ), (table[0], table[1] + 4), ls="--")
    ax.text(64, 42.2, "timed runs\nof all 33\nsettings", ha="center", va="center", fontsize=5.8, color=INK_2)

    ax.plot([1, W - 1], [30, 30], color=AXIS, lw=0.8, ls=":")

    # ---------------- per-query band
    ax.text(1, 29, "Per query (one thread)", fontsize=8, weight="bold", color=INK_2, va="top")
    q = b(ax, 1, 13, 11, 9, "Query", "vector q\n+ filter f")
    g = b(ax, 15, 13, 17, 9, "1 Global estimate", "share of all vectors\nmatching f\n(~ 0.005 ms)",
          fill=OURS, edge=OURS_EDGE)
    loc = b(ax, 40, 13, 19, 9, "2 Local estimate", "share of matches in the\n10 nearest clusters\n(0.04-0.16 ms)",
            fill=OURS, edge=OURS_EDGE)
    look = b(ax, 63.5, 13, 14, 9, "3 Table cell", "selectivity level\nx ratio class", fill=OURS, edge=OURS_EDGE)
    arrow(ax, right(q), left(g))
    arrow(ax, right(g), left(loc), label=">= 0.3%", label_dy=0.5, fontsize=5.8)
    arrow(ax, right(loc), left(look))
    arrow(ax, bottom(summ, 0.5), top(loc, 0.5), ls="--", color=OURS_EDGE)
    arrow(ax, (table[0] + 4, table[1]), top(look, 0.5), ls="--", color=OURS_EDGE)
    ax.text(61, 25.5, "ratio = local / global", fontsize=5.8, color=INK_2, ha="center")

    # methods column, pre-filter at the bottom so the "< 0.3%" shortcut lands on it
    y = 6
    boxes = {}
    for m in METHODS:
        boxes[m] = box(ax, 81, y, 17.5, 3.0, METHOD_LABEL[m].replace(" (ours)", ""), fill="white",
                       edge=METHOD_COLOR[m], title_size=6.2, lw=1.6)
        y += 3.9
    arrow(ax, right(look), (81, look[1] + look[3] / 2))
    corner = (g[0] + g[2] / 2, boxes["prefilter"][1] + 1.5)
    arrow(ax, bottom(g, 0.5), corner, style="-")
    arrow(ax, corner, left(boxes["prefilter"]), label="< 0.3% of vectors match: pre-filter (exact)",
          label_pos=0.45, label_dy=0.3, fontsize=5.8)
    ax.text(89.75, 3.2, "-> top-10 ids", ha="center", va="center", fontsize=7, weight="bold", color=INK_2)
    ax.text(89.75, 1.4, "(filter-aware IVF reuses the\ncentroid distances of step 2)", ha="center", va="top",
            fontsize=5.3, color=INK_2)

    fig.legend(handles=[Patch(fc=OURS, ec=OURS_EDGE, label="our contribution"),
                        Patch(fc=FILL, ec=AXIS, label="standard component"),
                        Patch(fc="white", ec=INK_2, label="search methods (same colours as in the results)")],
               loc="lower left", ncol=3, bbox_to_anchor=(0.01, -0.03), fontsize=6.5)
    return [save(fig, "architecture")]


if __name__ == "__main__":
    print(*main(), sep="\n")
