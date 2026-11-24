"""Implementation figure (report section 4): the packages, their main classes / functions, and which
FAISS calls they use. Arrows = "calls / reads". Violet = our contribution; blue = external library.

    python -m plots.fig_implementation
"""

from matplotlib.patches import Patch

from plots.diagram import (
    FILL,
    LIB,
    LIB_EDGE,
    OURS,
    OURS_EDGE,
    arrow,
    bottom,
    box,
    canvas,
    right,
    top,
)
from plots.style import AXIS, INK_2, save

W, H = 100, 60
T, B = 7, 5.6
C1, C2, C3, CW = 1, 35, 69, 30  # column x positions and width


def b(ax, *args, **kw):
    return box(ax, *args, title_size=T, body_size=B, align="left", **kw)


def main():
    fig, ax = canvas(W, H, (7.2, 4.3))

    pipe = b(ax, C1, 51, CW, 8, "scripts/",
             "run_pipeline.py: data -> bench -> evaluate\n"
             "download_datasets.py, prepare_datasets.py")
    data = b(ax, C1, 29.5, CW, 18, "data/",
             "dataset.py: Dataset, Categorical (CSR postings)\n"
             "sources.py: readers (fvecs/fbin, YFCC tags,\n"
             "   YouTube-8M TFRecords, GloVe)\n"
             "workloads.py: generated filters, exact top-100,\n"
             "   split_of (train = even query id)\n"
             "filters.py: FilterEvaluator (filter -> bitmap)")
    base = b(ax, C1, 10, CW, 15, "baselines/",
             "prefilter.py: PreFilter (gather or scan)\n"
             "strategies.py: build_hnsw,\n"
             "   hnsw_postfilter_search (k'),\n"
             "   hnsw_infilter_search (efSearch),\n"
             "   bitmap_selector")
    bench = b(ax, C2, 41, CW, 18, "bench/",
              "runner.py: run_workload (33 settings x queries\n"
              "   x 3 repeats, 1 thread), run_method,\n"
              "   planner_estimate -> results/bench/*.csv\n"
              "measure.py: timed, memory, environment\n"
              "summarize.py: winners, percentiles, build table")
    index = b(ax, C2, 10, CW, 26, "index/ivf_summary.py",
              "class FilterAwareIVF\n"
              "build: k-means, IVF lists, summaries\n"
              "   (dense or sparse label counts,\n"
              "   64-bin histograms per numeric attribute)\n"
              "estimate_global_fast\n"
              "centroid_scores, local_selectivity_fast\n"
              "search_filtered (budget of expected matches)\n"
              "search_plain (nprobe)", fill=OURS, edge=OURS_EDGE)
    plan = b(ax, C3, 31, CW, 28, "planner/",
             "planner.py: class Planner\n"
             "   fit (fills the lookup table)\n"
             "   lookup, plan(index, query, filter)\n"
             "   calibrate_configs (new dataset)\n"
             "evaluate.py: replay on the test queries\n"
             "transfer.py: leave-one-dataset-out\n"
             "experiments/: planner_rules,\n"
             "   index_params (E10), estimator_test", fill=OURS, edge=OURS_EDGE)
    plots = b(ax, C3, 10, CW, 16, "plots/",
              "make_all: every figure and table\n"
              "from results/ (one command)\n"
              "style.py: one colour per method")
    faiss = box(ax, C1, 0.5, 98, 7, "FAISS 1.15 (C++)  +  NumPy, pandas, matplotlib",
                "Kmeans  |  IndexIVFFlat + search_preassigned (our cluster order)  |  IndexHNSWFlat  |  "
                "IDSelectorBitmap  |  knn", fill=LIB, edge=LIB_EDGE, title_size=T, body_size=B)

    arrow(ax, right(pipe), (C2, pipe[1] + pipe[3] / 2))
    arrow(ax, bottom(pipe, 0.5), top(data, 0.5))
    arrow(ax, (C2, 47), (C1 + CW, 47))
    arrow(ax, (C2, 42), top(base, 0.85))
    arrow(ax, bottom(bench, 0.5), top(index, 0.5))
    arrow(ax, (C2 + CW, 52), (C3, 52), label="CSVs", label_dy=0.3, fontsize=5.5)
    arrow(ax, (C3, 33), (C2 + CW, 33), label="plan()", label_dy=0.3, fontsize=5.5)
    arrow(ax, bottom(plan, 0.5), top(plots, 0.5))
    for src in (base, index):
        arrow(ax, bottom(src, 0.5), (src[0] + src[2] / 2, faiss[1] + faiss[3]))

    fig.legend(handles=[Patch(fc=OURS, ec=OURS_EDGE, label="our contribution"),
                        Patch(fc=FILL, ec=AXIS, label="our experiment code"),
                        Patch(fc=LIB, ec=LIB_EDGE, label="external library")],
               loc="lower left", ncol=3, bbox_to_anchor=(0.01, -0.05), fontsize=6.5)
    ax.text(W - 1, -1.2, "arrows: calls / reads", ha="right", va="top", fontsize=6, color=INK_2)
    return [save(fig, "implementation")]


if __name__ == "__main__":
    print(*main(), sep="\n")
