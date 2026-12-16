"""Shared look of every figure: one colour per method and per planner, used in every plot.

Colours come from a colour-blind-checked categorical palette (8 fixed hues, used in order). A method keeps
its colour in every figure, and the "always pre-filter" planner uses the pre-filter method's colour.
Reference rows (best per workload, oracle) are grey: they are not real planners.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"

DATASETS = ["sift1m", "deep1m", "glove100", "yfcc1m", "yt8m1m"]
DATASET_LABEL = {"sift1m": "SIFT", "deep1m": "Deep", "glove100": "GloVe", "yfcc1m": "YFCC",
                 "yt8m1m": "YouTube-8M"}
MODES = ["near", "random", "far"]
SELECTIVITIES = [0.5, 0.1, 0.01, 0.001, 0.0001]
TARGET = 0.9

# Search methods (bench/runner.py names)
METHODS = ["prefilter", "post", "infilter", "ivf_plain", "ivf"]
METHOD_LABEL = {"prefilter": "pre-filter", "post": "HNSW post-filter", "infilter": "HNSW in-filter",
                "ivf_plain": "IVF (plain)", "ivf": "filter-aware IVF (ours)"}
METHOD_COLOR = {"prefilter": "#2a78d6", "post": "#eb6834", "infilter": "#1baf7a",
                "ivf_plain": "#eda100", "ivf": "#e87ba4"}
METHOD_MARKER = {"prefilter": "s", "post": "v", "infilter": "^", "ivf_plain": "D", "ivf": "o"}

# Planners (planner/evaluate.py names)
PLANNERS = ["always pre-filter", "global-only planner", "local-aware planner",
            "reference: best per workload", "reference: per-query oracle"]
PLANNER_LABEL = {"always pre-filter": "always pre-filter", "global-only planner": "global-only planner",
                 "local-aware planner": "local-aware planner (ours)",
                 "reference: best per workload": "best per workload (ref.)",
                 "reference: per-query oracle": "per-query oracle (ref.)"}
PLANNER_COLOR = {"always pre-filter": METHOD_COLOR["prefilter"], "global-only planner": "#008300",
                 "local-aware planner": "#6250d6", "reference: best per workload": "#b5b3ab",
                 "reference: per-query oracle": "#6f6e69"}

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "legend.frameon": False, "font.family": ["Calibri", "DejaVu Sans"],
    "pdf.fonttype": 42,  # real fonts in the PDF (the ACM template asks for embedded TrueType/Type 1 fonts)
})


def save(fig, name):
    """Write results/figures/<name>.png (slides) and .pdf (report); return the PNG path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    return FIG_DIR / f"{name}.png"


def save_table(df, name, title, float_format=None):
    """Write results/tables/<name>.csv and a readable <name>.txt with a title line; return the text."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    text = f"{title}\n\n{df.to_string(index=False, float_format=float_format)}\n"
    (TABLE_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return text


def sel_label(s):
    return f"{s * 100:.3g}%"
