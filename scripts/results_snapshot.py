"""Pack or unpack the saved results, so a teammate can redo every figure and table without re-running
the benchmarks (about 10 hours on our laptop).

results/ is not in git (it is large and changes on every run). This script packs the parts that the
figures, tables and planner evaluation read into one compressed file, results_snapshot.zip (~25 MB),
which IS in git:

  results/bench/<dataset>/*.csv, build.json, env.json   every recorded search (recall, time, distances)
  results/reports/                                        summaries, planner results, transfer, E10, share rule
  results/planner_<dataset>.json                          the learned planner tables
  results/figures/, results/tables/                       the report figures and tables

Run from the repo root:
    python scripts/results_snapshot.py unpack     # results_snapshot.zip -> results/  (keeps newer files you have)
    python scripts/results_snapshot.py pack       # results/ -> results_snapshot.zip  (after new runs)
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "results_snapshot.zip"
PATTERNS = ["results/bench/*/*.csv", "results/bench/*/*.json", "results/reports/*", "results/planner_*.json",
            "results/figures/*", "results/tables/*"]


def pack():
    files = sorted({p for pattern in PATTERNS for p in ROOT.glob(pattern) if p.is_file()})
    if not files:
        raise SystemExit("nothing to pack: results/ is empty")
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"packed {len(files)} files into {ZIP.name} ({ZIP.stat().st_size / 1e6:.1f} MB)")


def unpack(overwrite):
    if not ZIP.exists():
        raise SystemExit(f"missing {ZIP.name}; run 'git pull' or produce results with scripts/run_pipeline.py")
    written = kept = 0
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts or name.parts[0] != "results":
                raise SystemExit(f"unexpected path in the snapshot: {info.filename}")
            dest = ROOT / name
            if dest.exists() and not overwrite:
                kept += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))
            written += 1
    print(f"unpacked {written} files into results/" + (f" ({kept} existing files kept; --overwrite replaces them)"
                                                       if kept else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pack", "unpack"])
    ap.add_argument("--overwrite", action="store_true", help="unpack: replace files that already exist")
    a = ap.parse_args()
    pack() if a.action == "pack" else unpack(a.overwrite)


if __name__ == "__main__":
    main()
