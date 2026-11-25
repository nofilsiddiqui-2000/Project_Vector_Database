"""Run the whole pipeline for one or more datasets on this computer, step by step.

Steps (in order):
  data       download the raw files and prepare datasets/prepared/<name>/   (skipped if already prepared)
  bench      run every search method on the workloads -> results/bench/<name>/*.csv
             (+ build.json: index build times, sizes, memory; env.json: machine and versions)
             (workloads that already have a CSV are skipped, so an interrupted run can be resumed)
  summarize  fastest method per workload             -> printed and saved in results/reports/
  evaluate   train and replay the planners           -> printed and saved in results/reports/,
                                                        planner table in results/planner_<name>.json

Run from the repo root (inside the .venv):
    python scripts/run_pipeline.py sift1m
    python scripts/run_pipeline.py sift1m deep1m glove100 --queries 400
    python scripts/run_pipeline.py deep1m --steps summarize evaluate
    python scripts/run_pipeline.py sift1m --steps bench --methods prefilter ivf
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ["data", "bench", "summarize", "evaluate"]
DATASETS = ["sift1m", "deep1m", "glove100", "yfcc1m", "yt8m1m"]
RAW_NAME = {"deep1m": "deep", "glove100": "glove", "yfcc1m": "yfcc", "yt8m1m": "yt8m"}


def run(cmd, log=None):
    """Run one command from the repo root; show its output and, if asked, save it to a file."""
    print(f"\n$ {' '.join(cmd[1:] if cmd[0] == sys.executable else cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if proc.wait() != 0:
        raise SystemExit(f"step failed (exit code {proc.returncode}): {' '.join(cmd)}")
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(lines), encoding="utf-8")
        print(f"(saved to {log.relative_to(ROOT).as_posix()})")
    print(f"(took {time.perf_counter() - t0:.0f}s)", flush=True)


def step_data(name):
    if (ROOT / "datasets" / "prepared" / name / "manifest.json").exists():
        print(f"[{name}] already prepared, skipping download and preparation")
        return
    if name == "sift1m":
        run([sys.executable, "scripts/download_sift1m.py"])
    else:
        run([sys.executable, "scripts/download_datasets.py", RAW_NAME[name]])
    run([sys.executable, "scripts/prepare_datasets.py", name])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=DATASETS)
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--queries", type=int, default=400, help="queries per workload (half train, half test)")
    ap.add_argument("--workloads", nargs="*", help="bench: only these workloads (default: all, generated and real-label)")
    ap.add_argument("--methods", nargs="*", help="bench: only run (and replace) these methods")
    ap.add_argument("--repeats", type=int, default=3, help="bench: repeat the query list, keep the median time")
    ap.add_argument("--warmup", type=int, default=5, help="bench: untimed queries per configuration first")
    ap.add_argument("--rebuild-hnsw", action="store_true", help="bench: rebuild the cached HNSW index (to time it)")
    ap.add_argument("--mmap", action="store_true", help="bench: keep the vectors on disk to save RAM")
    ap.add_argument("--target", type=float, default=0.9, help="evaluate: recall target")
    a = ap.parse_args()

    reports = ROOT / "results" / "reports"
    for name in a.datasets:
        print(f"\n========== {name}: {' -> '.join(s for s in STEPS if s in a.steps)} ==========", flush=True)
        if "data" in a.steps:
            step_data(name)
        if "bench" in a.steps:
            cmd = [sys.executable, "-m", "bench.runner", "--dataset", name, "--queries", str(a.queries),
                   "--repeats", str(a.repeats), "--warmup", str(a.warmup)]
            if a.rebuild_hnsw:
                cmd.append("--rebuild-hnsw")
            if a.workloads:
                cmd += ["--workloads", *a.workloads]
            if a.methods:
                cmd += ["--methods", *a.methods]
            if a.mmap:
                cmd.append("--mmap")
            run(cmd)
        if "summarize" in a.steps:
            run([sys.executable, "-m", "bench.summarize", "--dataset", name, "--split", "test"],
                log=reports / f"{name}_summary.txt")
        if "evaluate" in a.steps:
            run([sys.executable, "-m", "planner.evaluate", "--dataset", name, "--target", str(a.target),
                 "--save", f"results/planner_{name}.json"],
                log=reports / f"{name}_planner.txt")
    print("\nAll steps finished.")


if __name__ == "__main__":
    main()
