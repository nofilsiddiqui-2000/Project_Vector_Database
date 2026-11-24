"""Write progress_report.txt: what exists in the project, whether the tests pass, and which
benchmarks have finished. Attach the file when you want someone to pick up where you stopped.

Run from the repo root:
    python scripts/progress_report.py
"""

import datetime
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "progress_report.txt"
CODE_DIRS = ["baselines", "bench", "data", "experiments", "index", "planner", "scripts", "tests"]


def run(cmd, timeout=1800):
    try:
        r = subprocess.run(cmd, check=False, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip() or "(no output)"
    except Exception as e:  # noqa: BLE001 -- report the problem instead of stopping
        return f"(could not run: {e})"


def line_count(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def modified(path):
    return datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def code_files():
    rows = []
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")) if (ROOT / d).exists() else []:
            if "__pycache__" not in p.parts:
                rows.append(f"{p.relative_to(ROOT).as_posix():45s} {line_count(p):5d} lines   {modified(p)}")
    return "\n".join(rows) or "(none)"


def prepared_datasets():
    base = ROOT / "datasets" / "prepared"
    rows = []
    for d in sorted(base.glob("*")) if base.exists() else []:
        n_work = len(list((d / "workloads").glob("*.json"))) if (d / "workloads").exists() else 0
        rows.append(f"{d.name:12s} {n_work} workloads   {modified(d)}")
    return "\n".join(rows) or "(no prepared datasets)"


def bench_files():
    rows = []
    for p in sorted((ROOT / "results" / "bench").glob("*/*.csv")):
        rows.append(f"{p.parent.name}/{p.name:28s} {line_count(p) - 1:7d} rows   {modified(p)}")
    return "\n".join(rows) or "(no benchmark tables yet)"


def main():
    sections = []

    def add(title, body):
        sections.append(f"===== {title} =====\n{body}\n")

    add("when / python", f"{datetime.datetime.now():%Y-%m-%d %H:%M}   {sys.version.split()[0]}")
    add("git status (short)", run(["git", "status", "--short"]))
    add("git log (last 15)", run(["git", "log", "--oneline", "-15"]))
    add("code files", code_files())
    add("prepared datasets", prepared_datasets())
    add("benchmark tables", bench_files())
    print("Running the tests ...", flush=True)
    add("pytest", run([sys.executable, "-m", "pytest", "-q", "--tb=short"]))
    for d in sorted((ROOT / "results" / "bench").glob("*")):
        if d.is_dir():
            print(f"Summarizing {d.name} ...", flush=True)
            add(f"bench.summarize ({d.name})", run([sys.executable, "-m", "bench.summarize", "--dataset", d.name]))

    OUT.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
