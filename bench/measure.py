"""Small measuring helpers for the benchmark: repeated timing, memory, machine info.

timed(fn, repeats)    run fn several times, return its result and the MEDIAN time (seconds)
rss() / peak_rss()    current and peak memory of this process (bytes)
env_info()            machine, operating system and library versions, saved with every run
"""

import datetime
import os
import platform
import subprocess
import sys
import time

import numpy as np
import psutil


def timed(fn, repeats=1):
    """Call fn() `repeats` times. Returns (result of the first call, median seconds per call).

    The searches are deterministic, so every call returns the same result; repeating only
    makes the time less noisy. The median ignores a single slow call (e.g. the OS interrupting).
    """
    times, result = [], None
    for i in range(max(1, repeats)):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
        if i == 0:
            result = out
    return result, float(np.median(times))


def rss():
    """Memory this process uses right now (resident set size), in bytes."""
    return int(psutil.Process().memory_info().rss)


def peak_rss():
    """Highest memory use of this process so far, in bytes (Windows: peak working set)."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource  # Linux / macOS (not on Windows)

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak *= 1 if sys.platform == "darwin" else 1024  # macOS reports bytes, Linux kilobytes
        except (ImportError, AttributeError):
            peak = info.rss
    return int(peak)


def _git_commit(root):
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=10, check=False)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=10, check=False)
        return out.stdout.strip() + ("+local changes" if dirty.stdout.strip() else "")
    except OSError:
        return None


def env_info(root=None):
    """What the numbers were measured on. Saved next to the results of every run."""
    import faiss
    import pandas as pd

    vm = psutil.virtual_memory()
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_logical": os.cpu_count(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(vm.total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "faiss": faiss.__version__,
        "git_commit": _git_commit(root) if root else None,
    }
