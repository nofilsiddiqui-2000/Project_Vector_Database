"""Convert raw downloads into the common format, with generated + real workloads and ground truth.

Usage (from the repo root):
    python scripts/prepare_datasets.py sift1m deep1m glove100 yfcc1m yt8m1m
    python scripts/prepare_datasets.py all
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import dataset as dsmod  # noqa: E402
from data.sources import BUILDERS  # noqa: E402
from data.workloads import (  # noqa: E402
    add_generated_attributes,
    build_generated_workloads,
    build_workload,
)


def prepare(name):
    t0 = time.perf_counter()
    print(f"[{name}] reading raw files", flush=True)
    ds, real = BUILDERS[name]()
    print(f"[{name}] {ds.n} base vectors, dim {ds.base.shape[1]}, {len(ds.queries)} queries; "
          f"adding generated attributes", flush=True)
    centroids = add_generated_attributes(ds)
    dsmod.save(ds, region_centroids=centroids)
    print(f"[{name}] workloads + exact ground truth", flush=True)
    build_generated_workloads(ds, centroids)
    for wname, filters, query_ids, description, meta in real:
        build_workload(ds, wname, filters, query_ids, description, meta)
    dsmod.write_manifest(name)
    print(f"[{name}] done in {time.perf_counter() - t0:.0f}s -> {ds.dir}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    for name in BUILDERS if names == ["all"] else names:
        prepare(name)
