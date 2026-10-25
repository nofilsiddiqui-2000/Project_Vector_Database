"""The common on-disk format every dataset is converted to.

datasets/prepared/<name>/
    base.npy, queries.npy         float32 vectors (angular datasets are pre-normalized, so L2 works)
    attr_<a>.npy                  numeric attribute, one value per base vector
    attr_<a>.indptr.npy / .indices.npy   categorical (multi-)label attribute in CSR form
    region_centroids.npy          centroids of the generated "region" labels
    workloads/<w>.json            filters (one per query) + description
    workloads/<w>.gt.npz          exact top-k ids / distances / number of matches per query
    manifest.json                 source, subset, seeds and SHA-256 of every file

Every method is evaluated on exactly these files, so all of them see the same subset,
queries and ground truth (course requirement).
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PREPARED = Path(__file__).resolve().parent.parent / "datasets" / "prepared"


@dataclass
class Categorical:
    """Multi-valued labels in CSR form: labels of vector i are indices[indptr[i]:indptr[i+1]]."""
    indptr: np.ndarray
    indices: np.ndarray
    n_values: int

    @classmethod
    def from_single(cls, labels, n_values):
        labels = np.asarray(labels, dtype=np.int32)
        return cls(np.arange(len(labels) + 1, dtype=np.int64), labels, n_values)

    def postings(self):
        """Inverted index: ids of the vectors that carry each label value (CSR over values)."""
        rows = np.repeat(np.arange(len(self.indptr) - 1, dtype=np.int64), np.diff(self.indptr))
        order = np.argsort(self.indices, kind="stable")
        bounds = np.searchsorted(self.indices[order], np.arange(self.n_values + 1))
        return bounds, rows[order]


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    queries: np.ndarray
    attrs: dict = field(default_factory=dict)  # name -> Categorical or 1-D numeric array
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.base)

    @property
    def dir(self):
        return PREPARED / self.name


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def save(ds, region_centroids=None):
    out = ds.dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "base.npy", np.ascontiguousarray(ds.base, dtype=np.float32))
    np.save(out / "queries.npy", np.ascontiguousarray(ds.queries, dtype=np.float32))
    attr_meta = {}
    for name, a in ds.attrs.items():
        if isinstance(a, Categorical):
            np.save(out / f"attr_{name}.indptr.npy", a.indptr)
            np.save(out / f"attr_{name}.indices.npy", a.indices)
            attr_meta[name] = {"type": "categorical", "n_values": int(a.n_values)}
        else:
            np.save(out / f"attr_{name}.npy", np.asarray(a))
            attr_meta[name] = {"type": "numeric"}
    if region_centroids is not None:
        np.save(out / "region_centroids.npy", region_centroids)
    write_manifest(ds.name, {**ds.meta, "n": ds.n, "dim": int(ds.base.shape[1]),
                             "n_queries": len(ds.queries), "attributes": attr_meta})


def write_manifest(name, meta=None):
    """(Re)writes manifest.json with checksums of everything currently in the dataset folder."""
    out = PREPARED / name
    path = out / "manifest.json"
    if meta is None:
        meta = {k: v for k, v in json.loads(path.read_text()).items() if k != "files"}
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    meta["files"] = {p.relative_to(out).as_posix(): sha256(p) for p in files}
    path.write_text(json.dumps(meta, indent=2))


def load(name, mmap=False):
    d = PREPARED / name
    meta = json.loads((d / "manifest.json").read_text())
    mode = "r" if mmap else None
    attrs = {}
    for a, info in meta["attributes"].items():
        if info["type"] == "categorical":
            attrs[a] = Categorical(np.load(d / f"attr_{a}.indptr.npy"), np.load(d / f"attr_{a}.indices.npy"),
                                   info["n_values"])
        else:
            attrs[a] = np.load(d / f"attr_{a}.npy")
    return Dataset(name, np.load(d / "base.npy", mmap_mode=mode), np.load(d / "queries.npy"), attrs, meta)


def available():
    return sorted(p.name for p in PREPARED.glob("*") if (p / "manifest.json").exists())
