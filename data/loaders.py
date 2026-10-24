"""Readers for the TEXMEX vector formats (.fvecs / .ivecs) and dataset loaders."""

from pathlib import Path

import numpy as np

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def read_ivecs(path):
    """Each record is an int32 dimension d followed by d int32 values."""
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:].copy()


def read_fvecs(path):
    """Same layout as .ivecs, but the values are float32."""
    return read_ivecs(path).view(np.float32)


def load_sift1m(root=None):
    """Returns (base [1M x 128], queries [10K x 128], unfiltered ground truth [10K x 100])."""
    root = Path(root) if root else DATASETS_DIR / "sift"
    base = read_fvecs(root / "sift_base.fvecs")
    queries = read_fvecs(root / "sift_query.fvecs")
    gt = read_ivecs(root / "sift_groundtruth.ivecs")
    return base, queries, gt
