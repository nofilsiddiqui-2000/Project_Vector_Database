"""Readers for the raw dataset files, and one builder per dataset.

Each builder returns (Dataset, real_workloads), where real_workloads is a list of
(name, filters, query_ids, description, meta) built from the dataset's own labels.
Raw files come from scripts/download_datasets.py and scripts/download_sift1m.py.
"""

import io
import struct
import zipfile
from pathlib import Path

import numpy as np

from data.dataset import Categorical, Dataset
from data.loaders import read_fvecs
from data.workloads import N_QUERIES, SELECTIVITIES

DATASETS = Path(__file__).resolve().parent.parent / "datasets"
RAW = DATASETS / "raw"


# ---------- file formats ----------

def read_bin(path, dtype):
    """BigANN .fbin / .u8bin: uint32 n, uint32 d, then n*d values."""
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        return np.fromfile(f, dtype=dtype, count=n * d).reshape(n, d)


def read_spmat(path, max_rows=None):
    """BigANN sparse metadata matrix: int64 nrow, ncol, nnz; int64 indptr; int32 indices; float32 data."""
    with open(path, "rb") as f:
        nrow, ncol, nnz = np.fromfile(f, dtype=np.int64, count=3)
        indptr = np.fromfile(f, dtype=np.int64, count=nrow + 1)
        indices = np.fromfile(f, dtype=np.int32, count=nnz)
    if max_rows is not None and max_rows < nrow:
        indptr = indptr[:max_rows + 1]
        indices = indices[:indptr[-1]]
    return indptr.copy(), indices.copy(), int(ncol)


def _varint(buf, pos):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Yields (field_number, wire_type, value) for a protobuf message; LEN values are memoryviews."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 2:
            size, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + size], pos + size
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield field, wire, val


def _parse_example(buf):
    """Minimal tf.train.Example decoder -> {feature name: bytes list | float array | int list}."""
    out = {}
    for f, _, features in _fields(buf):
        if f != 1:
            continue
        for _, _, entry in _fields(features):
            key = value = None
            for ef, _, ev in _fields(entry):
                if ef == 1:
                    key = bytes(ev).decode()
                elif ef == 2:
                    value = ev
            for kind, _, lst in _fields(value):
                if kind == 1:    # BytesList
                    out[key] = [bytes(v) for _, _, v in _fields(lst)]
                elif kind == 2:  # FloatList (packed or not)
                    parts = [np.frombuffer(v, dtype="<f4") for _, _, v in _fields(lst)]
                    out[key] = np.concatenate(parts) if parts else np.empty(0, np.float32)
                elif kind == 3:  # Int64List (packed or not)
                    vals = []
                    for _, wire, v in _fields(lst):
                        if wire == 0:
                            vals.append(v)
                        else:
                            p = 0
                            while p < len(v):
                                x, p = _varint(v, p)
                                vals.append(x)
                    out[key] = vals
    return out


def read_tfrecord(path):
    """Yields parsed tf.train.Example records from a TFRecord file (CRCs are not checked)."""
    data = memoryview(Path(path).read_bytes())
    pos = 0
    while pos < len(data):
        (length,) = struct.unpack_from("<Q", data, pos)
        pos += 12
        yield _parse_example(data[pos:pos + length])
        pos += length + 4


# ---------- datasets ----------

def first_queries(n=N_QUERIES):
    return list(range(n))


def build_sift():
    root = DATASETS / "sift"
    ds = Dataset("sift1m", read_fvecs(root / "sift_base.fvecs"), read_fvecs(root / "sift_query.fvecs"),
                 meta={"family": "SIFT", "source": "TEXMEX sift.tar.gz", "metric": "L2"})
    return ds, []


def build_deep():
    root = RAW / "deep"
    ds = Dataset("deep1m", read_bin(root / "base.1M.fbin", np.float32), read_bin(root / "query.public.10K.fbin", np.float32),
                 meta={"family": "Deep", "source": "Yandex Deep1B base.1B.fbin, first 1M vectors", "metric": "L2"})
    return ds, []


def build_glove(n_queries=10_000, seed=0):
    """GloVe Twitter 100d. File order = frequency order, so line number gives a real frequency rank."""
    with zipfile.ZipFile(RAW / "glove" / "glove.twitter.27B.zip") as z:
        with z.open("glove.twitter.27B.100d.txt") as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace").read()
    lines = [line for line in text.split("\n") if line.strip()]  # the file ends with an empty line
    vecs = np.empty((len(lines), 100), dtype=np.float32)
    words = []
    for i, line in enumerate(lines):
        parts = line.rstrip().split(" ")
        vecs[i] = np.asarray(parts[-100:], dtype=np.float32)
        words.append(" ".join(parts[:-100]))
    norms = np.linalg.norm(vecs, axis=1)
    keep = np.flatnonzero(norms > 0)                 # zero vectors have no direction (angular metric)
    vecs = vecs[keep] / norms[keep, None]            # normalized: L2 order = angular order
    rng = np.random.default_rng(seed)
    is_query = np.zeros(len(keep), dtype=bool)
    is_query[rng.choice(len(keep), size=n_queries, replace=False)] = True
    base_rows = np.flatnonzero(~is_query)            # still in frequency order
    ds = Dataset("glove100", vecs[base_rows], vecs[is_query],
                 meta={"family": "GloVe", "source": "glove.twitter.27B.100d (Hugging Face mirror)",
                       "metric": "angular (vectors normalized, L2 used)", "n_zero_vectors_dropped": int(len(lines) - len(keep)),
                       "first_words": [words[keep[i]] for i in base_rows[:10]]})
    ds.attrs["freq_rank"] = np.arange(ds.n, dtype=np.float64)  # 0 = most frequent word

    query_ids = first_queries()
    real = []
    for s in SELECTIVITIES:
        k = max(1, round(ds.n * s))
        flt = [{"attr": "freq_rank", "op": "range", "lo": 0.0, "hi": float(k - 1)}]
        real.append((f"real_frequent_{s:g}", [flt] * len(query_ids), query_ids,
                     f"words among the {s:.2%} most frequent", {"kind": "real", "target_selectivity": s}))
    return ds, real


def build_yfcc(n=1_000_000, min_matches=10):
    root = RAW / "yfcc"
    base = read_bin(root / "base.1M.u8bin", np.uint8)[:n].astype(np.float32)
    queries = read_bin(root / "query.public.100K.u8bin", np.uint8).astype(np.float32)
    indptr, indices, ncol = read_spmat(root / "base.metadata.10M.spmat", max_rows=n)
    q_indptr, q_indices, _ = read_spmat(root / "query.metadata.public.100K.spmat")
    ds = Dataset("yfcc1m", base, queries, {"tags": Categorical(indptr, indices, ncol)},
                 meta={"family": "YFCC", "source": "BigANN NeurIPS'23 filter track, first 1M of base.10M", "metric": "L2"})

    # Official query filters (1 or 2 tags, all must match). Keep queries whose filter still
    # has at least min_matches matches in our 1M subset.
    bounds, posting_ids = ds.attrs["tags"].postings()
    filters, query_ids = [], []
    for qi in range(len(queries)):
        tags = q_indices[q_indptr[qi]:q_indptr[qi + 1]].tolist()
        matched = posting_ids[bounds[tags[0]]:bounds[tags[0] + 1]]
        for t in tags[1:]:
            matched = np.intersect1d(matched, posting_ids[bounds[t]:bounds[t + 1]], assume_unique=True)
        if len(matched) < min_matches:
            continue
        flt = [{"attr": "tags", "op": "all", "values": sorted(tags)}]
        filters.append(flt)
        query_ids.append(qi)
        if len(query_ids) == N_QUERIES:
            break
    real = [("real_official", filters, query_ids,
             f"official BigANN query filters with >= {min_matches} tag matches in the 1M subset",
             {"kind": "real"})]
    return ds, real


def build_yt8m(max_base=1_000_000, seed=0):
    root = RAW / "yt8m"

    def load(partition, limit):
        # Fill a preallocated array: stacking a list of 1M x 1024 vectors would need 2x the memory.
        vecs = np.empty((limit, 1024), dtype=np.float32)
        labels = []
        for shard in sorted((root / partition).glob("*.tfrecord")):
            for ex in read_tfrecord(shard):
                vecs[len(labels)] = ex["mean_rgb"]
                labels.append(ex["labels"])
                if len(labels) == limit:
                    return vecs, labels
        return vecs[:len(labels)], labels

    base_vecs, base_labels = load("train", max_base)
    q_vecs, q_labels = load("validate", 100_000)
    n_classes = 3862
    indptr = np.concatenate([[0], np.cumsum([len(lab) for lab in base_labels])]).astype(np.int64)
    indices = np.concatenate([np.asarray(lab, dtype=np.int32) for lab in base_labels])
    ds = Dataset("yt8m1m", base_vecs, q_vecs, {"classes": Categorical(indptr, indices, n_classes)},
                 meta={"family": "YouTube-8M", "source": "video-level mean_rgb, sorted train shards (us mirror)",
                       "metric": "L2", "query_source": "validate shards"})

    rng = np.random.default_rng(seed)
    bounds, posting_ids = ds.attrs["classes"].postings()

    def members(c):
        return posting_ids[bounds[c]:bounds[c + 1]]

    min_matches = 10   # labels / label pairs too rare in the subset are skipped
    one, one_ids, two, two_ids = [], [], [], []
    for qi, labels in enumerate(q_labels):
        labels = [lab for lab in labels if len(members(lab)) >= min_matches]
        if labels and len(one) < N_QUERIES:
            one.append([{"attr": "classes", "op": "any", "values": [int(rng.choice(labels))]}])
            one_ids.append(qi)
        if len(labels) >= 2 and len(two) < N_QUERIES:
            pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]
            for p in rng.permutation(len(pairs)):
                a, b = pairs[p]
                if len(np.intersect1d(members(a), members(b), assume_unique=True)) >= min_matches:
                    two.append([{"attr": "classes", "op": "all", "values": sorted([int(a), int(b)])}])
                    two_ids.append(qi)
                    break
    real = [("real_own_class", one, one_ids, "one of the query video's own classes", {"kind": "real"}),
            ("real_own_two_classes", two, two_ids, "two of the query video's own classes (AND)", {"kind": "real"})]
    return ds, real


BUILDERS = {"sift1m": build_sift, "deep1m": build_deep, "glove100": build_glove, "yfcc1m": build_yfcc, "yt8m1m": build_yt8m}
