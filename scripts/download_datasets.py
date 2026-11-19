"""Download the raw files for the project datasets into datasets/raw/<name>/.

Usage (from the repo root):
    python scripts/download_datasets.py deep glove yfcc yt8m
    python scripts/download_datasets.py all

Large sources are cut with HTTP range requests, so only the part we use is downloaded
(e.g. the first 1M vectors of Deep1B). Files that are already complete are skipped.
SIFT1M has its own script: scripts/download_sift1m.py.
"""

import re
import struct
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "datasets" / "raw"
N_BASE = 1_000_000

DEEP = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP"
YFCC = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M"
GLOVE = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.twitter.27B.zip"
YT8M = "http://us.data.yt8m.org/2/video"
YT8M_VOCAB = "https://research.google.com/youtube8m/csv/2/vocabulary.csv"
YT8M_TRAIN_SHARDS = 1000   # ~1,000 videos per shard -> ~1M base vectors
YT8M_QUERY_SHARDS = 5      # validate shards (~310 videos each), used only for queries


def fetch(url, dest, n_bytes=None):
    """Download url (or only its first n_bytes) to dest; skip if dest is already complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if n_bytes is None:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            n_bytes = int(r.headers["Content-Length"])
    if dest.exists() and dest.stat().st_size == n_bytes:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n_bytes - 1}"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  {url} -> {dest.name} ({n_bytes / 1e6:.0f} MB)", flush=True)
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size != n_bytes:
        raise OSError(f"incomplete download: {url}")
    tmp.replace(dest)


def fetch_prefix_bin(url, dest, n, row_bytes):
    """First n rows of a BigANN .fbin/.u8bin file (8-byte header: n, d), header patched to n."""
    fetch(url, dest, 8 + n * row_bytes)
    with open(dest, "r+b") as f:
        total, d = struct.unpack("<II", f.read(8))
        if total != n:
            f.seek(0)
            f.write(struct.pack("<II", n, d))


def deep():
    out = RAW / "deep"
    fetch_prefix_bin(f"{DEEP}/base.1B.fbin", out / "base.1M.fbin", N_BASE, 96 * 4)
    fetch(f"{DEEP}/query.public.10K.fbin", out / "query.public.10K.fbin")


def glove():
    fetch(GLOVE, RAW / "glove" / "glove.twitter.27B.zip")


def yfcc():
    out = RAW / "yfcc"
    fetch_prefix_bin(f"{YFCC}/base.10M.u8bin", out / "base.1M.u8bin", N_BASE, 192)
    for name in ["base.metadata.10M.spmat", "query.public.100K.u8bin", "query.metadata.public.100K.spmat"]:
        fetch(f"{YFCC}/{name}", out / name)


def yt8m_shards(partition):
    with urllib.request.urlopen(f"{YT8M}/{partition}/index.html") as r:
        return sorted(set(re.findall(r'href="([^"]+\.tfrecord)"', r.read().decode())))


def yt8m():
    out = RAW / "yt8m"
    fetch(YT8M_VOCAB, out / "vocabulary.csv")
    for partition, count in [("validate", YT8M_QUERY_SHARDS), ("train", YT8M_TRAIN_SHARDS)]:
        shards = yt8m_shards(partition)[:count]  # sorted, so the subset is reproducible
        for i, name in enumerate(shards):
            if i % 100 == 0:
                print(f"  yt8m {partition}: {i}/{len(shards)} shards", flush=True)
            # Shard names differ only by letter case (trainpj vs trainPJ), which collide on
            # Windows/macOS file systems, so prefix each local file with its sorted position.
            fetch(f"{YT8M}/{partition}/{name}", out / partition / f"{i:04d}_{name}")


SOURCES = {"deep": deep, "glove": glove, "yfcc": yfcc, "yt8m": yt8m}

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    for name in SOURCES if names == ["all"] else names:
        print(f"[{name}]", flush=True)
        SOURCES[name]()
        print(f"[{name}] done", flush=True)
