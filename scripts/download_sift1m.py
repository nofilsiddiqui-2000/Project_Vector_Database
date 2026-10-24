"""Download SIFT1M from the TEXMEX corpus into datasets/sift/."""

import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
EXPECTED = ["sift_base.fvecs", "sift_query.fvecs", "sift_groundtruth.ivecs", "sift_learn.fvecs"]


def main():
    target = DATASETS_DIR / "sift"
    if all((target / f).exists() for f in EXPECTED):
        print(f"SIFT1M already present in {target}")
        return
    DATASETS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "sift.tar.gz"
        print(f"Downloading {URL} (~168 MB) ...")
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if Path(m.name).name in EXPECTED]
            tar.extractall(DATASETS_DIR, members=members, filter="data")
    print(f"Done: {target}")


if __name__ == "__main__":
    main()
