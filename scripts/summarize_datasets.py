"""Print a summary table of the prepared datasets and their workloads (for the report)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from data.dataset import PREPARED, available  # noqa: E402


def main():
    print(f"{'dataset':10s} {'family':11s} {'vectors':>9s} {'dim':>5s}  {'metric':12s} attributes")
    for name in available():
        m = json.loads((PREPARED / name / "manifest.json").read_text())
        print(f"{name:10s} {m['family']:11s} {m['n']:>9,d} {m['dim']:>5d}  {m['metric'][:12]:12s} "
              f"{', '.join(m['attributes'])}")
    print("\nReal-label workloads (generated ones always hit their exact target):")
    for name in available():
        for w in sorted((PREPARED / name / "workloads").glob("real_*.json")):
            meta = json.loads(w.read_text())
            n_match = np.load(w.with_name(w.stem + ".gt.npz"))["n_match"]
            n = json.loads((PREPARED / name / "manifest.json").read_text())["n"]
            sel = n_match / n
            print(f"  {name:10s} {w.stem:24s} {len(n_match):5d} queries  selectivity "
                  f"min {sel.min():.4%}  median {np.median(sel):.4%}  max {sel.max():.4%}")


if __name__ == "__main__":
    main()
