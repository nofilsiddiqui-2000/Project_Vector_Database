"""Replay planners on recorded benchmark runs (no searches are re-run).

Each planner picks one configuration per test query from its features; we look up the recorded recall and
time of that configuration and add the planner's own estimator cost.

    python -m planner.evaluate --dataset sift1m [--target 0.9] [--save results/planner_sift1m.json]
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from planner.planner import Planner, SKIP_LEVELS, ratio_class, selectivity_level

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 220)


def load(dataset):
    files = sorted(glob.glob(str(ROOT / "results" / "bench" / dataset / "*.csv")))
    if not files:
        raise SystemExit(f"no benchmark tables in results/bench/{dataset}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--save")
    a = ap.parse_args()
    df = load(a.dataset)
    need = ["est_fast_global", "est_fast_local", "est_fast_g_time", "est_fast_time"]
    if any(c not in df for c in need):
        raise SystemExit("These tables lack the planner's own features. Record them with\n"
                         f"  python -m bench.runner --dataset {a.dataset} --methods prefilter\n(about 10 minutes)")

    planner = Planner.fit(df, a.target)
    global_only = Planner.fit(df, a.target, use_local=False)
    print("Local-aware planner table:", planner.describe())
    print("Global-only planner table:", global_only.describe(), "\n")
    if a.save:
        (ROOT / a.save).write_text(planner.to_json())

    df["cfg"] = list(zip(df.method, df.param.astype(int)))
    cfgs = list(dict.fromkeys(df.cfg))
    key = ["workload", "pos"]
    R = df.pivot(index=key, columns="cfg", values="recall")[cfgs]
    T = df.pivot(index=key, columns="cfg", values="time")[cfgs]
    Q = df.drop_duplicates(key).set_index(key).loc[R.index]
    Rv, Tv = R.to_numpy(), T.to_numpy()
    col = {c: i for i, c in enumerate(cfgs)}
    test = (Q.split == "test").to_numpy()
    n = len(Q)

    def pick(plan_fn):
        """plan_fn(row) -> (config, estimator seconds)"""
        ch, over = np.empty(n, int), np.zeros(n)
        for i, row in enumerate(Q.itertuples()):
            c, o = plan_fn(row)
            ch[i], over[i] = col[c], o
        return ch, over

    def local_aware(r):
        g = r.est_fast_global
        if selectivity_level(g) < SKIP_LEVELS:
            return planner.lookup(g), r.est_fast_g_time
        return planner.lookup(g, ratio_class(r.est_fast_local, g)), r.est_fast_time

    def global_only_fn(r):
        return global_only.lookup(r.est_fast_global), r.est_fast_g_time

    def single(c):
        return lambda r: (c, 0.0)

    def best_cfg(mask):
        rec, tim = Rv[mask].mean(0), Tv[mask].mean(0)
        ok = np.flatnonzero(rec >= a.target)
        return cfgs[int(ok[np.argmin(tim[ok])]) if len(ok) else int(np.argmax(rec))]

    train = (Q.split == "train").to_numpy()
    wl = (Q["mode"] + Q.target_selectivity.astype(str)).to_numpy()
    wl_best = {w: best_cfg(train & (wl == w)) for w in np.unique(wl)}
    oracle = np.where(Rv >= a.target, Tv, np.inf).argmin(1)

    results = {
        "always pre-filter": pick(single(("prefilter", 0))),
        "best single configuration": pick(single(best_cfg(train))),
        "global-only planner": pick(global_only_fn),
        "local-aware planner": pick(local_aware),
        "reference: best per workload": (np.array([col[wl_best[w]] for w in wl]), np.zeros(n)),
        "reference: per-query oracle": (oracle, np.zeros(n)),
    }
    rows_idx = np.arange(n)
    summ, per = [], {}
    for name, (ch, over) in results.items():
        rec, tim = Rv[rows_idx, ch], Tv[rows_idx, ch] + over
        per[name] = (rec, tim)
        summ.append(dict(planner=name, mean_recall=rec[test].mean(), share_ge_target=(rec[test] >= a.target).mean(),
                         mean_ms=tim[test].mean() * 1e3))
    print(f"target recall {a.target}; {test.sum()} test queries\n")
    print(pd.DataFrame(summ).round(3).to_string(index=False))

    print("\nPer workload (test queries): mean recall / QPS, planners include their estimator cost")
    short = {"always pre-filter": "prefilter", "best single configuration": "single", "global-only planner": "global-only",
             "local-aware planner": "local-aware", "reference: best per workload": "wl-best"}
    out = []
    for (mode, sel), idx in Q[test].groupby(["mode", "target_selectivity"]).indices.items():
        r = np.flatnonzero(test)[idx]
        row = dict(mode=mode, sel=sel)
        for name, sh in short.items():
            rec, tim = per[name]
            row[sh] = f"{rec[r].mean():.2f} / {1 / tim[r].mean():.0f}"
        out.append(row)
    print(pd.DataFrame(out).sort_values(["sel", "mode"], ascending=[False, True]).to_string(index=False))


if __name__ == "__main__":
    main()
