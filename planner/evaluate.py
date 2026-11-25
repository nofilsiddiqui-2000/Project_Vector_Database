"""Replay planners on recorded benchmark runs (no searches are re-run).

Each planner picks one configuration per test query from its features; we look up the recorded recall and
time of that configuration and add the planner's own estimator cost.

Planners and references compared:
  always pre-filter            exact, the safe default
  best single configuration    the one configuration that is best on the training queries overall
  global-only planner          our planner using only the global selectivity (the usual practice)
  local-aware planner          our planner: global selectivity + local/global ratio
  local-aware, reuse distances same, but an IVF search it picks reuses the query-to-centroid distances the
                               estimator already computed (Planner.plan returns them), so it does not pay
                               for them twice
  best per workload            reference: knows the workload, picks its best configuration
  per-query oracle             reference: the fastest configuration reaching the target for every query

    python -m planner.evaluate --dataset sift1m [--target 0.9] [--save results/planner_sift1m.json]
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from data.workloads import split_of
from planner.planner import SKIP_LEVELS, Planner, ratio_class, selectivity_level

ROOT = Path(__file__).resolve().parent.parent
IVF_METHODS = ("ivf", "ivf_plain")
NEED = ["est_fast_global", "est_fast_local", "est_fast_g_time", "est_fast_time"]
pd.set_option("display.width", 220)


def load(dataset):
    files = sorted(glob.glob(str(ROOT / "results" / "bench" / dataset / "*.csv")))
    if not files:
        raise SystemExit(f"no benchmark tables in results/bench/{dataset}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if any(c not in df for c in NEED):
        raise SystemExit(f"results/bench/{dataset} lacks the planner's features; re-run bench.runner")
    if "scores_time" not in df:
        df["scores_time"] = 0.0  # older tables: no reuse credit
    df["split"] = split_of(df.query_id)  # tables written before the split followed the query id
    if "kind" not in df:
        df["kind"] = "generated"
    return df.assign(dataset=dataset)


def best_config(df, target):
    """The configuration with the lowest mean time whose mean recall reaches the target (else best recall)."""
    m = df.assign(cfg=list(zip(df.method, df.param.astype(int)))).groupby("cfg").agg(rec=("recall", "mean"), t=("time", "mean"))
    ok = m[m.rec >= target]
    return ok.t.idxmin() if len(ok) else m.rec.idxmax()


def replay(test_df, train_df, target, same_dataset=True, min_share=None, configs=None):
    """Replay every planner on the TEST queries of test_df; planners and baselines learn from the TRAIN
    queries of train_df (min_share, configs: see Planner.fit). Returns (summary, per-workload table,
    local-aware planner, global-only planner)."""
    planner = Planner.fit(train_df, target, min_share=min_share, configs=configs)
    global_only = Planner.fit(train_df, target, use_local=False, min_share=min_share, configs=configs)
    train = train_df[train_df.split == "train"]
    if configs is not None:
        train = train[[(m, int(p)) in configs for m, p in zip(train.method, train.param)]]

    df = test_df.assign(cfg=list(zip(test_df.method, test_df.param.astype(int))))
    cfgs = list(dict.fromkeys(df.cfg))
    key = ["dataset", "workload", "pos"]
    R = df.pivot(index=key, columns="cfg", values="recall")[cfgs].to_numpy()
    T = df.pivot(index=key, columns="cfg", values="time")[cfgs]
    Q = df.drop_duplicates(key).set_index(key).loc[T.index]
    T = T.to_numpy()
    col = {c: i for i, c in enumerate(cfgs)}
    n = len(Q)

    def pick(plan_fn, reuse=False):
        """plan_fn(row) -> (config, estimator seconds, computed the centroid distances?)"""
        ch, over = np.empty(n, int), np.zeros(n)
        for i, row in enumerate(Q.itertuples()):
            c, o, scored = plan_fn(row)
            ch[i] = col[c]
            # An IVF search the planner picks can reuse the distances it computed (never below 0).
            over[i] = o - (min(row.scores_time, T[i, col[c]]) if reuse and scored and c[0] in IVF_METHODS else 0.0)
        return ch, over

    def local_aware(r):
        g = r.est_fast_global
        if selectivity_level(g) < SKIP_LEVELS:
            return planner.lookup(g), r.est_fast_g_time, False
        return planner.lookup(g, ratio_class(r.est_fast_local, g)), r.est_fast_time, True

    def fixed(c):
        return lambda r: (c, 0.0, False)

    results = {
        "always pre-filter": pick(fixed(("prefilter", 0))),
        "best single configuration": pick(fixed(best_config(train, target))),
        "global-only planner": pick(lambda r: (global_only.lookup(r.est_fast_global), r.est_fast_g_time, False)),
        "local-aware planner": pick(local_aware),
        "local-aware, reuse distances": pick(local_aware, reuse=True),
    }
    if same_dataset:
        wl_best = {w: best_config(sub, target) for w, sub in train.groupby("workload")}
        wl = Q.index.get_level_values("workload")
        results["reference: best per workload"] = (np.array([col[wl_best[w]] for w in wl]), np.zeros(n))
    results["reference: per-query oracle"] = (np.where(R >= target, T, np.inf).argmin(1), np.zeros(n))

    test = (Q.split == "test").to_numpy()
    rows, per = [], {}
    for name, (ch, over) in results.items():
        rec, tim = R[np.arange(n), ch], T[np.arange(n), ch] + over
        per[name] = (rec, tim)
        est = np.maximum(over[test], 0.0)
        rows.append({"planner": name, "mean_recall": rec[test].mean(), "share_ge_target": (rec[test] >= target).mean(),
                     "mean_ms": tim[test].mean() * 1e3, "estimator_ms": est.mean() * 1e3,
                     "estimator_share": est.sum() / tim[test].sum()})
    summary = pd.DataFrame(rows)

    short = {"always pre-filter": "prefilter", "best single configuration": "single", "global-only planner": "global",
             "local-aware planner": "local", "local-aware, reuse distances": "local+reuse",
             "reference: best per workload": "wl-best", "reference: per-query oracle": "oracle"}
    out = []  # one row per (workload, planner), test queries only
    for wname, idx in Q[test].groupby(level="workload").indices.items():
        r = np.flatnonzero(test)[idx]
        sel = Q.selectivity.to_numpy()[r].mean() if "selectivity" in Q else np.nan
        for name, sh in short.items():
            if name in per:
                rec, tim = per[name]
                out.append({"workload": wname, "sel": sel, "planner": name, "short": sh,
                            "mean_recall": rec[r].mean(), "share_ge_target": (rec[r] >= target).mean(),
                            "mean_ms": tim[r].mean() * 1e3})
    return summary, pd.DataFrame(out), planner, global_only


def per_workload_text(per_workload):
    """The per-workload table as printed: one row per workload, 'mean recall / QPS' per planner."""
    p = per_workload.assign(cell=[f"{r:.2f} / {1e3 / t:.0f}" for r, t in
                                  zip(per_workload.mean_recall, per_workload.mean_ms)])
    order = list(dict.fromkeys(p.short))
    table = p.pivot(index=["workload", "sel"], columns="short", values="cell")[order].reset_index()
    return table.sort_values(["sel", "workload"], ascending=[False, True]).rename_axis(columns=None)


def print_result(title, summary, per_workload, target):
    print(f"\n{title}\n(target recall {target}; test queries only; time includes each planner's estimator)\n")
    print(summary.round({"mean_recall": 3, "share_ge_target": 3, "mean_ms": 3, "estimator_ms": 3,
                         "estimator_share": 3}).to_string(index=False))
    if per_workload is not None:
        print("\nPer workload: mean recall / QPS\n")
        print(per_workload_text(per_workload).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--min-share", type=float,
                    help="a configuration qualifies only if this share of queries reach the target (default: mean recall)")
    ap.add_argument("--save")
    a = ap.parse_args()
    df = load(a.dataset)

    summary, per_wl, planner, global_only = replay(df, df, a.target, min_share=a.min_share)
    print("Local-aware planner table:", planner.describe())
    print("Global-only planner table:", global_only.describe())
    print_result(f"{a.dataset}: planners trained on this dataset's training queries (all workloads)",
                 summary, per_wl, a.target)
    if a.save:
        (ROOT / a.save).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.save).write_text(planner.to_json())

    real = df[df.kind == "real"]
    if len(real):
        gen = df[df.kind != "real"]
        summary, per_wl, _, _ = replay(real, gen, a.target, same_dataset=False, min_share=a.min_share)
        print_result(f"{a.dataset}: planners trained on GENERATED workloads only, tested on the REAL-label workloads",
                     summary, per_wl, a.target)


if __name__ == "__main__":
    main()
