"""Every report table, printed from the saved results (no hand-copied numbers).

Writes results/tables/<name>.csv and <name>.txt:
  t1_main          planners per dataset: ms, recall, share of queries reaching 0.9 (headline, E6)
  t2_real          real-label filters, planners learned on generated filters only (E4)
  t3_transfer      leave-one-dataset-out (E6)
  t4_share_rule    planner table filled with the per-query share rule instead of the mean (analysis)
  t5_estimator     local-estimate accuracy and cost (E5)
  t6_build         build time, sizes, memory (E7)
  t7_distances     distance computations of each method's fastest setting reaching 0.9 (E8)
  t8_winners       fastest configuration per generated workload, with recall and latency percentiles (E1/E3)
  t9_nlist         our index's parameters: nlist and the estimate's nprobe (E10)

    python -m plots.tables
"""

import json

import numpy as np
import pandas as pd

from plots import data
from plots.fig_e5_estimator import per_query
from plots.style import (
    DATASET_LABEL,
    DATASETS,
    MODES,
    PLANNERS,
    ROOT,
    TARGET,
    save_table,
)

SHORT = {"always pre-filter": "pre-filter", "global-only planner": "global-only",
         "local-aware planner": "local-aware (ours)", "local-aware, reuse distances": "ours + reuse",
         "reference: best per workload": "best/workload (ref)", "reference: per-query oracle": "oracle (ref)",
         "best single configuration": "best single config"}


def t1_main():
    rows = []
    for ds in data.available():
        s = data.planners_own(ds)[0].set_index("planner")
        global_ms = s.loc["global-only planner", "mean_ms"]
        for p in PLANNERS[:3] + ["local-aware, reuse distances"] + PLANNERS[3:]:
            r = s.loc[p]
            rows.append({"dataset": DATASET_LABEL[ds], "planner": SHORT[p], "mean_ms": r.mean_ms,
                         "mean_recall": r.mean_recall, "share_ge_0.9": r.share_ge_target,
                         "estimator_ms": r.estimator_ms, "global_ms / this": global_ms / r.mean_ms})
    return save_table(pd.DataFrame(rows), "t1_main",
                      f"Planners, trained and tested on each dataset (test queries; target recall {TARGET}; "
                      "ms = mean per query incl. estimator)", float_format="{:.3f}".format)


def t2_real():
    rows = []
    for ds in data.available():
        res = data.planners_real(ds)
        if res is None:
            continue
        s = res[0]
        for _, r in s.iterrows():
            rows.append({"dataset": DATASET_LABEL[ds], "planner": SHORT[r.planner], "mean_ms": r.mean_ms,
                         "mean_recall": r.mean_recall, "share_ge_0.9": r.share_ge_target})
        for _, r in res[1].iterrows():  # per real workload, the two planners
            if r.planner in ("global-only planner", "local-aware planner"):
                rows.append({"dataset": DATASET_LABEL[ds], "planner": f"  {r.workload}: {SHORT[r.planner]}",
                             "mean_ms": r.mean_ms, "mean_recall": r.mean_recall, "share_ge_0.9": r.share_ge_target})
    return save_table(pd.DataFrame(rows), "t2_real",
                      "Real-label filters; planners learned on GENERATED workloads only (test queries)",
                      float_format="{:.3f}".format)


def t3_transfer():
    t = data.report_csv("transfer.csv")
    t = t.assign(rank=t.held_out.map({d: i for i, d in enumerate(DATASETS)}))
    t = t.sort_values("rank", kind="stable").drop(columns="rank")
    t = t.assign(planner=t.planner.map(SHORT), held_out=t.held_out.map(DATASET_LABEL))
    return save_table(t, "t3_transfer", "Leave-one-dataset-out (results/reports/transfer.csv)",
                      float_format="{:.3f}".format)


def t4_share_rule():
    t = data.report_csv("planner_rules.csv")
    t = t.assign(dataset=t.dataset.map(DATASET_LABEL))
    return save_table(t, "t4_share_rule",
                      "Planner cells filled with the mean-recall rule (headline) vs the share rule "
                      "(>= 90% of training queries reach 0.9); results/reports/planner_rules.csv",
                      float_format="{:.3f}".format)


def t5_estimator():
    rows = []
    for ds in data.available():
        q = per_query(ds)  # queries where the planner uses the local estimate
        all_q = data.bench(ds).drop_duplicates(["workload", "pos"])
        for kind, k in q.groupby("kind"):
            rel = (k.est_fast_local - k.true_local).abs() / k.true_local.clip(lower=1e-9)
            rows.append({"dataset": DATASET_LABEL[ds], "filters": kind, "queries": len(k),
                         "same_class": k.same_class.mean(),
                         "median_abs_err": (k.est_fast_local - k.true_local).abs().median(),
                         "median_rel_err": rel.median(), "p90_rel_err": rel.quantile(0.9),
                         "est_ms_median": all_q.est_fast_time.median() * 1e3,
                         "est_ms_p99": all_q.est_fast_time.quantile(0.99) * 1e3})
    return save_table(pd.DataFrame(rows), "t5_estimator",
                      "Local-selectivity estimate (10 nearest clusters) vs exact, on the queries where the "
                      "planner uses it; same_class = same far/random/near class as the exact value",
                      float_format="{:.4f}".format)


def t6_build():
    rows = []
    for ds in data.available():
        b = json.loads((ROOT / "results" / "bench" / ds / "build.json").read_text())
        ivf = b["ivf"]
        rows.append({"dataset": DATASET_LABEL[ds], "n": b["n"], "dim": b["dim"], "raw_MB": b["base_vectors_mb"],
                     "HNSW_M/efC": f"{b['hnsw']['M']}/{b['hnsw']['ef_construction']}",
                     "HNSW_build_s": b["hnsw"]["build_s"], "HNSW_MB": b["hnsw"]["size_mb"],
                     "IVF_build_s": ivf["build_s"], "IVF_MB": ivf["plain_ivf_size_mb"],
                     "summaries_MB": ivf["size_mb"]["summaries"], "cache_MB": ivf["size_mb"]["cache"],
                     "extra_vs_IVF_%": 100 * ivf["filter_aware_extra_mb"] / ivf["plain_ivf_size_mb"],
                     "peak_mem_MB": b["memory_mb"]["peak"]})
    threads = sorted({json.loads((ROOT / "results" / "bench" / ds / "build.json").read_text())["ivf"]["build_threads"]
                      for ds in data.available()})
    return save_table(pd.DataFrame(rows), "t6_build",
                      f"Build time ({'/'.join(map(str, threads))} threads) and size; summaries + cache = what filter-aware IVF adds to plain IVF",
                      float_format="{:.1f}".format)


def t7_distances(selectivities=(0.1, 0.01)):
    rows = []
    for ds in data.available():
        best = data.best_per_method(ds)
        n_match = data.bench(ds).groupby("workload").n_match.mean()  # exact count per filter
        for s in selectivities:
            for m in MODES:
                b = best[(best.target_selectivity == s) & (best["mode"] == m)].set_index("method")
                wl = f"gen_{m}_{s}"
                row = {"dataset": DATASET_LABEL[ds], "workload": f"{m} {s * 100:g}%",
                       "matches": round(n_match[wl]) if wl in n_match else None}
                for method in ("prefilter", "post", "infilter", "ivf_plain", "ivf"):
                    row[method] = b.ndis[method] if method in b.index else np.nan
                rows.append(row)
    t = pd.DataFrame(rows)
    return save_table(t, "t7_distances",
                      "Mean distance computations per query, fastest setting of each method reaching recall 0.9 "
                      "(NaN = never reaches it); matches = vectors passing the filter", float_format="{:.0f}".format)


def t8_winners():
    out = []
    for ds in data.available():
        w = data.winners(ds)
        w = w[w["mode"].isin(MODES)].sort_values(["target_selectivity", "mode"], ascending=[False, True])
        out.append(w.assign(dataset=DATASET_LABEL[ds])[
            ["dataset", "workload", "method", "param", "recall", "qps", "p50_ms", "p95_ms", "p99_ms", "ndis"]])
    return save_table(pd.concat(out, ignore_index=True), "t8_winners",
                      "Fastest configuration per generated workload reaching recall 0.9 (all 400 queries)",
                      float_format="{:.3f}".format)


def t9_nlist():
    t = data.report_csv("index_params.csv")
    cols = ["dataset", "nlist", "nprobe", "build_s", "summaries_mb", "est_ms", "class_agreement", "global_ms",
            "global_recall", "local_ms", "local_recall", "local_share", "wl_best_ms", "oracle_ms"]
    t = t[cols].assign(dataset=t.dataset.map(DATASET_LABEL))
    return save_table(t, "t9_nlist", "E10: nlist and the estimate's nprobe (results/reports/index_params.csv)",
                      float_format="{:.3f}".format)


TABLES = [t1_main, t2_real, t3_transfer, t4_share_rule, t5_estimator, t6_build, t7_distances, t8_winners, t9_nlist]


def main():
    pd.set_option("display.width", 250)
    texts = [f() for f in TABLES]
    return texts


if __name__ == "__main__":
    print("\n".join(main()))
