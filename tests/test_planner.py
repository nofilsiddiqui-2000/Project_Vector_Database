"""Checkpoint 5: the cheap global estimate and the plan-selection table."""

import numpy as np
import pandas as pd
import pytest

from data.dataset import Categorical, Dataset
from data.filters import FilterEvaluator
from data.workloads import add_generated_attributes
from index.ivf_summary import FilterAwareIVF
from planner.planner import (
    Planner,
    calibrate_configs,
    cell_of,
    ratio_class,
    selectivity_level,
)

FILTERS = [
    [{"attr": "tags", "op": "any", "values": [1, 5]}],
    [{"attr": "tags", "op": "all", "values": [2, 3]}],
    [{"attr": "x", "op": "range", "lo": 0.2, "hi": 0.3}],
    [{"attr": "tags", "op": "any", "values": [4]}, {"attr": "x", "op": "range", "lo": 0.0, "hi": 0.5}],
    [{"attr": "region", "op": "any", "values": [3, 17, 30]}],
]


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(5)
    centers = rng.normal(size=(20, 12)) * 3
    base = (centers[rng.integers(0, 20, 20_000)] + rng.normal(size=(20_000, 12))).astype(np.float32)
    counts = rng.integers(0, 4, size=len(base))
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.concatenate([rng.choice(8, size=c, replace=False) for c in counts]).astype(np.int32)
    ds = Dataset("toy_pl", base, base[:5].copy(), {"tags": Categorical(indptr, indices, 8), "x": rng.random(len(base))})
    add_generated_attributes(ds, n_regions=40, train_size=20_000)
    return ds, FilterAwareIVF(nlist=50, n_bins=32, seed=0).build(ds), FilterEvaluator(ds)


@pytest.mark.parametrize("flt", FILTERS)
def test_fast_global_estimate_is_close(built, flt):
    _ds, index, ev = built
    assert abs(index.estimate_global_fast(flt) - ev.mask(flt).mean()) < 0.03


def test_levels_and_cells():
    assert selectivity_level(1e-4) == 0 and selectivity_level(0.001) == 1 and selectivity_level(0.5) == 4
    assert cell_of(1e-4, 2) == 0                      # skipped levels ignore the ratio
    assert cell_of(0.5, 2) == 42 and cell_of(0.5) == 40
    assert [ratio_class(loc, 0.1) for loc in (0.01, 0.1, 0.3)] == [0, 1, 2]


def table(rows):
    out = []
    for pos, (g, local, split) in enumerate(rows):
        for method, param, rec, t in [("prefilter", 0, 1.0, 0.05), ("post", 50, 0.5 if local < 0.1 else 1.0, 0.001)]:
            out.append({"workload": "w", "pos": pos, "split": split, "method": method, "param": param, "recall": rec, "time": t,
                            "est_fast_global": g, "est_fast_local": local})
    return pd.DataFrame(out)


def test_planner_learns_cheapest_config_that_reaches_the_target():
    # same selectivity: when matches are near, post-filter is fine; when far, it fails and pre-filter is needed
    df = table([(0.2, 0.05, "train"), (0.2, 0.05, "train"), (0.2, 0.5, "train"), (0.2, 0.5, "train")])
    p = Planner.fit(df, 0.9)
    assert p.lookup(0.2, ratio_class(0.05, 0.2)) == ("prefilter", 0)
    assert p.lookup(0.2, ratio_class(0.5, 0.2)) == ("post", 50)
    assert Planner.from_json(p.to_json()).table == p.table


def test_planner_skips_local_estimate_for_tiny_selectivity(built):
    ds, index, _ev = built
    p = Planner({0: ("prefilter", 0), 10: ("prefilter", 0)}, ("prefilter", 0))
    flt = [{"attr": "x", "op": "range", "lo": 0.0, "hi": 0.0005}]
    choice, scores = p.plan(index, ds.queries[0], flt)
    assert choice == ("prefilter", 0) and scores is None
    _, scores = p.plan(index, ds.queries[0], FILTERS[2])
    assert scores is not None


@pytest.mark.parametrize("flt", FILTERS)
def test_local_estimate_on_nearest_clusters_equals_the_full_one(built, flt):
    ds, index, _ = built
    for q in ds.queries[:3]:
        scores = index.centroid_scores(q)
        full = index.local_selectivity(index.prepare(flt), scores, 5)
        assert index.local_selectivity_fast(flt, scores, 5) == pytest.approx(full)


# ---- Step 8: replay with real-label workloads, distance reuse, leave-one-dataset-out ----

def fake_bench(dataset, n=40, seed=0):
    """A recorded benchmark: a near and a far generated workload plus one real workload, all at 10%.
    post-filter is fast but only finds near matches; ivf finds everything and is mid-speed; pre-filter is slow."""
    rng = np.random.default_rng(seed)
    rows = []
    for wname, kind, local in (("gen_near_0.1", "generated", 0.5), ("gen_far_0.1", "generated", 0.0),
                               ("real_x", "real", 0.45)):
        for pos in range(n):
            common = {"dataset": dataset, "workload": wname, "kind": kind, "pos": pos,
                      "mode": wname.split("_")[1] if kind == "generated" else "real",
                      "target_selectivity": 0.1 if kind == "generated" else np.nan,
                      "split": "train" if pos % 2 == 0 else "test", "selectivity": 0.1,
                      "est_fast_global": 0.1, "est_fast_local": local + rng.normal(0, 0.01),
                      "est_fast_g_time": 1e-5, "est_fast_time": 2e-4, "scores_time": 1.5e-4}
            near = local > 0.3
            for method, param, rec, t in (("prefilter", 0, 1.0, 0.05), ("post", 50, 1.0 if near else 0.0, 0.0005),
                                          ("ivf", 1000, 1.0, 0.002)):
                rows.append(dict(common, method=method, param=param, recall=rec, time=t, ndis=1))
    return pd.DataFrame(rows)


def test_replay_handles_real_workloads_and_picks_by_location():
    from planner.evaluate import replay

    df = fake_bench("a")
    summary, per_wl, _planner, _global_only = replay(df, df, 0.9)
    s = summary.set_index("planner")
    assert set(per_wl.workload) == {"gen_near_0.1", "gen_far_0.1", "real_x"}  # real workload not dropped
    assert s.loc["local-aware planner", "share_ge_target"] == 1.0
    # global-only must pick one method for near AND far at 10% -> ivf (safe) or post (fails far)
    assert s.loc["local-aware planner", "mean_ms"] < s.loc["global-only planner", "mean_ms"]
    assert s.loc["local-aware planner", "mean_ms"] < s.loc["always pre-filter", "mean_ms"]
    assert s.loc["reference: per-query oracle", "mean_ms"] <= s.loc["local-aware planner", "mean_ms"] + 1e-12


def test_reuse_credit_only_for_ivf_choices_and_never_negative():
    from planner.evaluate import replay

    df = fake_bench("a")
    s = replay(df, df, 0.9)[0].set_index("planner")
    # far queries go to ivf: reusing the centroid distances saves exactly scores_time on those
    saved = (s.loc["local-aware planner", "mean_ms"] - s.loc["local-aware, reuse distances", "mean_ms"]) / 1e3
    n_far_test = 20
    n_test = 60
    assert saved == pytest.approx(1.5e-4 * n_far_test / n_test, rel=1e-6)
    assert (s.estimator_ms >= 0).all()


def test_generated_only_training_transfers_to_real():
    from planner.evaluate import replay

    df = fake_bench("a")
    summary, _per_wl, _, _ = replay(df[df.kind == "real"], df[df.kind != "real"], 0.9, same_dataset=False)
    s = summary.set_index("planner")
    assert "reference: best per workload" not in s.index
    assert s.loc["local-aware planner", "share_ge_target"] == 1.0  # real filter looks "near" -> post works


def test_leave_one_dataset_out_table():
    from planner.transfer import transfer_table

    table = transfer_table({"a": fake_bench("a", seed=1), "b": fake_bench("b", seed=2)}, 0.9)
    assert set(table.held_out) == {"a", "b"}
    other = table[(table.trained_on == "other datasets") & (table.planner == "local-aware planner")]
    assert len(other) == 2 and (other.share_ge_target == 1.0).all()
    assert not ((table.trained_on == "other datasets") & (table.planner == "always pre-filter")).any()


def test_true_local_selectivity_matches_a_direct_count(built):
    from bench.runner import true_local_selectivity

    ds, index, ev = built
    flt = FILTERS[0]
    mask = ev.mask(flt)
    for q in ds.queries[:3]:
        scores = index.centroid_scores(q)
        probe = index.nearest_clusters(q, 10)
        direct = mask[np.isin(index.assign, probe)].mean()
        assert true_local_selectivity(index, mask, scores, 10) == pytest.approx(direct)


def test_per_query_rule_protects_individual_queries():
    # "post": mean recall 0.925 but half of the queries miss 0.9; "ivf": slower, every query reaches it
    rows = []
    for pos in range(20):
        common = {"workload": "w", "pos": pos, "split": "train", "est_fast_global": 0.2, "est_fast_local": 0.2}
        rows += [dict(common, method="post", param=50, recall=1.0 if pos % 2 else 0.85, time=0.001),
                 dict(common, method="ivf", param=1000, recall=0.95, time=0.002)]
    df = pd.DataFrame(rows)
    assert Planner.fit(df, 0.9).lookup(0.2, 1) == ("post", 50)
    assert Planner.fit(df, 0.9, min_share=0.9).lookup(0.2, 1) == ("ivf", 1000)
    # only allowed configurations can be chosen
    assert Planner.fit(df, 0.9, configs={("ivf", 1000)}).lookup(0.2, 1) == ("ivf", 1000)


def test_calibration_drops_configs_that_are_much_worse_on_the_new_dataset():
    def rows(post_recall):
        return pd.DataFrame([{"method": "post", "param": 20, "recall": post_recall}, {"method": "ivf", "param": 1000, "recall": 0.97},
                             {"method": "prefilter", "param": 0, "recall": 1.0}])
    keep = calibrate_configs(rows(0.55), [rows(0.95), rows(0.93)])
    assert keep == {("ivf", 1000), ("prefilter", 0)}
    assert ("post", 20) in calibrate_configs(rows(0.92), [rows(0.95)])  # within the margin: kept


def test_per_workload_rows_agree_with_summary_and_print_as_before():
    from planner.evaluate import per_workload_text, replay

    df = fake_bench("a")
    summary, per_wl, _, _ = replay(df, df, 0.9)
    s = summary.set_index("planner")
    # the per-workload rows are numbers (for the figures); averaged over workloads of equal size they
    # give the summary's mean
    for name, rows in per_wl.groupby("planner"):
        assert rows.mean_ms.mean() == pytest.approx(s.loc[name, "mean_ms"])
        assert rows.mean_recall.mean() == pytest.approx(s.loc[name, "mean_recall"])
    text = per_workload_text(per_wl)
    assert list(text.columns[:2]) == ["workload", "sel"]
    assert text.loc[text.workload == "gen_far_0.1", "local"].item() == "1.00 / {:.0f}".format(
        1e3 / per_wl[(per_wl.workload == "gen_far_0.1") & (per_wl.short == "local")].mean_ms.item())


def test_fit_on_several_datasets_keeps_each_querys_own_estimate():
    # Same workload name and positions in two datasets, but in "b" the matches are far (local 0.0001) and post-filter
    # fails. Keyed by (workload, pos) only, b's queries took a's "near" cell and the planner picked post-filter there.
    a = table([(0.2, 0.5, "train")] * 4).assign(dataset="a")
    b = table([(0.2, 0.0001, "train")] * 4).assign(dataset="b")
    p = Planner.fit(pd.concat([a, b], ignore_index=True), 0.9)
    assert p.lookup(0.2, ratio_class(0.5, 0.2)) == ("post", 50)
    assert p.lookup(0.2, ratio_class(0.0001, 0.2)) == ("prefilter", 0)
