# Project progress

COEN 6317 (Vector Databases), Concordia. *Where Are the Matches? Correlation-Aware Plan Selection for Filtered Vector Search.*
Team: Mustafa Ghouri, Nofil Siddiqui. Last updated: 2026-11-17. Final report and presentation due about 2026-11-26.

## In one paragraph

No single filtered-vector-search method is fastest: the best one depends on how many vectors match **and on where they are
relative to the query**. We built a filter-aware IVF index with per-cluster attribute summaries, a cheap estimator of the
local selectivity around a query, and a lookup-table planner that picks a method per query. On three datasets it is
2.6 to 3.1 times faster than always pre-filtering, and 2.3 to 2.6 times faster than a planner that knows only the global
selectivity (Deep1M, GloVe-100), reaching recall 0.9 on 92% to 97% of unseen test queries.

## Done

- [x] Data pipeline: five dataset families, generated near / random / far workloads at 5 selectivities, exact ground truth (`data/`)
- [x] Baselines: pre-filter (hybrid scan or gather), HNSW post-filter, HNSW in-filter (FAISS selector), plain IVF (`baselines/`)
- [x] Filter-aware IVF: per-cluster summaries, global and local selectivity estimates, match-budget probing (`index/ivf_summary.py`)
- [x] Benchmark runner with method subsets, resume and merge (`bench/runner.py`, `bench/summarize.py`)
- [x] Planner: lookup table on global selectivity and local/global ratio, skips the local estimate below about 0.3% selectivity, replay evaluation (`planner/`)
- [x] Benchmarks finished on SIFT1M (400 queries per workload), Deep1M and GloVe-100 (200 each), 15 workloads each
- [x] Tests: `pytest` (estimator, pre-filter, planner, data pipeline) passes on the laptop with real FAISS
- [x] Report draft (all sections, 2 tables, architecture figure), see `docs/report/` once added
- [x] Colab notebooks for running a dataset (`notebooks/`)

## Results so far (test queries, target recall 0.9, planner estimation time included)

| Dataset | Planner | Mean recall | Queries with recall >= 0.9 | Mean ms per query |
| --- | --- | --- | --- | --- |
| SIFT1M | Always pre-filter | 1.000 | 100% | 17.2 |
| SIFT1M | Global-only planner | 0.974 | 92.6% | 5.8 |
| SIFT1M | Local-aware planner | 0.975 | 94.0% | 5.5 |
| Deep1M | Always pre-filter | 1.000 | 100% | 17.7 |
| Deep1M | Global-only planner | 0.983 | 95.1% | 15.6 |
| Deep1M | Local-aware planner | 0.972 | 92.5% | 6.9 |
| GloVe-100 | Always pre-filter | 1.000 | 100% | 18.8 |
| GloVe-100 | Global-only planner | 1.000 | 100% | 18.9 |
| GloVe-100 | Local-aware planner | 0.985 | 97.1% | 7.3 |

Main findings:

- At 10% selectivity the best method for near matches runs at 3,000 to 4,900 QPS; for far matches the best reaches only 33 to 43 QPS.
- Standard IVF filtering never reaches recall 0.9 for far matches; our filter-aware IVF does.
- Pre-filter wins at 0.1% selectivity and below, so the planner skips the local estimate there.
- A planner trained on the other two datasets still gets 6.0 to 6.9 ms (recall target met on 86% to 92% of queries).
- The estimator costs 0.05 to 0.13 ms (global) and 0.3 to 0.5 ms in total (with local); this limits the speedup on fast workloads.

## How to reproduce

Laptop (small checks): `pytest`.

Colab (benchmarks, needs about 12 GB RAM): use `notebooks/vdb_new_dataset_colab_v3.ipynb`, set `DATASET` to `deep1m` or
`glove100`, run the cells in order. Equivalent commands:

```bash
python scripts/download_datasets.py deep          # or: glove  (SIFT1M: scripts/download_sift1m.py)
python scripts/prepare_datasets.py deep1m
python -m bench.runner --dataset deep1m --queries 200
python -m bench.summarize --dataset deep1m --split test
python -m planner.evaluate --dataset deep1m
```

Raw results are not in git (`results/`, `datasets/` and `indexes/` are ignored). `python scripts/progress_report.py` writes
`progress_report.txt` with file sizes, tests and benchmark status.

## Repository map (new since the proposal)

```
baselines/prefilter.py     hybrid exact pre-filter
index/ivf_summary.py       filter-aware IVF: summaries, estimates, filtered search
bench/runner.py            runs all methods on all workloads, records recall / time / estimator cost
bench/summarize.py         tables from the benchmark CSVs
planner/planner.py         lookup-table planner (fit, plan, save)
planner/evaluate.py        replay evaluation against baselines and oracles
tests/                     test_ivf_summary, test_prefilter, test_planner, data tests
notebooks/                 Colab notebooks
```

## Left to do

1. Report: confirm the contributions table with the teammate, add references, convert to the ACM template, add result figures, cut to 6 pages.
2. Slides: 10 minutes, 8 slides.
3. README: replace the "planning stage" status, remove or qualify the ACORN claim, list what was actually evaluated.
4. Install script / Docker image, tested from a clean checkout.
5. Extra evidence (optional, in order of value): confidence intervals by bootstrapping test queries; one real-attribute run (GloVe frequency-rank workloads already exist); a stronger in-filter baseline.
6. Practice the talk.

## Known limitations

Generated near / far filters are a best case for separation; YFCC and YouTube-8M loaders exist but were not benchmarked
(dense summaries are too large for their tag sets); FAISS in-filter is weaker than ACORN-style graph filtering; one run per
setting on a shared Colab CPU; pooled numbers assume the three filter types are equally common.
