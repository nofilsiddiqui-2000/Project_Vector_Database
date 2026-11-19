# Correlation-Aware Filtered Vector Search

COEN 6317 (Vector Databases) course project, Concordia University, Fall 2026.

> **Status:** datasets, baselines, the filter-aware IVF index, the selectivity estimator and the
> planner are implemented. Benchmarks are done on SIFT1M, Deep1M and GloVe-100 (generated
> workloads). YFCC and YouTube-8M benchmarks, real-label workloads and Docker are in progress.
> Everything runs locally from the command line (see "Running the experiments").

## Proposal materials

- [Proposal report source](docs/proposal/main.tex) and [references](docs/proposal/refs.bib)
- [Proposal presentation](docs/Proposal_Presentation.pptx) (five slides with speaker notes)

The proposal materials describe the current agreed scope for contributors.

## The problem

Many real vector-database queries combine similarity search with a filter, for example:

```sql
SELECT * FROM images
WHERE country = 'Canada' AND year >= 2024
ORDER BY distance(embedding, query_vector)
LIMIT 10;
```

Standard approximate nearest-neighbor (ANN) indexes such as HNSW and IVF don't handle this well
when the filter keeps only a small part of the data:

- **Pre-filtering** (filter, then exact search) is always correct but slow when many rows match.
- **Post-filtering** (ANN search, then filter) is fast but often returns too few correct results.
- **In-index filtering** (skip non-matching vectors during search) breaks down when the matching
  vectors are far from the query.

No single strategy is best for every query.

## What we aim to do

1. **Build a filter-aware IVF index** that stores a small summary of the attribute values in each cluster.
2. **Estimate local selectivity**: use those summaries to estimate how many matching vectors are
   *near the query*, not just how many exist in the whole database.
3. **Build a query planner** that uses this estimate to choose the best strategy for each query.
   It is a lookup table learned from benchmark runs, keyed on global selectivity and the
   local-to-global ratio.
4. **Evaluate it thoroughly** against existing approaches.

## Evaluation plan

- **Baselines:** pre-filter (exact), HNSW post-filter, HNSW in-filter (FAISS id selector),
  standard IVF filtering, and a planner that only knows the global selectivity.
  ACORN is discussed as related work; it is not in the pip FAISS package.
- **Datasets:** YFCC-10M, YouTube-8M, GloVe, SIFT, Deep (GIST as a backup)
- **What we vary:** filter selectivity (50%, 10%, 1%, 0.1%, 0.01%), how the filter relates to
  the query (matches near it, far from it, or random), search parameters, dataset size
- **Metrics:** Recall@10, latency (p50/p99), QPS, number of distance computations, index size,
  memory, build time

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_sift1m.py     # ~168 MB, saved to datasets/sift/
pytest                                # sanity checks
python -m experiments.smoke_test      # random filters, ~10 min
python -m experiments.correlation_test  # near / random / far filters, ~15 min
```

Both experiments compare pre-filter, HNSW post-filter and HNSW in-filter on SIFT1M at 50%, 10%,
1%, 0.1% and 0.01% selectivity. `smoke_test` uses random filters. `correlation_test` keeps the
number of matches the same but places them near the query, at random, or far from it. Results
and plots go to `results/`. The first run builds and caches an HNSW index in `indexes/`.

## Datasets

Five approved dataset families, each converted to one common format with filters and exact
ground truth. Every method is evaluated on the same subsets, queries and answers.

| Dataset | Family | Vectors | Dim | Labels |
|---|---|---|---|---|
| `sift1m` | SIFT | 1,000,000 | 128 | generated |
| `deep1m` | Deep | 1,000,000 (first 1M of Deep1B) | 96 | generated |
| `glove100` | GloVe | 1,183,517 (Twitter, angular) | 100 | real word-frequency rank + generated |
| `yfcc1m` | YFCC | 1,000,000 (first 1M of YFCC-10M) | 192 | real tags + official query filters + generated |
| `yt8m1m` | YouTube-8M | ~1,000,000 videos (mean RGB) | 1024 | real classes + generated |

```bash
python scripts/download_sift1m.py
python scripts/download_datasets.py all      # ~8.5 GB in total (Deep, GloVe, YFCC, YouTube-8M)
python scripts/prepare_datasets.py all       # writes datasets/prepared/<name>/
python scripts/summarize_datasets.py         # table of datasets and workloads
pytest                                       # includes ground-truth checks on every dataset
```

Every dataset gets 15 generated workloads (`gen_<random|near|far>_<selectivity>`) at 50%, 10%, 1%,
0.1% and 0.01% selectivity, with exactly that many matches per query:

- **random:** a range filter on a random attribute `u`.
- **near / far:** a label filter on `region` (k-means regions closest to or farthest from the
  query) AND a range filter on `u`.

Real-label workloads (`real_*`) use each dataset's own metadata:

- GloVe: the most frequent words.
- YFCC: the official 1–2 tag query filters.
- YouTube-8M: one or two of the query video's own classes.

Each workload has 1,000 queries and exact top-100 ground truth. `manifest.json` in each dataset
folder records the source, seeds and SHA-256 checksums.

## Running the experiments

Everything runs on your own computer from the repo root, inside the `.venv`.
One command runs the whole pipeline for a dataset: download + prepare (skipped if already
prepared), benchmark, summarize, and planner evaluation.

```bash
python scripts/run_pipeline.py sift1m                      # one dataset, all steps
python scripts/run_pipeline.py sift1m deep1m glove100       # several datasets
python scripts/run_pipeline.py deep1m --steps summarize evaluate   # only some steps
python scripts/run_pipeline.py sift1m --steps bench --methods prefilter ivf   # re-run some methods
```

- The benchmark step takes about 1 to 2 hours per dataset at 400 queries per workload
  (`--queries` changes this). It builds an HNSW index once and caches it in `indexes/`.
- Results go to `results/bench/<dataset>/<workload>.csv`, one file per workload. A workload that
  already has a CSV is skipped, so an interrupted run continues where it stopped. Delete the CSV
  (or pass `--methods`) to re-run it.
- Timing: every search runs on one CPU thread. Each configuration runs over the whole query list
  after a few untimed warm-up queries, the list is repeated 3 times (`--repeats`), and the median
  time per query is kept. The summary reports recall, QPS and p50/p95/p99 latency together.
- `results/bench/<dataset>/build.json` holds the build time and size of every index (HNSW, plain
  IVF, our summaries) and the memory use of the run; `env.json` holds the machine and library
  versions. `--rebuild-hnsw` rebuilds the cached HNSW index to time its construction.
- Summaries and planner results are printed and saved in `results/reports/`; the learned planner
  table goes to `results/planner_<dataset>.json`.
- `--mmap` keeps the vectors on disk instead of in RAM.
- `python scripts/progress_report.py` writes `progress_report.txt` (tests + benchmark status).

The single steps can also be run on their own:

```bash
python -m bench.runner --dataset sift1m --queries 400
python -m bench.summarize --dataset sift1m --split test
python -m planner.evaluate --dataset sift1m
python -m experiments.estimator_test --dataset sift1m   # estimated vs true local selectivity, every workload
python -m planner.transfer                              # leave-one-dataset-out: train on 4, test on the 5th
```

The benchmark runs every workload of a dataset by default: the 15 generated ones and the real-label
ones (GloVe word-frequency ranges, YFCC tag filters, YouTube-8M class filters). `planner.evaluate`
also reports a planner trained only on generated workloads and tested on the real-label ones.

## Tech stack

Python, NumPy, pandas, FAISS, hnswlib. Docker for reproducibility (planned).

## Repository layout

```
data/          dataset loaders, filters, generated attributes, workloads, ground truth
index/         our filter-aware IVF index (ivf_summary.py)
planner/       planner (planner.py) and replay evaluation (evaluate.py)
baselines/     pre-filter, HNSW post-filter / in-filter
bench/         benchmark runner and summaries
experiments/   pilot experiments and the estimator test
scripts/       download, prepare, run the full pipeline, progress report
tests/         pytest tests
```

## Milestones

- [x] Project proposal (1-page report + presentation)
- [x] Datasets, filters and ground truth ready
- [x] Baselines and benchmark harness (warm-up, repeats, latency percentiles and memory still to add)
- [x] Filter-aware index and planner
- [ ] Full experiments (3 of 5 datasets done)
- [ ] Final report + presentation
- [ ] Reproducibility (Docker, scripts, final README)

## Team

| Member | GitHub |
|---|---|
| Nofil Siddiqui | [@nofilsiddiqui-2000](https://github.com/nofilsiddiqui-2000) |
| Mustafa Ghouri | collaborator |
