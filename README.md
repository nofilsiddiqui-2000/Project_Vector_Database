# Correlation-Aware Filtered Vector Search

COEN 6317 (Vector Databases) course project, Concordia University, Fall 2026.

> **Status:** dataset preparation and initial SIFT baseline experiments are implemented.
> The proposed index extension, estimator, and query planner are planned work.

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
3. **Build a query planner** that uses this estimate and a cost model to choose the best
   strategy for each query.
4. **Evaluate it thoroughly** against existing approaches.

## Evaluation plan

- **Baselines:** pre-filter (exact), HNSW post-filter, HNSW in-filter, IVF in-filter, ACORN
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

## Planned tech stack

Python, NumPy, FAISS, hnswlib, plus C++ (pybind11) or Numba for our index. Docker for reproducibility.

## Planned repository layout

```
data/        dataset loaders, attribute generation, ground truth
index/       our filter-aware IVF index
planner/     selectivity estimator, cost model, planner
baselines/   wrappers for FAISS / hnswlib / ACORN
bench/       benchmark runner
plots/       scripts that produce the report figures
scripts/     download data and reproduce experiments
```

## Milestones

- [ ] Project proposal (1-page report + presentation)
- [ ] Datasets, filters and ground truth ready
- [ ] Baselines and benchmark harness
- [ ] Filter-aware index and planner
- [ ] Full experiments
- [ ] Final report + presentation
- [ ] Reproducibility (Docker, scripts, final README)

## Team

| Member | GitHub |
|---|---|
| Nofil Siddiqui | [@nofilsiddiqui-2000](https://github.com/nofilsiddiqui-2000) |
| _Teammate_ | _TBD_ |
