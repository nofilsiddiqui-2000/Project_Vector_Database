# Where Are the Matches? Correlation-Aware Plan Selection for Filtered Vector Search

COEN 6317 (Vector Databases) course project, Concordia University, Fall 2026.
Team: Nofil Siddiqui ([@nofilsiddiqui-2000](https://github.com/nofilsiddiqui-2000)), Mustafa Ghouri.

**In one sentence:** filtered vector-search engines choose a search method from *how many* vectors pass
the filter; we show that *where* those vectors are relative to the query matters just as much, estimate it
cheaply from per-cluster summaries, and use it to pick a method per query. Across 5 datasets this is
1.14–2.22× faster than a planner that only knows the number of matches, at the same recall target (0.9).

Contents:
[1. What you need](#1-what-you-need) ·
[2. Install](#2-install-about-5-minutes) ·
[3. Check the install](#3-check-the-install-1-minute) ·
[4. Redo every figure and table from our saved results](#4-redo-every-figure-and-table-from-our-saved-results-2-minutes) ·
[5. Re-run everything from scratch](#5-re-run-everything-from-scratch-hours) ·
[6. Where everything is](#6-where-everything-is) ·
[7. How the project works](#7-how-the-project-works) ·
[8. Main results](#8-main-results) ·
[9. Troubleshooting](#9-troubleshooting) ·
[10. Status](#10-status)

---

## 1. What you need

| | Needed for sections 2–4 (figures from saved results) | Needed for section 5 (full re-run) |
|---|---|---|
| Python | **3.11 or newer** (we used 3.14.3) | same |
| Git | yes | yes |
| Disk | ~1 GB | **~35 GB** (datasets 14 GB, HNSW indexes 12 GB, results 1 GB, plus downloads) |
| RAM | 4 GB | **16 GB** (YouTube-8M: 1M × 1024 floats = 4 GB of vectors + a 4.4 GB graph) |
| Time | a few minutes | about **10 hours** for all 5 datasets on an 8-core laptop |
| Internet | to clone and `pip install` | ~8.5 GB of downloads |

Everything was run on Windows 11 (AMD Ryzen, 8 cores, 16 GB). The code is plain Python and also runs on
macOS / Linux; the only difference is how you activate the virtual environment (shown below).

All commands below are run **from the repository root** (the folder that contains this README),
**inside the virtual environment**.

## 2. Install (about 5 minutes)

### Option A: one command (recommended)

The install script finds Python, creates the virtual environment `.venv`, installs the exact package
versions we used, runs the tests and unpacks our saved results. It ends with `INSTALL OK.` or with
`INSTALL FAILED:` and the reason.

**Windows (PowerShell):**

```powershell
git clone https://github.com/nofilsiddiqui-2000/Project_Vector_Database.git
cd Project_Vector_Database
powershell -ExecutionPolicy Bypass -File install.ps1
.venv\Scripts\Activate.ps1
```

**macOS / Linux (or Git Bash on Windows):**

```bash
git clone https://github.com/nofilsiddiqui-2000/Project_Vector_Database.git
cd Project_Vector_Database
bash install.sh
source .venv/bin/activate
```

Then go straight to [section 4](#4-redo-every-figure-and-table-from-our-saved-results-2-minutes) and run
`python -m plots.make_all` (the script already did sections 3 and the unpack step of 4).
Running the script again is safe: it reuses `.venv` and keeps files you already have in `results/`.

### Option B: by hand

**Windows (PowerShell):**

```powershell
git clone https://github.com/nofilsiddiqui-2000/Project_Vector_Database.git
cd Project_Vector_Database
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux (bash or zsh):**

```bash
git clone https://github.com/nofilsiddiqui-2000/Project_Vector_Database.git
cd Project_Vector_Database
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

You know the environment is active when your prompt starts with `(.venv)`. Every time you open a new
terminal, `cd` into the folder and activate it again (the `Activate.ps1` / `source` line).

`requirements.txt` lists the minimum versions. The exact versions we used are in
`requirements-lock.txt`; if something behaves differently, install those instead:
`pip install -r requirements-lock.txt`.

## 3. Check the install (1 minute)

```bash
pytest
```

Expected last line: `122 passed, 2 skipped` (with no datasets downloaded; the 2 skipped tests
check the real datasets and run once you have prepared them in section 5).
Any `failed` or `error` means the install is broken: see [Troubleshooting](#9-troubleshooting).

## 4. Redo every figure and table from our saved results (2 minutes)

Our benchmark results (every recorded search: recall, time, distance computations) are saved in
`results_snapshot.zip` (~25 MB, in git). You do **not** need the datasets for this.

```bash
python scripts/results_snapshot.py unpack
python -m plots.make_all
```

- The first command extracts the zip into `results/` (it never overwrites files you already have).
- The second command regenerates every figure and table in about 30 seconds:
  - `results/figures/<name>.png` (for slides) and `<name>.pdf` (for the report)
  - `results/tables/<name>.txt` (readable) and `<name>.csv` (for the report)
- Only some parts: `python -m plots.make_all --only e6 tables` (parts: `architecture implementation e1 e2 e3 e4 e5 e6 e10 tables`).

To see the planner results in the terminal (no figures):

```bash
python -m planner.evaluate --dataset sift1m      # any of: sift1m deep1m glove100 yfcc1m yt8m1m
python -m bench.summarize --dataset sift1m --split test
python -m planner.transfer                       # leave-one-dataset-out (train on 4, test on the 5th)
python -m experiments.planner_rules              # mean rule vs share rule
```

These read `results/bench/` and take a few seconds each.

| Figure / table | What it shows | Script |
|---|---|---|
| `architecture` | the system: offline build, per-query estimate → plan → search | `plots/fig_architecture.py` |
| `implementation` | code modules and how they connect | `plots/fig_implementation.py` |
| `e1_winners` | fastest method per workload (selectivity × near/random/far) | `plots/fig_e1_winners.py` |
| `e2_recall_qps_<dataset>` | recall vs queries per second for every method and parameter | `plots/fig_e2_recall_qps.py` |
| `e3_correlation` | same selectivity, different location → different winner | `plots/fig_e3_correlation.py` |
| `e4_real_labels` | planners on real-label filters (trained on generated filters only) | `plots/fig_e4_real.py` |
| `e5_estimator` | estimated vs exact local selectivity | `plots/fig_e5_estimator.py` |
| `e6_planners`, `e6_transfer` | planner comparison; leave-one-dataset-out | `plots/fig_e6_planners.py` |
| `e10_nlist` | sensitivity to the number of clusters | `plots/fig_e10_params.py` |
| `t1_main` … `t9_nlist` | every report table (headline, real labels, transfer, share rule, estimator, build cost, distance counts, winners, E10) | `plots/tables.py` |

## 5. Re-run everything from scratch (hours)

Do this only if you want new measurements (different machine, changed code). Results from different
computers should not be mixed: the planner learns from measured times.

### 5.1 One dataset end to end

```bash
python scripts/run_pipeline.py sift1m
```

This runs four steps for the dataset; each prints what it does and how long it took:

| Step | What it does | Output | Time (our laptop) |
|---|---|---|---|
| `data` | download the raw files and convert them (skipped if `datasets/prepared/<name>/` exists) | `datasets/prepared/<name>/` | 5–30 min |
| `bench` | build HNSW (cached) and the filter-aware IVF, run all 33 search settings on 400 queries × every workload | `results/bench/<name>/*.csv`, `build.json`, `env.json` | 25 min (SIFT) – 1.5 h (YouTube-8M), plus the first HNSW build: 2 min – 23 min |
| `summarize` | fastest method per workload | `results/reports/<name>_summary.txt` | seconds |
| `evaluate` | train the planners on even query ids, replay them on odd ids | `results/reports/<name>_planner.txt`, `results/planner_<name>.json` | seconds |

The `bench` step can be stopped and restarted: a workload whose CSV already exists is skipped.
To redo a workload, delete its CSV. Useful options:

```bash
python scripts/run_pipeline.py sift1m deep1m glove100 yfcc1m yt8m1m     # all five, one after another
python scripts/run_pipeline.py deep1m --steps summarize evaluate          # only some steps
python scripts/run_pipeline.py sift1m --steps bench --methods prefilter ivf   # re-run some methods only
python scripts/run_pipeline.py sift1m --queries 100                       # quicker, noisier (default 400)
python scripts/run_pipeline.py yt8m1m --mmap                              # keep vectors on disk (low RAM)
python scripts/run_pipeline.py sift1m --steps bench --rebuild-hnsw        # rebuild HNSW to time its build
```

Datasets (names to use in commands):

| Name | Family | Vectors | Dim | Download | Real-label filters |
|---|---|---|---|---|---|
| `sift1m` | SIFT | 1,000,000 | 128 | 168 MB (FTP) | — |
| `deep1m` | Deep | 1,000,000 (first 1M of Deep1B) | 96 | 370 MB | — |
| `glove100` | GloVe | 1,183,517 (Twitter, 100-d) | 100 | 1.5 GB | word-frequency rank ranges |
| `yfcc1m` | YFCC | 1,000,000 (first 1M of YFCC-10M) | 192 | 1.1 GB | 1–2 tags (BigANN'23 queries) |
| `yt8m1m` | YouTube-8M | ~1,000,000 videos (mean RGB) | 1024 | 4.5 GB | the video's own classes |

Download and prepare without benchmarking: `python scripts/download_datasets.py all` (or `deep glove yfcc yt8m`),
`python scripts/download_sift1m.py`, then `python scripts/prepare_datasets.py all`.
`python scripts/summarize_datasets.py` prints a table of what is prepared. After preparing, `pytest` also runs
the ground-truth checks on every prepared dataset.

### 5.2 The cross-dataset experiments (after 5.1 for the datasets you want)

```bash
python -m planner.transfer --save results/reports/transfer.csv           # E6 transfer, seconds
python -m experiments.planner_rules                                       # share rule, seconds
python -m experiments.estimator_test --dataset glove100                   # E5 per-query estimates, minutes
python -m experiments.index_params run --datasets sift1m glove100         # E10, about 2 hours, resumable
python -m experiments.index_params report --datasets sift1m glove100      # E10 table, seconds
python -m plots.make_all                                                  # every figure and table
python scripts/results_snapshot.py pack                                   # refresh results_snapshot.zip for git
```

### 5.3 The two pilot experiments (Step 1 of the project)

```bash
python scripts/download_sift1m.py
python -m experiments.smoke_test          # random filters, ~10 min
python -m experiments.correlation_test    # near / random / far filters, ~15 min
```

Both compare pre-filter, HNSW post-filter and HNSW in-filter on SIFT1M and write to `results/smoke/` and
`results/correlation/`.

### Timing rules (so numbers stay comparable)

- Every search runs on **one CPU thread**. Index builds use all cores.
- Each setting runs over the whole query list after 5 untimed warm-up queries; the list is repeated
  3 times and the median time per query is kept.
- The ids that pass the filter are given to every method for free (as an attribute index would).
- Planner times always include the estimator's own cost.
- Close other heavy programs and keep the laptop plugged in on a "best performance" power plan:
  we saw 1.6–1.9× slower runs on battery / power-saving, for identical work.

## 6. Where everything is

```
data/          dataset loaders, generated attributes, filters, workloads, exact ground truth
index/         our filter-aware IVF index + selectivity estimators (ivf_summary.py)
baselines/     pre-filter, HNSW post-filter / in-filter, plain IVF (prefilter.py, strategies.py)
bench/         benchmark runner (runner.py), timing helpers (measure.py), summaries (summarize.py)
planner/       the planner (planner.py), replay evaluation (evaluate.py), leave-one-dataset-out (transfer.py)
experiments/   pilots (smoke_test, correlation_test), estimator test (E5), share rule, index parameters (E10)
plots/         one script per figure, tables.py, make_all.py; style.py holds the colours and labels
scripts/       download, prepare, run_pipeline, results_snapshot, progress_report
tests/         pytest tests (run: pytest)
docs/          proposal (LaTeX + slides), final report (docs/report: LaTeX + PDF), final talk
results_snapshot.zip   our saved results (section 4)
install.ps1, install.sh   one-command setup (section 2)
requirements.txt       minimum package versions; requirements-lock.txt: the exact ones we used
```

Not in git (made by the commands above): `datasets/`, `indexes/` (cached HNSW graphs), `results/`.

**If you want to change something:**

| To change | Edit |
|---|---|
| the 33 search settings (k′, efSearch, nprobe, budget values) | `K_PRIMES`, `EF_SEARCHES`, `NPROBES`, `BUDGETS` in `bench/runner.py` |
| HNSW M / efConstruction per dataset | `HNSW_M`, `HNSW_BY_DATASET` in `bench/runner.py` (YouTube-8M uses M=64, efC=500) |
| number of clusters (nlist), histogram bins | `bench/runner.py --nlist`, `index/ivf_summary.py` |
| planner levels, ratio classes, skip rule | `planner/planner.py` (`SELECTIVITY_EDGES`, `RATIO_CUTS`, `SKIP_LEVELS`) |
| recall target | `--target` on `run_pipeline.py`, `planner.evaluate`, `planner.transfer`; `TARGET` in `plots/style.py` |
| figure colours / labels | `plots/style.py` |

After a code change run `pytest` (and `ruff check .` if you have ruff) before committing.

## 7. How the project works

**The problem.** A filtered query asks for the 10 nearest vectors that also pass a filter
(e.g. `tag = beach AND year >= 2024`). There are several ways to answer it, and none is always best:

| Method | How | Fails when |
|---|---|---|
| pre-filter | exact distances to every matching vector | many vectors match (slow) |
| HNSW post-filter (k′) | normal graph search for k′ candidates, drop non-matching | few vectors match (need huge k′) |
| HNSW in-filter (efSearch) | graph search that only returns matching vectors | matches are far from the query |
| plain IVF (nprobe) | scan the nprobe nearest clusters, keep matching vectors | matches are not in the nearest clusters |
| **filter-aware IVF (budget)** — ours | visit clusters nearest-first, skip clusters whose summary says 0 matches, stop after ~budget matching vectors | — (slower than HNSW when matches are near) |

Engines like Milvus choose by **global selectivity** (the share of all vectors that match). Our pilot showed
that with the *same* 10% filter HNSW gets recall 1.0 when the matches are near the query and 0.0 when they
are far: the *location* of the matches matters.

**What we built.**

1. **Filter-aware IVF index** (`index/ivf_summary.py`): k-means with 1000 clusters (FAISS `IndexIVFFlat`),
   plus per-cluster label counts (sparse for YFCC's ~200K tags) and 64-bin equal-frequency histograms for
   numeric attributes. The summaries add 1.6–5% to the IVF index.
2. **Estimator:** global selectivity from the summaries (~0.005 ms), and **local selectivity** = the
   estimated share of matches in the query's 10 nearest clusters (0.04–0.16 ms). Their ratio says where the
   matches are: < 0.3 far, 0.3–1.4 random, > 1.4 near. Assumptions: AND clauses are independent inside a
   cluster; values are uniform inside a histogram bin.
3. **Planner** (`planner/planner.py`): a lookup table with 5 global-selectivity levels × 3 ratio classes.
   Each cell holds the cheapest (method, parameter) whose mean recall on the training queries of that cell
   is ≥ 0.9. Below ~0.3% global selectivity it skips the local estimate and uses pre-filter.

**How we test it.** Each dataset gets 15 generated workloads: selectivity 50%, 10%, 1%, 0.1%, 0.01% ×
matches *near* the query / *random* / *far*, with exactly that many matches, plus real-label workloads.
Every query is run with all 33 settings and recorded; planners are trained on even query ids and replayed
on odd ones. We compare: always pre-filter, a global-only planner (what engines do today), ours, and two
references that cannot be built in practice (best setting per workload, per-query oracle).

## 8. Main results

Test queries, recall target 0.9, mean milliseconds per query including the estimator
(`results/tables/t1_main.txt`):

| Dataset | always pre-filter | global-only planner | **ours (local-aware)** | best per workload (ref) | per-query oracle (ref) | ours vs global-only |
|---|---|---|---|---|---|---|
| SIFT1M | 11.95 | 1.78 | **1.16** | 1.13 | 0.89 | 1.54× |
| Deep1M | 9.70 | 3.63 | **1.63** | 1.60 | 1.48 | 2.22× |
| GloVe-100 | 9.09 | 4.63 | **2.49** | 2.45 | 1.64 | 1.86× |
| YFCC-1M | 16.0 | 3.44 | **2.47** | 2.45 | 1.89 | 1.39× |
| YouTube-8M | 47.0 | 10.83 | **9.47** | 9.26 | 6.27 | 1.14× |

- Ours is within 1–3% of knowing the best setting for each workload in advance; mean recall 0.96–0.98.
- On real-label filters (planner trained on generated filters only) ours is ~16× faster on GloVe and ~8×
  on YFCC than global-only. Weak spot: GloVe's 1% frequency-range filter reaches recall 0.82 (the
  "uniform inside a bin" assumption breaks at the rare-word end).
- The estimate puts 99–100% of queries in the same far/random/near class as the exact value.
- A planner learned on the other 4 datasets still beats global-only on the 5th; on YouTube-8M it needs
  a 20-query calibration to keep recall ≥ 0.9.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found / wrong version | install Python 3.11+ from python.org; on Windows tick "Add to PATH"; check with `python --version` |
| `ModuleNotFoundError: No module named 'faiss'` (or numpy, pandas…) | the virtual environment is not active: run the activate line from section 2, then `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'data'` / `'plots'` | you are not in the repository root; `cd` into the folder with this README. Run modules with `python -m plots.make_all`, not `python plots/make_all.py` |
| `no benchmark tables in results/bench/<name>` | run `python scripts/results_snapshot.py unpack` (section 4) or the pipeline (section 5) |
| `missing results/reports/transfer.csv` (or `planner_rules.csv`, `index_params.csv`) | unpack the snapshot, or run the commands in 5.2 |
| `pip install faiss-cpu` fails | your Python is too new or 32-bit for the available wheels; use 64-bit Python 3.11–3.14 |
| SIFT download hangs | it uses FTP (`ftp.irisa.fr`), which some networks block; try another network |
| `MemoryError` / the computer freezes on YouTube-8M | add `--mmap`, close other programs; it needs ~16 GB |
| times much slower than ours | power-saving mode or another heavy program; plug in, use the best-performance power plan |

## 10. Status

Done: data pipeline (5 datasets, generated + real-label workloads, exact ground truth), baselines,
filter-aware IVF + estimator, planner, all experiments (E1–E8, E10), independent code review, every
figure and table (`python -m plots.make_all`), final presentation and final report.

Proposal materials: [report source](docs/proposal/main.tex), [references](docs/proposal/refs.bib),
[slides](docs/Proposal_Presentation.pptx). Final report: [PDF](docs/report/COEN6317_Final_Report_Nofil_Mustafa.pdf), [LaTeX source](docs/report/COEN6317_Final_Report_Nofil_Mustafa.tex).
