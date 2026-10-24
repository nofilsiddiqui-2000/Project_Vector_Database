# COEN 6317 Project Plan: Filtered Vector Search (Topic A.5)

Source: `VDB_coen6317_project_description.pdf` (all 15 pages re-checked line by line).

---

## 0. The project in one paragraph

Real vector-database queries often combine "find the most similar vectors" with a filter
("...WHERE country = 'Canada' AND year >= 2024"). Standard ANN indexes (HNSW, IVF) break down
when the filter keeps only a small fraction of the data: post-filtering returns too few results
(low recall), and in-graph filtering gets lost because most neighbours are invalid. Pre-filtering
(brute force on the matching rows) is exact but slow when the filter keeps many rows.
**No single strategy wins at every selectivity.**

**Our contribution:** a *filter-aware IVF index* that stores lightweight per-cluster attribute
statistics, plus a *correlation-aware query planner* that uses those statistics to estimate the
**local selectivity** (how many matching vectors sit near *this* query, not just in the whole
database) and picks the cheapest strategy per query. We'll compare it with fixed pre-filter,
post-filter and in-filter strategies (HNSW and IVF) across 5 selectivity levels, 3 filter/query
correlation settings and 5 dataset families.

Working title: **"Where Are the Matches? Correlation-Aware Plan Selection for Filtered
Approximate Nearest-Neighbor Search"**

Why this is more than calling a library (the PDF forbids that alone): we design and build
(1) a new index structure (an IVF with per-cluster attribute summaries), (2) a selectivity
estimator, (3) a cost model and planner, and (4) a filtered-ground-truth and workload generator.
FAISS and hnswlib are used **only as baselines and as low-level distance kernels**.

---

## 1. Requirement checklist (every "must/should" in the PDF → how we meet it)

| # | Requirement (PDF section) | How we satisfy it | Where |
|---|---|---|---|
| R1 | Groups of 2–3 (§1) | Team of 2; roles in §6 | — |
| R2 | Go beyond calling an existing library / building an app (§1, §2, A.9) | Our own index structure, estimator, cost model and planner (§0) | Code, report §3 |
| R3 | A clear, meaningful technical problem (§2) | "No single filtered-search strategy wins; choosing per query needs local selectivity" | Proposal, report §1 |
| R4 | Study existing approaches *before* proposing (§2) | Literature review (§3 below) done in Phase 1 | Proposal "Related", report §2 |
| R5 | Non-trivial implementation (§2) | §4 architecture | Repo |
| R6 | Quantitative evaluation with metrics, datasets and **experimental variables** (§2) | Experiments E1–E8 (§5) | Report §5 |
| R7 | **At least 2 meaningful baselines** (§2, §4.1, §5.2.5, A.5) | We use 6: brute-force pre-filter, HNSW post-filter, HNSW in-filter, IVF in-filter, ACORN (FAISS), and a global-selectivity-only planner (ablation) | Report §5 |
| R8 | Analyse trade-offs and explain **why** (§2, §5.2.6) | Analysis section with distance-computation counts that explain *why* each method wins or loses | Report §6 |
| R9 | **≥ 5 dataset families** from the approved list (§3, §4.1) ⚠️ the final report says ≥ 3; we do 5 | YFCC, YouTube-8M, GloVe, SIFT, Deep (+ GIST as a spare) | Proposal, report §5 |
| R10 | Variants of the same dataset = 1 family (§3) | Each family counted once | — |
| R11 | Varied sizes, dimensions, domains and distributions (§3, "encouraged") | 100 to 1024 dims; image, text, video and descriptor domains; float32 and uint8 | Dataset table |
| R12 | Subsets allowed, but **every method uses the same subset, queries and ground truth** (§3) | Datasets frozen once in Phase 2; ground truth computed once and stored; every method reads the same files (with checksums) | Repo `data/` |
| R13 | **ACM proceedings template** for the proposal *and* the final report (§4) | Overleaf ACM `sigconf` from day 1 | Both PDFs |
| R14 | Proposal ≤ **1 page** with: problem, motivation, related approaches + how we differ, proposed approach, evaluation plan (datasets, baselines, metrics, variables, **≥5 families, ≥2 baselines**), anticipated difficulties (§4.1) | Proposal template in §7.1 has exactly these 6 headings | Proposal |
| R15 | Proposal talk ≈ **5 min, ≤ 5 slides**, recommended structure (§4.2) | Slide plan in §7.2 | Slides |
| R16 | Proposal talk needs **≥ 1 original figure**: components, inputs/outputs, data flow, index structure, query workflow, interactions (§4.2) | One self-drawn architecture diagram covering all six | Slide 3 |
| R17 | Final talk ≈ **10 min, ≤ 8 slides**: problem (~1), solution (2–3), implementation (~1), evaluation (2–3); focus on contribution, little background (§5.1) | Slide plan in §7.3 | Slides |
| R18 | Final report ≤ **6 pages excl. references**; appendix allowed; **publication quality, no typos or formatting issues** (§5.2) | Page budget in §7.4; 2 proofreading passes; Grammarly + LaTeX overflow check | Report |
| R19 | Report §1 Problem & Motivation | ✔ | Report |
| R20 | Report §2 Related Approaches **with citations** supporting baselines and design choices | ≥ 12 citations (§3 list) | Report |
| R21 | Report §3 Design, with an **original architecture/algorithm figure** | Figure 1 | Report |
| R22 | Report §4 Implementation: **modules, classes, functions, external libraries** + an **implementation-level figure** | Figure 2 (module/class diagram) + a table of libraries | Report |
| R23 | All figures created by us and **matching the real implementation** | Draw Fig 2 *after* the code freeze; check against the repo | Report |
| R24 | Report §5 Quantitative evaluation; **≥ 3 families** in the report (we show all 5) | E1–E8 | Report |
| R25 | Compare across **multiple datasets and parameters**, not one configuration (§5.2.5) | Sweeps over efSearch, nprobe, overfetch, selectivity, correlation, N | Report |
| R26 | **Report recall together with performance** (§5.2.5) | Every speed plot is a recall-vs-QPS curve or is paired with recall | Report |
| R27 | Pick the metrics that fit the question (§5.2.5, A.5) | Recall@10, latency (mean/p50/p99), QPS, #distance computations, index size, memory, build time, planner overhead and accuracy | Report |
| R28 | Analysis: trade-offs, unexpected behaviour, strengths/limitations, when it works well or poorly (§5.2.6) | Dedicated subsections, one per bullet | Report §6 |
| R29 | **2–4 project-specific lessons learned, backed by evidence** (§5.2.6) | Exactly 3, each pointing to a figure or table | Report §6 |
| R30 | **Contribution table** with each member's responsibilities; everyone does meaningful technical work (§5.2.7) | Each member owns code *and* writing (§6) | Report §7 |
| R31 | **GitHub link** in the report (§5.2.8) | Footnote on page 1 | Report |
| R32 | Repo: source, clear README, build/install steps, dependencies, run instructions, **scripts that reproduce the major experiments** (§5.2.8) | `README.md`, `requirements.txt`/`environment.yml`, `scripts/reproduce_all.sh`, one script per figure | Repo |
| R33 | Docker or automated install **strongly recommended** (§5.2.8) | `Dockerfile` + `make setup` | Repo |
| R34 | A.5: study **filter selectivity at 50 %, 10 %, 1 %, 0.1 %, 0.01 %** | E1 uses exactly these 5 levels | Report |
| R35 | A.5: metrics recall@k, latency, throughput, #distance computations, index size, memory, build time | All 7 reported | Report |
| R36 | A.5: datasets with labels/metadata (YFCC, YouTube-8M, LAION) are "particularly appropriate" | We use 2 real-label datasets (YFCC, YouTube-8M) | Report |
| R37 | A.5 approaches listed (pre-/post-filter, graph-based filtered index, partitioning by attributes, filter-aware construction/traversal, multiple indexes, adaptive execution, range filters, multi-label) | We cover pre, post, in-graph (filter-aware traversal), ACORN (filter-aware construction), partition statistics, adaptive execution, **range** filters (E6) and **multi-label AND** filters (E6) | Report |

---

## 2. Things the PDF does NOT tell you: ask the professor **this week**

These are the only things that could force a change of plan. Email the professor or ask in
class before writing the proposal.

1. **5 or 3 dataset families?** §3 and §4.1 say ≥ 5; §5.2 says ≥ 3 in the report. *Our plan uses 5,
   so we're safe either way.* Still worth confirming.
2. **Synthetic attributes:** only YFCC, YouTube-8M and LAION (and partly Cohere and GloVe) come with
   real metadata. For SIFT and Deep we have to *generate* attributes. The PDF doesn't forbid this,
   and it's standard practice in the papers (ACORN, Filtered-DiskANN, NHQ), but confirm
   "synthetic attributes with controlled selectivity and correlation on SIFT/Deep are acceptable."
   **This is the single most important question.**
3. **Deadlines:** the PDF has none. Get the dates for the proposal, proposal talk, final talk and
   final report.
4. **Talk length and slide limits** are "subject to change after DNE." Re-check after the drop deadline.
5. **Does the 1-page proposal include references?** If unclear, fit everything, references included, on one page.
6. **Is using FAISS/hnswlib for baselines and distance kernels OK** as long as the index, estimator
   and planner are our own? (Almost certainly yes; one sentence of confirmation removes the risk.)
7. **Public repo, or private with the professor added?**
8. **Topic overlap:** if another group also picks A.5, does the professor want the topics differentiated?

---

## 3. Related work to read and cite (Phase 1)

Must-cite (these are also our baselines and design justifications):
- **HNSW**: Malkov & Yashunin, TPAMI 2018
- **IVF / PQ**: Jégou et al., TPAMI 2011; **FAISS**: Douze et al., 2024 ("The Faiss library")
- **Filtered-DiskANN**: Gollapudi et al., WWW 2023
- **ACORN**: Patel et al., SIGMOD 2024 (predicate-agnostic filtered HNSW; implemented in FAISS)
- **NHQ**: Wang et al., NeurIPS 2023 (hybrid queries)
- **Milvus**: Wang et al., SIGMOD 2021 (cost-based strategy selection for attribute filtering)
- **AnalyticDB-V**: Wei et al., VLDB 2020 (hybrid query plans)
- **CAPS**: Gupta et al., 2023 (partitioning by attributes)
- **SeRF** (range-filtered ANN): Zuo et al., SIGMOD 2024
- **BigANN NeurIPS'23 filtered track**: Simhadri et al., 2024 (source of YFCC-10M)
- **iRangeGraph / window filters** (range filtering), optional
- **Big-ANN / ANN-Benchmarks** (Aumüller et al.) for evaluation methodology

How we differ (one sentence for the proposal): *existing planners (Milvus, AnalyticDB-V) estimate
**global** selectivity, but whether in-index filtering works depends on **local** selectivity
around the query, i.e. how the filter correlates with the query vector. We estimate local
selectivity cheaply from per-cluster attribute summaries.*

---

## 4. System design (what we build)

```
            ┌──────────────── offline (build) ────────────────┐
 vectors ──►│ k-means → IVF lists                             │
 attributes►│ per-cluster summaries: label counts / bitmaps,  │──► Filter-Aware IVF Index
            │ min/max + equi-depth histogram for numeric attrs│
            │ (optional) HNSW over the same vectors            │
            └──────────────────────────────────────────────────┘

 query (q, filter, k)
      │
      ▼
 ┌─────────────────┐   global sel. s_g    ┌─────────────────┐
 │ Selectivity     │  local sel. s_l(q)   │ Cost model      │  calibrated once per
 │ estimator       │ ───────────────────► │ (est. #dist,    │  dataset by a micro-
 │ (cluster stats) │                      │  est. latency)  │  benchmark
 └─────────────────┘                      └────────┬────────┘
                                                   ▼ choose argmin cost s.t. recall target
          ┌──────────────┬───────────────┬────────────────┬──────────────────┐
          ▼              ▼               ▼                ▼                  ▼
   Pre-filter       IVF-filtered     HNSW in-filter   HNSW post-filter   (cluster skip:
   brute force      scan (skips      traversal        with adaptive      clusters with 0
   on matching ids  empty clusters)                   overfetch k/s_l    matches never read)
          └──────────────┴───────────────┴────────────────┘
                                   ▼
                           top-k results + stats (#dist, latency)
```

Components (also the module layout of the repo):

| Module | What it does | Built by us? |
|---|---|---|
| `data/` loaders | Read fvecs/bvecs/fbin/u8bin/npy, subsetting, normalisation | ✔ |
| `attrs/` | Real-label parsing (YFCC, YT-8M) + synthetic attribute generator with controlled **selectivity** and **correlation** (uncorrelated / positive / negative) | ✔ |
| `groundtruth/` | Exact filtered top-k for every (query, filter) via GPU/CPU brute force; saved once | ✔ |
| `index/fa_ivf` | Filter-aware IVF: lists + per-cluster attribute summaries; filtered scan with cluster skipping | ✔ (C++ via pybind11 or Numba for speed) |
| `planner/estimator` | Global and local selectivity estimates | ✔ |
| `planner/cost_model` | Predicts cost per strategy; calibrated per dataset | ✔ |
| `planner/planner` | Picks a strategy and its parameters (nprobe, ef, overfetch) | ✔ |
| `baselines/` | Wrappers: FAISS brute force on a subset, FAISS/hnswlib HNSW with `IDSelector`/filter functor, FAISS IVF with `IDSelector`, FAISS ACORN | wrappers only |
| `bench/` | Runner, timing (single thread, warm-up, 3 repeats), memory measurement, CSV output | ✔ |
| `plots/` | One script per figure in the report | ✔ |

**Fallback if C++ gets painful:** implement `fa_ivf` scanning in Numba. It's still our own code,
and we report it honestly as "Numba-JIT".

---

## 5. Datasets and experiments

### 5.1 Datasets (5 families + 1 spare)

| Family | Variant we use | Dim | Size used | Attributes | Why |
|---|---|---|---|---|---|
| **YFCC** | YFCC-10M (BigANN NeurIPS'23 filtered track) | 192 (uint8) | 1M subset (+10M if time allows) | **Real** multi-label tags; real query filters | Gold-standard filtered benchmark |
| **YouTube-8M** | Video-level features | 1024 | ~1M (subset of shards) | **Real** multi-labels (3,862 classes) | Real labels, high dimension |
| **GloVe** | GloVe-100 | 100 | 1.18M | Word **frequency rank** (real, numeric → range filters) + synthetic categories | Text domain, angular distance, natural range attribute |
| **SIFT** | SIFT1M (+ SIFT10M for scalability) | 128 | 1M / 10M | Synthetic | Classic benchmark, scalability study |
| **Deep** | Deep1M (+ Deep10M) | 96 | 1M / 10M | Synthetic | Different distribution, scalability |
| *GIST (spare)* | GIST1M | 960 | 1M | Synthetic | Backup if YT-8M download fails |

Synthetic attribute protocol (in the report, for reproducibility):
- **Uncorrelated:** each vector gets a random label; label frequencies set so a filter keeps exactly 50/10/1/0.1/0.01 %.
- **Positively correlated:** labels assigned by k-means region, so a query's filter tends to match vectors near it.
- **Negatively correlated:** the query's filter matches vectors in *far* regions (worst case for HNSW in-filter).
- Fixed random seed; the attribute files go in the repo or are regenerated by a script.

At 0.01 % of 1M = 100 matching vectors there are still ≥ 10 valid neighbours for k = 10. ✔

### 5.2 Methods compared
1. **PRE**: exact brute force on matching ids (recall = 1.0, slow at high selectivity)
2. **POST-HNSW**: HNSW search with k' = k·α, then filter (sweep α)
3. **IN-HNSW**: HNSW traversal that skips invalid nodes (FAISS `IDSelector` / hnswlib filter)
4. **IN-IVF**: FAISS IVF with `IDSelector`
5. **ACORN-γ**: FAISS ACORN (state-of-the-art filtered graph)
6. **FA-IVF (ours)**: filter-aware IVF alone
7. **Planner-Global (ablation)**: our planner using global selectivity only
8. **Planner-Local (ours, full)**
9. **Oracle**: best strategy per query, chosen after the fact (an upper bound, not a method)

### 5.3 Experiments

| ID | Question | Vary | Datasets | Main plot |
|---|---|---|---|---|
| E1 | How does each method behave as selectivity drops? | selectivity ∈ {50, 10, 1, 0.1, 0.01}% | all 5 | QPS @ recall ≥ 0.9 vs selectivity (crossover plot) |
| E2 | Recall/speed trade-off | efSearch, nprobe, α (overfetch) | all 5 | Recall@10 vs QPS curves per selectivity |
| E3 | Effect of filter/query **correlation** | uncorrelated / positive / negative | SIFT, Deep, GloVe | Recall-QPS per correlation; Planner-Global vs Local |
| E4 | Is the planner accurate and cheap? | — | all 5 | % queries where planner = oracle; latency regret vs oracle; planner overhead (µs) |
| E5 | Index cost | — | all 5 | Table: build time, index size, peak memory, size of the summaries |
| E6 | Richer predicates | range (GloVe frequency, synthetic year), multi-label AND (YFCC, YT-8M) | GloVe, YFCC, YT-8M | Recall-QPS |
| E7 | Scalability | N ∈ {100K, 1M, 10M} | SIFT, Deep | Latency and memory vs N |
| E8 | Why? (explanatory) | — | 2 representative | **#distance computations** per method vs selectivity |

Measurement rules (written into the report's "Experimental Setup"):
- Same machine, CPU model, RAM and OS reported; **single thread** for latency, all threads for QPS (state which).
- Warm-up run, then 3 repeats; report mean and p50/p99; error bars or std.
- Same subset, query set (e.g. 1,000–10,000 queries) and ground-truth file for every method (R12).
- k = 10 (also k = 100 for one dataset).
- Peak RSS via `psutil`/`/usr/bin/time -v`; index size = serialized bytes.
- Every number in the paper is produced by a script in `scripts/`.

---

## 6. Team roles (two-person team; each person codes AND writes)

| Area | Person A | Person B |
|---|---|---|
| Data loaders, attributes, ground truth | ★ | |
| Baseline wrappers (FAISS/hnswlib/ACORN) | ★ | |
| Benchmark runner + plots | ★ | |
| FA-IVF index (core C++/Numba) | | ★ |
| Estimator + cost model + planner | | ★ |
| Docker, README, reproduce scripts | | ★ |
| Report: §1–2, §5 | ★ | |
| Report: §3–4 + Figs 1–2, §6 | | ★ |
| Slides | both | both |
Keep a running log of who did what (git history helps) for the contribution table (R30).

---

## 7. Deliverables: exact templates

### 7.1 Proposal (1 page, ACM `sigconf`), with these six headings and nothing else
1. **Problem Statement**: 2–3 sentences.
2. **Motivation and Relevance**: filtered queries are everywhere (e-commerce, image search, RAG with access control); recall collapses at low selectivity.
3. **Related Approaches**: pre/post/in-filter, ACORN, Filtered-DiskANN, Milvus/AnalyticDB-V planners; *how we differ*: local selectivity via cluster summaries; not just applying a library.
4. **Proposed Approach**: FA-IVF + estimator + cost model + planner (a mini version of Fig 1 if it fits).
5. **Evaluation Plan**: **5 named families** (YFCC, YouTube-8M, GloVe, SIFT, Deep); **named baselines** (PRE, POST-HNSW, IN-HNSW, IN-IVF, ACORN); metrics (recall@10, latency p50/p99, QPS, #dist, index size, memory, build time); variables (selectivity 50→0.01 %, correlation, ef/nprobe/α, N).
6. **Anticipated Difficulties**: large downloads (YT-8M, YFCC); exact filtered ground truth cost; fair timing across Python/C++; cost-model calibration; very low selectivity giving < k results.

### 7.2 Proposal talk (≤ 5 slides, ~5 min)
1. Problem + motivation (example SQL query; a toy plot of recall collapsing)
2. Background: the 3 strategies and why none wins
3. **Original figure:** our architecture (components, inputs/outputs, data flow, index structure, query workflow, interactions; tick all six from §4.2)
4. Method: local-selectivity estimation + planner
5. Evaluation plan + difficulties

### 7.3 Final talk (≤ 8 slides, ~10 min)
1. Problem (1)
2–4. Solution: architecture, FA-IVF index, planner/cost model (3)
5. Implementation: module figure, libraries, LOC (1)
6–8. Evaluation: crossover plot (E1), correlation result (E3), planner accuracy + costs (E4/E5) (3)
(Lessons learned go as one line on slide 8. Minimal background.)

### 7.4 Final report (≤ 6 pages + references + optional appendix)
Page budget:
- Abstract + §1 Problem & Motivation: 0.6 p
- §2 Related Approaches (cited): 0.6 p
- §3 System Design + **Fig 1 (architecture)**: 1.0 p
- §4 Implementation + **Fig 2 (module/class diagram)** + library table: 0.7 p
- §5 Experimental Evaluation (setup, datasets table, 4–5 plots): 2.0 p
- §6 Analysis & Lessons Learned (trade-offs, unexpected behaviour, strengths/limitations, when it works well or poorly, **3 lessons**): 0.8 p
- §7 Contribution table: 0.2 p
- §8 Availability: **GitHub link** + "all results reproducible via `scripts/reproduce_all.sh`": 0.1 p
- Appendix: extra plots for the remaining datasets

Quality pass: vector-PDF figures with readable fonts, consistent colours per method across all plots,
no overfull boxes, spell-check, every figure referenced in the text, numbers in the text match the plots.

---

## 8. Game plan in batches

> Deadlines aren't in the PDF. Fill them in once known. Durations assume ~8–10 weeks in total.

**Batch 0: Lock it in (days 1–3)**
- [ ] Form the team; create the GitHub repo, Overleaf ACM project and a shared folder
- [ ] Send the professor the §2 questions (especially #2, synthetic attributes)
- [ ] Get all deadlines and put them on a calendar

**Batch 1: Read and propose (week 1, due before the proposal deadline)**
- [ ] Each person reads 3–4 papers from §3; one paragraph of notes each
- [ ] Download SIFT1M, GloVe-100 and Deep1M (small and fast); start the YFCC-10M and YT-8M downloads
- [ ] **Smoke test:** HNSW post-filter vs pre-filter on SIFT1M at 1 % selectivity, to prove the problem exists (a real plot for the proposal slides)
- [ ] Write the 1-page proposal (§7.1); check all 6 headings, 5 families, ≥ 2 baselines
- [ ] Draw the original figure (draw.io/TikZ) and make 5 slides (§7.2); rehearse to 5:00

**Batch 2: Data foundation (week 2)**
- [ ] Loaders for all formats; freeze the subsets (save ids plus checksums)
- [ ] Attribute generator (uncorrelated/positive/negative; 5 selectivities); real-label parsers
- [ ] Filtered ground truth for every (dataset × filter config); store as `.npy`
- [ ] Unit tests: selectivity hits its target ±1 %; ground truth verified on a small sample with NumPy

**Batch 3: Baselines + benchmark harness (week 3)**
- [ ] Wrappers for PRE, POST-HNSW, IN-HNSW, IN-IVF, ACORN
- [ ] Runner: timing, repeats, memory, #distance computations (FAISS `hnsw_stats`/our counters), CSV
- [ ] First full baseline sweep on SIFT1M → first versions of the E1/E2 plots

**Batch 4: Our method (weeks 4–5)**
- [ ] FA-IVF index + per-cluster summaries + cluster-skipping filtered scan
- [ ] Global and local selectivity estimator; check estimate vs true value (a plot in itself)
- [ ] Cost model + calibration micro-benchmark; planner; oracle
- [ ] Correctness tests (planner results = ground truth when PRE is chosen, etc.)

**Batch 5: Full experiments (weeks 6–7)**
- [ ] Run E1–E8 on all datasets with `scripts/run_E*.sh` (overnight runs; log everything)
- [ ] Generate all figures from CSVs with `plots/`
- [ ] Investigate anything surprising; *negative results are fine if explained* (PDF §2)

**Batch 6: Write (week 7–8, overlapping with batch 5)**
- [ ] Report sections per §7.4; Fig 2 drawn from the **final** code
- [ ] 3 lessons learned, each tied to a figure
- [ ] Contribution table
- [ ] Two full proofreading passes by *different* teammates; confirm ≤ 6 pages

**Batch 7: Reproducibility + final talk (week 8–9)**
- [ ] Dockerfile; `make setup`; `scripts/download_data.sh`; `scripts/reproduce_all.sh`
- [ ] README: overview, install, dependencies, data download, how to run each experiment, expected runtime, hardware used
- [ ] **Fresh-clone test:** a teammate follows the README on a clean machine/container and reproduces one figure
- [ ] 8 slides (§7.3); rehearse to 10:00; prepare answers for likely questions

**Final check before submitting**: walk through the §1 checklist (R1–R37) and tick every row.

---

## 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| YouTube-8M is too large or slow to download | Use a few shards (~1M videos); if it still fails, swap in **GIST1M** or **Cohere Wikipedia** (both approved) |
| YFCC-10M too heavy | 1M subset; recompute ground truth on the subset (allowed, R12) |
| Professor rejects synthetic attributes | Use real-metadata families only: YFCC, YouTube-8M, LAION, Cohere (language/title metadata), GloVe (frequency); that's still 5 |
| Not enough RAM for 10M | Scalability study on 100K/1M/5M only (PDF allows subsets) |
| C++ binding issues | Numba implementation |
| Planner doesn't beat the best fixed strategy | Still a valid result: show it is close to the oracle across *all* settings while every fixed strategy fails somewhere; explain why (PDF: negative results are OK if analysed) |
| Unequal contribution | Clear ownership in §6 plus git history |

---

## 10. Gaps in the proposal idea and how this plan closes them

1. *"A planner over FAISS calls might look like 'just calling a library'."* → Added our own index
   structure (FA-IVF with summaries) and the local-selectivity estimator; FAISS is only a baseline.
2. *"Most approved datasets have no attributes."* → Two real-label families, plus GloVe's real
   frequency attribute, plus a documented synthetic protocol; confirmed with the professor (§2 Q2).
3. *"Selectivity alone doesn't explain failures."* → Added the correlation dimension (E3), which is
   where the method is new.
4. *"Speed numbers without recall are meaningless."* → Every result is a recall–QPS pair (R26).
5. *"Explain why."* → #distance-computation counts (E8) give the mechanism behind each result.
6. *"A ≥ 2-baseline minimum is risky if one is weak."* → 5 external baselines + an ablation + an oracle.
