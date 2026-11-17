# Where Are the Matches? Correlation-Aware Plan Selection for Filtered Vector Search

Nov 17, 2026 · @Mustafa

Draft of the COEN 6317 final report (ACM format, 6 pages). Numbers come from our benchmark runs on SIFT1M, Deep1M and GloVe-100.

## Abstract

Filtered vector search returns the nearest vectors that also satisfy an attribute filter, and no single method is fastest: the best one depends on how many vectors match and on where they sit relative to the query. We measure pre-filter, post-filter, in-filter HNSW and two IVF variants on SIFT1M, Deep1M and GloVe-100 with 15 generated workloads each (matches near, random or far from the query; 50% to 0.01% selectivity). We then add per-cluster attribute summaries to an IVF index and use them to estimate the local selectivity around each query in about 0.4 ms. A lookup-table planner built on global selectivity and the local-to-global ratio picks a method per query. At a target recall of 0.9 it is 2.6 to 3.1 times faster than always pre-filtering, and 2.3 to 2.6 times faster than a planner that knows only global selectivity on Deep1M and GloVe-100, reaching the target on 92% to 97% of test queries.

## 1. Introduction

A filtered vector query asks for the k nearest vectors to a query among only those whose attributes satisfy a predicate, for example "the ten most similar product photos priced under 50 dollars". Production systems answer it in one of three ways. Pre-filtering finds the matching vectors first and searches only those, which is exact but slow when many vectors match. Post-filtering runs an ordinary approximate search and discards non-matches, which is fast but loses recall when few of the retrieved vectors match. In-filtering applies the predicate during the graph or index traversal.

The usual rule of thumb picks the method from the selectivity, the fraction of the database that matches. Our central claim is that selectivity alone is not enough. Two filters with the same selectivity behave very differently depending on whether the matches lie close to the query (the attribute is correlated with the embedding) or far from it. In our SIFT1M tests at 10% selectivity, the best method for near matches reaches about 3,400 queries per second, while the best method that reaches the same recall for far matches reaches about 43.

We therefore ask three questions. (1) How much does the best method change with the location of the matches? (2) Can a small per-cluster attribute summary estimate the local selectivity around a query cheaply enough to be useful? (3) Does a planner that uses that estimate beat one that knows only the global selectivity?

Our contributions are:

- A benchmark of five filtered-search methods on three embedding families with generated near, random and far workloads at five selectivities, with exact ground truth.
- A filter-aware IVF index whose per-cluster summaries give global and local selectivity estimates in 0.05 to 0.5 ms per query, and a match-budget probing rule that reaches far-away matches where standard IVF filtering cannot.
- A learned lookup-table planner keyed on global selectivity and the local-to-global ratio, evaluated against global-only and fixed baselines, including transfer between datasets.

## 2. Methods compared

All methods return the 10 nearest matching vectors under L2 distance and run on one CPU thread with FAISS.

- **Pre-filter.** The matching ids come from an attribute index, which we do not time, and the query is compared only against those vectors. It is exact. For many matches it scans the vector array once with a FAISS ID selector; for few matches it gathers them first.
- **Post-filter.** HNSW (M=32, efConstruction=200) retrieves k' candidates, and non-matches are dropped. We sweep k' from 10 to 2,000.
- **In-filter.** FAISS HNSW search with an ID selector, swept over efSearch. FAISS applies the selector to results rather than skipping graph nodes, so this is a weak form of in-filtering and not a full graph-aware method such as ACORN.
- **Plain IVF (ivf\_plain).** 1,000 k-means clusters; scan the nprobe nearest clusters and keep the matches, swept over nprobe.
- **Filter-aware IVF (ivf).** The same clusters plus attribute summaries (Section 3). It skips clusters that hold no matches and keeps visiting clusters, nearest first, until about B matching vectors are expected, with B swept from 30 to 300,000. Counting expected matches instead of clusters is what lets it reach matches that are far from the query.

## 3. System design

The index is built once: vectors are clustered into 1,000 k-means cells and each cell stores a small summary of its attributes (label counts for categorical attributes, equal-frequency histograms for numeric ones). At query time the planner makes a cheap global estimate, stops early for very selective filters, and otherwise estimates the local selectivity from the 10 nearest clusters. The ratio of local to global selectivity (below 0.3 for far-like, 0.3 to 1.4 for random-like, above 1.4 for near-like) and the global selectivity level pick a cell of a lookup table learned from training queries, which names the method and its setting.

&#91;embedded content: system design - offline index and per-query planning\]

Within a cluster, clauses of a filter are assumed independent. For a label attribute with at most one label per vector, expected matches are the sum of the label counts; with several labels per vector they combine as one minus the product of the complements; for an "all of these labels" clause they multiply.

## 4. Experimental setup

**Datasets.** SIFT1M (128 dimensions, 1M base vectors), Deep1M (96 dimensions, the first 1M vectors of Deep1B) and GloVe-100 (100-dimensional Twitter word vectors, about 1.18M base vectors after 10,000 are held out as queries, length-normalized so L2 order equals angular order). The three differ in modality and in how clustered the vectors are.

**Attributes and workloads.** Every base vector gets a `region` label (its cell in a separate 1,000-cluster k-means, with its own seed so it is not the index's own clustering) and a uniform random number `u`. A workload fixes the filter type and the exact number of matches:

- *Random:* `u <= t`, so matches are spread evenly.
- *Near:* `region IN (the regions closest to the query) AND u <= t`.
- *Far:* the same with the regions farthest from the query.

There are 15 workloads per dataset (3 types by selectivity 50%, 10%, 1%, 0.1% and 0.01%). Each query's filter matches exactly round(n times selectivity) vectors, and ground truth is the exact top 100 under the filter, computed by brute force.

**Queries and split.** SIFT1M uses 400 queries per workload and Deep1M and GloVe-100 use 200. Even-numbered queries train the planner and odd-numbered queries test it, so every planner result below is on queries it never saw.

**Metrics.** Recall@10 against the exact filtered top 10, and queries per second (the inverse of mean time per query, single thread). A method is reported at its fastest setting whose mean recall is at least 0.9.

**Setup.** FAISS (faiss-cpu) on a Google Colab CPU runtime; HNSW with M=32 and efConstruction=200; IVF with 1,000 clusters and 64-bin histograms for numeric attributes. Planner estimation time is counted in its query time.

## 5. Results

### 5.1 The best method depends on where the matches are

Table 1 lists, for each workload, the fastest configuration whose mean recall is at least 0.9, with its queries per second (test queries). At 10% selectivity on SIFT1M the best method for near matches runs at 3,397 QPS (in-filter), while the best for far matches runs at 43 (pre-filter). The same pattern holds on Deep1M (4,906 QPS with post-filter against 35) and GloVe-100 (3,519 against 33). Pre-filter wins every workload at 0.01% selectivity and most at 0.1%.

| Selectivity | Dataset | Matches near | Matches random | Matches far |
| --- | --- | --- | --- | --- |
| 50% | SIFT1M | infilter 3,761 | infilter 2,739 | ivf 22 |
| 50% | Deep1M | post 4,314 | infilter 3,815 | prefilter 17 |
| 50% | GloVe-100 | post 4,759 | infilter 4,323 | prefilter 14 |
| 10% | SIFT1M | infilter 3,397 | infilter 1,822 | prefilter 43 |
| 10% | Deep1M | post 4,906 | infilter 2,638 | prefilter 35 |
| 10% | GloVe-100 | post 3,519 | ivf\_plain 3,444 | prefilter 33 |
| 1% | SIFT1M | infilter 3,166 | ivf\_plain 1,832 | ivf 218 |
| 1% | Deep1M | post 3,723 | ivf\_plain 1,443 | ivf 163 |
| 1% | GloVe-100 | post 3,447 | ivf\_plain 2,816 | prefilter 330 |
| 0.1% | SIFT1M | infilter 2,243 | prefilter 5,564 | prefilter 3,004 |
| 0.1% | Deep1M | prefilter 2,295 | prefilter 3,365 | prefilter 2,388 |
| 0.1% | GloVe-100 | infilter 3,506 | prefilter 3,195 | prefilter 2,711 |
| 0.01% | SIFT1M | prefilter 7,560 | prefilter 16,681 | prefilter 11,627 |
| 0.01% | Deep1M | prefilter 5,580 | prefilter 9,280 | prefilter 7,378 |
| 0.01% | GloVe-100 | prefilter 8,727 | prefilter 9,347 | prefilter 8,313 |

*Table 1. Fastest configuration reaching mean recall 0.9 per workload, with QPS (test queries).*

### 5.2 Summaries help when matches are far away

Standard IVF filtering (`ivf_plain`) never reaches recall 0.9 on far workloads, because the nearest clusters hold no matches. The filter-aware IVF does on SIFT1M and Deep1M at every selectivity (from 22 QPS at 50% to about 2,000 QPS at 0.01% on SIFT1M), and on GloVe-100 from 10% selectivity down. It also beats pre-filter for far matches at 1% selectivity on SIFT1M (218 against 80 QPS) and Deep1M (163 against 89). For near and random matches at 10% and above, plain IVF is as fast or faster, so the summaries earn their cost only for far or scattered matches.

### 5.3 A local-aware planner beats a global-only planner

Table 2 compares planners on the test queries. The local-aware planner chooses by selectivity level and the local-to-global ratio, and its time includes the estimator. On Deep1M and GloVe-100 it is 2.3 and 2.6 times faster than the global-only planner. On SIFT1M the two have similar mean time, but the global-only planner reaches the target on 92.6% of queries against 94.0%, because it must choose one configuration for all three filter types. At 10% to 50% selectivity with near or random matches, the local-aware planner runs at about 1,000 to 1,900 QPS where the global-only planner runs at 15 to 140.

| Dataset | Planner | Mean recall | Queries with recall at least 0.9 | Mean ms per query |
| --- | --- | --- | --- | --- |
| SIFT1M | Always pre-filter | 1.000 | 100% | 17.2 |
| SIFT1M | Global-only planner | 0.974 | 92.6% | 5.8 |
| SIFT1M | Local-aware planner | 0.975 | 94.0% | 5.5 |
| SIFT1M | Local-aware, trained on the other two datasets | 0.950 | 86.0% | 6.0 |
| Deep1M | Always pre-filter | 1.000 | 100% | 17.7 |
| Deep1M | Global-only planner | 0.983 | 95.1% | 15.6 |
| Deep1M | Local-aware planner | 0.972 | 92.5% | 6.9 |
| Deep1M | Local-aware, trained on the other two datasets | 0.972 | 92.5% | 6.9 |
| GloVe-100 | Always pre-filter | 1.000 | 100% | 18.8 |
| GloVe-100 | Global-only planner | 1.000 | 100% | 18.9 |
| GloVe-100 | Local-aware planner | 0.985 | 97.1% | 7.3 |
| GloVe-100 | Local-aware, trained on the other two datasets | 0.962 | 92.1% | 6.1 |

*Table 2. Planners on the test queries, estimator cost included.*

### 5.4 Cost of the estimate and the recall trade-off

The planner first computes a global selectivity from whole-database histograms (0.05 to 0.13 ms), then, only if that is above about 0.3%, the centroid distances and a local estimate over the 10 nearest clusters; the total is 0.28 to 0.52 ms on SIFT1M and about 0.4 to 0.5 ms on Deep1M. This is the main remaining cost: on near workloads at 10% to 50% selectivity the planner reaches about 1,000 to 1,300 QPS where the best fixed choice for that workload reaches 3,400 to 4,900. The planner's recall target is a tunable knob. On Deep1M, raising it from 0.90 to 0.95 raises the share of queries at or above 0.9 from 92.5% to 97.7% and the mean time from 6.9 to 7.0 ms.

## 6. Why the results look like this

The patterns in Section 5 follow from how each method spends its distance computations. These are explanations consistent with the data, not separately tested mechanisms.

- **Pre-filter** compares the query with every match, so its time grows with the number of matches (about 14 to 24 QPS at 50% against 5,500 to 17,000 at 0.01%). It does not depend on where the matches are, which is why it is the safe choice for far matches and for very low selectivity.
- **Post-filter and in-filter HNSW** only see vectors near the query in the graph. If matches are near, a small candidate list is enough (post-filter with k'=20 reaches recall 0.9 on near workloads down to 1% selectivity). If matches are random, k' must grow like k divided by the selectivity, so they stop reaching 0.9 below 1% to 0.1%. If matches are far, nothing the graph returns matches, so they never reach 0.9.
- **Plain IVF** has the same limit with clusters: the nearest clusters rarely contain far-away matches. The filter-aware IVF avoids this by skipping clusters the summaries say are empty and counting expected matches, not clusters.
- **The planner's features separate the cases.** On SIFT1M the median of the estimated local-to-global ratio is 0.0 for far filters, 1.0 for random filters and 2 to 47 for near filters (higher at low selectivity), so a two-threshold rule on the ratio is enough to tell them apart.
- **Selectivity still matters.** At 0.1% and below, the match set is small enough that exact search is as fast as anything else, and the estimate would cost more than it saves, so the planner stops after the cheap global estimate.

## 7. Limitations

- **Generated filters.** Near, random and far filters are built from k-means regions and an independent random number, so they separate cleanly and the clauses really are independent. Real attributes such as tags or categories correlate with the embedding less cleanly. Our loaders for YFCC and YouTube-8M exist, but we did not benchmark them: their tag sets are too large for the dense per-cluster summaries we use.
- **Estimator assumptions.** Clauses are assumed independent, and numeric values are assumed uniform inside a histogram bin. The global estimate was within 0.2% (median) on our workloads, which is the best case for these assumptions.
- **Baselines.** FAISS in-filter applies the selector to results and does not skip graph nodes, so it is weaker than graph-aware methods such as ACORN, which we did not implement. Pre-filter is given its matching ids for free.
- **Statistics.** One run per setting, single thread, on a shared Colab CPU, with 100 to 200 test queries per workload and no confidence intervals. The pooled numbers assume the three filter types occur equally often.
- **Planner.** It is a lookup table learned per dataset. A table learned on the other two datasets still beats pre-filter by 2.6 to 3 times but reaches the recall target on 86% to 92% of queries. Its estimate costs about 0.4 ms, which limits speedups on fast workloads.

## 8. Contributions

To confirm with Nofil Siddiqui before submission; the assignments below are placeholders.

| Area | Who | Status |
| --- | --- | --- |
| Data pipeline, filters, workloads, exact ground truth | To confirm | Done |
| Pre-filter, post-filter and in-filter baselines | To confirm | Done |
| Filter-aware IVF index, summaries and estimator | To confirm | Done |
| Benchmark runner on three datasets | To confirm | Done |
| Planner and evaluation | To confirm | Done |
| Report, slides, README and install script | To confirm | In progress |
