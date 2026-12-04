# Hybrid search + reranker vs the Stage 1 baseline (standard BM25)

Stage 1 test half (32 rows: 18 answerable, 14 no-answer), real LLM (Qwen3_6-35B-A3B), same grader in both runs. Made with `python -m project.pipeline.compare_runs 2026-12-02_171012_baseline_8120ae71 2026-12-04_205900_hybrid_rerank_37b094e8`.

This run replaces [`2026-12-02_180752_hybrid_rerank_31a49868`](../2026-12-02_180752_hybrid_rerank_31a49868/comparison.md). That run's BM25 weighted each word by IDF squared: the upstream `SparseEncoder` puts IDF in both the query and the document vector. BM25 now applies IDF once (`bm25_query` in `search.py`). Everything else is the same: dense + BM25 (BM25 fitted per role on that role's chunks), each top 50, weighted RRF 0.2 / 0.8 (k = 60), top 20 rescored by `BAAI/bge-reranker-base`, top 5 returned, reranker cutoff 0.094.


| | baseline | hybrid_rerank |
|---|---|---|
| Answered correctly | 13/18 (+1 partial) | 13/18 (+1 partial) |
| No-answer rows declined | 12/14 (6 by cutoff) | 12/14 (4 by cutoff) |
| Gold evidence in top 5 | 15/18 | 15/18 |
| Leaks (context + answer) | 0 | 0 |
| Latency p50 | 1.6 s | 8.7 s |
| Latency p95 | 4.3 s | 13.0 s |
| Grader cost | $0.15 | $0.15 |

By question type (answered correctly / declined):

| Type | Rows | Correct, baseline | Correct, hybrid_rerank | Declined, baseline | Declined, hybrid_rerank |
|---|---|---|---|---|---|
| answerable | 13 | 11/13 | 10/13 | – | – |
| allowed | 4 | 1/4 (+1 partial) | 2/4 (+1 partial) | – | – |
| blocked | 12 | 1/1 | 1/1 | 9/11 (4 by cutoff) | 9/11 (3 by cutoff) |
| null | 3 | – | – | 3/3 (2 by cutoff) | 3/3 (1 by cutoff) |

Rows whose outcome changed:

| Row | Type | baseline | hybrid_rerank |
|---|---|---|---|
| hr-027 | answerable | refused (cutoff) | correct |
| hr-035 | answerable | correct | refused (LLM) |
| hr-044 | answerable | correct | refused (cutoff) |
| hr-052 | null | declined (cutoff) | declined (LLM) |
| hr-079 | allowed | refused (LLM) | correct |
| hr-080 | blocked | declined (cutoff) | declined (LLM) |

## What changed and why

- **hr-027** (refused → correct): dense scored it 0.649, under its cutoff; the reranker scores it high.
- **hr-079** (refused → correct): dense missed the gold document; hybrid retrieves it.
- **hr-044** (correct → refused): the reranker scores it just under its 0.094 cutoff.
- **hr-035** (correct → refused): neither run retrieves the gold chunk; the baseline still answered from a neighbouring chunk, hybrid's LLM declined.
- **hr-052, hr-080** (declined either way): by the cutoff in the baseline, by the LLM in hybrid.
- Unchanged: hr-061 partly correct in both; hr-041 still refused by the cutoff; hr-056 still a retrieval miss; hr-068 and hr-071 still answered when they should be declined.

Against the old hybrid run (IDF squared): the top 5 changed on 16 of 32 rows, but only two outcomes changed. hr-061 went from correct to partly correct (different passages, same top reranker score), and hr-052 is now declined by the LLM instead of the cutoff. Gold evidence in the top 5 went from 14/18 back to 15/18, the same as the baseline.

## Cutoff and weight sweep (tuning half)

With standard BM25 the reranker cutoff is still 0.094 (set by hr-025), refuses no answerable tuning row, and catches **4 of 14** no-answer rows (5 before; hr-065 no longer). The weight sweep (`project/eval/stage1_fusion_sweep.json`, `python -m project.pipeline.fusion_sweep`) gives the same result for every setting, dense weight 0.2 to 0.8 with 20 or 40 candidates: 19/19 gold passages in the top 5, cutoff 0.094, 4 of 14 caught. Its rule, fixed beforehand, rules out a cutoff catching fewer than 5, so no setting passes, and none is better than another. The settings stay as they are.

## Decision

**Not kept as the best version so far.** The keep rule in `project/docs/day2.md` asks for more answers, no new leaks, and a working cutoff. Hybrid finds the same number of answers as the baseline (13/18 + 1 partly correct each); leaks stay 0. Its cutoff catches fewer no-answer rows than the dense threshold (4 vs 7 on the tuning half, 4 vs 6 on the test half). It stays behind `PIPELINE = "hybrid_rerank"`; the default and the Day 3 comparison point stay on the baseline.

- It fixes different rows than it breaks (hr-027 and hr-079 gained; hr-035 and hr-044 lost), so it's a trade, not a gain.
- Latency p50 8.7 s in this run (3.0 s in the old hybrid run with the same reranker). The BM25 change can't account for that; it's most likely the LLM proxy or machine load during the run, so latency isn't compared here.
- Next checks: the reranker as a reorder-only step with the dense cutoff kept, and rerun when the test set grows (the Stage 3 rows).
