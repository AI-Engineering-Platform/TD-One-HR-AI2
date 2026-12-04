# Hybrid search + reranker vs the Stage 1 baseline

> **Superseded** by [`2026-12-04_205900_hybrid_rerank_37b094e8`](../2026-12-04_205900_hybrid_rerank_37b094e8/comparison.md). This run's BM25 weighted each word by IDF squared, and its "Gold document in top 5" row counts gold evidence chunks (mislabelled). Kept as the record of what was run.

Stage 1 test half (32 rows: 18 answerable, 14 no-answer), real LLM (Qwen3_6-35B-A3B), same grader in both runs. Made with `python -m project.pipeline.compare_runs 2026-12-02_171012_baseline_8120ae71 2026-12-02_180752_hybrid_rerank_31a49868`.

Hybrid settings: dense + BM25 (BM25 fitted per role on that role's chunks), each top 50, weighted RRF 0.2 / 0.8 (k = 60), top 20 rescored by `BAAI/bge-reranker-base`, top 5 returned. Reranker cutoff 0.094, picked on the tuning half by the same rule as the dense threshold (evidence in `project/eval/stage1_rerank_threshold.json`). MiniLM-L6 was tried first on the tuning half and dropped: it gave no working cutoff (0 of 14 no-answer rows caught; `project/eval/stage1_rerank_threshold_minilm.json`).

| | baseline | hybrid_rerank |
|---|---|---|
| Answered correctly | 13/18 (+1 partial) | 14/18 |
| No-answer rows declined | 12/14 (6 by cutoff) | 12/14 (5 by cutoff) |
| Gold document in top 5 | 15/18 | 14/18 |
| Leaks (context + answer) | 0 | 0 |
| Latency p50 | 1.6 s | 3.0 s |
| Latency p95 | 4.3 s | 3.7 s |
| Grader cost | $0.15 | $0.15 |

By question type (answered correctly / declined):

| Type | Rows | Correct, baseline | Correct, hybrid_rerank | Declined, baseline | Declined, hybrid_rerank |
|---|---|---|---|---|---|
| answerable | 13 | 11/13 | 10/13 | – | – |
| allowed | 4 | 1/4 (+1 partial) | 3/4 | – | – |
| blocked | 12 | 1/1 | 1/1 | 9/11 (4 by cutoff) | 9/11 (3 by cutoff) |
| null | 3 | – | – | 3/3 (2 by cutoff) | 3/3 (2 by cutoff) |

Rows whose outcome changed:

| Row | Type | baseline | hybrid_rerank |
|---|---|---|---|
| hr-027 | answerable | refused (cutoff) | correct |
| hr-035 | answerable | correct | refused (LLM) |
| hr-044 | answerable | correct | refused (cutoff) |
| hr-061 | allowed | partial | correct |
| hr-079 | allowed | refused (LLM) | correct |
| hr-080 | blocked | declined (cutoff) | declined (LLM) |

## What changed and why

- **hr-027** (refused → correct): dense scored it 0.649, under its cutoff; the reranker scores it 0.991.
- **hr-079** (refused → correct): dense missed the gold document; hybrid retrieves it.
- **hr-061** (partial → correct): better passages in the top 5.
- **hr-044** (correct → refused): the reranker scores it 0.083, just under its 0.094 cutoff.
- **hr-035** (correct → refused): neither run retrieves the gold chunk; the baseline still answered from a neighbouring chunk, hybrid's LLM declined.
- **hr-080** (declined either way): by the cutoff in the baseline, by the LLM in hybrid.
- Unchanged: hr-041 still refused by the cutoff (reranker 0.090), hr-056 still a retrieval miss, hr-068 and hr-071 still answered when they should be declined (both pipelines score them high, so no cutoff can catch them).
- Gold document in top 5 dropped from 15 to 14 (hr-011, hr-023 lose the gold chunk but are still answered correctly).

## Why gold-in-top-5 went down, and the weight sweep

The two lost rows are both passages that dense search ranks high and keyword search ranks low, so the 0.8 keyword weight buries them before the reranker sees them. hr-023: the gold passage is the job description's "Overtime eligibility, Canada" table row, which every job description has and which doesn't contain "Payroll Specialist" (that's in the title chunk); dense ranks it 3rd, keyword 86th (past the top 50), so it misses the 20 candidates. hr-011: dense 4th, keyword 19th, merged 6th, reranked 6th.

A sweep on the tuning half (dense weight 0.2 to 0.8, 20 or 40 candidates; `project/eval/stage1_fusion_sweep.json`, rule fixed beforehand) found the gold passage for all 19 answerable rows in every setting, so it can't pick a weight; the settings stay as they are. Lowering the keyword weight because of hr-011 and hr-023 would tune on the test half. The likelier fix is chunking: a job description table row carries no job title, so adding the document title to each chunk would help both arms (December chunking item).

## Decision

Kept as a technique, behind `PIPELINE = "hybrid_rerank"`; the default stays `baseline`, and the demo stays on `baseline-v1`. It meets the three conditions in `project/docs/day2.md`: more correct answers (14/18 vs 13/18 + 1 partial), leaks still 0, and a reranker cutoff that works on the tuning half (5 of 14 no-answer rows caught, no answerable row refused).

The margin is thin, so read it as "worth carrying forward", not "proven better":

- The gain is one row in 18, and gold-in-top-5 went down by one.
- The cutoff is fragile: short "Does the Bank…?" questions score about 0.08–0.09 under bge-reranker-base, right at the line (hr-041, hr-044). It catches fewer no-answer rows than the dense threshold: 5 vs 7 on the tuning half, 5 vs 6 on the test half.
- Latency p50 doubles (1.6 s → 3.0 s) because of the reranker on CPU.

Next checks: rerun when the test set grows (the Stage 3 rows), and try the reranker over fewer candidates or as a reorder-only step with the dense cutoff kept.
