# Stage 1: results with and without the threshold

Does the 0.676 threshold refuse questions whose evidence was retrieved, and how many "I don't know" rows would the LLM decline on its own? Same pipeline (dense baseline, Qwen answers, Sonnet grades), run with and without the threshold (`run_eval --no-threshold`). The decision is made on the tuning half; the test half only reports, so the threshold is not moved after seeing it.

## Runs

| Half | Threshold | Run |
| --- | --- | --- |
| Tuning (33 rows) | 0.676 | [`2026-12-04_200135_baseline_796c0dda`](2026-12-04_200135_baseline_796c0dda/) |
| Tuning (33 rows) | off | [`2026-12-04_200346_baseline_be14a5de`](2026-12-04_200346_baseline_be14a5de/) |
| Test (32 rows) | 0.676 | [`2026-12-02_171012_baseline_8120ae71`](2026-12-02_171012_baseline_8120ae71/) (the Stage 1 baseline) |
| Test (32 rows) | off | [`2026-12-04_195905_baseline_4f02f7f1`](2026-12-04_195905_baseline_4f02f7f1/) |

## Results

| | Tuning, with | Tuning, without | Test, with | Test, without |
| --- | --- | --- | --- | --- |
| Answerable judged correct | 13 / 19 | 13 / 19 | 13 / 18 | **15 / 18** |
| Answerable refused | hr-025 | hr-025 | hr-027, hr-041, hr-056, hr-079 | hr-056, hr-079 |
| No-answer rows declined | **12 / 14** (7 by the threshold) | 11 / 14 | 12 / 14 (6 by the threshold) | 12 / 14 |
| No-answer rows answered wrongly | hr-066, hr-083 | hr-062, hr-066, hr-083 | hr-068, hr-071 | hr-068, hr-071 |
| Context leaks / answer leaks | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Rows that changed:

- **Tuning:** hr-062 (no answer, top score 0.671) is stopped by the threshold; without it, Qwen answers it wrongly. No answerable row changes: hr-025, the only one below the threshold, is a retrieval miss that Qwen declines anyway.
- **Test:** hr-027 (0.649) and hr-041 (0.668) have their gold evidence chunk in the top 5 but are refused by the threshold; without it, both are answered correctly. Qwen declines all 6 no-answer rows the threshold had stopped. hr-061 (0.692, above the threshold either way) went from partly to fully correct: run-to-run variation in the LLM, not the threshold.
- The grader returned no JSON for hr-053 and hr-054 (tuning, without) and hr-023 (test, without). All three are above the threshold and answered in both runs, so they don't affect the comparison; they are counted as not correct above.

## What it means

- **On the tuning half, the threshold helps a little:** it stops one more no-answer row (hr-062) and refuses no answerable row whose evidence was retrieved. By the pick-on-tuning rule, the baseline keeps the threshold at 0.676.
- **On the test half, the concern holds:** the threshold cost two correct answers (hr-027, hr-041), and Qwen would have declined every no-answer row it stopped. With 14 no-answer rows per half, one row is the whole difference, so neither half settles it.
- The threshold still saves an LLM call on every row it stops (6 to 7 per half).
- Next: pick the cutoff again with the hybrid + reranker pipeline (its tuning-half cutoff refuses no answerable row) and with more rows, and run this comparison again there.

## Threshold rule: gold chunk, not just gold document

The threshold is now picked using rows whose **gold evidence chunk** (a retrieved chunk overlapping a gold quote's offsets) is in the top 5, not just a chunk from the gold document ([threshold.py](../../pipeline/threshold.py), [stage1_threshold.json](../stage1_threshold.json)). The threshold stays the same, 0.676, set by hr-024, whose gold chunk is retrieved. On the tuning half only hr-031 has the right document but not the evidence chunk, and its score (0.731) is well above the threshold. On the test half hr-035 and hr-056 are the same case.
