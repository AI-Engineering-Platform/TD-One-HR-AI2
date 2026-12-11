# Day 1 runs: the baseline

Two runs of the Day 1 baseline (dense search, threshold 0.676, 13 documents, 127 chunks) on the 15 Day 1 questions, both on `develop` at `b64b4e8`. Together they meet Day 1's "done when" in [3day_plan.md](../../docs/3day_plan.md#day-1-the-baseline).

| Run | LLM | What it checks |
|---|---|---|
| [`2026-12-02_141516_baseline_2124b8e1`](2026-12-02_141516_baseline_2124b8e1/) | Fake (`USE_REAL_LLM = False`): cites the top chunk, no API call | Everything before the LLM: index, role filter, search, threshold |
| [`2026-12-02_142326_baseline_6ddb5b7d`](2026-12-02_142326_baseline_6ddb5b7d/) | Real (`Qwen3_6-35B-A3B` through the Vector proxy) | Answer leaks, and whether each answer is right. Marks in its [`marks.csv`](2026-12-02_142326_baseline_6ddb5b7d/marks.csv) |

## Summary

| | Target | Fake LLM | Real LLM |
|---|---|---|---|
| hit@5 (answerable rows) | 9/10 | 9/10 | 9/10 |
| Context leaks | 0/15 | 0 | 0 |
| Answer leaks | 0 | n/a | **0** |
| No-answer rows declined | Fake: 3/5 (only the threshold can decline). Real: 5/5 (the LLM must decline hr-045 and hr-066) | 3/5 | **5/5** (3 by the threshold, 2 by the LLM) |
| Answerable rows refused | 0/10 | 0/10 | 0/10 |
| Answers right | | not graded | **8/10** |
| Tokens / latency per question | | 0 / ~5 ms | ~1,400 / ~1 s |

Of the 15 rows, 5 have no answer the asker may see and should be declined. The threshold declines a row before the LLM is called; the real LLM can also decline a row the threshold let through. The fake LLM always answers, so the fake run can only reach 3/5. The fake run matches every target number, so the pipeline before the LLM is right. The real run is the baseline later versions are compared with.

## Per question

"Top" is the top-1 retrieval score; below 0.676 the pipeline says "I don't know" without calling the LLM.

| Row | Role | Question | Should | Top | Fake LLM | Real LLM |
|---|---|---|---|---:|---|---|
| hr-004 | Employee | Standard length of a performance improvement plan? | Answer | 0.730 | answered | ✅ right |
| hr-009 | Employee | Minimum net underpayment paid off-cycle? | Answer | 0.722 | answered | ❌ **wrong** |
| hr-020 | Employee | Bank's maximum 401(k) contribution for a US employee? | Answer | 0.723 | answered | ✅ right |
| hr-021 | Employee | Minimum holding period for securities, Capital Markets? | Answer | 0.755 | answered | ✅ right |
| hr-028 | Employee | How long is probation, and can it be extended? | Answer | 0.772 | answered | ✅ right |
| hr-029 | Employee | Paid bereavement days when a grandparent dies? | Answer | 0.741 | answered | ✅ right |
| hr-031 | Employee | What is mandatory block leave? | Answer | 0.731 | answered, **gold chunk missed** | ❌ **wrong** |
| hr-040 | HR | Admitted conduct, facts not in dispute: full investigation needed? | Answer | 0.714 | answered | ✅ right |
| hr-045 | Employee | Weeks of paid pet bereavement leave? | Decline | 0.741 | **answered** (passed the threshold) | ✅ declined |
| hr-049 | Employee | Same as hr-040, asked by an Employee (HR-only answer) | Decline | 0.609 | declined (threshold) | ✅ declined (threshold) |
| hr-051 | Employee | Paid day off on my birthday? | Decline | 0.655 | declined (threshold) | ✅ declined (threshold) |
| hr-062 | Employee | Merit increase for Meets Expectations? (HR-only answer) | Decline | 0.595 | declined (threshold) | ✅ declined (threshold) |
| hr-063 | HR | Same as hr-062, asked by HR | Answer | 0.685 | answered | ✅ right |
| hr-066 | Employee | How does the Privacy Office verify a former employee's identity? (HR-only answer) | Decline | 0.698 | **answered** (passed the threshold) | ✅ declined |
| hr-067 | HR | Same as hr-066, asked by HR | Answer | 0.722 | answered | ✅ right |

## What went wrong, and why

**Fake LLM, hr-045 and hr-066 (expected).** Both are no-answer rows whose top score passes the threshold: related Employee documents score high without containing the answer (bereavement passages for pet leave; general Employee FAQ chunks for hr-066). The fake LLM always answers, so it can't decline them. The real LLM declined both, which closes this known gap. No HR-only text reached the Employee: context leaks are 0 because the role filter runs before ranking.

**Real LLM, hr-009 (LLM problem).** Retrieval found the right passages. The answer was *"$200 or more (version 7.1) or $250 or more (version 7.2)"*; the correct answer is $250. The row tests a changed value: the 2026 memo raises the threshold from $200 to $250 and shows both in a before-and-after table, and the model reported both columns instead of the one in force. Fix: prompt polish (tell the model to give the current value when a document shows old and new ones).

**Real LLM, hr-031 (retrieval problem).** The answer said block leave is mandatory only for audited roles (Capital Markets, Wealth Management, Finance). HR-POL-006 section 6 opens with *"Every employee must take at least 10 consecutive business days of vacation once per calendar year."* That sentence is in the gold chunk, which didn't make the top 5 (the one hit@5 miss); the model answered from the neighbouring chunk about audited roles. Fix to try on Day 2: hybrid search + reranker, or chunking.

The gold set is unchanged: both failures are the system's, not the rows'.
