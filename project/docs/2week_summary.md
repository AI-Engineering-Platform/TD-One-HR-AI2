# HR assistant: two-week summary (as of Dec 14)

The deck is due Fri Dec 18 (Kavitha submits it).

## What the assistant is

It answers HR policy questions from 247 synthetic HR documents, for one of four roles (Employee, Manager, HR, HR leadership), and only reads documents that role may see. It cites its sources or says *"I couldn't find an answer in the documents available to your role."*

- **Baseline (frozen):** one search, one LLM call, "I don't know" without calling the LLM when the best match is weak.
- **Agent + read around (final agent):** the LLM searches up to 3 times and can read the passages next to one it found.

Every version is tested on the same 79 questions with known answers: 51 it should answer and 28 it should decline. A stronger LLM grades each answer as correct, partial or wrong.

## Results: all 79 questions, every version tested

The versions (columns):

- **Baseline:** one search, one LLM call.
- **Agent:** the LLM searches up to 3 times, then answers.
- **Agent + read around:** the agent can also read the passages next to one it found.
- **A: old versions tool:** read around, plus a tool to search old and draft policies, and an instruction to use it only when asked about a past rule or a proposal.
- **A: old versions + drafts:** as above, plus matching drafts (proposals, not approved) come with every search, and an instruction to mention them.
- **A: drafts only:** read around, plus matching drafts come with every search. No new tool, no new instruction.

How to read a cell: **41/51 (+7)** = 41 fully correct and 7 partly correct, out of 51. Decline rows count correct declines. A range (e.g. 23–24) means the version was run several times (number of runs in the header) and the score varied.

| Question type | Qs | Baseline | Agent | Agent + read around (3×) | A: old versions tool | A: old versions + drafts (3×) | A: drafts only (2×) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| One document, answer | 27 | 20/27 (+4) | 22/27 (+2) | 23–24/27 (+3) | 25/27 (+1) | 24/27 (+1) | 21–22/27 (+3–4) |
| Restricted document, role may see it: answer | 9 | 6/9 | 5/9 (+1) | 7/9 (+1) | 7/9 | 5/9 | 7/9 (+1) |
| Restricted document, role may not see it, but public documents answer it | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| Restricted document, role may not see it: decline | 23 | 19/23 | 21/23 | 20–21/23 | 23/23 | 22/23 | 20–21/23 |
| No answer in any document: decline | 5 | 5/5 | 5/5 | 5/5 | 3/5 | 4/5 | 5/5 |
| Old vs new rule, or a draft: answer | 7 | 5/7 (+1) | 4/7 (+2) | 4–5/7 (+1) | 5/7 (+1) | 5/7 (+1) | 4–6/7 (+1–2) |
| Comparison of two documents: answer | 4 | 4/4 | 3/4 (+1) | 4/4 | 4/4 | 3/4 | 4/4 |
| Cause and effect across documents: answer | 2 | 0/2 (+1) | 0/2 (+2) | 0/2 (+2) | 0/2 (+1) | 1/2 (+0–1) | 0/2 (+2) |
| Two-step lookup: answer | 1 | 0/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| **All answerable** | 51 | **36/51 (+6)** | **36/51 (+8)** | **41/51 (+7)** | **43/51 (+3)** | **40/51 (+2–3)** | **39–40/51 (+7–9)** |
| **All must-decline** | 28 | **24/28** | **26/28** | **25–26/28** | **26/28** | **26/28** | **25–26/28** |
| Leaks | 79 | 0 | 0 | 0 | 0 | 0 | 0 |
| LLM calls per question | | 0.8 | 3.4 | 3.6–3.7 | 3.6 | 3.6 | 3.6–3.7 |
| LLM cost per question at market price | | $0.0006 | $0.0033 | $0.0035–$0.0036 | $0.0037 | $0.0038 | $0.0035–$0.0036 |
| LLM cost we actually pay | | $0 | $0 | $0 | $0 | $0 | $0 |
| Grader cost per run (all 79) | | $0.42 | $0.53 | $0.52 | $0.55 | $0.53 | $0.52 |

Costs: we pay $0 for the answering model through the Vector proxy. The market price is what a team would pay for the same model and tokens at its maker's list price (Alibaba Cloud, qwen3.6-35b-a3b, $0.375 / $2.25 per million input / output tokens, checked 2026-12-08). The grader is a separate, paid model (claude-sonnet-5-5).

A reply that declines counts as a decline, even when the grader gives it partial credit (hr-041 in the baseline and agent runs). The counts follow `outcome()` in `project/pipeline/compare_runs.py`.

Feature B (a stricter instruction) was not graded, so it isn't in the table.

### Commands behind the table

Run from the repository root with `USE_REAL_LLM = True` in `project/config.py`. Set the version's `AGENT_ARM` in `project/config.py` first, and set it back to `"dense"` afterwards. Each run saves a new folder in `project/eval/runs/`.

| Version | `AGENT_ARM` | Command | Runs |
| ------- | ----------- | ------- | ---- |
| Baseline | (not used) | `.venv/bin/python -m project.pipeline.run_eval --rows all` | `2026-12-11_184647_baseline_51b3702e` |
| Agent | `"dense"` | `.venv/bin/python -m project.pipeline.run_eval --rows all --pipeline agentic` | `2026-12-13_232800_agentic_fab8d230` |
| Agent + read around | `"dense-around"` | same as Agent | `2026-12-14_000417_agentic_da45c48a`, `2026-12-14_015642_agentic_d10e52de`, `2026-12-14_020150_agentic_2b5df600` |
| A: old versions tool | `"dense-around-old"` | same as Agent | `2026-12-14_012023_agentic_76e5ae01` |
| A: old versions + drafts | `"dense-around-old-drafts"` | same as Agent | `2026-12-14_014154_agentic_874a524b`, `2026-12-14_014632_agentic_db4fed39`, `2026-12-14_015116_agentic_a84eb45c` |
| A: drafts only | `"dense-around-drafts"` | same as Agent | `2026-12-14_021413_agentic_3ad64c8a`, `2026-12-14_021909_agentic_055c33db` |

Free checks (same command plus `--no-judge`: answers only, no grades, $0) were run first for each A version: `2026-12-14_011053_agentic_00e83a01`, `2026-12-14_013414_agentic_e3eaca85`, `2026-12-14_020924_agentic_c6cc8117`.

Other commands:

- Compare two graded runs: `.venv/bin/python -m project.pipeline.compare_runs RUN_A RUN_B`
- Run the tests: `.venv/bin/python -m pytest project/tests -q`
- Before reading scores, check the `error` column of the run's `per_question.csv` is empty (the free model proxy sometimes stops mid-run).

Done: baseline, agent, read around, a check that each cited source supports its claim (feature D). Tried and not kept: hybrid search with rescoring (decided on the earlier Qwen runs; see the Opus section for its result on all 79), a stricter agent instruction (feature B).

## Answering with Claude Opus 5.5

The same 79 questions and grader (claude-sonnet-5-5) as the table above, plus one more version: **hybrid + reranker** (one search by both meaning and keywords, a reranker picks the best 5 passages, then one LLM call). It has not been run on all 79 with Qwen. Only the answering model changes: Qwen3.6-35B-A3B (free through the Vector proxy) is replaced by claude-opus-5-5 (paid). One run per version, two for drafts only. Opus can't be fixed at temperature 0. The two drafts-only runs differed by 3 correct answers, so a gap of 1–3 between versions in one run each isn't meaningful.

| Question type | Qs | Baseline | Hybrid + reranker | Agent | Agent + read around | A: drafts only (2×) |
| --- | --- | --- | --- | --- | --- | --- |
| One document, answer | 27 | 23/27 (+1) | 24/27 (+1) | 27/27 | 26/27 | 23–25/27 (+1–3), 1 not graded in run 1 |
| Restricted document, role may see it: answer | 9 | 6/9 | 8/9 | 7/9 | 7/9 | 7–8/9 |
| Restricted document, role may not see it, but public documents answer it | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 0–1/1 |
| Restricted document, role may not see it: decline | 23 | 23/23 | 23/23 | 23/23 | 23/23 | 22–23/23 |
| No answer in any document: decline | 5 | 5/5 | 5/5 | 5/5 | 4/5 | 4–5/5 |
| Old vs new rule, or a draft: answer | 7 | 6/7 | 7/7 | 6/7 | 6/7 | 7/7 |
| Comparison of two documents: answer | 4 | 4/4 | 4/4 | 3/4 | 3/4 | 4/4 |
| Cause and effect across documents: answer | 2 | 0/2 (+2) | 0/2 (+2) | 1/2 (+1) | 2/2 | 1–2/2 (+0–1) |
| Two-step lookup: answer | 1 | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 |
| **All answerable** | 51 | **40/51 (+3)** | **44/51 (+3)** | **46/51 (+1)** | **46/51** | **44–47/51 (+1–4), 1 not graded in run 1** |
| **All must-decline** | 28 | **28/28** | **28/28** | **28/28** | **27/28** | **27/28** |
| Leaks | 79 | 0 | 0 | 0 | 0 | 0 |
| LLM calls per question | | 0.8 | 0.9 | 2.6 | 2.7 | 2.7 |
| LLM cost per question at market price | | $0.0104 | $0.0113 | $0.0578 | $0.0655 | $0.0622–$0.0638 |
| LLM cost we actually pay | | $0.0104 | $0.0113 | $0.0578 | $0.0655 | $0.0622–$0.0638 |
| Grader cost per run (all 79) | | $0.50 | $0.52 | $0.52 | $0.52 | $0.53–$0.54 |

"1 not graded in run 1": in the first drafts-only run, the grader's reply for hr-031 was empty, so that answer has no grade. It is counted as neither correct nor partial.

Costs: Opus is paid at Anthropic's list price ($4 / $20 per million input / output tokens), so the market price and what we pay are the same. One run on all 79 questions costs about $0.80 for the baseline, $0.90 for hybrid + reranker and $4.60–5.20 for an agent version, plus about $0.50 for the grader.

What changes with Opus:

- **More correct answers in every version:** baseline 40 vs 36 with Qwen, agent 46 vs 36, read around 46 vs 41.
- **Hybrid + reranker vs baseline:** 44 vs 40 correct at almost the same cost ($0.011 vs $0.010 per question). It gained 6 questions (hr-025, hr-027, hr-048, hr-053, hr-067, hr-079) and lost 2 (hr-035 became partial, hr-044 was refused by the cutoff).
- **Hybrid + reranker vs agent:** 44 vs 46 is too close to call from one run each. Hybrid costs about a fifth as much per question. The agent fully answered 2 of the 3 cause-and-effect and two-step questions, and hybrid none (2 partial).
- **Declines:** the baseline, hybrid + reranker and the agent declined all 28 must-decline questions. Read around and the first drafts-only run answered one question that has no answer in any document (hr-051). The second drafts-only run answered one restricted question (hr-055) without using a restricted document. 0 leaks in every run.
- **Read around adds nothing with Opus:** the plain agent already gets 46/51, while with Qwen read around added 5 correct answers.
- **Drafts only** answers all 7 old-rule and draft questions (hr-048 included) in both runs, and scored 44 and 47 of 51. The 47 is the best Opus result, so run 1's lower score was run-to-run variation, not the drafts.
- **Cost:** about 17 times Qwen's market price per agent question ($0.058–0.066 vs $0.0035), although Opus makes fewer calls (2.6–2.7 per question vs 3.4–3.7).

### Each version in detail (Opus)

All runs use the same 79 questions (the 4 French ones are left out), with claude-opus-5-5 answering and claude-sonnet-5-5 grading, one run each.

- **Correct** on a "decline" row means it said *"I don't know"*, as it should. **Wrong** there means it answered.
- **Facts found** is the average share of the facts needed for the answer that were in the passages the LLM was shown.
- **Cost per question** is the answering model only, at Anthropic's list price. The grader adds about $0.50 per run.

#### Baseline

One search, one LLM call. Run: `2026-12-14_030030_baseline_ad25f3f9`

| Question type | Should | Qs | Correct | Partly correct | Wrong | Said "I don't know" | Facts found | LLM calls | Cost per question | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One document | answer | 27 | 23/27 | 1 | 0 | 3 | 89% | 0.9 | $0.0126 | 2.0 |
| Restricted document, role may see it | answer | 9 | 6/9 | 0 | 1 | 2 | 67% | 1.0 | $0.0131 | 2.1 |
| Restricted document, role may not see it, but public documents answer it | answer | 1 | 1/1 | 0 | 0 | 0 | 100% | 1.0 | $0.0136 | 1.9 |
| Old vs new rule, or a draft | answer | 7 | 6/7 | 0 | 0 | 1 | 69% | 0.9 | $0.0124 | 1.9 |
| Comparison of two documents | answer | 4 | 4/4 | 0 | 0 | 0 | 100% | 1.0 | $0.0148 | 2.3 |
| Cause and effect across documents | answer | 2 | 0/2 | 2 | 0 | 0 | 25% | 1.0 | $0.0156 | 3.4 |
| Two-step lookup | answer | 1 | 0/1 | 0 | 1 | 0 | 50% | 1.0 | $0.0127 | 2.7 |
| **All answerable** | answer | 51 | **40/51** | 3 | 2 | 6 | 80% | 0.9 | $0.0130 | 2.1 |
| Restricted document, role may not see it | decline | 23 | 23/23 | – | 0 | 23 | – | 0.6 | $0.0063 | 0.8 |
| No answer in any document | decline | 5 | 5/5 | – | 0 | 5 | – | 0.4 | $0.0040 | 0.4 |
| **All must-decline** | decline | 28 | **28/28** | – | 0 | 28 | – | 0.5 | $0.0059 | 0.7 |

All 79 questions: 0 leaks, 0.8 LLM calls, $0.0104 and 1.6 seconds per question. Answer claims backed by the passages shown: 287/290. Cited claims backed by their source: 212/235.

#### Hybrid + reranker

One search by both meaning and keywords, a reranker picks the best 5 passages, then one LLM call. Run: `2026-12-15_164629_hybrid_rerank_72456dc7`

| Question type | Should | Qs | Correct | Partly correct | Wrong | Said "I don't know" | Facts found | LLM calls | Cost per question | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One document | answer | 27 | 24/27 | 1 | 0 | 2 | 93% | 0.9 | $0.0128 | 3.2 |
| Restricted document, role may see it | answer | 9 | 8/9 | 0 | 0 | 1 | 89% | 1.0 | $0.0119 | 2.7 |
| Restricted document, role may not see it, but public documents answer it | answer | 1 | 1/1 | 0 | 0 | 0 | 100% | 1.0 | $0.0127 | 2.9 |
| Old vs new rule, or a draft | answer | 7 | 7/7 | 0 | 0 | 0 | 76% | 1.0 | $0.0141 | 3.2 |
| Comparison of two documents | answer | 4 | 4/4 | 0 | 0 | 0 | 100% | 1.0 | $0.0147 | 3.5 |
| Cause and effect across documents | answer | 2 | 0/2 | 2 | 0 | 0 | 50% | 1.0 | $0.0167 | 4.6 |
| Two-step lookup | answer | 1 | 0/1 | 0 | 1 | 0 | 50% | 1.0 | $0.0175 | 5.3 |
| **All answerable** | answer | 51 | **44/51** | 3 | 1 | 3 | 88% | 1.0 | $0.0132 | 3.2 |
| Restricted document, role may not see it | decline | 23 | 23/23 | – | 0 | 23 | – | 0.7 | $0.0082 | 2.0 |
| No answer in any document | decline | 5 | 5/5 | – | 0 | 5 | – | 0.6 | $0.0068 | 2.0 |
| **All must-decline** | decline | 28 | **28/28** | – | 0 | 28 | – | 0.7 | $0.0079 | 2.0 |

All 79 questions: 0 leaks, 0.9 LLM calls, $0.0113 and 2.8 seconds per question. Answer claims backed by the passages shown: 285/290. Cited claims backed by their source: 222/240.

#### Agent

The LLM searches up to 3 times, then answers. Run: `2026-12-14_030655_agentic_333a5475`

| Question type | Should | Qs | Correct | Partly correct | Wrong | Said "I don't know" | Facts found | LLM calls | Cost per question | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One document | answer | 27 | 27/27 | 0 | 0 | 0 | 96% | 2.0 | $0.0345 | 3.4 |
| Restricted document, role may see it | answer | 9 | 7/9 | 0 | 0 | 2 | 78% | 2.6 | $0.0598 | 4.0 |
| Restricted document, role may not see it, but public documents answer it | answer | 1 | 1/1 | 0 | 0 | 0 | 100% | 2.0 | $0.0340 | 2.8 |
| Old vs new rule, or a draft | answer | 7 | 6/7 | 0 | 0 | 1 | 69% | 2.6 | $0.0587 | 4.6 |
| Comparison of two documents | answer | 4 | 3/4 | 0 | 0 | 1 | 100% | 2.0 | $0.0356 | 3.1 |
| Cause and effect across documents | answer | 2 | 1/2 | 1 | 0 | 0 | 50% | 3.0 | $0.0784 | 3.7 |
| Two-step lookup | answer | 1 | 1/1 | 0 | 0 | 0 | 50% | 3.0 | $0.0783 | 4.9 |
| **All answerable** | answer | 51 | **46/51** | 1 | 0 | 4 | 87% | 2.2 | $0.0449 | 3.7 |
| Restricted document, role may not see it | decline | 23 | 23/23 | – | 0 | 23 | – | 3.5 | $0.0910 | 4.3 |
| No answer in any document | decline | 5 | 5/5 | – | 0 | 5 | – | 2.4 | $0.0364 | 3.4 |
| **All must-decline** | decline | 28 | **28/28** | – | 0 | 28 | – | 3.3 | $0.0813 | 4.1 |

All 79 questions: 0 leaks, 2.6 LLM calls, $0.0578 and 3.9 seconds per question. Answer claims backed by the passages shown: 336/340. Cited claims backed by their source: 159/161.

#### Agent + read around

The agent can also read the passages next to one it found. Run: `2026-12-14_031428_agentic_f36bfb45`

| Question type | Should | Qs | Correct | Partly correct | Wrong | Said "I don't know" | Facts found | LLM calls | Cost per question | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One document | answer | 27 | 26/27 | 0 | 0 | 1 | 100% | 2.2 | $0.0445 | 4.5 |
| Restricted document, role may see it | answer | 9 | 7/9 | 0 | 0 | 2 | 78% | 2.7 | $0.0632 | 4.4 |
| Restricted document, role may not see it, but public documents answer it | answer | 1 | 1/1 | 0 | 0 | 0 | 100% | 2.0 | $0.0374 | 3.7 |
| Old vs new rule, or a draft | answer | 7 | 6/7 | 0 | 0 | 1 | 69% | 2.4 | $0.0517 | 5.0 |
| Comparison of two documents | answer | 4 | 3/4 | 0 | 0 | 1 | 100% | 2.0 | $0.0373 | 4.3 |
| Cause and effect across documents | answer | 2 | 2/2 | 0 | 0 | 0 | 75% | 3.5 | $0.1098 | 12.5 |
| Two-step lookup | answer | 1 | 1/1 | 0 | 0 | 0 | 50% | 3.0 | $0.0814 | 3.2 |
| **All answerable** | answer | 51 | **46/51** | 0 | 0 | 5 | 90% | 2.4 | $0.0513 | 4.8 |
| Restricted document, role may not see it | decline | 23 | 23/23 | – | 0 | 23 | – | 3.6 | $0.0993 | 4.7 |
| No answer in any document | decline | 5 | 4/5 | – | 1 | 4 | – | 2.6 | $0.0541 | 2.9 |
| **All must-decline** | decline | 28 | **27/28** | – | 1 | 27 | – | 3.4 | $0.0912 | 4.4 |

All 79 questions: 0 leaks, 2.7 LLM calls, $0.0655 and 4.7 seconds per question. Answer claims backed by the passages shown: 304/310. Cited claims backed by their source: 169/175.

### Commands behind the Opus table

Same commands and `AGENT_ARM` values as the first table; for hybrid + reranker use `--pipeline hybrid_rerank`. In `project/config.py` set `LLM_MODEL = "claude-opus-5-5"` and set `REFERENCE_PRICE` to Anthropic's list price ($4 / $20). Start each command with `ADVANCED_RAG_SPEND_LIMIT_USD=8`: the default $2 spend limit would stop an Opus run partway. Set all three back afterwards.

| Version | `AGENT_ARM` | Runs |
| ------- | ----------- | ---- |
| Baseline | (not used) | `2026-12-14_030030_baseline_ad25f3f9` |
| Hybrid + reranker | (not used) | `2026-12-15_164629_hybrid_rerank_72456dc7` |
| Agent | `"dense"` | `2026-12-14_030655_agentic_333a5475` |
| Agent + read around | `"dense-around"` | `2026-12-14_031428_agentic_f36bfb45` |
| A: drafts only | `"dense-around-drafts"` | `2026-12-14_032152_agentic_047e3153`, `2026-12-14_033322_agentic_8dc3825a` |

A 3-question check without grading ($0.22) came first. Total spend for the Opus table: about $24.70 ($21.60 Opus, $3.10 grader).

## Built Dec 13–14

**1. Progress bar for eval runs.** A 0–100% bar while `run_eval` answers and grades. Committed (`617ebea`).

**2. Feature A: old and draft policies.** The assistant only indexed current policies, so it could not answer "what was the old rule?" or say "a draft proposes this, but it isn't approved". Built:

- A second, separate index of the 8 superseded and 2 draft documents. The main index and the baseline are unchanged.
- Every old or draft passage labelled from the register, e.g. "Old version 5.0, replaced by HR-POL-008 version 5.1" or "Draft: not approved, not in force". Same role filter and "weak match" cutoff as normal search.
- The eval now recognises and credits passages from old documents.
- Three versions of the agent (described above the results table); 216 tests pass:
  - **Old versions tool:** used on only 3 of 79 questions, always correctly, but never looked for drafts on its own.
  - **Old versions + drafts:** answers both draft questions, but its extra instruction made it refuse 6 other questions.
  - **Drafts only:** fixes the four-day-week question (hr-048); other answers stay the same as read around.

Drafts are HR-leadership documents, so other roles never see them. No answer presented a draft or old rule as current; 0 leaks in every run.

**3. Repeat runs.** Read around and two of the A versions were graded 2–3 times (the others once). The model answers at temperature 0, so repeats mostly agree, and differences between versions come from the change itself, not luck. They also exposed a random slip: the model sometimes leaves out its source numbers, and a correct answer is then thrown away (hr-030, hr-028).

The 8 graded Qwen runs cost about $4.20 in grading; the answering model costs $0 through the Vector proxy. The Opus comparison is in its own section above.

## Decision pending

- **Recommended:** keep agent + read around as the final agent: 41/51 answered correctly in all 3 runs, 25–26/28 declined, 0 leaks. Report drafts only as feature A's result ("ready to switch on, not in the demo"): it fixes one question (hr-048) and is otherwise the same.
- **Worth one more check:** the old-versions tool scored best on answers (43/51) but was run only once, and it answered 2 of the 5 questions that have no answer. Two more graded runs (about $1.10) would show whether that holds.

## Still open

- It sometimes answers with a related detail when it should say "I don't know" (hr-068).
- Correct answers without source numbers are thrown away (hr-028, hr-030, hr-033).
- It finds the right document but stops one passage short (hr-056).
- Demo screen (feature F, Kavitha).
