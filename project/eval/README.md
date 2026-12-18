# eval/

The eval scores the pipeline on the test set. Owned by Person B.

- End-to-end runs call `answer(question, role)`; retrieval-only runs pass a `retrieve(question, role)` callback to the shared scorer.
- The implementation is [project/pipeline/eval.py](../pipeline/eval.py).
- The scoring functions (`can_see`, `context_leaks`, `answer_leaks`) come from [hr_gold_set/scoring.py](../../hr_gold_set/scoring.py).
- The test set and the target numbers it must reproduce are in [docs/3day_dataset.md](../docs/3day_dataset.md).
- Every run saves to its own folder in [runs/](runs/), including per-question scores, traces, aggregate metrics and setup metadata.

The eval script is created on Day 1 on a `feat/...` branch.

## Run the Day 1 evaluation

From the repository root, run `python -m project.pipeline.run_eval`. The runner
selects the 15 cases listed in [docs/3day_dataset.md](../docs/3day_dataset.md),
loads the index and permission register, calls `answer()` through the shared
evaluator, and saves a uniquely named report folder under `runs/`. The
`USE_REAL_LLM` setting in `project/config.py` determines whether the real LLM or
the configured fake LLM is used.

## Run on all rows, by section

`python -m project.pipeline.run_eval --rows all` runs 79 of the 83 gold rows. The 4 French rows (tagged `french` or `cross_lingual`) are left out, as there are no French documents. Each row's section is saved in `setup.json`, and `summary.json` gets a `by_section` summary for each. `compare_runs` reports each section separately, with no all-rows total:

| Section | Rows | Source |
| --- | --- | --- |
| Main test | 32 | `stage1_split.json` "test". The headline: neither version was tuned on it |
| Multi-document | 11 | `stage3_rows.json` "rows" |
| Tuning set | 33 | `stage1_split.json` "tune". Cutoffs were picked on it, so it is never part of the headline |
| Old and draft policies | 3 | `stage3_rows.json` "moved_to_stage2" |

The run stops if a row is in two sections, or if a row that isn't French is in none.

## Cost per question

Each run reports two costs for the answering model. The **actual** cost is $0: the package's price table prices `LLM_MODEL` at $0, as we use it free through the Vector proxy. The **reference** cost prices the same tokens at `REFERENCE_PRICE` in `project/config.py`, a market price for the same model from a public host, so the agent's extra calls can be shown in dollars. It is labelled as a reference wherever it appears and never added to the actual cost. Questions refused at the cutoff make no LLM call and cost $0 at either price. The grader's cost is reported apart (`judge_cost_usd_estimate` in `setup.json`).

## Judge metrics

`llm_judged.answer_correctness_rate` and `evidence_sufficiency_rate` use only
successfully judged answerable cases; a score of 1 counts as fully correct or
sufficient. Check `assessed_answerable_cases`, `unassessed_answerable_cases`, and
`failed_cases` before comparing runs: a partial result may not represent the
unassessed questions. When no case is judged, the rates remain `null`. Previously
saved runs are not changed.
