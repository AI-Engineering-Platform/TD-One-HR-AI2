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

## Run on all supported-language rows

Run `python -m project.pipeline.run_eval --rows all` to evaluate all 79 English
rows. The four French or cross-lingual rows are excluded because this corpus does
not include French.

## Judge metrics

`llm_judged.answer_correctness_rate` and `evidence_sufficiency_rate` use only
successfully judged answerable cases; a score of 1 counts as fully correct or
sufficient. Check `assessed_answerable_cases`, `unassessed_answerable_cases`, and
`failed_cases` before comparing runs: a partial result may not represent the
unassessed questions. When no case is judged, the rates remain `null`. Previously
saved runs are not changed.
