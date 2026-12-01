# eval/

The eval scores the pipeline on the test set. Owned by Person B.

- End-to-end runs call `answer(question, role)`; retrieval-only runs pass a `retrieve(question, role)` callback to the shared scorer.
- The implementation is [project/pipeline/eval.py](../pipeline/eval.py).
- The scoring functions (`can_see`, `context_leaks`, `answer_leaks`) come from [hr_gold_set/scoring.py](../../hr_gold_set/scoring.py).
- The test set and the target numbers it must reproduce are in [docs/3day_dataset.md](../docs/3day_dataset.md).
- Every run saves to its own folder in [runs/](runs/), including per-question scores, traces, aggregate metrics and setup metadata.

The eval script is created on Day 1 on a `feat/...` branch.
