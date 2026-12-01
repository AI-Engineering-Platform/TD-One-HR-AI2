# eval/

The eval scores the pipeline on the test set. Owned by Person B.

- It calls only `answer(question, role)`, never the pipeline's internals.
- The scoring functions (`can_see`, `context_leaks`, `answer_leaks`) come from [hr_gold_set/scoring.py](../../hr_gold_set/scoring.py).
- The test set and the target numbers it must reproduce are in [docs/3day_dataset.md](../docs/3day_dataset.md).
- Every run saves to its own folder in [runs/](runs/).

The eval script is created on Day 1 on a `feat/...` branch.
