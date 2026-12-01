# Day 1: branches and merge order

Day 1 builds the baseline end to end (see [3day_plan.md](3day_plan.md#day-1-the-baseline) for the tasks and the "done when"). **Frank is Person A (pipeline) and Kavitha is Person B (data, eval, LLM).** Every branch starts from `develop` and is merged back through a pull request. Branch names are `feat/<initial>/<feature>`: `f` for Frank, `k` for Kavitha.

## Before the first branch

The planning docs and the `project/` folders are on `3day-build`. Merge `3day-build` into `develop` first, so every feature branch starts with them. The gold set is already in `develop` (PR #19).

## Branches

| Branch | Contents | Merge by |
|---|---|---|
| `feat/f/config` | `project/config.py` (paths, the 13-document list, roles, chunk size 1,200 / 200, top-k 5, threshold, model, `PIPELINE = "baseline"`) and the `__init__.py` files that make `from project.pipeline.answer import answer` work | **First hour.** It's small, and both tracks import it |
| `feat/k/llm` | `call_real_llm(prompt)` in `project/pipeline/llm.py`, checked on hr-029 (should answer) and hr-045 (should decline) | **Before lunch.** This is the hand-off from B to A |
| `feat/f/pipeline` | `project/pipeline/index.py`, `search.py` (`retrieve(question, role, k)`), `answer.py`, and the tests in `project/tests/` | Afternoon |
| `feat/k/eval` | The eval script in `project/eval/`, plus the first saved run in `project/eval/runs/<run>/` | End of day, after `feat/f/pipeline` |

`llm.py` sits in `project/pipeline/` but is written by Person B on Day 1. A only calls it from `answer.py`.

## Workflow

```
develop ──●(3day-build docs)──●(feat/f/config)──●(feat/k/llm)──●(feat/f/pipeline)──●(feat/k/eval)──tag baseline-v1
            │                    ↑    │            ↑             ↑                    ↑
            ├─ feat/f/config ────┘    │            │             │                    │
            ├─ feat/k/llm ────────────┼────────────┘             │                    │
            │                         ├─ feat/f/pipeline ────────┘ (merge develop     │
            │                         │                             to pick up llm.py)
            │                         └─ feat/k/eval ─────────────────────────────────┘ (dummy answer() until the pipeline lands)
```

1. Merge `3day-build` into `develop`.
2. Frank branches `feat/f/config` from `develop`, and Kavitha branches `feat/k/llm` from `develop`.
3. Merge `feat/f/config` in the first hour.
4. Frank branches `feat/f/pipeline` and Kavitha branches `feat/k/eval`, both from the updated `develop`. Until the pipeline is ready, the eval runs on a dummy `answer()` that returns the agreed dictionary with fixed values.
5. Merge `feat/k/llm` before lunch. Frank merges `develop` into `feat/f/pipeline` to pick up `llm.py`.
6. Merge `feat/f/pipeline` in the afternoon, once its tests pass and it reproduces the target numbers with the fake LLM.
7. Kavitha merges `develop` into `feat/k/eval`, runs the eval with the fake LLM and then the real one, and merges the branch with the saved run.
8. End of day, together: check the target numbers in [3day_dataset.md](3day_dataset.md#target-numbers-for-day-1), then tag `baseline-v1` on `develop`. The demo runs on this tag.

## Rules

- Each branch touches only its own files, so the pull requests don't conflict. A setting that B needs goes into `config.py` through a small pull request, never into a second file.
- Never commit `.env`.
- On Day 2 the tracks switch: Kavitha is Person A and Frank is Person B.
