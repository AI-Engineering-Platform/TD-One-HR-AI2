# project/

The team's code for the HR assistant. The plan is in [docs/3day_scope.md](docs/3day_scope.md) (what we build and why) and [docs/3day_plan.md](docs/3day_plan.md) (who does what, day by day).

| Folder | What goes there | Owner |
| --- | --- | --- |
| [docs/](docs/) | The scope, the day plan and the 3-day test set | Both |
| `config.py` | Every setting, read by the pipeline and the eval (created on Day 1) | Person A |
| [pipeline/](pipeline/) | The pipeline: index, search, `answer()` | Person A |
| [eval/](eval/) | The eval and its saved runs | Person B |
| [tests/](tests/) | Tests for the pipeline | Person A |
| [app/](app/) | The UI (December–January) | Decided later |
| [experiments/](experiments/) | Comparisons behind past decisions, such as `harness_v1.ipynb` for dense retrieval | Both |

The gold set and its scoring functions are in [hr_gold_set/](../hr_gold_set/), outside this folder.

## Rules

- The eval and the UI call only `answer(question, role)`, never the pipeline's internals.
- Every setting lives in `config.py` only. Docs cite it; they don't redefine it.
- Never commit `.env` (it holds the LLM key and is git-ignored).
- Code goes on a `feat/<initial>/<feature>` branch from `develop` (for example `feat/f/config`), merged through a pull request.
- Person A and Person B switch each day: Frank is A and Kavitha is B on Day 1 (see [docs/3day_plan.md](docs/3day_plan.md#the-two-tracks)).
