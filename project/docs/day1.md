# Day 1: branches

**Frank is Person A (pipeline) and Kavitha is Person B (data, eval, LLM).** Every branch starts from `develop` and is merged back through a pull request. Tasks are in [3day_plan.md](3day_plan.md#day-1-the-baseline).

## Before you start

The gold set is in this repo (`hr_gold_set/`), but the HR documents are in a separate repo and stored as a zip. Clone it next to this repo and unzip it. Run from the folder that holds `TD-One-HR-AI2`:

```bash
git clone https://github.com/rouzbeh-afrasiabi/the_bank_hr_corpus.git
cd the_bank_hr_corpus
unzip The_Bank_HR_Corpus_CC_BY_SA_4.0.zip -d extracted
```

`config.py` finds it there. If you put it anywhere else, set `HR_CORPUS_DIR` to the `hr_documents_CC_BY_SA_4.0` folder.

## Branches

| Branch | What it does | Contents | Merge by |
|---|---|---|---|
| `feat-f-config` | Holds every setting in one place, so the pipeline and the eval read the same values | `config.py` and the `__init__.py` files | First hour |
| `feat-k-llm` | Connects the real LLM: sends a prompt, returns its reply | `call_real_llm(prompt)` in `pipeline/llm.py` | Before lunch |
| `feat-f-pipeline` | Builds `answer(question, role)`: index, role filter, search, threshold, LLM call, citation check | `index.py`, `search.py`, `answer.py`, tests | Afternoon |
| `feat-k-eval` | Scores `answer()` on the 15 questions and saves the run | The eval and the first saved run | End of day |

## Workflow

```
develop ──●(3day-build)──●(f-config)──●(k-llm)──●(f-pipeline)──●(k-eval)──tag baseline-v1
            ├─ feat-f-config ──┘          ↑          ↑              ↑
            ├─ feat-k-llm ────────────────┘          │              │
            ├─ feat-f-pipeline ──────────────────────┘              │
            └─ feat-k-eval ─────────────────────────────────────────┘
```

1. Merge `3day-build` into `develop`.
2. Merge `feat-f-config`, then `feat-k-llm`. The other two branches merge `develop` to pick them up.
3. Merge `feat-f-pipeline`, then `feat-k-eval` with the saved run.
4. Check the target numbers together and tag `baseline-v1`.
