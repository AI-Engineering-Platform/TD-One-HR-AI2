# Day 2: branches

**Frank holds both tracks on Day 2.** Kavitha has been pulled onto an urgent request, so Frank does the pipeline work (Person A) and the data, eval and LLM work (Person B). The Day 3 rotation in [3day_plan.md](3day_plan.md#the-two-tracks) is unchanged for now. Every branch starts from `develop` and is merged back through a pull request. Tasks are in [3day_plan.md](3day_plan.md#day-2-more-data-then-hybrid--reranker); the stages and the rule for keeping a technique are in [3day_scope.md](3day_scope.md#after-the-baseline).

**Goal:** a baseline on enough questions to show real differences (Stage 1, 65 rows), and hybrid search + reranker measured against it.

## Before you start

- **Close Day 1:** merge the Day 1 runs (#38, `feat-f-day1-runs`) into `develop` and tag the merge commit `baseline-v1`. The demo runs from that tag; nothing on Day 2 changes it.
- **Each person has a proxy key in `.env`** (`VECTOR_PROXY_API_KEY=...`, see [.env.example](../../.env.example)): the real-LLM runs and the answer grader both call the model.
- **Reviews:** with one person on Day 2, Frank merges his own pull requests. Kavitha reads them before Day 3, which is also when Day 2's results get a second look.

## Branches

The work runs one branch after another, in the order below. The Stage 1 index goes on `feat-f-stage1-eval` rather than its own branch: it needs the four roles already committed there, and with one person nothing is gained by splitting it. The planned `feat-k-stage1-index` and `feat-k-hybrid-rerank` branches have no commits and aren't used.

| Order | Branch | What it does | Contents |
|---|---|---|---|
| 1 | `feat-f-stage1-eval` | Indexes all 247 English `Current` documents and runs the Stage 1 baseline | Already in: the 65 Stage 1 rows, the saved half-and-half split, HR leadership as a fourth role. To add: `DOC_IDS` in `config.py` set to every document (the 9 Managers documents come in, visible to Manager and above, and the 4 HR leadership documents, visible only to HR leadership), any `index.py` fixes, the corpus check passing on 247 documents, the threshold picked on the tuning half (in `config.py`), `judge_answers` wired in, the Stage 1 baseline run |
| 2 | `feat-f-hybrid-rerank` | Adds hybrid search + reranker behind `PIPELINE = "hybrid_rerank"`, all inside `retrieve()`; `answer()` and its dictionary don't change | BM25 + dense merged by RRF (formula in [3day_scope.md](3day_scope.md)), then the package's reranker reorders the top results; tests |
| 3 | `feat-f-hybrid-eval` | Compares hybrid + reranker with the Stage 1 baseline on the same split | The hybrid run, a comparison table (overall and per question type), and the check of the reranker score as the "I don't know" cutoff |
| 4 | `feat-f-stage3-rows` | Gets the Day 3 questions ready | The 14 Stage 3 rows (multi-hop, comparison, temporal) and the list of documents they need; any outside the 247 (a superseded version, for instance) is added to the Day 3 document list |

## Workflow

```
develop ──#38, tag baseline-v1──●(f-stage1-eval)──●(f-hybrid-rerank)──●(f-hybrid-eval)──●(f-stage3-rows)
                                 ├─ feat-f-stage1-eval ──┘     ↑                  ↑                 ↑
                                 ├─ feat-f-hybrid-rerank ──────┘                  │                 │
                                 ├─ feat-f-hybrid-eval ───────────────────────────┘                 │
                                 └─ feat-f-stage3-rows ─────────────────────────────────────────────┘
```

1. Merge #38 and tag `baseline-v1`. Then merge `develop` into `feat-f-stage1-eval`.
2. `feat-f-stage1-eval`: index all 247 documents, check the four roles against the new index, pick the threshold on the tuning half, and save the **Stage 1 baseline** run (`PIPELINE = "baseline"`, real LLM). Merge it.
3. `feat-f-hybrid-rerank` from `develop`: build it and check it on the tuning half before it merges.
4. `feat-f-hybrid-eval` from `develop`: run `PIPELINE = "hybrid_rerank"` on the same split, write the comparison, and decide whether hybrid + reranker is kept. Record the decision and the numbers behind it in the pull request, so Kavitha can check it on Day 3.
5. `feat-f-stage3-rows` last; nothing else today depends on it. Work on it while a long run is going (65 real-LLM answers plus the grader take a while).

## If the day runs short

Cut from the end, never from the start:

1. **Must:** the Stage 1 baseline run. Every later number is compared with it.
2. **Should:** hybrid + reranker and its comparison. If only the code is done, merge it behind its `PIPELINE` value and run the comparison first thing on Day 3.
3. **Can move:** the Stage 3 rows and their document check move to Day 3 morning, before the agent work starts.
4. **Dropped for today:** chunking variants (they move to December, see [3day_plan.md](3day_plan.md#after-the-session-decemberjanuary)).

## Rules for today

- **Pick on one half, score on the other.** The split is fixed and saved before any threshold or cutoff is picked; every reported score comes from the test half. Picking and scoring on the same rows flatters the result.
- **The Day 1 numbers no longer apply.** The 0.676 threshold was picked on 13 documents and will move with 247. The Stage 1 baseline run becomes the number to beat.
- **Report per question type** (`kind` and `tags` in the gold set) as well as overall, so a technique that helps one type and hurts another shows up.
- **Each row is scored as its asker's own role:** Manager rows as Manager, HR leadership rows as HR leadership, never a role above or below.
- **Keep the grader fixed:** the same judge model and rubric for the baseline run and the hybrid run, or the comparison means nothing.
- **The eval calls only `answer()`.** Hybrid + reranker lives inside `retrieve()`; the eval only switches `PIPELINE`. Holding both tracks makes it tempting to read pipeline internals from the eval; don't.

## Done when

- The Stage 1 baseline run is saved.
- Hybrid + reranker has a saved run on the same split, and the decision to keep it or not is recorded. It is kept only if it finds more answers, adds no leaks (context and answer leaks stay 0), and has a working "I don't know" cutoff.
- The Stage 3 rows and their documents are ready for Day 3 (or moved to Day 3 morning, see above).

## Watch

- **hr-031:** the one Day 1 retrieval miss (the neighbouring chunk of HR-POL-006 ranks first). It shows whether hybrid + reranker or chunking helps.
- **The "I don't know" cutoff under hybrid:** RRF scores come only from rank positions, so they can't tell a weak match from a strong one (see [3day_scope.md](3day_scope.md)). The cutoff has to come from the reranker score; if no reranker cutoff works on the tuning half, hybrid + reranker isn't kept.
- **Cost:** the reranker adds time per question. Record latency in both runs.
