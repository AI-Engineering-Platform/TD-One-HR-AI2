# 3-day plan

Who does what, day by day, to build the HR assistant described in [3day_scope.md](3day_scope.md) on the test set in [3day_dataset.md](3day_dataset.md). The team is **Kavitha and Frank**. Kavitha is on an urgent request on Day 2, so Frank holds both tracks that day.

The three days are a working session with a facilitator available; the presentation is in late January. So the session goes to the work that benefits most from the facilitator, the advanced techniques, and the work we can do on our own (UI, prompt polish, presentation) moves to December and January.

## Schedule at a glance

| When | Goal | Done when |
|---|---|---|
| **Day 1** | The baseline end to end with the **real LLM** on the 15 questions | The Day 1 target numbers hold, the real LLM answers, and the first eval run is saved |
| **Day 2** | Stage 1 data (all 247 English `Current` documents), then hybrid search + reranker | The Stage 1 baseline run is saved, and hybrid + reranker is compared with it on the same rows |
| **Day 3** | Stage 3 questions (multi-hop, comparison, temporal) and agentic retrieval | Agentic retrieval is compared with the best version so far, per question type, including cost per question |
| **December–January** | Prompt polish, chunking, Stage 2, UI, presentation | The demo runs from the UI and the results summary matches the eval runs |

What the stages and techniques are, and the rules for keeping one, are in [3day_scope.md](3day_scope.md#after-the-baseline). Each day starts only when the previous day's "done when" holds: if Day 1 overruns, Day 2 finishes the baseline first.

## The two tracks

The work splits into two tracks that meet at one function, `answer(question, role)`. Kavitha and Frank switch tracks each day, so both work on both sides of `answer()`. Each day's branches and pull requests belong to whoever holds the track that day.

- **Person A, the pipeline:** everything inside `answer()`: index, search, the LLM call, and each new technique behind the `PIPELINE` setting.
- **Person B, data, eval, LLM:** everything that judges `answer()` from outside: the test set for each stage, the eval, the LLM connection and the prompt.

Fixing what `answer()` takes and returns at kickoff lets both start without waiting: A builds with a fake LLM while B connects the real one, and B writes the eval before A's code is finished.

| | **Person A: pipeline** | **Person B: data, eval, LLM** |
|---|---|---|
| The question they answer | "Does the system run?" | "Are its answers right, and does it refuse when it should?" |
| Owns | `config.py`, `index.py`, `search.py`, `answer.py`, each technique | The test sets, the eval, the LLM connection, the prompt |
| Day 1 | Index, role filter, search, `answer()` with the real LLM | Connect the LLM, check the 15 questions, build and run the eval |
| Day 2 | Index all 247 documents; build hybrid + reranker | Stage 1 test set and split, Stage 1 baseline run, hybrid comparison; load the Stage 3 rows |
| Day 3 | Build agentic retrieval | Compare agentic retrieval with the best version so far |

The Day 1 target numbers in [3day_dataset.md](3day_dataset.md) check A's code: if `answer()` reproduces them, the index, filter, search and threshold are right.

| | **Person A: pipeline** | **Person B: data, eval, LLM** |
|---|---|---|
| Day 1 | Frank | Kavitha |
| Day 2 | Frank | Frank |
| Day 3 | Frank | Kavitha |

The switch happens at the start of each day, once the previous day's work is merged into `develop`. Whoever takes over a track reads the previous day's pull requests first. Day 1's branches and order are in [day1.md](day1.md); Day 2's, done one after another by Frank alone, are in [day2.md](day2.md).

## Code we reuse

Two sources. [harness_v1.ipynb](../experiments/harness_v1.ipynb) compares four search methods on the full corpus (its sections are labelled C1 to C6); it has no `answer()`, role filter, threshold or LLM, but its loading, chunking, embedding and scoring cells carry over. The bootcamp package `aieng-advanced-rag` (installed with the repo; import it, never edit it) provides the embedder, the LLM client, grounded generation with citations, the metrics, and the building blocks for Days 2 and 3. Everything marked **new** is written during the session.

**Person A: pipeline (Day 1)**

| Task | What to reuse | Where |
|---|---|---|
| Find the corpus, load the documents and their audiences | Corpus path lookup, `load_folder`, `scoring.load_register` | harness_v1 C1.1 to C1.2; the document list comes from `config.py` |
| Map each document's audience to a role | nothing | **new**: Employees → Employee, Managers → Manager, HR only and above → HR |
| Chunk 1,200 / 200 with `chunk_id`, `start`, `end` | `chunks_for` | harness_v1 C2.2. Skip its `doc_id="*"` relabel: it only serves the comparison's retriever |
| Embed chunks and questions | `SentenceTransformerEmbedder`: `.encode()` for chunks, `.encode_queries()` for questions (adds the BGE query prompt) | harness_v1 C2.3; `aieng.advanced_rag.retrieval.embedders` |
| Filter by role before ranking, then dense search | nothing: the package's `DenseRetriever` can't filter by audience | **new**: about 10 lines of numpy (keep allowed chunks, dot product, top 5), behind `retrieve(question, role, k)` |
| Threshold | nothing | **new**: one check against the value in `config.py` |
| Prompt, numbered citations, JSON parsing, abstention | `generate()` and `GENERATION_TEMPLATE`: numbers the passages, parses the JSON reply, abstains when no valid source is cited | `aieng.advanced_rag.pipeline.generate`; use it directly or as the model for a shorter version of our own |
| Citation check | `generate()`'s citation gate (`require_citations`) | same module; map the cited numbers back to chunk IDs |
| `answer()` | nothing | **new**: chains the steps above and returns the agreed dictionary |
| Corpus check | nothing | **new** (see "Corpus check" in [3day_scope.md](3day_scope.md)) |

**Person B: data, eval, LLM (Day 1)**

| Task | What to reuse | Where |
|---|---|---|
| Connect the real LLM | `choose_models`, `ChatCompleter`, `resolve_api_key`, `resolve_base_url` (Vector proxy key, model choice, cost tracking) | the 10-line example in [01_harness_and_baseline.ipynb §7](../../implementations/regulatory_policy_qa/01_harness_and_baseline.ipynb); model choice in [docs/models-and-spend.md](../../docs/models-and-spend.md) |
| Load the gold rows | `SyntheticSet.from_jsonl` | harness_v1 C1.3; keep only the rows of the current stage |
| Answer key for hit@5 | `gold.qrels(chunks)` | harness_v1 C2.2 |
| Run the questions | nothing | **new**: one loop that calls `answer()` per row and keeps the results |
| hit@5 and MRR | `first_gold_rank` and the per-question table, or `hit_at_k` and `reciprocal_rank` | harness_v1 C6.1; `aieng.advanced_rag.evaluation.metrics` |
| Pick the threshold | nothing | **new**: the top-1 score of each row; the lowest answerable score minus 0.01 (from Stage 1, on one half of the rows only) |
| Abstention ("I don't know" on the no-answer rows, LLM skipped or not) | `score_null_detection` | `aieng.advanced_rag.evaluation.metrics`; count `llm_called` from `answer()` |
| Context leaks | `scoring.context_leaks` | harness_v1 C4.2, run on `answer()`'s retrieved chunks |
| Answer leaks | `scoring.answer_leaks` | [hr_gold_set/scoring.py](../../hr_gold_set/scoring.py); not used in harness_v1 |
| Grade answers right or wrong | Mark the answers by hand, or use `judge_answers` (an LLM grader; needed from Stage 1, when there are too many to mark by hand) | `aieng.advanced_rag.evaluation.answers` |
| Record each run's settings | the `setup` record | harness_v1 C5.3; add `PIPELINE` and the corpus sha256, and write it to a folder per run (**new**) |

**Days 2 and 3 (both)**

| Task | What to reuse | Where |
|---|---|---|
| Keyword search (BM25) for hybrid | the package's sparse retriever; the hybrid (RRF) cells of harness_v1 | [sparse.py](../../aieng-advanced-rag/aieng/advanced_rag/retrieval/sparse.py); harness_v1 C2.3 to C2.5 |
| Reranker | the package's rerankers | [rerankers.py](../../aieng-advanced-rag/aieng/advanced_rag/retrieval/rerankers.py); worked example in [02_retrieval_levers.ipynb](../../implementations/regulatory_policy_qa/02_retrieval_levers.ipynb) |
| Chunking variants (if time) | the package's chunkers | [chunkers.py](../../aieng-advanced-rag/aieng/advanced_rag/retrieval/chunkers.py); [03_chunking_variants.ipynb](../../implementations/regulatory_policy_qa/03_chunking_variants.ipynb) |
| Agent loop and tools | the package's agent loop | [agents/](../../aieng-advanced-rag/aieng/advanced_rag/agents/); worked examples in [02_agentic_retrieval.ipynb](../../implementations/cross_document_synthesis/02_agentic_retrieval.ipynb) and [agent_native_retrieval](../../implementations/agent_native_retrieval/) |

## Kickoff (Day 1, both, 30 min)

Agree these before anyone writes code:

1. **The track rotation** (above): Frank is Person A and Kavitha is Person B on Day 1.
2. **Repo layout** (the folders already exist, each with a README; see [project/README.md](../README.md)): `project/config.py` (every setting, read by the pipeline and the eval), `project/pipeline/` (pipeline code), `project/eval/` (eval script) with `project/eval/runs/` (one folder per run, committed), `project/tests/` (pipeline tests), `project/app/` (UI, later). To agree: the eval imports `answer()` as `from project.pipeline.answer import answer`, run from the repo root (the first code PR adds the `__init__.py` files).
3. **The chunk record:** `chunk_id` (`"{doc_id}::{i:04d}"`), `doc_id`, `audience`, `text`, `start`, `end`.
4. **The `answer()` contract.** The eval and the UI call only this function, so both tracks can build against it from the first hour:

   ```python
   answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
   ```

   `trace` is optional and empty in the baseline. It's reserved for the steps of the agentic version on Day 3, so the contract doesn't change later.

5. **Roles (agreed):** Employee, Manager, HR and HR leadership, one per audience level. Each sees its own documents and every level below: Manager sees Employee and Managers documents, HR adds HR-only documents, HR leadership sees everything. See [3day_scope.md](3day_scope.md#decision-four-roles-one-per-audience-level).
6. **Which LLM provider and model** the team credit covers. Person B confirms it in the first hour.
7. **Working rules:**
   - **Branches:** `3day-build` holds the planning docs only. Code goes on one branch per feature, named `feat-<initial>-<feature>` after whoever builds it (`f` for Frank, `k` for Kavitha; for example `feat-f-config`, `feat-k-llm`), each branched from `develop` and merged back through a pull request. Before Day 1, the gold set and these docs are merged into `develop`, so every feature branch starts with both.
   - Never commit `.env`.
   - Every setting lives in `config.py` only.
   - Every eval run saves to its own folder.
8. **How the LLM cites passages. Recommended: numbers.** The prompt labels the 5 passages `[1]` to `[5]`, the model cites numbers, and the code maps each number back to its chunk ID (`retrieved_ids[n - 1]`) before the citation check. The alternative has the model copy chunk IDs such as `HR-POL-026_bereavement-jury-duty-and-other-leaves-policy.md::0003`. Why numbers: one wrong character in a 70-character ID gets a correct citation dropped, which can turn a correct answer into "I don't know"; the model can't invent a believable passage number outside 1 to 5; the bootcamp package uses numbers for this reason. The `answer()` contract doesn't change: `citations` still returns chunk IDs. Neither approach catches a model citing the wrong retrieved passage; only reading the answers does.
9. **Leave room for Days 2 and 3.** The document list in `config.py` can be set to all documents, not only the 13; a `PIPELINE` setting in `config.py` (`"baseline"` for now) picks the pipeline version; `answer()` gets its passages from one function, `retrieve(question, role, k)`, so hybrid, a reranker or an agent can replace it; the eval reports scores per question type (`kind` and `tags`) as well as overall.
10. **The agent rules for Day 3** (from [3day_scope.md](3day_scope.md#after-the-baseline)): the agent's search tool applies the audience filter itself, a rule for when the agent says "I don't know", a cap on searches and LLM calls per question, and the same `answer()` dictionary. Agreeing them now, with the facilitator, leaves Day 3 for building.

## Day 1: the baseline

**Goal:** the full pipeline runs end to end with the real LLM on the 15 questions, and reproduces the target numbers.

| | **Person A: pipeline** | **Person B: data, eval, LLM** |
|---|---|---|
| Morning | `config.py`: paths, the document list (the 13 for now, settable to all), roles, chunk size, top-k, threshold, model, `PIPELINE = "baseline"`. `index.py`: load the corpus (with the corpus check in the scope doc) → chunk (1,200 / 200) → tag each chunk's audience → embed with `bge-small-en-v1.5`, normalised | **Connect the LLM first.** Put the key in the git-ignored `.env`, send hr-029 (should answer) and hr-045 (should decline), and record whether the JSON parses, latency and tokens. Hand `call_real_llm(prompt)` to A before lunch. It's the step most likely to stall (key, provider, reply format), so it goes first. Then **check the 15 questions**: read each row against its document (the quote answers the question, the reference says only what's asked, the blocked rows' leak markers are exact, the null topics appear in none of the 13 documents) |
| Midday | `search.py`: `filter_by_audience` **before** ranking, then `dense_search` with the BGE query prompt, both behind `retrieve(question, role, k)`. `answer.py` with a fake LLM and the citation check | **Build the eval.** The scoring cells adapted from harness_v1, plus the new parts (threshold pick, abstention, answer leaks, scores per question type). Each run saves `per_question.csv`, `summary.txt` and `setup.json` (settings including `PIPELINE`, + corpus sha256) to its own folder. Until A's `answer()` is ready, test the cells on a dummy `answer()` that returns the contract with fixed values |
| Afternoon | Put `call_real_llm` into `answer.py` behind a setting in `config.py`. Every failure (a timeout, a reply that isn't JSON, JSON wrapped in extra text) ends as "I don't know", never as a crash. Tests: an Employee never gets an HR chunk, HR still reaches HR documents, chunk IDs are unique and offsets exact, a made-up chunk ID is dropped by the citation check | **Run the eval.** First with the fake LLM, to check the target numbers; then with the real LLM. Read the 15 answers, mark each right or wrong, check the answer leaks on the 3 blocked rows. One quick prompt pass if hr-045 or hr-066 doesn't decline; the rest of the tuning waits until December |

**End of day (both, 30 min):** run the eval together and save the run. **Done when:**

- The target numbers in [3day_dataset.md](3day_dataset.md) hold with the fake LLM: 127 chunks · hit@5 9/10 · context leaks 0/15 · threshold 0.676 · 3 of 5 no-answer rows caught by the threshold · 0 of 10 answerable rows refused.
- The real-LLM run is saved, with 0 answer leaks on the blocked rows and each answer marked right or wrong.
- The baseline is committed and tagged (for example `baseline-v1`). The demo will run on this version.

**Traps:**

- Missing the BGE query prompt: scores shift and the threshold breaks.
- Filtering after ranking instead of before.
- Dropping `start`/`end` from chunks: hit@5 can't be scored.
- Committing `.env`.
- The eval calling anything except `answer()`.
- The corpus changing without anyone noticing: a changed file moves the gold offsets, and hit@5 drops with no error. Never edit `data/hr_corpus/` (see its README).

## Day 2: more data, then hybrid + reranker

**Goal:** a baseline on enough questions to show real differences, and the first advanced technique measured against it.

Frank does both columns on Day 2, one task after another, in the order and with the cut list in [day2.md](day2.md). Chunking variants are dropped for the day.

| | **Person A: pipeline** | **Person B: data, eval, LLM** |
|---|---|---|
| Morning | **Stage 1 index.** Set the document list to all 247 English `Current` documents, rebuild the index (the 9 Managers documents now come in, visible to Manager and above, and the 4 HR leadership documents, visible only to HR leadership), and check that loading and the corpus check still pass | **Stage 1 test set.** Load the Stage 1 rows (65; see [3day_dataset.md](3day_dataset.md#full-scope)), fix the half-and-half split and save it, pick the threshold on one half. Run the baseline: this is the **Stage 1 baseline**. Set up `judge_answers`, since 65 answers are too many to mark by hand |
| Midday | **Hybrid + reranker** behind `PIPELINE = "hybrid_rerank"`: BM25 and dense search merged, then the reranker reorders the top results, all inside `retrieve()` | **Load the Stage 3 rows** (14 multi-hop, comparison and temporal) and check which documents they need: any outside the 247 (a superseded version, for instance) is added for Day 3 |
| Afternoon | Fix what the eval turns up. Chunking variants behind a setting if time remains | **Compare hybrid + reranker with the Stage 1 baseline** on the same split, overall and per question type. Check whether the reranker's score can serve as the "I don't know" cutoff (pick it on the same half as the threshold) |

**End of day (Frank, 30 min):** write up the decision on hybrid + reranker in its pull request for Kavitha. **Done when:**

- The Stage 1 baseline run is saved.
- Hybrid + reranker has a saved run on the same split, and the team has decided to keep it or not: kept only if it finds more answers with no new leaks and a working "I don't know" cutoff.
- The Stage 3 rows and their documents are ready for Day 3.

## Day 3: agentic retrieval

**Goal:** agentic retrieval built, and measured against the best version so far on the questions it's meant for.

| | **Person A: pipeline** | **Person B: data, eval, LLM** |
|---|---|---|
| Morning | **The agent**, behind `PIPELINE = "agentic"`, using the package's agent loop. One search tool that wraps `retrieve()` with the asker's role fixed, so the agent can't search as anyone else. Apply the cap on searches and LLM calls agreed at kickoff | Add the Stage 3 rows to the test set. Extend the eval with cost and latency per question (LLM calls, tokens, seconds) |
| Midday | Map the agent's output to the `answer()` contract: `retrieved_ids` lists every chunk the agent saw, the citation check runs against that list, `trace` records the steps. Apply the agreed "I don't know" rule | Run agentic retrieval and the best version so far on the same rows. Read the multi-hop answers: does the agent combine the right passages? |
| Afternoon | Fix what the eval turns up | **Compare**, per question type: answers right, abstention, leaks, cost per question |

**End of day (both, 30 min):** **Done when:**

- Agentic retrieval has a saved run on the same rows as the best version so far.
- A comparison table per question type exists, with cost per question.
- Context and answer leaks are 0.
- The team has decided which version the demo uses.

## After the session (December–January)

No facilitator is needed for these, so they come after the session, in this order:

1. **Prompt polish:** hr-045 and hr-066 decline, one change per run with a version label (`v1`, `v2`, ...), and no answerable row starts being refused.
2. **Chunking variants**, if Day 2 didn't get to them.
3. **Stage 2:** superseded and draft documents, with a document-status filter.
4. **Chat UI** (Streamlit or Gradio, decided then): pick a role (Employee / Manager / HR / HR leadership), type a question, see the answer with its source document, or the message *"I couldn't find an answer in the documents available to your role."* The UI calls only `answer()`, and never shows that a restricted document exists.
5. **Results summary and presentation:** a baseline vs. advanced table from the saved eval runs, and a demo script: one answered question, one access pair (the same question as HR, then as Employee), one null question, and one multi-hop question if agentic retrieval is kept.

## If we fall behind

- **Day 1 overruns:** Day 2 morning finishes the baseline; hybrid + reranker shrinks to the afternoon; agentic retrieval may move to after the session.
- **The LLM provider isn't ready:** the pipeline and eval run with the fake LLM; Day 2 retrieval work (Stage 1, hybrid + reranker) needs no LLM for hit@5 and MRR, so it goes ahead.
- **A Day 1 number doesn't match:** stop and find out why before building on it. The traps list above covers the usual causes.
- **Day 3 runs short:** a working agent on a few Stage 3 rows, with its trace, is enough to show; the full comparison can finish after the session.

## Daily rhythm

- **Start of day (15 min):** what each person does today, what they need from the other, and what to ask the facilitator.
- **End of day (30 min):** run the eval together, save the run, and check the day's "done when".
