# pipeline/

The pipeline behind `answer(question, role)`. Owned by Person A. The files are created on Day 1, on `feat/...` branches. Their settings come from [project/config.py](../config.py) (paths, the document list, roles, chunk size, top-k, threshold, model, `PIPELINE`), created on Day 1 as well.

| File | What it does |
| --- | --- |
| `index.py` | Loads the corpus, chunks it, tags each chunk's audience, embeds the chunks |
| `search.py` | `retrieve(question, role, k)`: the audience filter **before** ranking, then dense search |
| `answer.py` | `answer(question, role)`: threshold, one LLM call, citation check |
| `eval.py` | Runs retrieval-only or end-to-end evaluation, scores metrics, checks access, and saves run reports |

## The contract

The UI and end-to-end eval call this function. Retrieval-only eval supplies a `retrieve(question, role)` callback to the same scoring runner.

```python
answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
```

`trace` is empty in the baseline and is reserved for the agent's steps on Day 3.
For agent runs, each trace event should expose returned `evidence_ids` or `doc_ids`, optional `context_ids`, and `retrieval_calls`/`tool_calls`; the evaluator independently checks each exposed source against the permission labels.

Each chunk is a record with `chunk_id` (`"{doc_id}::{i:04d}"`), `doc_id`, `audience`, `text`, `start` and `end`. Keep `start` and `end`: the eval needs them to score hit@5.

Hybrid search, a reranker and the agent (Days 2 and 3) replace what `retrieve()` does, chosen by the `PIPELINE` setting, so `answer()` doesn't change.

## Evaluation harness

`eval.py` loads the gold JSONL cases, maps permission-authorized evidence spans to indexed chunks, runs a callback, scores each question, and saves a report. Use `mode="retrieval"` with a retriever callback or `mode="end_to_end"` with `answer(question, role)`. Pass the indexed chunk records (including `doc_id`, `start`, `end`, and `text`) and the corpus permission register. Expected status comes from the gold labels and evidence visible to the asker; an explicit `expected_status` takes precedence.

Retrieval metrics are averaged over expected-answer cases. Precision always divides by K, so missing result slots count as irrelevant. `fact_recall_at_k` is also reported: it measures required facts covered and avoids treating equivalent passages as separate facts.

| Metric | What it measures | Why it matters |
| --- | --- | --- |
| Rate@K | Answerable questions with at least one relevant chunk in the top K / answerable questions. | Shows whether retrieval finds any usable evidence. |
| Recall@K | Unique relevant chunks retrieved / unique relevant chunks known for each answerable question; then averaged. | Measures evidence coverage, not just whether one chunk was found. |
| Precision@K | Unique relevant results in the top K / K; unfilled slots are non-relevant. | Shows how much of the returned context is useful. |
| MRR@K | Reciprocal rank of the first relevant chunk; zero when none is found. | Rewards systems that surface useful evidence early. |
| Fact Recall@K | Required facts covered by retrieved evidence / required facts, using the gold-set scorer. | Checks coverage when multiple passages express the same fact. |
| Abstention Rate | `ABSTAIN` responses / all evaluated questions. | Tracks how often the system declines to answer. |
| Correct / False Abstention Rate | Abstentions on expected-`ABSTAIN` cases / expected-`ABSTAIN`; abstentions on expected-`ANSWER` cases / expected-`ANSWER`. | Distinguishes safe refusals from missed answers and unnecessary refusals. |
| Access Violation Count | Executions exposing unauthorized or unmapped evidence in results, context, traces, or citations. | Verifies permissions independently of the pipeline's own checks. |
| Call Budget Violation Count | Executions whose traced tool calls exceed the configured budget. | Detects excessive or uncontrolled agent/tool use. Missing agent call counts make the security result incomplete. |
| Latency P50/P95 | Median and 95th-percentile elapsed time per execution. Retrieval-only and end-to-end are reported in separate runs. | Captures typical responsiveness and tail delays. |
| Average Tokens | Input plus output tokens per system execution, with input/output also recorded separately. Judge usage is excluded. | Measures LLM operating cost and supports fair system comparisons. |
| Average Retrieval Calls | Retrieval calls per execution, including agent iterations when present in the trace. | Shows how much retrieval work the system needs. |
| Evidence Sufficiency / Answer Correctness | Optional judge rates for fully sufficient evidence and fully correct answers, respectively, among answerable cases. | Measures evidence support and answer quality beyond deterministic retrieval scores. |
| Groundedness / Citation Correctness | Optional judge ratios of supported factual claims / total claims and supported claim-citation pairs / total pairs. Citation IDs are also validated deterministically. | Checks whether answers and their citations are actually supported by retrieved text. |

LLM judging is opt-in via a judge callback (or `judge_with_llm`) and uses separate latency/token accounting; keep the judge model and rubric fixed when comparing runs. Results are also grouped by question kind. No multi-hop success metric is included. Runs save `per_question.csv`, `traces.jsonl`, `summary.json`, `summary.txt`, and `setup.json` under `project/eval/runs/`; the setup records dataset/corpus hashes, permissions, K, pipeline, budgets, and judge model. Optional baseline differences are written only when the recorded settings match.
