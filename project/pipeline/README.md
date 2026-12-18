# pipeline/

The pipeline behind `answer(question, role)`. Owned by Person A. The files are created on Day 1, on `feat/...` branches. Their settings come from [project/config.py](../config.py) (paths, the document list, roles, chunk size, top-k, threshold, model, `PIPELINE`), created on Day 1 as well.

| File | What it does |
| --- | --- |
| `index.py` | Loads the corpus, chunks it, tags each chunk's audience, embeds the chunks |
| `search.py` | `retrieve(question, role, k)`: the audience filter **before** ranking, then dense search (`PIPELINE = "baseline"`) or hybrid search + reranker (`"hybrid_rerank"`). `score_cutoff()` gives the matching "I don't know" cutoff |
| `answer.py` | `answer(question, role)`: dispatches baseline, hybrid or agentic answering |
| `threshold.py` | Picks the "I don't know" cutoff on the Stage 1 tuning half: `THRESHOLD`, or `RERANK_THRESHOLD` with `--pipeline hybrid_rerank` |
| `compare_runs.py` | Compares two saved runs (overall, by question type, rows whose outcome changed), including the grader's two support scores: answer claims backed by the passages shown, and cited claims backed by their source; reads run folders only |
| `progress.py` | The 0-100% bar `run_eval` prints to stderr while it answers and grades (one line per 10% when the output goes to a file) |
| `sections.py` | Splits the 79 tested gold rows (all but the 4 French ones) into the sections an all-rows run (`run_eval --rows all`) reports separately: Main test, Multi-document, Tuning set, Old and draft policies |
| `llm.py` | Sends grounded prompts to the real LLM, parses JSON, validates citations, and maps source numbers back to chunk IDs |
| `eval.py` | Runs retrieval-only or end-to-end evaluation, scores metrics, checks access, and saves run reports |

## Real LLM connection

`llm.py` performs these steps:

1. Receives a question and a sequence of passages retrieved by the dense pipeline.
2. Rejects an empty question or an empty passage list.
3. Builds one grounded prompt with passages numbered `[1]`, `[2]`, and so on.
4. Instructs the model to use only those passages, avoid outside knowledge, and
   decline when they do not answer the question.
5. Requests a JSON response containing `answer`, `citations`, and `not_stated`.
6. Loads the model, timeout, and token limit from `project/config.py`.
7. Resolves the Vector proxy URL and API key through the bootcamp package.
8. Sends the prompt to the configured `LLM_MODEL` with zero temperature and
   reasoning disabled.
9. Uses `ChatCompleter` to collect token usage and report call timing to the
   package meter, and returns an empty result for API errors, timeouts, or empty
   completions.
10. Extracts a JSON object even when it is surrounded by prose or fences, and
    validates that `answer` is a string, `citations` is a list, and
    `not_stated` is a boolean.
11. Converts valid citation numbers into the retrieved chunk IDs at the matching
    positions.
12. Records out-of-range integer citations as dropped; malformed citation types
    cause an abstention rather than being coerced.
13. Returns an abstention when `not_stated` is true, the answer is empty, or no
    citation resolves to a retrieved chunk.
14. Otherwise returns the trimmed answer together with validated chunk IDs and
    any dropped citation numbers.
15. Leaves the threshold decision and the final abstention wording to `answer.py`
    so all pipeline versions keep the same output contract.

`llm.py` provides `call_real_llm(prompt)`, the Day 1 connection to the
model set by `LLM_MODEL` in `project/config.py`. The token limit and timeout
also come from that config.
The function reads the Vector proxy URL and API key from the environment or the
git-ignored `.env` file through the bootcamp package. The OpenAI SDK is used as
the transport for the proxy's OpenAI-compatible API; `ChatCompleter` records
usage and call timing for evaluation.

`build_grounded_prompt(question, passages)` labels retrieved passages `[1]`,
`[2]`, and so on, and instructs the model to return only JSON:

```json
{"answer": "answer text or empty string", "citations": [1, 2], "not_stated": false}
```

`parse_grounded_response(raw_response, retrieved_chunk_ids)`:

- extracts and validates a JSON object;
- maps valid citation numbers to the corresponding retrieved chunk IDs;
- rejects citation values that are not JSON integers (including booleans and
  decimal numbers);
- rejects fabricated source numbers;
- returns an abstention when the model says `not_stated`, leaves no answer, or
  has no valid citation; and
- never returns a claim with an invalid or missing citation.

API errors, timeouts, empty replies and malformed JSON become an abstention
rather than an exception. Missing credentials remain an explicit configuration
error. `answer.py` can then return the project-wide
*"I couldn't find an answer in the documents available to your role."* message
without revealing whether a restricted document exists.

## Integrating retrieval results

`llm.py` does not perform retrieval itself. `answer.py` should pass the retrieved
chunks to it in this order:

```python
retrieved_chunks = retrieve(question, role, k)

passages = [chunk["text"] for chunk in retrieved_chunks]
chunk_ids = [chunk["chunk_id"] for chunk in retrieved_chunks]

prompt = build_grounded_prompt(question, passages)
raw_reply = call_real_llm(prompt)
result = parse_grounded_response(raw_reply, chunk_ids)
```

The `GroundedLLMResult` returned by `parse_grounded_response()` has these fields:

- `answer`: the trimmed answer, or an empty string on abstention.
- `citations`: valid chunk IDs mapped from the model's source numbers.
- `dropped`: source numbers that did not match a retrieved passage.
- `not_stated`: whether the pipeline should abstain.

The baseline calls `retrieve()` only after applying the role filter and only
call `call_real_llm()` when the top retrieval score meets the configured
threshold. A threshold miss, API failure, malformed JSON, missing citation, or
invalid citation should set the response to `"I couldn't find an answer in the
documents available to your role."` rather than returning an unsupported claim.

## The contract

The UI and end-to-end eval call this function. Retrieval-only eval supplies a `retrieve(question, role)` callback to the same scoring runner.

```python
answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
```

`trace` is empty in the baseline and is reserved for the agent's steps on Day 3.
For agent runs, each trace event should expose returned `evidence_ids` or `doc_ids`, optional `context_ids`, and `retrieval_calls`/`tool_calls`; the evaluator independently checks each exposed source against the permission labels.

Each chunk is a record with `chunk_id` (`"{doc_id}::{i:04d}"`), `doc_id`, `audience`, `text`, `start` and `end`. Keep `start` and `end`: the eval needs them to score hit@5.

In `hybrid_rerank` the filter runs first, BM25 is fitted per role on only the chunks that role may see, and `score` is the reranker's score, so `answer()` compares it with `RERANK_THRESHOLD` instead of `THRESHOLD`. Run the eval on it with `python -m project.pipeline.run_eval --pipeline hybrid_rerank`.

The `agentic` pipeline uses the configured `AGENT_ARM` and role-filtered tools.
Run it with `python -m project.pipeline.run_eval --pipeline agentic`. Its tool
cutoff cannot be disabled with `--no-threshold`. See [agent/README.md](agent/README.md).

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
| Rate, Fact Recall and All Facts over the passages shown (`rate_seen`, `fact_recall_seen`, `all_facts_seen`) | The same scores over every retrieved ID, not only the first K. | The @K scores read the first K IDs, which for the agent are its first search only. For a one-search pipeline the two agree. `compare_runs` reports these. |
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
