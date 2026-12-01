# pipeline/

The pipeline behind `answer(question, role)`. Owned by Person A. The files are created on Day 1, on `feat/...` branches. Their settings come from [project/config.py](../config.py) (paths, the document list, roles, chunk size, top-k, threshold, model, `PIPELINE`), created on Day 1 as well.

| File | What it does |
| --- | --- |
| `index.py` | Loads the corpus, chunks it, tags each chunk's audience, embeds the chunks |
| `search.py` | `retrieve(question, role, k)`: the audience filter **before** ranking, then dense search |
| `answer.py` | `answer(question, role)`: threshold, one LLM call, citation check |
| `llm.py` | Sends grounded prompts to the real LLM, parses JSON, validates citations, and maps source numbers back to chunk IDs |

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

`answer.py` should call `retrieve()` only after applying the role filter and only
call `call_real_llm()` when the top retrieval score meets the configured
threshold. A threshold miss, API failure, malformed JSON, missing citation, or
invalid citation should set the response to `"I couldn't find an answer in the
documents available to your role."` rather than returning an unsupported claim.

## The contract

The eval and the UI call only this function:

```python
answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
```

`trace` is empty in the baseline and is reserved for the agent's steps on Day 3.

Each chunk is a record with `chunk_id` (`"{doc_id}::{i:04d}"`), `doc_id`, `audience`, `text`, `start` and `end`. Keep `start` and `end`: the eval needs them to score hit@5.

Hybrid search, a reranker and the agent (Days 2 and 3) replace what `retrieve()` does, chosen by the `PIPELINE` setting, so `answer()` doesn't change.

