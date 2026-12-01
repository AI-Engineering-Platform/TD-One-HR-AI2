# pipeline/

The pipeline behind `answer(question, role)`. Owned by Person A. The files are created on Day 1, on `feat/...` branches. Their settings come from [project/config.py](../config.py) (paths, the document list, roles, chunk size, top-k, threshold, model, `PIPELINE`), created on Day 1 as well.

| File | What it does |
| --- | --- |
| `index.py` | Loads the corpus, chunks it, tags each chunk's audience, embeds the chunks |
| `search.py` | `retrieve(question, role, k)`: the audience filter **before** ranking, then dense search |
| `answer.py` | `answer(question, role)`: threshold, one LLM call, citation check |

## The contract

The eval and the UI call only this function:

```python
answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
```

`trace` is empty in the baseline and is reserved for the agent's steps on Day 3.

Each chunk is a record with `chunk_id` (`"{doc_id}::{i:04d}"`), `doc_id`, `audience`, `text`, `start` and `end`. Keep `start` and `end`: the eval needs them to score hit@5.

Hybrid search, a reranker and the agent (Days 2 and 3) replace what `retrieve()` does, chosen by the `PIPELINE` setting, so `answer()` doesn't change.
