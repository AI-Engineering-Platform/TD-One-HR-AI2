# Agent retrieval pipeline

With `USE_REAL_LLM = True`, the reference `AgentLoop` chooses queries, tool
calls, and when to answer. `AGENT_ARM` selects the available tools:

- `dense`: semantic search.
- `grep`: regex search returning chunks.
- `grep-open`: regex search returning previews, plus open.
- `dense-grep-open`: dense search, grep scoped to dense results, and open.
- `dense-around`: dense search, plus `read_around(source)`, which returns the
  chunks just before and after a source already shown, from the same document.
- `hybrid-rerank`: dense and BM25 search fused by weighted reciprocal-rank fusion,
  followed by the configured cross-encoder reranker. The agent can call this tool
  repeatedly with model-selected queries.

All search tools use the caller's role. Dense results below `THRESHOLD` and
hybrid-rerank results below `RERANK_THRESHOLD` are withheld from the model. Grep's
score of 1.0 is a match marker, not a cosine score. Results retain real index chunk IDs.
The model must cite sources; for arms with open, cited sources must be opened.

Set `AGENT_REQUIRE_COMPLETE_ANSWER = True` to instruct the real agent to abstain
instead of giving a partial answer when evidence is missing for any requested part.
The rule also applies when the model-call budget is exhausted. It is off by default
and relies on the model following the instruction; it is not a deterministic check.
Compare false answers and false abstentions before adopting it.
New agent runs record this setting as `agent_require_complete_answer` in
`summary.json` and `setup.json`. It has no effect in fake-LLM mode.

`AGENT_MAX_SEARCHES` and `AGENT_MAX_MODEL_CALLS` cap tool and model calls,
respectively. The current tool-call limit includes searches and opens.
`AGENT_TIMEOUT_SECONDS` bounds the overall run. The loop forces a final
response at the model-call limit and uses the reference prompt-size and
read-before-answer guards. Tool outputs are capped at approximately 4,000
tokens, broad grep results request a narrower query, and reopening a chunk
returns an already-read notice.

**Reading around a source.** Dense search often finds the right document but not
the chunk that holds the answer: in the HR Policy Committee minutes the votes are
table rows ("D1 | Approved … | For 7, Against 2") whose wording is far from "how did
the committee vote", so rewording the query returns the same chunks. `read_around`
reads on from a found chunk instead, as a person would scroll. Neighbours become new
numbered sources the model can cite, and the eval counts them as passages shown.
The source must have been shown by a search, and each neighbour is checked against
the role again; one the role can't see is left out without a word, since saying it
exists would itself leak. A neighbour already shown is returned as a note without
its text. Each call counts as one tool call against `AGENT_MAX_SEARCHES`.

`USE_REAL_LLM = False` retains a scripted fake-mode retrieval for testing;
it does not test model-driven tool selection or answer quality.

**Final reply format.** The agent is told to reply in JSON, but when it stops
searching on its own the model sometimes answers in prose with a "Citations" list.
The parser reads such a reply as "I don't know", which discarded correct answers in
the first scored run (`2026-12-13_221841_agentic_ce828c3c`: 11 of 79 rows). So when
the final reply has no JSON object and at least one source was shown, one extra
model call restates that reply as JSON, adding no facts. The usual citation check
then applies: no valid citation still means "I don't know". The repair call can
be a fifth model call beyond `AGENT_MAX_MODEL_CALLS`; it is counted in
`model_calls` and in the eval's LLM calls. The trace ends with a `final_reply` event
holding the model's raw reply, whether it was repaired, and the repaired text.

The `agent_answer(question, role, arm)` result contains the answer, status,
citations, retrieved chunk IDs, tool-call counts, and a trace of evidence
returned by each retrieval call. Roles are `Employee`, `Manager`, `HR`, or
`HR leadership`.
`retrieved_ids` contains all chunks shown to the real agent, deduplicated.
`top_score` is the maximum tool score seen; grep and dense scores are not
comparable. Model responses and citations are validated with the baseline
parser, but a valid citation does not prove the answer is correct.

## Evaluate the arms

From the repository root:

```powershell
python -c "from project.pipeline.agent.agent_evaluator import evaluate_all_arms; evaluate_all_arms(save_to_runs=True)"
```

By default this evaluates the same 15 Day 1 gold questions as the baseline.
`AGENT_ARMS_TO_EVALUATE` in `project/config.py` selects the arms, or `None`
selects all configured arms. For the shared entry point, set `PIPELINE = "agentic"`
and `AGENT_ARM = "hybrid-rerank"` in `project/config.py`, then run
`python -m project.pipeline.run_eval`.
The default pipeline remains `baseline`. With the fake LLM, add `--no-judge`
to skip the paid grader.

Real agent runs require the Vector proxy credentials and the agent dependencies.
From the repository root, install them with:

```powershell
python -m pip install -e ".\aieng-advanced-rag[agents]"
```

Alternatively, a `uv` workspace can use `uv sync --extra hr-agent`.

The evaluator runs each selected arm on the same questions, indexed chunks,
permission register, and K used by the baseline runner. It uses each gold
question's asker role and calls
`project.pipeline.eval.evaluate`, so relevance is based on overlap with gold
evidence spans, retrieval metrics are averaged over answerable questions,
and abstention is scored against expected status. Every retrieval trace is
independently checked for unauthorized evidence. Per-arm tool-call budgets
come from `AGENT_ARMS`; they can differ from the baseline's budget.

Each saved run in `project/eval/runs/` contains the standard `per_question.csv`,
`traces.jsonl`, `setup.json`, `summary.json`, and `summary.txt`. The JSON
summary contains the metrics produced by the shared evaluator. LLM judging is
not enabled by this runner. Inspect failed-case
counts before interpreting the scores; the shared evaluator counts failed
answerable executions as zero retrieval scores and fails security closed.

Earlier agent reports used different scoring and roles and should not be
compared directly with these runs. Use the same dataset, corpus, K, LLM
configuration, and comparable budgets when comparing results.
