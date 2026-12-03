# Agent retrieval pipeline

The agent runs one of five configured retrieval arms: `dense`,
`dense-iterative`, `grep`, `grep-iterative`, or `hybrid`. Dense search ranks
role-authorized chunks by embedding similarity. Grep uses the reference's
regex backend on those role-authorized chunks, returning matching chunks in
index order with match previews. The agent selects and escapes literal
search terms; callers of the grep tool can also supply regex patterns.
Unlike the reference's separate open tool, full authorized chunks are returned
for the existing grounded-answer pipeline. Iterative arms retry when
search is empty, the dense score is below threshold, or the grounded answer
cannot be supported by the retrieved context. Dense retries with a simplified
query and then a key term; grep retries with distinctive terms or policy
identifiers. Hybrid starts with dense and then tries grep. Searches stop on a
supported answer, when distinct queries run out, or at the arm's tool budget.
The latest hits are prioritized and deduplicated with earlier hits, up to K.

The `agent_answer(question, role, arm)` result contains the answer, status,
citations, retrieved chunk IDs, tool-call counts, and a trace of evidence
returned by each retrieval call. Roles are `Employee`, `Manager`, or `HR`.
The dense threshold is applied to each dense search, including rewritten
queries. Grep's matching score is fixed at 1.0, not a cosine similarity, so
grep hits are not evaluated using the dense threshold. A grounded model can
still make mistakes; its response is not proof that evidence is sufficient.
Malformed model responses also abstain under the shared response parser and
may cause a retry. The fake LLM always treats eligible context as sufficient,
so it cannot test retries triggered by irrelevant nonempty results.

## Evaluate the arms

From the repository root:

```powershell
python -c "from project.pipeline.agent.agent_evaluator import evaluate_all_arms; evaluate_all_arms(save_to_runs=True)"
```

By default this evaluates the same 15 Day 1 gold questions as the baseline.
`AGENT_ARMS_TO_EVALUATE` in `project/config.py` selects the arms, or `None`
selects all five. `USE_REAL_LLM` selects the real or fake answer generator;
fake answers do not measure answer quality. The real model requires the Vector
proxy credentials.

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

For an informal single-role comparison, `compare_arms_on_question` and
`run_agent_arms` are also available from `project.pipeline.agent`. The quick
comparison's DataFrame output requires pandas and does not replace the
gold-set evaluation above.
