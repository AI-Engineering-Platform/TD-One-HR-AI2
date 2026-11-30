# Techniques to explore (draft for discussion)

Proposed techniques to try once the core pipeline in [3day_scope.md](3day_scope.md) works. **Nothing here is decided.** Each item targets a gap we've already seen, and we'd keep it only if the eval improves.

| # | Technique | Gap it might address |
|---|---|---|
| 1 | **Hybrid search + reranker** (keyword + dense, then a model that rescores each passage against the question) | Dense misses exact HR terms; hybrid found 48/55 answers vs 46 on the full corpus. Need to check that the reranker score can serve as the "I don't know" cutoff |
| 2 | **Better chunking** (split by section, or also pass neighbouring chunks) | hr-031: the chunk next to the answer ranks first |
| 3 | **Answer-level abstention** (check whether the passages actually answer the question) | hr-045 and hr-066 pass the score threshold |
| 4 | **Document-status filter** (current vs archived/superseded/draft) | Out-of-date answers once old versions are indexed |
| 5 | **Multilingual embeddings** | French documents |
| 6 | **Query decomposition** (split a compound question into sub-questions) | Multi-hop and comparison questions |

## Open question: can we go beyond one LLM call per question?

If the team is open to it, we could try **agentic retrieval** if time permits: the LLM searches, reads, and can search again before answering, which may help with multi-hop questions. It would need the audience filter on every search, a rule for when to say "I don't know", and a cap on calls per question.
