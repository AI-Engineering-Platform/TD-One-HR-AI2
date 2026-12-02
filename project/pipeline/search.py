"""Dense search with the role filter applied before ranking.

The filter runs first, so a chunk the role may not see is never scored, never ranked
and never reaches the LLM. Hybrid search and the reranker (Day 2) replace this
function, chosen by PIPELINE in project/config.py; its output stays the same.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from project.config import TOP_K, VISIBLE_TO
from project.pipeline.index import get_index


def retrieve(question: str, role: str, k: int = TOP_K) -> list[dict[str, Any]]:
    """Return the k chunks this role may see that best match the question, best first.

    Each result is the chunk record (chunk_id, doc_id, audience, text, start, end)
    plus ``score``, the cosine similarity between question and chunk.
    """
    if role not in VISIBLE_TO:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")

    index = get_index()
    visible = VISIBLE_TO[role]
    allowed = np.array([i for i, c in enumerate(index.chunks) if c["audience"] in visible], dtype=int)
    if allowed.size == 0:
        return []

    query = np.array(index.embedder.encode_queries([question])[0])
    scores = index.vectors[allowed] @ query  # vectors are normalised: dot product = cosine
    best = np.argsort(-scores)[:k]
    return [{**index.chunks[allowed[i]], "score": float(scores[i])} for i in best]
