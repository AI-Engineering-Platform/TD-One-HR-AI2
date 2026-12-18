"""Search with the role filter applied before ranking, in one of two versions.

The filter runs first, so a chunk the role may not see is never scored, never ranked
and never reaches the LLM. PIPELINE in project/config.py picks the version:

- "baseline": dense search, scored by cosine similarity.
- "hybrid_rerank": dense search and BM25 keyword search each rank the role's chunks,
  the two lists are merged by weighted reciprocal rank fusion (RRF), and a
  cross-encoder rescores the best merged candidates. The score is the reranker's.

Both return the same records, so answer() doesn't care which one ran; it only asks
score_cutoff() which "I don't know" cutoff matches the score.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np
from aieng.advanced_rag.retrieval.embedders import tokenize
from aieng.advanced_rag.retrieval.sparse import SparseEncoder, sparse_dot, sparse_index, weighted_rrf

from project import config
from project.config import TOP_K, VISIBLE_TO
from project.pipeline.index import get_index


def retrieve(question: str, role: str, k: int = TOP_K) -> list[dict[str, Any]]:
    """Return the k chunks this role may see that best match the question, best first.

    Each result is the chunk record (chunk_id, doc_id, audience, text, start, end)
    plus ``score``: the cosine similarity in the baseline, the reranker's score in
    hybrid_rerank (which also adds ``rrf_score``).
    """
    if role not in VISIBLE_TO:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")
    pipeline = config.PIPELINE
    if pipeline == "baseline":
        return _dense(question, role)[:k]
    if pipeline == "hybrid_rerank":
        return hybrid_retrieve(question, role, k)
    raise ValueError(f"unknown retrieval PIPELINE {pipeline!r}; expected 'baseline' or 'hybrid_rerank'")


def hybrid_retrieve(question: str, role: str, k: int = TOP_K) -> list[dict[str, Any]]:
    """Run role-filtered dense + BM25 fusion followed by cross-encoder reranking."""
    if role not in VISIBLE_TO:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")
    return _rerank(question, hybrid_candidates(question, role))[:k]


def score_cutoff() -> float:
    """Return the "I don't know" cutoff on the scale of the current PIPELINE's score."""
    return config.RERANK_THRESHOLD if config.PIPELINE == "hybrid_rerank" else config.THRESHOLD


def _allowed(role: str) -> np.ndarray:
    """Return the positions of the chunks this role may see (the filter)."""
    visible = VISIBLE_TO[role]
    return np.array([i for i, c in enumerate(get_index().chunks) if c["audience"] in visible], dtype=int)


def _dense(question: str, role: str) -> list[dict[str, Any]]:
    """Rank every chunk the role may see by cosine similarity, best first."""
    index = get_index()
    allowed = _allowed(role)
    if allowed.size == 0:
        return []
    query = np.array(index.embedder.encode_queries([question])[0])
    scores = index.vectors[allowed] @ query  # vectors are normalised: dot product = cosine
    order = np.argsort(-scores)  # same call as the baseline, so its order is unchanged
    return [{**index.chunks[allowed[i]], "score": float(scores[i])} for i in order]


@lru_cache(maxsize=len(VISIBLE_TO))
def _keyword_index(role: str) -> tuple[list[int], SparseEncoder, list[dict[int, float]]]:
    """Fit BM25 on only the chunks this role may see, and encode them.

    BM25 weights a word by how rare it is in the collection. Fitting per role keeps
    restricted text from changing those weights, so it can't affect the ranking.
    """
    chunks = get_index().chunks
    positions = [int(i) for i in _allowed(role)]
    texts = [chunks[i]["text"] for i in positions]
    encoder = SparseEncoder.fit(texts)
    return positions, encoder, [encoder.encode_document(t) for t in texts]


def bm25_query(question: str) -> dict[int, float]:
    """Return the question's word counts as a sparse vector for sparse_dot.

    Standard BM25 weights each matching word by its IDF once:
    score = sum over query words of IDF(word) * tf-part(word, chunk). The document
    vectors from SparseEncoder.encode_document already carry the IDF, so the query side
    holds plain counts. SparseEncoder.encode_query multiplies by IDF again, which would
    square it and push rare words up far more than BM25 does.
    """
    return {i: float(n) for i, n in Counter(sparse_index(t) for t in tokenize(question)).items()}


def _keyword(question: str, role: str) -> list[str]:
    """Rank the role's chunks by BM25, best first (no shared word: left out)."""
    chunks = get_index().chunks
    positions, _, vectors = _keyword_index(role)
    query = bm25_query(question)
    scored = [(sparse_dot(query, v), chunks[p]["chunk_id"]) for p, v in zip(positions, vectors)]
    scored = [s for s in scored if s[0] > 0]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [chunk_id for _, chunk_id in scored]


def hybrid_candidates(question: str, role: str) -> list[dict[str, Any]]:
    """Merge the dense and keyword rankings by weighted RRF; return the best candidates.

    RRF score = DENSE_WEIGHT / (RRF_K + dense rank)
              + BM25_WEIGHT / (RRF_K + keyword rank),
    each list cut at FUSION_DEPTH. Returns RERANK_CANDIDATES records, best first, each
    with ``rrf_score``. Both lists come from the role's chunks only.
    """
    if role not in VISIBLE_TO:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")
    dense_ids = [c["chunk_id"] for c in _dense(question, role)[: config.FUSION_DEPTH]]
    keyword_ids = _keyword(question, role)[: config.FUSION_DEPTH]
    fused = weighted_rrf(
        [dense_ids, keyword_ids],
        [config.DENSE_WEIGHT, config.BM25_WEIGHT],
        limit=config.RERANK_CANDIDATES,
        rank_constant=config.RRF_K,
    )
    by_id = {c["chunk_id"]: c for c in get_index().chunks}
    return [{**by_id[chunk_id], "rrf_score": score} for chunk_id, score in fused]


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> Any:
    """Load the cross-encoder once per process."""
    from aieng.advanced_rag.retrieval.rerankers import CrossEncoderReranker  # noqa: PLC0415

    return CrossEncoderReranker(model_name)


def _rerank(question: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescore the candidates with the cross-encoder, best first (ties on chunk_id)."""
    if not candidates:
        return []
    scores = _reranker(config.RERANK_MODEL).score(question, [c["text"] for c in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda p: (-p[0], p[1]["chunk_id"]))
    return [{**c, "score": float(s)} for s, c in ranked]
