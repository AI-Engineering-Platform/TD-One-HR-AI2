"""Search tool implementations for the agent-based retrieval pipeline.

Provides dense vector search and regular-expression matching over indexed chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from aieng.advanced_rag.agents.corpus_tools import Corpus, CorpusDocument, RegexGrep

from project.config import TOP_K, VISIBLE_TO
from project.pipeline.index import get_index


@dataclass(frozen=True)
class SearchResult:
    """Result of a single search/tool call."""

    query: str
    tool_used: Literal["dense", "grep"]
    hits: list[dict[str, Any]]  # chunks with doc_id, text, score, chunk_id
    total_hits: int
    trace_message: str


class DenseSearchTool:
    """Dense vector retrieval over role-authorized indexed chunks."""

    def __init__(self, role: str = "Employee", k: int = TOP_K):
        self.role = role
        self.k = k
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")

    def search(self, query: str) -> SearchResult:
        """Run dense search with role-based filtering."""
        index = get_index()
        visible = VISIBLE_TO[self.role]
        allowed = np.array(
            [i for i, c in enumerate(index.chunks) if c["audience"] in visible],
            dtype=int,
        )

        if allowed.size == 0:
            return SearchResult(
                query=query,
                tool_used="dense",
                hits=[],
                total_hits=0,
                trace_message=f"Dense search: role '{self.role}' has no visible documents",
            )

        query_vec = np.array(index.embedder.encode_queries([query])[0])
        scores = index.vectors[allowed] @ query_vec  # cosine similarity
        best_indices = np.argsort(-scores)[: self.k]
        hits = [
            {**index.chunks[allowed[i]], "score": float(scores[i])}
            for i in best_indices
        ]

        return SearchResult(
            query=query,
            tool_used="dense",
            hits=hits,
            total_hits=len(hits),
            trace_message=f"Dense search: found {len(hits)} relevant chunks (role: {self.role})",
        )


class GrepSearchTool:
    """Reference-style regex matching over role-authorized indexed chunks."""

    def __init__(self, role: str = "Employee", k: int = TOP_K):
        self.role = role
        self.k = k
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")

    def search(self, query: str) -> SearchResult:
        """Find matching chunks in index order using a Python regex pattern."""
        if not query.strip():
            raise ValueError("grep pattern must not be empty")
        try:
            re.compile(query)
        except re.error as exc:
            raise ValueError(f"invalid grep pattern: {exc}") from exc

        visible = VISIBLE_TO[self.role]
        chunks = [chunk for chunk in get_index().chunks if chunk["audience"] in visible]
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        corpus = Corpus(
            CorpusDocument(chunk["chunk_id"], chunk["doc_id"], chunk["text"])
            for chunk in chunks
        )
        found = RegexGrep(corpus).grep(query, max_results=self.k, within=chunks_by_id)
        if found.note:
            raise ValueError(f"grep pattern could not be applied: {found.note}")
        matches = [
            {
                **chunks_by_id[match.doc_id],
                "score": 1.0,
                "line": match.line,
                "preview": match.preview,
                "match_count": match.count,
            }
            for match in found.matches
        ]

        return SearchResult(
            query=query,
            tool_used="grep",
            hits=matches,
            total_hits=found.total_hits,
            trace_message=f"Grep search: found {found.total_hits} matching chunks (role: {self.role})",
        )
