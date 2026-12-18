"""Search tool implementations for the agent-based retrieval pipeline.

Provides dense vector search and regular-expression matching over indexed chunks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal

import numpy as np
from aieng.advanced_rag.agents.corpus_tools import Corpus, CorpusDocument, RegexGrep

from project.config import RERANK_THRESHOLD, THRESHOLD, TOP_K, VISIBLE_TO
from project.pipeline.index import get_index
from project.pipeline.search import hybrid_retrieve


@dataclass(frozen=True)
class SearchResult:
    """Result of a single search/tool call."""

    query: str
    tool_used: Literal["dense", "grep", "hybrid_rerank"]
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


class HybridRerankSearchTool:
    """Dense + BM25 search fused by RRF and ranked by the cross-encoder."""

    def __init__(self, role: str = "Employee", k: int = TOP_K):
        self.role = role
        self.k = k
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")

    def search(self, query: str) -> SearchResult:
        """Return the top reranked chunks the role is allowed to see."""
        hits = hybrid_retrieve(query, self.role, self.k)
        return SearchResult(
            query=query,
            tool_used="hybrid_rerank",
            hits=hits,
            total_hits=len(hits),
            trace_message=f"Hybrid rerank search: found {len(hits)} relevant chunks (role: {self.role})",
        )


class GrepSearchTool:
    """Reference-style regex matching over role-authorized indexed chunks."""

    def __init__(self, role: str = "Employee", k: int = TOP_K):
        self.role = role
        self.k = k
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")

    def search(self, query: str, *, within: set[str] | None = None) -> SearchResult:
        """Find matching chunks in index order using a Python regex pattern."""
        if not query.strip():
            raise ValueError("grep pattern must not be empty")
        try:
            re.compile(query)
        except re.error as exc:
            raise ValueError(f"invalid grep pattern: {exc}") from exc

        visible = VISIBLE_TO[self.role]
        chunks = [
            chunk for chunk in get_index().chunks
            if chunk["audience"] in visible
            and (within is None or chunk["chunk_id"] in within)
        ]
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


class AgentToolSession:
    """Role-bound tools and auditable state for one agent question."""

    def __init__(self, role: str, arm: str, max_tool_calls: int):
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")
        self.role = role
        self.arm = arm
        self.max_tool_calls = max_tool_calls
        self.dense = DenseSearchTool(role=role)
        self.grep = GrepSearchTool(role=role)
        self.hybrid_rerank = HybridRerankSearchTool(role=role)
        self.trace: list[dict[str, Any]] = []
        self.sources: dict[str, int] = {}
        self.opened: set[str] = set()
        self.searched: set[str] = set()
        self.top_score = 0.0
        self.calls = 0
        self.retrieval_calls = 0
        self._lock = RLock()

    def _begin(self, tool: str, query: str) -> bool:
        if self.calls >= self.max_tool_calls:
            self.trace.append({
                "type": "tool_limit", "tool": tool, "query": query,
                "evidence_ids": [], "tool_calls": 0, "retrieval_calls": 0,
            })
            return False
        self.calls += 1
        return True

    def _record_search(self, result: SearchResult, hits: list[dict[str, Any]]) -> dict[str, Any]:
        self.retrieval_calls += 1
        self.trace.append({
            "type": "retrieval", "tool": result.tool_used, "query": result.query,
            "evidence_ids": [hit["chunk_id"] for hit in result.hits],
            "tool_calls": 1, "retrieval_calls": 1,
        })
        if result.hits:
            self.top_score = max(self.top_score, result.hits[0]["score"])
        response: dict[str, Any] = {"matches": [], "total_hits": result.total_hits}
        for hit in hits:
            chunk_id = hit["chunk_id"]
            number = self.sources.get(chunk_id, len(self.sources) + 1)
            text = hit["text"]
            if self.arm in ("grep-open", "dense-grep-open"):
                text = hit["preview"] if result.tool_used == "grep" else text[:160]
            item: dict[str, Any] = {"source": number, "chunk_id": chunk_id, "text": ""}
            if result.tool_used in ("dense", "hybrid_rerank"):
                item["score"] = hit["score"]
                if result.tool_used == "hybrid_rerank":
                    item["rrf_score"] = hit["rrf_score"]
            response["matches"].append(item)
            if len(json.dumps(response)) > 15600:
                response["matches"].pop()
                response["note"] = "Output limit reached; narrow the query."
                break
            item["text"] = self._fit_text(response, item, text)
            self.sources.setdefault(chunk_id, number)
            if item["text"] != text:
                response["note"] = "Output truncated; narrow the query or open a source."
                break
        return response

    @staticmethod
    def _fit_text(response: dict[str, Any], item: dict[str, Any], text: str) -> str:
        """Bound serialized output below the reference's approximate 4,000-token cap."""
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            item["text"] = text[:middle]
            if len(json.dumps(response)) <= 15600:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def dense_search(self, query: str) -> dict[str, Any]:
        """Search accessible HR chunks by semantic similarity using a question or query."""
        with self._lock:
            if not self._begin("dense", query):
                return {"error": "Tool-call budget exhausted. Answer from what you have read."}
            result = self.dense.search(query)
            hits = result.hits if result.hits and result.hits[0]["score"] >= THRESHOLD else []
            response = self._record_search(result, hits)
            self.searched.update(hit["chunk_id"] for hit in response["matches"])
            if not hits:
                response["total_hits"] = 0
            return response

    def hybrid_rerank_search(self, query: str) -> dict[str, Any]:
        """Search accessible HR chunks with dense + BM25 fusion and reranking."""
        with self._lock:
            if not self._begin("hybrid_rerank", query):
                return {"error": "Tool-call budget exhausted. Answer from what you have read."}
            result = self.hybrid_rerank.search(query)
            hits = (
                result.hits
                if result.hits and result.hits[0]["score"] >= RERANK_THRESHOLD
                else []
            )
            response = self._record_search(result, hits)
            self.searched.update(hit["chunk_id"] for hit in response["matches"])
            if not hits:
                response["total_hits"] = 0
            return response

    def grep_search(self, pattern: str) -> dict[str, Any]:
        """Search accessible HR chunks with a regex for a distinctive term or identifier."""
        with self._lock:
            if not self._begin("grep", pattern):
                return {"error": "Tool-call budget exhausted. Answer from what you have read."}
            try:
                if not pattern.strip():
                    raise ValueError("grep pattern must not be empty")
                re.compile(pattern)
            except (ValueError, re.error) as exc:
                self.retrieval_calls += 1
                self.trace.append({
                    "type": "retrieval", "tool": "grep", "query": pattern,
                    "evidence_ids": [], "tool_calls": 1, "retrieval_calls": 1,
                })
                return {"error": f"Invalid grep pattern: {exc}"}
            if self.arm == "dense-grep-open" and not self.searched:
                self.retrieval_calls += 1
                self.trace.append({
                    "type": "retrieval", "tool": "grep", "query": pattern,
                    "evidence_ids": [], "tool_calls": 1, "retrieval_calls": 1,
                })
                return {"matches": [], "total_hits": 0, "note": "Search with dense first."}
            result = self.grep.search(pattern, within=self.searched if self.arm == "dense-grep-open" else None)
            hits = [] if result.total_hits > 200 else result.hits
            response = self._record_search(result, hits)
            if result.total_hits > 200:
                response["note"] = "Too many matches; narrow the pattern."
            return response

    def open_chunk(self, source: int) -> dict[str, Any]:
        """Read a previously found, role-authorized chunk by its source number."""
        with self._lock:
            if not self._begin("open", str(source)):
                return {"error": "Tool-call budget exhausted. Answer from what you have read."}
            chunk_id = next((key for key, number in self.sources.items() if number == source), None)
            self.trace.append({
                "type": "tool", "tool": "open", "query": str(source),
                "evidence_ids": [chunk_id] if chunk_id else [],
                "tool_calls": 1, "retrieval_calls": 0,
            })
            if chunk_id is None:
                return {"error": "Source was not returned by a search."}
            chunk = next(
                (item for item in get_index().chunks
                 if item["chunk_id"] == chunk_id and item["audience"] in VISIBLE_TO[self.role]),
                None,
            )
            if chunk is None:
                raise ValueError("Source is no longer available to this role")
            if chunk_id in self.opened:
                return {"source": source, "note": "This chunk has already been opened."}
            self.opened.add(chunk_id)
            text = chunk["text"]
            result = {"source": source, "chunk_id": chunk_id, "text": ""}
            result["text"] = self._fit_text(result, result, text)
            if result["text"] != text:
                result["note"] = "Chunk truncated at the tool output limit."
            return result
