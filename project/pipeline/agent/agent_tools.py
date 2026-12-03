"""Search tool implementations for the agent-based retrieval pipeline.

Provides two search methods:
- DenseSearchTool: Vector embedding + BM25 hybrid search (from search.py)
- GrepSearchTool: Regex pattern matching over corpus text
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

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
    """Wrapper around the existing hybrid retrieval from search.py."""

    def __init__(self, role: str = "employee", k: int = TOP_K):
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
    """Grep-based search using regex pattern matching over corpus text, with role-based access control."""

    def __init__(self, role: str = "employee", k: int = TOP_K):
        self.role = role
        self.k = k
        self.documents = {}
        self.doc_audiences = {}
        if role not in VISIBLE_TO:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(VISIBLE_TO)}")
        self._load_corpus()

    def _load_corpus(self):
        """Load all documents for grep search with their audience information."""
        from project.config import CORPUS_DIR, DOC_IDS
        from project.pipeline.index import get_index

        self.documents = {}
        self.doc_audiences = {}
        try:
            from aieng.advanced_rag.evaluation.synthetic.replay import load_folder

            docs = load_folder(CORPUS_DIR)
            
            # Get the index to look up audience (more reliable than register)
            index = get_index()
            index_audiences = {c["doc_id"]: c["audience"] for c in index.chunks}
            
            for doc in docs:
                if DOC_IDS is None or doc.doc_id in DOC_IDS:
                    self.documents[doc.doc_id] = doc.text
                    # Look up audience from index (which is used by dense search)
                    # Default to "Employee" if not found
                    self.doc_audiences[doc.doc_id] = index_audiences.get(doc.doc_id, "Employee")
        except Exception as e:
            print(f"Warning: Could not load corpus for grep: {e}")

    def search(self, query: str) -> SearchResult:
        """Search using regex pattern matching with role-based access control.
        
        For full-text questions, extracts key terms (words > 4 chars) for matching.
        This matches reference implementation behavior from aieng.
        """
        if not self.documents:
            return SearchResult(
                query=query,
                tool_used="grep",
                hits=[],
                total_hits=0,
                trace_message=f"Grep search: corpus not loaded (role: {self.role})",
            )

        # Get allowed audiences for this role
        visible = VISIBLE_TO[self.role]
        
        # Strategy: for multi-word queries, try key terms first (words > 4 chars)
        # This handles full questions like "What is the standard length of X?"
        queries_to_try = []
        
        # If query is long (likely a full question), extract key terms first
        words = query.split()
        if len(words) > 4:
            # Extract key terms (words > 4 characters)
            key_terms = [w.strip('?!.,;:') for w in words if len(w) > 4]
            if key_terms:
                # Try the first key term first
                queries_to_try.append((key_terms[0], "key_term"))
                # Then try combining first two key terms
                if len(key_terms) >= 2:
                    queries_to_try.append((f"{key_terms[0]} {key_terms[1]}", "key_terms_combined"))
        
        # Always include the original query as fallback
        queries_to_try.append((query, "original"))
        
        matches = []
        
        for search_query, search_type in queries_to_try:
            if matches:  # If we found matches with previous query, use them
                break
            
            try:
                pattern = re.compile(re.escape(search_query), re.IGNORECASE)
            except re.error:
                # If pattern is invalid, skip this query
                continue
            
            for doc_id, text in self.documents.items():
                # Check if role has access to this document
                doc_audience = self.doc_audiences.get(doc_id, "Employee")
                if doc_audience not in visible:
                    continue
                
                for match_obj in pattern.finditer(text):
                    # Get context around match (wider context for better readability)
                    start = max(0, match_obj.start() - 150)
                    end = min(len(text), match_obj.end() + 150)
                    context = text[start:end]
                    
                    # Avoid duplicate matches from same location
                    chunk_id = f"{doc_id}_grep_{match_obj.start()}"
                    if not any(m["chunk_id"] == chunk_id for m in matches):
                        matches.append(
                            {
                                "doc_id": doc_id,
                                "text": context,
                                "score": 1.0,
                                "chunk_id": chunk_id,
                                "audience": doc_audience,
                            }
                        )

        # Sort by doc_id and limit to k results
        matches = sorted(matches, key=lambda x: x["doc_id"])[: self.k]

        return SearchResult(
            query=query,
            tool_used="grep",
            hits=matches,
            total_hits=len(matches),
            trace_message=f"Grep search: found {len(matches)} matches for '{query}' (role: {self.role})",
        )
