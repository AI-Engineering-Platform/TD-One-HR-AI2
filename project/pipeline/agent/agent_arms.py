"""Agent arm configurations for different retrieval strategies.

An "arm" is a specific configuration of an agent with particular tools,
parameters, and behavior. Similar to agent_native_retrieval.

Available arms:
- 'dense': Dense search
- 'grep': Grep search
- 'grep-open': Grep search and open
- 'dense-grep-open': Dense search, grep within dense results, and open
- 'dense-around': Dense search, and read the passages around a found source
- 'dense-around-old': dense-around, plus search_old_versions over old and draft policies
- 'dense-around-old-drafts': dense-around-old, and each dense search also brings matching drafts
- 'dense-around-drafts': dense-around, and each dense search also brings matching drafts
  (no other tool, no added instruction)
- 'hybrid-rerank': Dense + BM25 search, fused by RRF and cross-encoder reranked
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from project.config import AGENT_MAX_SEARCHES, RERANK_THRESHOLD, THRESHOLD, TOP_K
from project.pipeline.agent.agent_tools import (
    DenseSearchTool,
    GrepSearchTool,
    HybridRerankSearchTool,
    SearchResult,
)


@dataclass
class AgentArm:
    """Configuration for an agent arm with specific tools and behavior."""

    name: str
    description: str
    tool_type: Literal["dense", "grep", "hybrid", "hybrid_rerank"]
    max_tool_calls: int = AGENT_MAX_SEARCHES
    use_refinement: bool = False
    fallback_tool: Literal["dense", "grep", None] = None


AGENT_ARMS = {
    "dense": AgentArm(
        name="dense",
        description="Dense search",
        tool_type="dense",
        use_refinement=False,
    ),
    "grep": AgentArm(
        name="grep",
        description="Grep search",
        tool_type="grep",
        use_refinement=False,
    ),
    "grep-open": AgentArm(
        name="grep-open",
        description="Grep search and open",
        tool_type="grep",
        use_refinement=True,
    ),
    "dense-grep-open": AgentArm(
        name="dense-grep-open",
        description="Dense search, grep within search results, and open",
        tool_type="hybrid",
        use_refinement=True,
        fallback_tool="grep",
    ),
    "dense-around": AgentArm(
        name="dense-around",
        description="Dense search, and read the passages around a found source",
        tool_type="dense",
        use_refinement=False,
    ),
    "dense-around-old": AgentArm(
        name="dense-around-old",
        description="Dense search, read around a found source, and search old and draft policies",
        tool_type="dense",
        use_refinement=False,
    ),
    "dense-around-drafts": AgentArm(
        name="dense-around-drafts",
        description="Dense search and read around; each dense search also brings matching drafts",
        tool_type="dense",
        use_refinement=False,
    ),
    "dense-around-old-drafts": AgentArm(
        name="dense-around-old-drafts",
        description="dense-around-old, and each dense search also brings matching drafts",
        tool_type="dense",
        use_refinement=False,
    ),
    "hybrid-rerank": AgentArm(
        name="hybrid-rerank",
        description="Dense and BM25 search fused by RRF, then cross-encoder reranked",
        tool_type="hybrid_rerank",
    ),
}


_QUERY_STOPWORDS = frozenset(
    "a an and are as at be by can could do does for from how i in is it my of "
    "on or our the their they to was what when where which who why will with "
    "would you your please tell me about under policy".split()
)


def _search_terms(question: str) -> list[str]:
    """Prefer policy identifiers and distinctive words for literal searches."""
    identifiers = re.findall(r"\b[A-Za-z]+(?:-[A-Za-z0-9]+)+\b", question)
    words = re.findall(r"\b[A-Za-z0-9]+\b", question)
    words = [word for word in words if len(word) >= 3 and word.lower() not in _QUERY_STOPWORDS]
    return list(dict.fromkeys([*identifiers, *sorted(words, key=len, reverse=True)]))


class AgentExecutor:
    """Executes an agent arm to retrieve documents for a question."""

    def __init__(self, arm: AgentArm, role: str = "Employee"):
        self.arm = arm
        self.role = role
        self._init_tools()

    def _init_tools(self):
        """Initialize search tools based on arm configuration."""
        if self.arm.tool_type in ("dense", "hybrid"):
            self.dense_tool = DenseSearchTool(role=self.role, k=TOP_K)
        else:
            self.dense_tool = None

        if self.arm.tool_type in ("grep", "hybrid"):
            self.grep_tool = GrepSearchTool(role=self.role, k=TOP_K)
        else:
            self.grep_tool = None

        if self.arm.tool_type == "hybrid_rerank":
            self.hybrid_rerank_tool = HybridRerankSearchTool(role=self.role, k=TOP_K)
        else:
            self.hybrid_rerank_tool = None

    def execute(
        self,
        question: str,
        evidence_checker: Callable[[list[dict[str, Any]], SearchResult], bool] | None = None,
    ) -> dict:
        """Execute the arm's retrieval strategy.

        Returns:
            Dictionary with:
            - retrieved_chunks: All chunks retrieved
            - tool_calls_made: Number of tool calls executed
            - search_history: List of SearchResult objects
            - reasoning: Human-readable trace of steps
        """
        retrieved_chunks: list[dict[str, Any]] = []
        search_history: list[SearchResult] = []
        reasoning = [
            f"Agent arm: {self.arm.name}",
            f"Question: {question}",
            f"Role: {self.role}",
        ]

        terms = _search_terms(question)
        first_tool = (
            "hybrid_rerank" if self.arm.tool_type == "hybrid_rerank"
            else "dense" if self.arm.tool_type in ("dense", "hybrid")
            else "grep"
        )
        first_query = re.escape(terms[0] if terms else question) if first_tool == "grep" else question
        attempts = [(first_tool, first_query)]
        if self.arm.use_refinement:
            if self.arm.tool_type == "dense":
                attempts.extend(("dense", query) for query in [" ".join(terms), *terms])
            elif self.arm.tool_type == "grep":
                attempts.extend(("grep", re.escape(term)) for term in terms)
            elif self.arm.fallback_tool == "grep":
                attempts.extend(("grep", re.escape(term)) for term in (terms or [question]))

        seen_queries: set[tuple[str, str]] = set()
        for tool_name, query in attempts:
            key = (tool_name, query.strip().lower())
            if not key[1] or key in seen_queries:
                continue
            if len(search_history) >= self.arm.max_tool_calls:
                break
            seen_queries.add(key)
            tool = {
                "dense": self.dense_tool,
                "grep": self.grep_tool,
                "hybrid_rerank": self.hybrid_rerank_tool,
            }[tool_name]
            if tool is None:
                raise ValueError(f"Tool {tool_name!r} is not configured for {self.arm.name!r}")
            result = tool.search(query)
            search_history.append(result)
            reasoning.append(result.trace_message)

            if result.hits:
                unique = {}
                for chunk in [*result.hits, *retrieved_chunks]:
                    unique.setdefault(chunk["chunk_id"], chunk)
                retrieved_chunks = list(unique.values())[:TOP_K]

            if evidence_checker is not None:
                sufficient = evidence_checker(retrieved_chunks, result)
            else:
                threshold = RERANK_THRESHOLD if result.tool_used == "hybrid_rerank" else THRESHOLD
                sufficient = bool(result.hits) and (
                    result.tool_used == "grep" or result.hits[0]["score"] >= threshold
                )
            if sufficient or not self.arm.use_refinement:
                break
            reasoning.append("Evidence insufficient; trying another search if budget permits.")

        return {
            "retrieved_chunks": retrieved_chunks,
            "tool_calls_made": len(search_history),
            "search_history": search_history,
            "reasoning": reasoning,
        }
