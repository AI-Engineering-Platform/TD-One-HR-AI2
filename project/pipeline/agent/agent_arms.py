"""Agent arm configurations for different retrieval strategies.

An "arm" is a specific configuration of an agent with particular tools,
parameters, and behavior. Similar to agent_native_retrieval.

Available arms:
- 'dense': Simple single-call dense search (baseline-like)
- 'dense-iterative': Dense search with bounded query refinement
- 'grep': Simple single-call grep search
- 'grep-iterative': Grep search with refinement
- 'hybrid': Try dense first, then grep if evidence is insufficient
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Callable
from typing import Any, Literal

from project.pipeline.agent.agent_tools import DenseSearchTool, GrepSearchTool, SearchResult
from project.config import THRESHOLD, TOP_K


@dataclass
class AgentArm:
    """Configuration for an agent arm with specific tools and behavior."""

    name: str
    description: str
    tool_type: Literal["dense", "grep", "hybrid"]
    max_tool_calls: int = 5
    use_refinement: bool = False
    fallback_tool: Literal["dense", "grep", None] = None


AGENT_ARMS = {
    "dense": AgentArm(
        name="dense",
        description="Single dense search call (closest to baseline)",
        tool_type="dense",
        max_tool_calls=1,
        use_refinement=False,
    ),
    "dense-iterative": AgentArm(
        name="dense-iterative",
        description="Dense search with bounded query refinement",
        tool_type="dense",
        max_tool_calls=3,
        use_refinement=True,
    ),
    "grep": AgentArm(
        name="grep",
        description="Single grep search call",
        tool_type="grep",
        max_tool_calls=1,
        use_refinement=False,
    ),
    "grep-iterative": AgentArm(
        name="grep-iterative",
        description="Grep search with bounded query refinement",
        tool_type="grep",
        max_tool_calls=3,
        use_refinement=True,
    ),
    "hybrid": AgentArm(
        name="hybrid",
        description="Try dense first, fallback to grep if evidence is insufficient",
        tool_type="hybrid",
        max_tool_calls=5,
        use_refinement=True,
        fallback_tool="grep",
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
        first_tool = "dense" if self.arm.tool_type in ("dense", "hybrid") else "grep"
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
            tool = self.dense_tool if tool_name == "dense" else self.grep_tool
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
                sufficient = bool(result.hits) and (
                    result.tool_used == "grep" or result.hits[0]["score"] >= THRESHOLD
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
