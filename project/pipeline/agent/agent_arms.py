"""Agent arm configurations for different retrieval strategies.

An "arm" is a specific configuration of an agent with particular tools,
parameters, and behavior. Similar to agent_native_retrieval.

Available arms:
- 'dense': Simple single-call dense search (baseline-like)
- 'dense-iterative': Dense search with refinement for empty results
- 'grep': Simple single-call grep search
- 'grep-iterative': Grep search with refinement
- 'dense-grep-hybrid': Try dense first, fallback to grep if no results
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from project.agent.agent_tools import DenseSearchTool, GrepSearchTool, SearchResult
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
        description="Dense search with refinement for empty results",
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
        description="Grep search with refinement for empty results",
        tool_type="grep",
        max_tool_calls=3,
        use_refinement=True,
    ),
    "hybrid": AgentArm(
        name="hybrid",
        description="Try dense first, fallback to grep if no results",
        tool_type="hybrid",
        max_tool_calls=5,
        use_refinement=True,
        fallback_tool="grep",
    ),
}


class AgentExecutor:
    """Executes an agent arm to retrieve documents for a question."""

    def __init__(self, arm: AgentArm, role: str = "employee"):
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

    def execute(self, question: str) -> dict:
        """Execute the arm's retrieval strategy.

        Returns:
            Dictionary with:
            - retrieved_chunks: All chunks retrieved
            - tool_calls_made: Number of tool calls executed
            - search_history: List of SearchResult objects
            - reasoning: Human-readable trace of steps
        """
        retrieved_chunks = []
        search_history = []
        reasoning = [
            f"Agent arm: {self.arm.name}",
            f"Question: {question}",
            f"Role: {self.role}",
        ]

        # Execute based on arm type
        if self.arm.tool_type == "dense":
            result = self.dense_tool.search(question)
            search_history.append(result)
            retrieved_chunks.extend(result.hits)
            reasoning.append(result.trace_message)

            # Refinement: if no results, try searching for key terms
            if (
                self.arm.use_refinement
                and result.total_hits == 0
                and len(search_history) < self.arm.max_tool_calls
            ):
                terms = [w for w in question.split() if len(w) > 4]
                if terms:
                    refined_query = terms[0]
                    result2 = self.dense_tool.search(refined_query)
                    search_history.append(result2)
                    retrieved_chunks.extend(result2.hits)
                    reasoning.append(
                        f"Refinement: searched for key term '{refined_query}': {result2.trace_message}"
                    )

        elif self.arm.tool_type == "grep":
            result = self.grep_tool.search(question)
            search_history.append(result)
            retrieved_chunks.extend(result.hits)
            reasoning.append(result.trace_message)

            # Refinement: if no results, try key terms
            if (
                self.arm.use_refinement
                and result.total_hits == 0
                and len(search_history) < self.arm.max_tool_calls
            ):
                terms = [w for w in question.split() if len(w) > 4]
                if terms:
                    refined_query = terms[0]
                    result2 = self.grep_tool.search(refined_query)
                    search_history.append(result2)
                    retrieved_chunks.extend(result2.hits)
                    reasoning.append(
                        f"Refinement: searched for term '{refined_query}': {result2.trace_message}"
                    )

        elif self.arm.tool_type == "hybrid":
            # Try dense first
            result = self.dense_tool.search(question)
            search_history.append(result)
            retrieved_chunks.extend(result.hits)
            reasoning.append(f"Hybrid (attempt 1 - dense): {result.trace_message}")

            # If no results, try fallback tool
            if (
                result.total_hits == 0
                and self.arm.fallback_tool
                and len(search_history) < self.arm.max_tool_calls
            ):
                if self.arm.fallback_tool == "grep":
                    result2 = self.grep_tool.search(question)
                    search_history.append(result2)
                    retrieved_chunks.extend(result2.hits)
                    reasoning.append(
                        f"Hybrid (attempt 2 - fallback to grep): {result2.trace_message}"
                    )

        return {
            "retrieved_chunks": retrieved_chunks,
            "tool_calls_made": len(search_history),
            "search_history": search_history,
            "reasoning": reasoning,
        }
