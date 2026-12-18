"""Agent-based retrieval pipeline for single-hop HR questions.

This module implements an agentic retrieval system that extends the base HR pipeline
by using tools iteratively to answer questions, similar to agent_native_retrieval.

Key components:
- agent_tools.py: Search tool implementations (dense, grep, hybrid rerank)
- agent_arms.py: Agent arm configurations
- agent.py: Main agent_answer() function
- agent_evaluator.py: Professional evaluation with official metrics (precision@k, recall@k, MRR, fact_recall)

Configuration-driven from config.py:
- GOLD_SET_PATH: Location of gold set file
- DAY1_DOC_IDS: Specific documents for Day 1 evaluation
- USE_REAL_LLM: False=fake LLM (fast), True=real LLM (via call_real_llm)
- AGENT_ARMS_TO_EVALUATE: Which arms to evaluate (default: all configured arms)

Usage:
    # Quick comparison on a question
    from project.pipeline.agent import agent_answer
    result = agent_answer("What is the leave policy?", role='Employee', arm='dense')

    # Professional evaluation with official metrics
    from project.pipeline.agent import evaluate_all_arms
    summaries = evaluate_all_arms()  # Respects AGENT_ARMS_TO_EVALUATE from config
"""

from __future__ import annotations

from project.pipeline.agent.agent import agent_answer
from project.pipeline.agent.agent_arms import AGENT_ARMS, AgentArm, AgentExecutor
from project.pipeline.agent.agent_evaluator import evaluate_all_arms
from project.pipeline.agent.agent_tools import (
    DenseSearchTool,
    GrepSearchTool,
    HybridRerankSearchTool,
    SearchResult,
)

__all__ = [
    # Main functions
    "agent_answer",
    # Professional evaluation
    "evaluate_all_arms",
    # Tools
    "DenseSearchTool",
    "GrepSearchTool",
    "HybridRerankSearchTool",
    "SearchResult",
    # Arms
    "AGENT_ARMS",
    "AgentArm",
    "AgentExecutor",
]
