"""Agent-based retrieval pipeline for single-hop HR questions.

This module implements an agentic retrieval system that extends the base HR pipeline
by using tools iteratively to answer questions, similar to agent_native_retrieval.

Key components:
- agent_tools.py: Search tool implementations (DenseSearchTool, GrepSearchTool)
- agent_arms.py: Agent arm configurations (dense, dense-iterative, grep, etc.)
- agent.py: Main agent_answer() function
- agent_report.py: Quick comparison and reporting utilities
- agent_evaluator.py: Professional evaluation with official metrics (precision@k, recall@k, MRR, fact_recall)

Configuration-driven from config.py:
- GOLD_SET_PATH: Location of gold set file
- DAY1_DOC_IDS: Specific documents for Day 1 evaluation
- USE_REAL_LLM: False=fake LLM (fast), True=real LLM (via call_real_llm)
- AGENT_ARMS_TO_EVALUATE: Which arms to evaluate (default: all 5)

Usage:
    # Quick comparison on a question
    from project.agent import agent_answer
    result = agent_answer("What is the leave policy?", role='Employee', arm='dense')

    # Quick comparison on multiple questions
    from project.agent import run_agent_arms, print_report, load_day1_questions
    report = run_agent_arms(arms=['dense', 'hybrid'])  # Uses DAY1_DOC_IDS and GOLD_SET_PATH
    print_report(report)
    
    # Professional evaluation with official metrics
    from project.agent import evaluate_all_arms, print_metrics_table
    all_metrics = evaluate_all_arms()  # Respects AGENT_ARMS_TO_EVALUATE from config
    print_metrics_table(all_metrics)
"""

from __future__ import annotations

from project.agent.agent import agent_answer
from project.agent.agent_arms import AGENT_ARMS, AgentArm, AgentExecutor
from project.agent.agent_evaluator import (
    ArmMetrics,
    evaluate_all_arms,
    evaluate_arm,
    print_metrics_table,
)
from project.agent.agent_report import (
    ComparisonResult,
    EvaluationReport,
    compare_arms_on_question,
    load_day1_questions,
    print_report,
    run_agent_arms,
)
from project.agent.agent_tools import (
    DenseSearchTool,
    GrepSearchTool,
    SearchResult,
)

__all__ = [
    # Main functions
    "agent_answer",
    "run_agent_arms",
    "print_report",
    "compare_arms_on_question",
    "load_day1_questions",
    # Professional evaluation
    "evaluate_all_arms",
    "evaluate_arm",
    "print_metrics_table",
    "ArmMetrics",
    # Tools
    "DenseSearchTool",
    "GrepSearchTool",
    "SearchResult",
    # Arms
    "AGENT_ARMS",
    "AgentArm",
    "AgentExecutor",
    # Reporting
    "ComparisonResult",
    "EvaluationReport",
]
