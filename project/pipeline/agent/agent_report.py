"""Evaluation and reporting utilities for agent-based retrieval.

Provides two levels of evaluation:

1. **Quick Comparison** (agent_report.py - this module):
   - Compares agent and baseline on same questions
   - Retrieves answer status, scores, tool calls
   - Fast, lightweight metrics for iteration
   - Functions: run_agent_arms(), print_report()

2. **Professional Evaluation** (agent_evaluator.py):
   - Uses same evaluate() function as run_eval.py (baseline)
   - Computes official retrieval metrics: precision@k, recall@k, MRR@k
   - Fact recall from HR gold set scoring module
   - Access control audit, permission checks
   - Respects USE_REAL_LLM config for real LLM grading
   - Functions: evaluate_arm(), evaluate_all_arms(), metrics_comparison()

Configuration-driven from config.py:
- GOLD_SET_PATH: Location of gold set
- DAY1_DOC_IDS: Specific documents for Day 1 evaluation
- USE_REAL_LLM: Whether to call real LLM (False=fake, True=real)
- TOP_K: Retrieval cutoff for metrics
- THRESHOLD: Score threshold for LLM calls

Usage:
    from project.agent import run_agent_arms, print_report
    report = run_agent_arms()  # Quick comparison
    print_report(report)
    
    from project.agent import evaluate_arm, print_metrics_table
    records, summary = evaluate_arm('hybrid')  # Professional evaluation
    # records include precision@k, recall@k, fact_recall, access control
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from project.agent.agent_arms import AGENT_ARMS
from project.agent.agent import agent_answer
from project.config import GOLD_SET_PATH, DAY1_DOC_IDS
from project.pipeline.answer import answer as baseline_answer
from project.pipeline.eval import load_dataset


@dataclass
class ComparisonResult:
    """Results from comparing agent and baseline on a single question."""

    query_id: str
    question: str
    arm: str
    agent_status: str
    baseline_status: str
    agent_retrieved: int
    baseline_retrieved: int
    agent_tool_calls: int
    agent_top_score: float
    baseline_top_score: float
    agent_answer: str = ""
    baseline_answer: str = ""
    match: bool = False  # Whether answers match


@dataclass
class EvaluationReport:
    """Summary report from evaluating agent arms."""

    results: list[ComparisonResult] = field(default_factory=list)
    arm_summary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add_result(self, result: ComparisonResult):
        """Add a comparison result to the report."""
        self.results.append(result)

        if result.arm not in self.arm_summary:
            self.arm_summary[result.arm] = {
                "total": 0,
                "agent_answered": 0,
                "baseline_answered": 0,
                "agreement": 0,
                "avg_tool_calls": 0.0,
                "avg_agent_score": 0.0,
                "avg_baseline_score": 0.0,
            }

        summary = self.arm_summary[result.arm]
        summary["total"] += 1
        if result.agent_status == "answered":
            summary["agent_answered"] += 1
        if result.baseline_status == "answered":
            summary["baseline_answered"] += 1
        if result.match:
            summary["agreement"] += 1
        summary["avg_tool_calls"] += result.agent_tool_calls
        summary["avg_agent_score"] += result.agent_top_score
        summary["avg_baseline_score"] += result.baseline_top_score

    def finalize(self):
        """Compute final averages."""
        for arm_stats in self.arm_summary.values():
            if arm_stats["total"] > 0:
                arm_stats["avg_tool_calls"] /= arm_stats["total"]
                arm_stats["avg_agent_score"] /= arm_stats["total"]
                arm_stats["avg_baseline_score"] /= arm_stats["total"]
                arm_stats["agreement_rate"] = (
                    arm_stats["agreement"] / arm_stats["total"]
                )
                arm_stats["agent_answer_rate"] = (
                    arm_stats["agent_answered"] / arm_stats["total"]
                )
                arm_stats["baseline_answer_rate"] = (
                    arm_stats["baseline_answered"] / arm_stats["total"]
                )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame for analysis."""
        return pd.DataFrame(
            [
                {
                    "query_id": r.query_id,
                    "question": r.question,
                    "arm": r.arm,
                    "agent_status": r.agent_status,
                    "baseline_status": r.baseline_status,
                    "agent_retrieved": r.agent_retrieved,
                    "baseline_retrieved": r.baseline_retrieved,
                    "agent_tool_calls": r.agent_tool_calls,
                    "agent_score": r.agent_top_score,
                    "baseline_score": r.baseline_top_score,
                    "match": r.match,
                }
                for r in self.results
            ]
        )


def load_day1_questions() -> list[dict[str, Any]]:
    """Load the fixed Day 1 gold set questions.
    
    Uses the same 15 query IDs as run_eval.py (baseline):
    hr-004, hr-009, hr-020, hr-021, hr-028, hr-029, hr-031, hr-040, 
    hr-045, hr-049, hr-051, hr-062, hr-063, hr-066, hr-067
    
    Returns:
        List of exactly 15 Day 1 questions from gold set
    """
    # Same fixed set as project/pipeline/run_eval.py
    DAY1_QUERY_IDS = (
        "hr-004",
        "hr-009",
        "hr-020",
        "hr-021",
        "hr-028",
        "hr-029",
        "hr-031",
        "hr-040",
        "hr-045",
        "hr-049",
        "hr-051",
        "hr-062",
        "hr-063",
        "hr-066",
        "hr-067",
    )
    
    all_rows = load_dataset(GOLD_SET_PATH)
    day1_rows = [row for row in all_rows if row.get("query_id") in DAY1_QUERY_IDS]
    
    if len(day1_rows) != len(DAY1_QUERY_IDS):
        raise ValueError(
            f"Day 1 gold set must contain exactly {len(DAY1_QUERY_IDS)} required rows; "
            f"found {len(day1_rows)}"
        )
    
    return day1_rows


def run_agent_arms(
    questions: list[dict[str, Any]] | None = None,
    arms: list[str] | None = None,
    role: str = "Employee",
    limit: int | None = None,
    use_day1: bool = True,
) -> EvaluationReport:
    """Run multiple agent arms on a set of questions and compare with baseline.

    Args:
        questions: List of question dicts with 'query_id' and 'query_text' keys.
                   If None and use_day1=True, loads Day 1 gold set questions.
                   If None and use_day1=False, loads all gold set questions.
        arms: Which arms to test (default: all)
        role: User role for access control
        limit: Max questions to run (None = all, or 10 for Day 1)
        use_day1: If True (default), load only Day 1 questions from GOLD_SET_PATH and DAY1_DOC_IDS
                  Configuration-driven from config.py

    Returns:
        EvaluationReport with comparison results
    """
    # Load questions from config
    if questions is None:
        if use_day1:
            questions = load_day1_questions()
        else:
            questions = load_dataset(GOLD_SET_PATH)
    
    if arms is None:
        arms = list(AGENT_ARMS.keys())

    if limit is not None:
        questions = questions[:limit]

    report = EvaluationReport()

    for question_dict in questions:
        query_id = question_dict.get("query_id", f"q_{len(report.results)}")
        question = question_dict.get("query_text", question_dict.get("question", ""))

        if not question:
            continue

        # Run baseline once per question
        baseline_result = baseline_answer(question, role=role)

        # Run each arm
        for arm in arms:
            agent_result = agent_answer(question, role=role, arm=arm)

            # Compare
            comparison = ComparisonResult(
                query_id=query_id,
                question=question,
                arm=arm,
                agent_status=agent_result["status"],
                baseline_status=baseline_result["status"],
                agent_retrieved=len(agent_result["retrieved_ids"]),
                baseline_retrieved=len(baseline_result["retrieved_ids"]),
                agent_tool_calls=agent_result["tool_calls_made"],
                agent_top_score=agent_result["top_score"],
                baseline_top_score=baseline_result["top_score"],
                agent_answer=agent_result["answer"],
                baseline_answer=baseline_result["answer"],
                match=(agent_result["status"] == baseline_result["status"]),
            )
            report.add_result(comparison)

    report.finalize()
    return report


def print_report(report: EvaluationReport):
    """Print a human-readable evaluation report."""
    print("\n" + "=" * 100)
    print("AGENT ARM EVALUATION REPORT")
    print("=" * 100)

    print("\nArm Summary:")
    print("-" * 100)
    for arm, stats in report.arm_summary.items():
        print(f"\n{arm}:")
        print(
            f"  Questions: {stats['total']} | "
            f"Agent Answered: {stats['agent_answered']}/{stats['total']} ({stats.get('agent_answer_rate', 0)*100:.1f}%) | "
            f"Baseline Answered: {stats['baseline_answered']}/{stats['total']} ({stats.get('baseline_answer_rate', 0)*100:.1f}%)"
        )
        print(
            f"  Avg Tool Calls: {stats['avg_tool_calls']:.1f} | "
            f"Avg Agent Score: {stats['avg_agent_score']:.4f} | "
            f"Avg Baseline Score: {stats['avg_baseline_score']:.4f}"
        )
        print(
            f"  Agreement Rate: {stats.get('agreement_rate', 0)*100:.1f}%"
        )

    print("\n" + "=" * 100)
    print("Per-Question Results (first 10):")
    print("-" * 100)
    df = report.to_dataframe()
    print(df.head(10).to_string(index=False))

    if len(df) > 10:
        print(f"\n... and {len(df) - 10} more questions")


def compare_arms_on_question(
    question: str, arms: list[str] | None = None, role: str = "employee"
) -> pd.DataFrame:
    """Compare multiple arms on a single question (for quick testing).

    Args:
        question: The question to answer
        arms: Which arms to test (default: all)
        role: User role

    Returns:
        DataFrame with one row per arm showing results
    """
    if arms is None:
        arms = list(AGENT_ARMS.keys())

    baseline = baseline_answer(question, role=role)

    results = []
    for arm in arms:
        agent = agent_answer(question, role=role, arm=arm)
        results.append(
            {
                "arm": arm,
                "status": agent["status"],
                "retrieved": len(agent["retrieved_ids"]),
                "tool_calls": agent["tool_calls_made"],
                "score": agent["top_score"],
                "answer": agent["answer"][:80] + "..." if len(agent["answer"]) > 80 else agent["answer"],
            }
        )

    results.append(
        {
            "arm": "baseline",
            "status": baseline["status"],
            "retrieved": len(baseline["retrieved_ids"]),
            "tool_calls": 1,
            "score": baseline["top_score"],
            "answer": baseline["answer"][:80] + "..." if len(baseline["answer"]) > 80 else baseline["answer"],
        }
    )

    return pd.DataFrame(results)
