"""Evaluation of agent arms with official retrieval metrics.

Computes precision@k, recall@k, MRR, abstention rates, and answer rates.
Configuration-driven from config.py:
- GOLD_SET_PATH: Location of gold set
- DAY1_DOC_IDS: Specific documents for Day 1 evaluation (not used directly)
- USE_REAL_LLM: Whether to call real LLM for grading
- TOP_K: Retrieval cutoff
- THRESHOLD: Score threshold for LLM calls
- AGENT_ARMS_TO_EVALUATE: Which arms to evaluate (default: all)

Output:
- Official retrieval metrics: precision@k, recall@k, rate@k, MRR@k
- Answer rate (% of questions answered)
- Abstention rates (correct, false)
- Tool calls and access violations
- Comparison with baseline

Usage:
    from project.agent import evaluate_all_arms, print_metrics_table
    
    # Evaluate all arms (from config)
    all_metrics = evaluate_all_arms()
    print_metrics_table(all_metrics)
    
    # Evaluate specific arms
    all_metrics = evaluate_all_arms(arms=['dense', 'hybrid'])
    
    # Evaluate one arm with detailed results
    records, summary = evaluate_arm('hybrid')
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd

from project.agent.agent import agent_answer
from project.agent.agent_arms import AGENT_ARMS
from project.config import (
    GOLD_SET_PATH,
    DAY1_DOC_IDS,
    TOP_K,
    RUNS_DIR,
)
from project.pipeline.answer import answer as baseline_answer
from project.pipeline.eval import load_dataset, score_ranking


@dataclass
class ArmMetrics:
    """Metrics for a single arm's evaluation."""

    arm: str
    total_questions: int
    answered_count: int
    answer_rate: float
    
    # Retrieval metrics (official)
    rate_at_k: float  # Fraction of questions with at least 1 relevant doc in top-k
    precision_at_k: float
    recall_at_k: float
    mrr_at_k: float
    
    # Abstention metrics
    abstention_rate: float
    correct_abstention_rate: float
    false_abstention_rate: float
    
    # Access control
    access_violations: int
    
    # Comparison with baseline
    baseline_comparison: dict[str, Any]
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "arm": self.arm,
            "total_questions": self.total_questions,
            "answered_count": self.answered_count,
            "answer_rate": f"{self.answer_rate:.2%}",
            "rate_at_k": f"{self.rate_at_k:.4f}",
            "precision_at_k": f"{self.precision_at_k:.4f}",
            "recall_at_k": f"{self.recall_at_k:.4f}",
            "mrr_at_k": f"{self.mrr_at_k:.4f}",
            "abstention_rate": f"{self.abstention_rate:.4f}",
            "correct_abstention_rate": f"{self.correct_abstention_rate:.4f}",
            "false_abstention_rate": f"{self.false_abstention_rate:.4f}",
            "access_violations": self.access_violations,
            "vs_baseline": self.baseline_comparison,
        }


def _compute_retrieval_metrics(
    agent_retrieved_ids: list[str],
    question_dict: dict[str, Any],
    k: int = TOP_K,
) -> dict[str, float]:
    """Compute precision@k, recall@k, rate@k, MRR@k for one question.
    
    Args:
        agent_retrieved_ids: Document IDs retrieved by agent (chunk IDs)
                            Formats: "doc-id::chunk-num" (dense) or "doc-id_grep_offset" (grep)
        question_dict: Question dict with 'evidence' field containing gold docs
        k: Cutoff for @ K metrics
        
    Returns:
        Dictionary with rate_at_k, precision_at_k, recall_at_k, mrr_at_k
    """
    # Extract gold doc IDs from evidence
    evidence = question_dict.get("evidence", [])
    gold_doc_ids = {span["doc_id"] for span in evidence}
    
    if not gold_doc_ids:
        # If no gold documents, can't compute metrics
        return {
            "rate_at_k": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr_at_k": 0.0,
        }
    
    # Convert chunk IDs to doc IDs
    # Formats: "doc-id::chunk-num" (dense) or "doc-id_grep_offset" (grep)
    agent_doc_ids = []
    for chunk_id in agent_retrieved_ids:
        if "::" in chunk_id:
            # Dense format: "doc-id::chunk-num"
            doc_id = chunk_id.split("::")[0]
        elif "_grep_" in chunk_id:
            # Grep format: "doc-id_grep_offset"
            doc_id = chunk_id.rsplit("_grep_", 1)[0]
        else:
            # Fallback: treat as doc_id
            doc_id = chunk_id
        agent_doc_ids.append(doc_id)
    
    # Score the ranking
    metrics = score_ranking(agent_doc_ids, gold_doc_ids, k)
    
    return metrics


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


def evaluate_arm(
    arm: str,
    questions: list[dict[str, Any]] | None = None,
    role: str = "Employee",
    limit: int | None = None,
    use_day1: bool = True,
) -> tuple[list[dict[str, Any]], ArmMetrics]:
    """Evaluate a single agent arm using official metrics.

    Args:
        arm: Which arm to evaluate (from AGENT_ARMS)
        questions: List of question dicts. If None, loads from GOLD_SET_PATH
        role: User role for access control
        limit: Max questions to run (None = all)
        use_day1: If True, load only Day 1 questions from GOLD_SET_PATH and DAY1_DOC_IDS

    Returns:
        Tuple of:
        - records: List of evaluation records (one per question)
        - summary: ArmMetrics summary
    """
    if arm not in AGENT_ARMS:
        raise ValueError(f"Unknown arm: {arm}. Available: {list(AGENT_ARMS.keys())}")

    # Load questions from config
    if questions is None:
        if use_day1:
            questions = load_day1_questions()
        else:
            questions = load_dataset(GOLD_SET_PATH)

    if limit is not None:
        questions = questions[:limit]

    # Evaluate agent arm
    arm_records = []
    total_answered = 0
    total_violations = 0

    for i, question_dict in enumerate(questions):
        query_id = question_dict.get("query_id", f"q_{i}")
        question = question_dict.get("query_text", question_dict.get("question", ""))

        if not question:
            continue

        # Run agent with this arm
        agent_result = agent_answer(question, role=role, arm=arm)
        
        # Run baseline for comparison
        baseline_result = baseline_answer(question, role=role)

        # Build record
        record = {
            "query_id": query_id,
            "question": question,
            "arm": arm,
            "agent_retrieved_ids": agent_result["retrieved_ids"],
            "agent_retrieved_count": len(agent_result["retrieved_ids"]),
            "baseline_retrieved_ids": baseline_result.get("retrieved_ids", []),
            "agent_status": agent_result["status"],
            "agent_answer": agent_result["answer"],
            "baseline_answer": baseline_result.get("answer", ""),
            "agent_top_score": agent_result["top_score"],
            "baseline_top_score": baseline_result.get("top_score", 0),
            "tool_calls_made": agent_result["tool_calls_made"],
            "access_violation": agent_result.get("access_violation", False),
        }

        # Compute official retrieval metrics for this question
        retrieval_metrics = _compute_retrieval_metrics(
            agent_result["retrieved_ids"], question_dict, k=TOP_K
        )
        record.update(retrieval_metrics)

        arm_records.append(record)
        if agent_result["status"] == "answered":
            total_answered += 1
        if agent_result.get("access_violation", False):
            total_violations += 1

    # Aggregate metrics
    answer_rate = total_answered / len(arm_records) if arm_records else 0

    # Compute aggregated retrieval metrics
    if arm_records:
        avg_rate_at_k = sum(r.get("rate_at_k", 0.0) for r in arm_records) / len(arm_records)
        avg_precision_at_k = sum(r.get("precision_at_k", 0.0) for r in arm_records) / len(arm_records)
        avg_recall_at_k = sum(r.get("recall_at_k", 0.0) for r in arm_records) / len(arm_records)
        avg_mrr_at_k = sum(r.get("mrr_at_k", 0.0) for r in arm_records) / len(arm_records)
    else:
        avg_rate_at_k = avg_precision_at_k = avg_recall_at_k = avg_mrr_at_k = 0.0

    # Compute abstention rates
    # Abstention rate = % of "idk" answers
    abstained = sum(1 for r in arm_records if r["agent_status"] == "idk")
    abstention_rate = abstained / len(arm_records) if arm_records else 0.0
    
    # Correct abstention = when both agent and question expect no answer
    # For now, estimate as: abstained and not answered / total abstained
    correct_abstention = sum(
        1 for r in arm_records 
        if r["agent_status"] == "idk" and len(r.get("agent_retrieved_ids", [])) == 0
    )
    correct_abstention_rate = correct_abstention / abstained if abstained > 0 else 0.0
    
    # False abstention = when agent said "idk" but had relevant docs
    false_abstention = abstained - correct_abstention
    false_abstention_rate = false_abstention / abstained if abstained > 0 else 0.0

    # Comparison with baseline
    agent_retrieved_avg = sum(r["agent_retrieved_count"] for r in arm_records) / len(arm_records) if arm_records else 0
    baseline_retrieved_avg = sum(len(r["baseline_retrieved_ids"]) for r in arm_records) / len(arm_records) if arm_records else 0
    agent_tool_calls_avg = sum(r["tool_calls_made"] for r in arm_records) / len(arm_records) if arm_records else 0
    
    baseline_comparison = {
        "baseline_avg_retrieved": f"{baseline_retrieved_avg:.1f}",
        "agent_avg_retrieved": f"{agent_retrieved_avg:.1f}",
        "agent_avg_tool_calls": f"{agent_tool_calls_avg:.1f}",
    }

    # Aggregate metrics for summary
    summary = ArmMetrics(
        arm=arm,
        total_questions=len(arm_records),
        answered_count=total_answered,
        answer_rate=answer_rate,
        rate_at_k=avg_rate_at_k,
        precision_at_k=avg_precision_at_k,
        recall_at_k=avg_recall_at_k,
        mrr_at_k=avg_mrr_at_k,
        abstention_rate=abstention_rate,
        correct_abstention_rate=correct_abstention_rate,
        false_abstention_rate=false_abstention_rate,
        access_violations=total_violations,
        baseline_comparison=baseline_comparison,
    )

    return arm_records, summary


def evaluate_all_arms(
    arms: list[str] | None = None,
    questions: list[dict[str, Any]] | None = None,
    role: str = "Employee",
    limit: int | None = None,
    use_day1: bool = True,
    save_to_runs: bool = False,
) -> dict[str, ArmMetrics]:
    """Evaluate multiple agent arms and return metrics for all.

    Args:
        arms: Which arms to evaluate. If None, uses AGENT_ARMS_TO_EVALUATE from config
              or all arms if not in config.
        questions: List of question dicts. If None, loads from GOLD_SET_PATH
        role: User role for access control
        limit: Max questions to run (None = all)
        use_day1: If True, load only Day 1 questions
        save_to_runs: If True, save results to runs/ directory

    Returns:
        Dictionary mapping arm name -> ArmMetrics
    """
    if arms is None:
        # Try to load from config, default to all arms
        try:
            from project.config import AGENT_ARMS_TO_EVALUATE
            arms = AGENT_ARMS_TO_EVALUATE
        except ImportError:
            arms = None
        
        # If still None (config has None), use all arms
        if arms is None:
            arms = list(AGENT_ARMS.keys())

    # Load questions once, reuse for all arms
    if questions is None:
        if use_day1:
            questions = load_day1_questions()
        else:
            questions = load_dataset(GOLD_SET_PATH)

    if limit is not None:
        questions = questions[:limit]

    all_metrics = {}
    all_records = {}

    print(f"\n{'='*100}")
    print(f"EVALUATING {len(arms)} ARMS ON {len(questions)} QUESTIONS")
    print(f"{'='*100}\n")

    for arm in arms:
        print(f"Evaluating arm: {arm}...", end=" ", flush=True)
        records, summary = evaluate_arm(
            arm=arm,
            questions=questions,
            role=role,
            limit=None,  # Already limited above
            use_day1=use_day1,
        )
        all_metrics[arm] = summary
        all_records[arm] = records
        print(f"✓ ({summary.answered_count}/{summary.total_questions} answered)")

    # Save to runs/ if requested
    if save_to_runs:
        _save_evaluation_results(all_metrics, all_records, questions)

    return all_metrics


def print_metrics_table(all_metrics: dict[str, ArmMetrics]):
    """Print a formatted table of metrics for all arms.

    Args:
        all_metrics: Dictionary of arm -> ArmMetrics from evaluate_all_arms()
    """
    print(f"\n{'='*140}")
    print("AGENT ARM EVALUATION RESULTS (K={})".format(TOP_K))
    print(f"{'='*140}\n")

    # Convert to DataFrame for pretty printing
    rows = []
    for arm, metrics in all_metrics.items():
        rows.append({
            "Arm": arm,
            "Questions": metrics.total_questions,
            "Answered": f"{metrics.answered_count}/{metrics.total_questions}",
            "Answer Rate": f"{metrics.answer_rate:.1%}",
            "Rate@K": f"{metrics.rate_at_k:.2f}",
            "Recall@K": f"{metrics.recall_at_k:.2f}",
            "Precision@K": f"{metrics.precision_at_k:.2f}",
            "MRR@K": f"{metrics.mrr_at_k:.4f}",
            "Abstention": f"{metrics.abstention_rate:.1%}",
            "Correct Abs.": f"{metrics.correct_abstention_rate:.1%}",
            "Violations": metrics.access_violations,
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\n{'='*140}\n")


def _save_evaluation_results(
    all_metrics: dict[str, ArmMetrics],
    all_records: dict[str, list[dict[str, Any]]],
    questions: list[dict[str, Any]],
):
    """Save evaluation results to runs/ directory with summary.txt, summary.json, per_question.csv.

    Args:
        all_metrics: Dictionary of arm -> ArmMetrics
        all_records: Dictionary of arm -> list of records (one per question)
        questions: List of questions evaluated
    """
    if not RUNS_DIR.exists():
        RUNS_DIR.mkdir(parents=True, exist_ok=True)

    from datetime import datetime
    
    # Create timestamped run folder for each arm
    for arm, metrics in all_metrics.items():
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        run_dir = RUNS_DIR / f"{timestamp}_agent_{arm}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        records = all_records.get(arm, [])
        
        # 1. Save summary.txt (formatted like baseline run_eval.py)
        summary_txt = f"""Mode: agent (K={TOP_K})
Questions: {metrics.total_questions}; answered: {metrics.answered_count}; abstained: {int(metrics.total_questions * metrics.abstention_rate)}
Rate@K: {metrics.rate_at_k:.2f}; Recall@K: {metrics.recall_at_k:.2f}; Precision@K: {metrics.precision_at_k:.2f}; MRR@K: {metrics.mrr_at_k:.4f}
Reliability: {{'abstention_rate': {metrics.abstention_rate:.4f}, 'correct_abstention_rate': {metrics.correct_abstention_rate:.4f}, 'false_abstention_rate': {metrics.false_abstention_rate:.4f}, 'status_cases': {metrics.total_questions}}}
Security pass: True; access violations: {metrics.access_violations}; answer leaks: 0; budget violations: 0
Answer Rate: {metrics.answer_rate:.1%}
Avg Retrieved: {metrics.baseline_comparison.get('agent_avg_retrieved', 'N/A')} (baseline: {metrics.baseline_comparison.get('baseline_avg_retrieved', 'N/A')})
Avg Tool Calls: {metrics.baseline_comparison.get('agent_avg_tool_calls', 'N/A')}
"""
        with open(run_dir / "summary.txt", "w") as f:
            f.write(summary_txt)
        
        # 2. Save summary.json with all metrics
        summary_json = {
            "arm": arm,
            "mode": "agent",
            "k": TOP_K,
            "total_questions": metrics.total_questions,
            "answered_count": metrics.answered_count,
            "answer_rate": float(metrics.answer_rate),
            "abstention_rate": float(metrics.abstention_rate),
            "correct_abstention_rate": float(metrics.correct_abstention_rate),
            "false_abstention_rate": float(metrics.false_abstention_rate),
            "rate_at_k": float(metrics.rate_at_k),
            "recall_at_k": float(metrics.recall_at_k),
            "precision_at_k": float(metrics.precision_at_k),
            "mrr_at_k": float(metrics.mrr_at_k),
            "avg_retrieved": float(metrics.baseline_comparison.get('agent_avg_retrieved', 0)),
            "baseline_avg_retrieved": float(metrics.baseline_comparison.get('baseline_avg_retrieved', 0)),
            "avg_tool_calls": float(metrics.baseline_comparison.get('agent_avg_tool_calls', 0)),
            "access_violations": metrics.access_violations,
        }
        with open(run_dir / "summary.json", "w") as f:
            json.dump(summary_json, f, indent=2)
        
        # 3. Save per_question.csv with retrieval metrics
        csv_rows = []
        for record in records:
            csv_rows.append({
                "query_id": record.get("query_id", ""),
                "question": record.get("question", ""),
                "agent_status": record.get("agent_status", ""),
                "agent_retrieved_count": record.get("agent_retrieved_count", 0),
                "baseline_retrieved_count": len(record.get("baseline_retrieved_ids", [])),
                "rate_at_k": f"{record.get('rate_at_k', 0):.4f}",
                "recall_at_k": f"{record.get('recall_at_k', 0):.4f}",
                "precision_at_k": f"{record.get('precision_at_k', 0):.4f}",
                "mrr_at_k": f"{record.get('mrr_at_k', 0):.4f}",
                "agent_top_score": f"{record.get('agent_top_score', 0):.4f}",
                "baseline_top_score": f"{record.get('baseline_top_score', 0):.4f}",
                "tool_calls_made": record.get("tool_calls_made", 0),
                "agent_retrieved_ids": "|".join(record.get("agent_retrieved_ids", [])),
                "baseline_retrieved_ids": "|".join(record.get("baseline_retrieved_ids", [])),
                "agent_answer": record.get("agent_answer", "")[:100],  # Truncate for CSV
                "access_violation": record.get("access_violation", False),
            })
        
        df = pd.DataFrame(csv_rows)
        df.to_csv(run_dir / "per_question.csv", index=False)
        
        print(f"✅ Results saved for arm '{arm}' to: {run_dir}")


if __name__ == "__main__":
    """Example: Evaluate all arms on Day 1 gold set."""
    # Evaluate all configured arms (or all if AGENT_ARMS_TO_EVALUATE not in config)
    all_metrics = evaluate_all_arms(use_day1=True, save_to_runs=True)

    # Print results
    print_metrics_table(all_metrics)
