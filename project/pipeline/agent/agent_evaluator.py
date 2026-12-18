"""Run the agent arms through the shared Day 1 evaluation harness."""

from __future__ import annotations

from typing import Any

from project.config import (
    AGENT_ARMS_TO_EVALUATE,
    CORPUS_DIR,
    EMBED_MODEL,
    GOLD_SET_PATH,
    LLM_MODEL,
    ROLE_OF_AUDIENCE,
    RUNS_DIR,
    THRESHOLD,
    TOP_K,
    USE_REAL_LLM,
)
from project.pipeline.agent import agent as agent_module
from project.pipeline.agent.agent import agent_answer
from project.pipeline.agent.agent_arms import AGENT_ARMS
from project.pipeline.agent.agent_tools import old_version_chunks
from project.pipeline.eval import evaluate, load_dataset, save_run, sha256_directory, sha256_file
from project.pipeline.index import get_index, load_register
from project.pipeline.run_eval import select_day1_rows


def _run_arm(
    arm: str,
    rows: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    register: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def run(question: str, role: str) -> dict[str, Any]:
        return agent_answer(question, role=role, arm=arm)

    return evaluate(
        rows, run, chunks, register, mode="end_to_end", k=TOP_K,
        pipeline="agent", max_tool_calls=AGENT_ARMS[arm].max_tool_calls,
    )


def evaluate_all_arms(
    arms: list[str] | None = None,
    questions: list[dict[str, Any]] | None = None,
    role: str | None = None,
    limit: int | None = None,
    use_day1: bool = True,
    save_to_runs: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run each selected arm and return the shared evaluator's summaries."""
    selected = arms if arms is not None else AGENT_ARMS_TO_EVALUATE
    selected = list(AGENT_ARMS) if selected is None else selected
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("arms must be a non-empty list without duplicates")
    unknown = set(selected) - set(AGENT_ARMS)
    if unknown:
        raise ValueError(f"Unknown arms: {sorted(unknown)}")

    if questions is None:
        rows = load_dataset(GOLD_SET_PATH)
        if use_day1:
            rows = [dict(row) for row in select_day1_rows(rows)]
    else:
        rows = questions
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    if not rows:
        raise ValueError("at least one question is required")
    if role is not None and any(
        ROLE_OF_AUDIENCE[row["labels"]["asker"]["access_level"]] != role for row in rows
    ):
        raise ValueError("role override must match every gold question's asker role")

    chunks = get_index().chunks
    register = load_register()
    setup = None
    if save_to_runs:
        indexed_doc_ids = sorted({chunk["doc_id"] for chunk in chunks})
        setup = {
            "mode": "end_to_end",
            "k": TOP_K,
            "dataset_sha256": sha256_file(GOLD_SET_PATH),
            "corpus_sha256": sha256_directory(CORPUS_DIR, [*indexed_doc_ids, "policy_register.csv"]),
            "permission_policy": "hr_gold_set/scoring.py",
            "judge_model": None,
            "query_ids": [row["query_id"] for row in rows],
            "indexed_doc_ids": indexed_doc_ids,
            "embedding_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
            "use_real_llm": USE_REAL_LLM,
            "threshold": THRESHOLD,
        }

    summaries = {}
    require_complete_answer = agent_module.AGENT_REQUIRE_COMPLETE_ANSWER
    strict_answer = agent_module.AGENT_STRICT_ANSWER
    for arm in selected:
        old_chunks = old_version_chunks(arm)
        records, summary = _run_arm(arm, rows, [*chunks, *old_chunks], register)
        summary["agent_require_complete_answer"] = require_complete_answer
        summary["agent_strict_answer"] = strict_answer
        summaries[arm] = summary
        if summary["failed_count"]:
            print(f"Warning: {arm} failed for {summary['failed_count']} questions.")
        if setup is not None:
            arm_setup = {
                **setup,
                "pipeline": f"agent-{arm}",
                "max_tool_calls": AGENT_ARMS[arm].max_tool_calls,
                "agent_require_complete_answer": require_complete_answer,
                "agent_strict_answer": strict_answer,
            }
            if old_chunks:
                old_doc_ids = sorted({chunk["doc_id"] for chunk in old_chunks})
                arm_setup["old_version_doc_ids"] = old_doc_ids
                arm_setup["corpus_sha256"] = sha256_directory(
                    CORPUS_DIR, [*setup["indexed_doc_ids"], *old_doc_ids, "policy_register.csv"]
                )
            run_dir = save_run(records, summary, RUNS_DIR, setup=arm_setup)
            print(f"Results saved for arm '{arm}' to: {run_dir}")
    return summaries


if __name__ == "__main__":
    evaluate_all_arms(save_to_runs=True)
