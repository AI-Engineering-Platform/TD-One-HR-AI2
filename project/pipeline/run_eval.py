"""Run the end-to-end evaluation on a fixed set of rows and save its report.

    python -m project.pipeline.run_eval                     # Stage 1 test half, graded
    python -m project.pipeline.run_eval --rows day1         # the 15 Day 1 rows
    python -m project.pipeline.run_eval --no-judge          # skip the grader
    python -m project.pipeline.run_eval --pipeline hybrid_rerank   # hybrid + reranker
    python -m project.pipeline.run_eval --rows stage1-tune  # the tuning half
    python -m project.pipeline.run_eval --no-threshold      # every question to the LLM

--no-threshold is for comparing results with and without the threshold: does it refuse
questions whose evidence was retrieved, and how many "I don't know" rows does the LLM
decline on its own? Decide on the tuning half; the test half only reports.

The grader (JUDGE_MODEL) is a paid model, so a run with it opens a spend guard that
stops the run once the estimate passes SPEND_LIMIT_USD.
"""

from __future__ import annotations

import argparse
import functools
import os
from collections.abc import Mapping, Sequence
from typing import Any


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


def select_day1_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Select the fixed Day 1 cases and fail if any are missing or duplicated."""
    wanted = set(DAY1_QUERY_IDS)
    selected = [row for row in rows if row.get("query_id") in wanted]
    selected_ids = [row["query_id"] for row in selected]
    missing = [query_id for query_id in DAY1_QUERY_IDS if query_id not in selected_ids]
    if missing or len(selected_ids) != len(DAY1_QUERY_IDS):
        raise ValueError(
            "Day 1 gold set must contain exactly 15 required rows; "
            f"missing={missing}, selected={len(selected_ids)}"
        )
    return selected


def select_split_rows(rows: Sequence[Mapping[str, Any]], query_ids: Sequence[str]) -> list[Mapping[str, Any]]:
    """Select the rows of one half of the saved split, in the split's order."""
    by_id = {row["query_id"]: row for row in rows}
    missing = [query_id for query_id in query_ids if query_id not in by_id]
    if missing:
        raise ValueError(f"split rows missing from the gold set: {missing}")
    return [by_id[query_id] for query_id in query_ids]


def judge_cost_usd(records: Sequence[Mapping[str, Any]], model: str) -> float | None:
    """Estimate the grader's dollars from the tokens each record reports."""
    from aieng.advanced_rag.spend import estimate_tokens  # noqa: PLC0415

    prompt = sum(r["judge_input_tokens"] or 0 for r in records)
    completion = sum(r["judge_output_tokens"] or 0 for r in records)
    return estimate_tokens(model, prompt, completion)


def main() -> None:
    """Load the rows, evaluate the configured pipeline, and save a run folder."""
    from project import config  # noqa: PLC0415
    from project.config import (  # noqa: PLC0415
        AGENT_ARM,
        AGENT_MAX_SEARCHES,
        CORPUS_DIR,
        EMBED_MODEL,
        GOLD_SET_PATH,
        JUDGE_MODEL,
        LLM_MODEL,
        PIPELINES,
        RUNS_DIR,
        SPEND_LIMIT_USD,
        TOP_K,
        USE_REAL_LLM,
    )
    from project.pipeline.answer import answer  # noqa: PLC0415
    from project.pipeline.eval import (  # noqa: PLC0415
        evaluate,
        judge_with_llm,  # noqa: PLC0415
        load_dataset,
        save_run,
        sha256_directory,
        sha256_file,
    )
    from project.pipeline.index import get_index, load_register  # noqa: PLC0415
    from project.pipeline.search import score_cutoff  # noqa: PLC0415
    from project.pipeline.stage1 import load_split  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", choices=["stage1-test", "stage1-tune", "day1"], default="stage1-test")
    parser.add_argument("--no-judge", action="store_true", help="skip the paid grader")
    parser.add_argument("--pipeline", choices=PIPELINES, default=config.PIPELINE)
    parser.add_argument("--no-threshold", action="store_true", help="send every question to the LLM (comparison only)")
    args = parser.parse_args()
    config.PIPELINE = args.pipeline  # retrieve() and answer() read it at call time
    pipeline = args.pipeline
    use_judge = not args.no_judge
    if use_judge and not USE_REAL_LLM:
        parser.error("grading fake answers wastes money: set USE_REAL_LLM = True or pass --no-judge")
    if pipeline == "agentic" and args.no_threshold:
        parser.error("--no-threshold is not supported by the agentic pipeline")

    max_tool_calls = AGENT_MAX_SEARCHES if pipeline == "agentic" else 0
    dataset = load_dataset(GOLD_SET_PATH)
    if args.rows == "day1":
        rows = select_day1_rows(dataset)
    else:
        rows = select_split_rows(dataset, load_split()[args.rows.removeprefix("stage1-")])
    runner = functools.partial(answer, use_threshold=False) if args.no_threshold else answer
    index = get_index()
    register = load_register()

    def run() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return evaluate(
            rows,
            runner,
            index.chunks,
            register,
            mode="end_to_end",
            k=TOP_K,
            pipeline=pipeline,
            max_tool_calls=max_tool_calls,
            judge=judge_with_llm if use_judge else None,
        )

    if use_judge:
        from aieng.advanced_rag.spend import SPEND_LIMIT_ENV, SpendSession  # noqa: PLC0415

        limit = float(os.environ.get(SPEND_LIMIT_ENV) or SPEND_LIMIT_USD)
        with SpendSession(limit_usd=limit):
            records, summary = run()
        judge_usd = judge_cost_usd(records, JUDGE_MODEL)
    else:
        records, summary = run()
        judge_usd = None

    indexed_doc_ids = sorted({chunk["doc_id"] for chunk in index.chunks})
    setup = {
        "pipeline": pipeline,
        "mode": "end_to_end",
        "k": TOP_K,
        "dataset_sha256": sha256_file(GOLD_SET_PATH),
        "corpus_sha256": sha256_directory(
            CORPUS_DIR, [*indexed_doc_ids, "policy_register.csv"]
        ),
        "permission_policy": "hr_gold_set/scoring.py",
        "max_tool_calls": max_tool_calls,
        "judge_model": JUDGE_MODEL if use_judge else None,
        "judge_cost_usd_estimate": judge_usd,
        "rows": args.rows,
        "query_ids": [row["query_id"] for row in rows],
        "indexed_doc_ids": indexed_doc_ids,
        "embedding_model": EMBED_MODEL,
        "llm_model": LLM_MODEL,
        "use_real_llm": USE_REAL_LLM,
        # THRESHOLD, or RERANK_THRESHOLD for hybrid_rerank; None when the run skips it
        "threshold": None if args.no_threshold else score_cutoff(),
    }
    if pipeline == "agentic":
        setup["agent_arm"] = AGENT_ARM
    if pipeline == "hybrid_rerank":
        setup["hybrid"] = {
            "rrf_k": config.RRF_K,
            "dense_weight": config.DENSE_WEIGHT,
            "bm25_weight": config.BM25_WEIGHT,
            "fusion_depth": config.FUSION_DEPTH,
            "rerank_model": config.RERANK_MODEL,
            "rerank_candidates": config.RERANK_CANDIDATES,
        }
    run_dir = save_run(records, summary, RUNS_DIR, setup=setup)
    print(f"Evaluation run saved to: {run_dir}")
    if judge_usd is not None:
        print(f"Grader ({JUDGE_MODEL}) estimated cost: ${judge_usd:.3f}")


if __name__ == "__main__":
    main()
