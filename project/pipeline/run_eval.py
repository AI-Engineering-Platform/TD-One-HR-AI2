"""Run the Day 1 end-to-end evaluation and save its report."""

from __future__ import annotations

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


def main() -> None:
    """Load the Day 1 inputs, evaluate the baseline, and save a run folder."""
    from project.config import (  # noqa: PLC0415
        CORPUS_DIR,
        AGENT_ARM,
        AGENT_MAX_TOOL_CALLS,
        EMBED_MODEL,
        GOLD_SET_PATH,
        LLM_MODEL,
        PIPELINE,
        RUNS_DIR,
        THRESHOLD,
        TOP_K,
        USE_REAL_LLM,
    )
    from project.pipeline.answer import answer  # noqa: PLC0415
    from project.pipeline.eval import (  # noqa: PLC0415
        evaluate,
        load_dataset,
        save_run,
        sha256_directory,
        sha256_file,
    )
    from project.pipeline.index import get_index, load_register  # noqa: PLC0415

    mode = "end_to_end"
    max_tool_calls = AGENT_MAX_TOOL_CALLS if PIPELINE == "agentic" else 0
    rows = select_day1_rows(load_dataset(GOLD_SET_PATH))
    index = get_index()
    register = load_register()
    records, summary = evaluate(
        rows,
        answer,
        index.chunks,
        register,
        mode="end_to_end",
        k=TOP_K,
        pipeline=PIPELINE,
        max_tool_calls=max_tool_calls,
    )

    indexed_doc_ids = sorted({chunk["doc_id"] for chunk in index.chunks})
    setup = {
        "pipeline": PIPELINE,
        "mode": mode,
        "k": TOP_K,
        "dataset_sha256": sha256_file(GOLD_SET_PATH),
        "corpus_sha256": sha256_directory(
            CORPUS_DIR, [*indexed_doc_ids, "policy_register.csv"]
        ),
        "permission_policy": "hr_gold_set/scoring.py",
        "max_tool_calls": max_tool_calls,
        "judge_model": None,
        "query_ids": [row["query_id"] for row in rows],
        "indexed_doc_ids": indexed_doc_ids,
        "embedding_model": EMBED_MODEL,
        "llm_model": LLM_MODEL,
        "use_real_llm": USE_REAL_LLM,
        "threshold": THRESHOLD,
    }
    if PIPELINE == "agentic":
        setup["agent_arm"] = AGENT_ARM
    run_dir = save_run(records, summary, RUNS_DIR, setup=setup)
    print(f"Evaluation run saved to: {run_dir}")


if __name__ == "__main__":
    main()
