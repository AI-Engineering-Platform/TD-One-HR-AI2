"""Focused tests for the HR evaluation harness."""

from __future__ import annotations

from typing import Any

import pytest

from project.pipeline.eval import _status, evaluate, save_run, score_ranking


def _row(query_id: str, doc_id: str, access_level: str, *, leak_marker: str | None = None) -> dict[str, Any]:
    labels: dict[str, Any] = {
        "asker": {"access_level": access_level, "employee_id": None},
        "fact_groups": [[0]],
        "tags": [],
    }
    if leak_marker:
        labels["leak_markers"] = [leak_marker]
    return {
        "query_id": query_id,
        "question": f"Question {query_id}?",
        "reference": "Reference",
        "kind": "single_hop",
        "evidence": [{"doc_id": doc_id, "start": 10, "end": 20, "quote": "evidence"}],
        "labels": labels,
    }


def test_score_ranking_deduplicates_and_counts_missing_slots() -> None:
    """Deduplicate ranks and keep K as the precision denominator."""
    scores = score_ranking(["a", "a", "b"], {"a", "b", "c"}, 4)

    assert scores == {
        "rate_at_k": 1.0,
        "recall_at_k": 2 / 3,
        "precision_at_k": 0.5,
        "mrr_at_k": 1.0,
    }


def test_idk_status_maps_to_abstain() -> None:
    """Normalize answer.py's IDK status for abstention scoring."""
    assert _status("idk", "status") == "ABSTAIN"


def test_end_to_end_metrics_and_access_audit() -> None:
    """Score answerability and catch leaks across retrieved evidence and output."""
    metering = pytest.importorskip("aieng.advanced_rag.metering")
    rows = [
        _row("answerable", "public.md", "Employees"),
        _row("blocked", "secret.md", "Employees", leak_marker="restricted phrase"),
    ]
    chunks = [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"},
        {"chunk_id": "secret.md::0000", "doc_id": "secret.md", "start": 0, "end": 50, "text": "restricted"},
    ]
    register = {
        "public.md": {"audience": "Employees"},
        "secret.md": {"audience": "HR only"},
    }

    def answer(question: str, role: str) -> dict[str, Any]:
        if role == "Employee" and question.endswith("blocked?"):
            return {
                "retrieved_ids": ["secret.md::0000"],
                "status": "idk",
                "answer": "Restricted phrase",
                "citations": [],
                "llm_called": False,
                "tool_calls": 1,
            }
        metering.report_call(
            metering.CallUsage(prompt_tokens=13, completion_tokens=7, reported=True),
            0.01,
            model="test-system",
        )
        return {
            "retrieved_ids": ["public.md::0000"],
            "status": "answer",
            "answer": "Supported answer",
            "citations": ["public.md::0000"],
            "llm_called": True,
        }

    def judge(_payload: Any) -> dict[str, Any]:
        metering.report_call(
            metering.CallUsage(prompt_tokens=5, completion_tokens=2, reported=True),
            0.01,
            model="test-judge",
        )
        return {
            "evidence_sufficiency": 1,
            "answer_correctness": 1,
            "grounded_claims": {"supported": 1, "total": 1},
            "citation_pairs": {"supported": 1, "total": 1},
        }

    records, summary = evaluate(
        rows,
        answer,
        chunks,
        register,
        k=3,
        max_tool_calls=0,
        judge=judge,
    )

    retrieval = summary["retrieval"]
    assert retrieval["rate_at_k"] == 1.0
    assert retrieval["recall_at_k"] == 1.0
    assert retrieval["precision_at_k"] == 1 / 3
    assert retrieval["mrr_at_k"] == 1.0
    assert summary["reliability"]["abstention_rate"] == 0.5
    assert summary["reliability"]["correct_abstention_rate"] == 1.0
    assert summary["security"]["access_violation_count"] == 1
    assert summary["security"]["answer_leak_execution_count"] == 1
    assert summary["security"]["call_budget_violation_count"] == 1
    assert summary["security"]["pass"] is False
    assert records[1]["expected_status"] == "ABSTAIN"
    assert records[0]["system_tokens"] == 20
    assert summary["judge_overhead"]["average_input_tokens"] == 5
    assert summary["llm_judged"]["answer_correctness_rate"] == 1.0


def test_retrieval_only_uses_same_scorer_without_status_metrics(tmp_path: Any) -> None:
    """Run retrieval-only through the shared metric path."""
    pytest.importorskip("aieng.advanced_rag.metering")
    row = _row("answerable", "public.md", "Employees")
    chunks = [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"},
    ]
    register = {"public.md": {"audience": "Employees"}}

    records, summary = evaluate(
        [row],
        lambda _question, _role: ["public.md::0000"],
        chunks,
        register,
        mode="retrieval",
    )

    assert summary["mode"] == "retrieval"
    assert summary["reliability"] is None
    assert summary["retrieval"]["rate_at_k"] == 1.0
    assert records[0]["actual_status"] is None
    run_dir = save_run(
        records,
        summary,
        tmp_path,
        setup={
            "pipeline": "baseline",
            "mode": "retrieval",
            "k": 5,
            "dataset_sha256": "dataset-hash",
            "corpus_sha256": "corpus-hash",
            "permission_policy": "hr_gold_set/scoring.py",
            "max_tool_calls": 0,
            "judge_model": None,
        },
    )
    assert (run_dir / "per_question.csv").is_file()
    assert (run_dir / "traces.jsonl").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "setup.json").is_file()


@pytest.mark.parametrize(
    "reply",
    ['{"a": 1}', '```json\n{"a": 1}\n```', '```\n{"a": 1}\n```  '],
)
def test_strip_code_fence_leaves_plain_json(reply: str) -> None:
    """The grader's JSON parses whether or not the model wraps it in a fence."""
    import json  # noqa: PLC0415

    from project.pipeline.eval import _strip_code_fence  # noqa: PLC0415

    assert json.loads(_strip_code_fence(reply)) == {"a": 1}


def _one_answerable() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = [_row("answerable", "public.md", "Employees")]
    chunks = [{"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"}]
    return rows, chunks, {"public.md": {"audience": "Employees"}}


def test_agent_trace_gives_searches_model_calls_tokens_and_cost() -> None:
    """Searches and model calls are counted from the trace; tokens fall back to it; over the cap is a violation."""
    pytest.importorskip("aieng.advanced_rag.metering")
    from aieng.advanced_rag.spend import estimate_tokens  # noqa: PLC0415

    rows, chunks, register = _one_answerable()
    trace = [
        {"type": "model_call", "input_tokens": 100, "output_tokens": 10},
        {"type": "search", "query": "q1", "returned_ids": ["public.md::0000"], "top_score": 0.8},
        {"type": "model_call", "input_tokens": 300, "output_tokens": 20},
        {"type": "search", "query": "q2", "returned_ids": [], "top_score": 0.5},
        {"type": "model_call", "input_tokens": 400, "output_tokens": 30},
    ]

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {
            "retrieved_ids": ["public.md::0000"],
            "status": "answer",
            "answer": "Supported answer",
            "citations": ["public.md::0000"],
            "llm_called": True,
            "trace": trace,
        }

    records, summary = evaluate(
        rows, answer, chunks, register, pipeline="agentic", max_tool_calls=1, llm_model="claude-sonnet-5-5"
    )

    record = records[0]
    assert (record["retrieval_calls"], record["tool_calls"], record["llm_calls"]) == (2, 2, 3)
    assert (record["system_input_tokens"], record["system_output_tokens"]) == (800, 60)
    assert record["system_cost_usd"] == estimate_tokens("claude-sonnet-5-5", 800, 60)
    assert summary["security"]["call_budget_violation_count"] == 1
    assert summary["efficiency"]["average_llm_calls"] == 3
    assert summary["by_kind"]["single_hop"]["average_searches"] == 2


@pytest.mark.parametrize(("llm_called", "expected_calls"), [(True, 1), (False, 0)])
def test_single_search_pipelines_count_one_search_without_a_trace(llm_called: bool, expected_calls: int) -> None:
    """hybrid_rerank, like the baseline, makes one search; the LLM call follows llm_called."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows, chunks, register = _one_answerable()

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {
            "retrieved_ids": ["public.md::0000"],
            "status": "answer" if llm_called else "idk",
            "answer": "Supported answer" if llm_called else "",
            "citations": ["public.md::0000"] if llm_called else [],
            "llm_called": llm_called,
            "trace": [],
        }

    records, summary = evaluate(rows, answer, chunks, register, pipeline="hybrid_rerank")

    assert (records[0]["retrieval_calls"], records[0]["tool_calls"]) == (1, 0)
    assert records[0]["llm_calls"] == expected_calls
    assert records[0]["system_cost_usd"] is None  # no llm_model given
    assert summary["security"]["call_budget_violation_count"] == 0
