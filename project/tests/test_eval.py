"""Focused tests for the HR evaluation harness."""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from types import ModuleType
from typing import Any

from project.pipeline.eval import evaluate, save_run, score_ranking


def _metering_stub(monkeypatch: Any) -> None:
    class UsageMeter:
        def __init__(self) -> None:
            self.questions: dict[str, dict[str, int]] = {}

        @contextmanager
        def question(self, query_id: str) -> Any:
            self.questions[query_id] = {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
            yield

        def totals(self) -> dict[str, Any]:
            return {"questions": self.questions}

    def using(meter: UsageMeter) -> Any:
        return nullcontext(meter)

    root = ModuleType("aieng")
    root.__path__ = []
    package = ModuleType("aieng.advanced_rag")
    package.__path__ = []
    metering = ModuleType("aieng.advanced_rag.metering")
    metering.UsageMeter = UsageMeter
    metering.using = using
    monkeypatch.setitem(sys.modules, "aieng", root)
    monkeypatch.setitem(sys.modules, "aieng.advanced_rag", package)
    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.metering", metering)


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


def test_end_to_end_metrics_and_access_audit(monkeypatch: Any) -> None:
    """Score answerability and catch leaks across retrieved evidence and output."""
    _metering_stub(monkeypatch)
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
                "status": "abstained",
                "answer": "Restricted phrase",
                "citations": [],
                "llm_called": False,
                "tool_calls": 1,
            }
        return {
            "retrieved_ids": ["public.md::0000"],
            "status": "answer",
            "answer": "Supported answer",
            "citations": ["public.md::0000"],
            "llm_called": True,
        }

    records, summary = evaluate(
        rows,
        answer,
        chunks,
        register,
        k=3,
        max_tool_calls=0,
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


def test_retrieval_only_uses_same_scorer_without_status_metrics(monkeypatch: Any, tmp_path: Any) -> None:
    """Run retrieval-only through the shared metric path."""
    _metering_stub(monkeypatch)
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
