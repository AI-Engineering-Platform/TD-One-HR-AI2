"""Regression tests for agent retrieval and baseline-compatible evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from project.pipeline import answer as baseline_module
from project.pipeline import search as baseline_search
from project.pipeline.agent import agent as agent_module
from project.pipeline.agent import agent_evaluator, agent_tools
from project.pipeline.agent.agent import agent_answer
from project.pipeline.agent.agent_tools import GrepSearchTool, SearchResult
from project.pipeline.eval import evaluate


@pytest.fixture
def indexed_corpus(monkeypatch):
    """Provide indexed chunks and deterministic vectors without external models."""
    chunks = [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "audience": "Employee",
         "start": 0, "end": 10, "text": "first text"},
        {"chunk_id": "public.md::0001", "doc_id": "public.md", "audience": "Employee",
         "start": 10, "end": 20, "text": "gold chunk"},
        {"chunk_id": "secret.md::0000", "doc_id": "secret.md", "audience": "HR",
         "start": 0, "end": 10, "text": "secret gold"},
    ]

    class Embedder:
        def encode_queries(self, questions):
            return [[0.0, 1.0] if "secret" in questions[0] else [1.0, 0.0]]

    index = SimpleNamespace(
        chunks=chunks,
        vectors=np.array([[0.7, 0.1], [1.0, 0.2], [0.1, 1.0]]),
        embedder=Embedder(),
    )
    register = {"public.md": {"audience": "Employees"}, "secret.md": {"audience": "HR only"}}
    monkeypatch.setattr(agent_evaluator, "get_index", lambda: index)
    monkeypatch.setattr(agent_evaluator, "load_register", lambda: register)
    monkeypatch.setattr(agent_tools, "get_index", lambda: index)
    monkeypatch.setattr(baseline_search, "get_index", lambda: index)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", False)
    monkeypatch.setattr(baseline_module, "USE_REAL_LLM", False)
    return index, register


def _row(query_id, question, doc_id, start, end, access):
    return {
        "query_id": query_id,
        "question": question,
        "reference": "answer",
        "kind": "single_hop",
        "evidence": [{"doc_id": doc_id, "start": start, "end": end}],
        "labels": {"asker": {"access_level": access}, "fact_groups": [[0]], "tags": []},
    }


def test_dense_arm_matches_baseline_scores_and_uses_gold_roles(indexed_corpus):
    """Dense and baseline score the same chunks, with HR-only and blocked cases."""
    index, register = indexed_corpus
    rows = [
        _row("public", "public question", "public.md", 10, 20, "Employees"),
        _row("allowed", "secret question", "secret.md", 0, 10, "HR only"),
        _row("blocked", "secret question", "secret.md", 0, 10, "Employees"),
    ]
    expected_records, expected = evaluate(rows, baseline_module.answer, index.chunks, register, k=5)

    records, summary = agent_evaluator._run_arm("dense", rows, index.chunks, register)

    assert [r["retrieved_ids"] for r in records] == [r["retrieved_ids"] for r in expected_records]
    assert [r["role"] for r in records] == ["Employee", "HR", "Employee"]
    assert [r["expected_status"] for r in records] == ["ANSWER", "ANSWER", "ABSTAIN"]
    assert summary["retrieval"] == expected["retrieval"]
    assert summary["reliability"] == expected["reliability"]
    assert summary["security"]["pass"] is True
    assert records[0]["tool_calls"] == 1
    assert records[1]["trace"][0]["evidence_ids"] == records[1]["retrieved_ids"]


def test_grep_returns_real_indexed_chunks_and_filters_permissions(indexed_corpus):
    """A same-document wrong chunk is not counted as gold evidence."""
    index, register = indexed_corpus
    employee_hits = GrepSearchTool(role="Employee").search("first").hits
    assert [hit["chunk_id"] for hit in employee_hits] == ["public.md::0000"]
    assert GrepSearchTool(role="Employee").search("secret").hits == []
    assert GrepSearchTool(role="HR").search("secret").hits[0]["chunk_id"] == "secret.md::0000"

    rows = [_row("public", "first", "public.md", 10, 20, "Employees")]
    records, _ = evaluate(rows, lambda question, role: agent_answer(question, role, "grep"),
                          index.chunks, register, k=5, pipeline="agent", max_tool_calls=1)
    assert records[0]["retrieval_scores"]["rate_at_k"] == 0
    assert records[0]["unknown_evidence_ids"] == []


def test_grep_regex_filters_before_matching_and_reports_total(indexed_corpus):
    employee = GrepSearchTool(role="Employee", k=1).search(r"gold|secret")
    hr = GrepSearchTool(role="HR", k=1).search(r"gold|secret")

    assert employee.total_hits == 1
    assert hr.total_hits == 2
    assert [hit["chunk_id"] for hit in employee.hits] == ["public.md::0001"]
    assert [hit["chunk_id"] for hit in hr.hits] == ["public.md::0001"]
    assert hr.hits[0]["line"] == 1
    assert "gold" in hr.hits[0]["preview"]
    assert hr.hits[0]["match_count"] == 1
    assert GrepSearchTool(role="HR").search(r"SECRET\s+gold").hits[0]["chunk_id"] == "secret.md::0000"


@pytest.mark.parametrize("pattern", ["", "["])
def test_grep_rejects_empty_or_invalid_patterns(indexed_corpus, pattern):
    with pytest.raises(ValueError):
        GrepSearchTool().search(pattern)


def test_grep_arm_selects_a_term_from_question(indexed_corpus):
    result = agent_answer("What is the gold policy?", "Employee", "grep")

    assert result["trace"][0]["query"] == "gold"
    assert result["retrieved_ids"] == ["public.md::0001"]
    assert result["tool_calls"] == 1


def test_every_tool_call_is_audited_even_if_not_in_final_results(indexed_corpus, monkeypatch):
    """An unauthorized intermediate result fails the baseline access audit."""
    index, register = indexed_corpus
    rows = [_row("public", "public question", "public.md", 10, 20, "Employees")]
    monkeypatch.setattr(agent_evaluator, "agent_answer", lambda question, role, arm: {
        "retrieved_ids": ["public.md::0001"],
        "status": "answered",
        "answer": "answer",
        "citations": ["public.md::0001"],
        "llm_called": False,
        "tool_calls": 2,
        "retrieval_calls": 2,
        "trace": [
            {"type": "retrieval", "evidence_ids": ["secret.md::0000"]},
            {"type": "retrieval", "evidence_ids": ["public.md::0001"]},
        ],
    })
    records, summary = agent_evaluator._run_arm("dense-iterative", rows, index.chunks, register)
    assert records[0]["access_violation"] is True
    assert summary["security"]["pass"] is False


def test_saved_arm_run_uses_standard_artifacts(indexed_corpus, monkeypatch, tmp_path):
    """Persist the shared evaluator's scores, traces and setup for an arm."""
    rows = [_row("public", "public question", "public.md", 10, 20, "Employees")]
    monkeypatch.setattr(agent_evaluator, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(agent_evaluator, "sha256_file", lambda path: "dataset-hash")
    monkeypatch.setattr(agent_evaluator, "sha256_directory", lambda path, files: "corpus-hash")

    results = agent_evaluator.evaluate_all_arms(arms=["dense"], questions=rows, save_to_runs=True)

    run_dir = next(tmp_path.iterdir())
    assert {file.name for file in run_dir.iterdir()} == {
        "per_question.csv", "traces.jsonl", "summary.json", "summary.txt", "setup.json"
    }
    assert results["dense"]["retrieval"]["rate_at_k"] == 1
    assert '"rate_at_k"' in (run_dir / "summary.json").read_text(encoding="utf-8")


def test_iterative_retries_nonempty_insufficient_evidence(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    queries = []

    def search(self, query):
        queries.append(query)
        chunk = index.chunks[0 if len(queries) == 1 else 1]
        return SearchResult(query, "dense", [{**chunk, "score": 0.9}], 1, "dense")

    replies = iter([
        '{"answer": "", "citations": [], "not_stated": true}',
        '{"answer": "found", "citations": [1], "not_stated": false}',
    ])
    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", search)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt: next(replies))

    result = agent_answer("What is the gold policy?", "Employee", "dense-iterative")

    assert len(queries) == 2
    assert queries[0] != queries[1]
    assert result["status"] == "answered"
    assert result["citations"] == ["public.md::0001"]
    assert result["retrieved_ids"] == ["public.md::0001", "public.md::0000"]
    assert len(result["trace"]) == 2


def test_hybrid_falls_back_on_low_dense_score_and_checks_access(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", lambda self, query: SearchResult(
        query, "dense", [{**index.chunks[0], "score": 0.1}], 1, "dense"
    ))

    result = agent_answer("secret", "Employee", "hybrid")

    assert [event["tool"] for event in result["trace"]] == ["dense", "grep"]
    assert result["trace"][1]["evidence_ids"] == []
    assert result["status"] == "idk"
    assert result["llm_called"] is False
    assert "secret.md::0000" not in result["retrieved_ids"]


def test_hybrid_retries_nonempty_dense_using_authorized_grep(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", lambda self, query: SearchResult(
        query, "dense", [{**index.chunks[0], "score": 0.9}], 1, "dense"
    ))
    replies = iter([
        '{"answer": "", "citations": [], "not_stated": true}',
        '{"answer": "found", "citations": [1], "not_stated": false}',
    ])
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt: next(replies))

    result = agent_answer("secret", "HR", "hybrid")

    assert [event["tool"] for event in result["trace"]] == ["dense", "grep"]
    assert result["trace"][1]["evidence_ids"] == ["secret.md::0000"]
    assert result["citations"] == ["secret.md::0000"]
    assert result["status"] == "answered"


def test_hybrid_grep_fallback_does_not_use_dense_threshold(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    monkeypatch.setattr(agent_module, "THRESHOLD", 1.5)
    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", lambda self, query: SearchResult(
        query, "dense", [{**index.chunks[0], "score": 0.1}], 1, "dense"
    ))

    result = agent_answer("gold", "Employee", "hybrid")

    assert [event["tool"] for event in result["trace"]] == ["dense", "grep"]
    assert result["status"] == "answered"
    assert result["citations"] == ["public.md::0001"]


def test_iterative_abstains_at_budget_and_keeps_context_bounded(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    queries = []

    def search(self, query):
        queries.append(query)
        chunk = index.chunks[(len(queries) - 1) % 2]
        return SearchResult(query, "grep", [{**chunk, "score": 1.0}], 1, "grep")

    monkeypatch.setattr(agent_tools.GrepSearchTool, "search", search)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt:
                        '{"answer": "", "citations": [], "not_stated": true}')

    result = agent_answer("vacation retirement benefits", "Employee", "grep-iterative")

    assert len(queries) == 3
    assert result["tool_calls"] == 3
    assert result["status"] == "idk"
    assert len(result["retrieved_ids"]) == len(set(result["retrieved_ids"])) <= 5
    assert result["final_context_ids"]
