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


@pytest.mark.parametrize("all_fail", [False, True])
def test_judge_rates_use_successfully_assessed_cases_and_report_missing(all_fail: bool) -> None:
    """Keep partial judge metrics distinct from unassessed answerable cases."""
    metering = pytest.importorskip("aieng.advanced_rag.metering")
    rows = [_row(query_id, "public.md", "Employees") for query_id in ("one", "two", "three")]
    chunks = [{"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"}]
    register = {"public.md": {"audience": "Employees"}}

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {
            "retrieved_ids": ["public.md::0000"], "status": "answer", "answer": "answer",
            "citations": ["public.md::0000"], "llm_called": False,
        }

    def judge(payload: Any) -> dict[str, Any]:
        metering.report_call(metering.CallUsage(prompt_tokens=5, completion_tokens=2, reported=True), 0.01)
        if all_fail or payload["question"] == "Question three?":
            raise ValueError("judge failed")
        return {
            "evidence_sufficiency": 1 if payload["question"] == "Question one?" else 0,
            "answer_correctness": 1,
            "grounded_claims": {"supported": 1, "total": 1},
            "citation_pairs": {"supported": 1, "total": 1},
        }

    _, summary = evaluate(rows, answer, chunks, register, judge=judge)
    judged = summary["llm_judged"]
    assert judged["answerable_cases"] == 3
    assert judged["assessed_answerable_cases"] == (0 if all_fail else 2)
    assert judged["unassessed_answerable_cases"] == (3 if all_fail else 1)
    assert judged["failed_cases"] == (3 if all_fail else 1)
    assert judged["answer_correctness_rate"] == (None if all_fail else 1.0)
    assert judged["evidence_sufficiency_rate"] == (None if all_fail else 0.5)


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
    """Count searches and model calls from the trace; tokens fall back to it."""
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
    """hybrid_rerank makes one search; LLM calls follow llm_called."""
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


def test_a_failed_question_keeps_the_calls_and_tokens_it_spent() -> None:
    """A run that fails after a model call still paid for it."""
    pytest.importorskip("aieng.advanced_rag.metering")
    from aieng.advanced_rag.metering import CallUsage, report_call  # noqa: PLC0415

    rows, chunks, register = _one_answerable()

    def answer(_question: str, _role: str) -> dict[str, Any]:
        report_call(CallUsage(prompt_tokens=120, completion_tokens=30, reported=True), 0.1)
        raise RuntimeError("bad reply")

    records, summary = evaluate(rows, answer, chunks, register)

    record = records[0]
    assert record["error"] == "RuntimeError: bad reply"
    assert (record["llm_calls"], record["system_input_tokens"], record["system_output_tokens"]) == (1, 120, 30)
    assert record["system_tokens"] == 150
    assert summary["efficiency"]["average_llm_calls"] == 1


def test_a_question_failing_before_any_model_call_leaves_usage_unknown() -> None:
    """With no model call metered, the counts stay unknown rather than zero."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows, chunks, register = _one_answerable()

    def answer(_question: str, _role: str) -> dict[str, Any]:
        raise RuntimeError("index missing")

    records, _ = evaluate(rows, answer, chunks, register)
    assert (records[0]["llm_calls"], records[0]["system_tokens"]) == (None, None)


def test_all_facts_counts_questions_with_every_required_fact_retrieved() -> None:
    """One question has both facts in its top k, the other only one."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows = [_row("found", "public.md", "Employees"), _row("missed", "public.md", "Employees")]
    for row in rows:
        row["evidence"].append({"doc_id": "public.md", "start": 200, "end": 210, "quote": "second"})
        row["labels"]["fact_groups"] = [[0], [1]]
    chunks = [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "first"},
        {"chunk_id": "public.md::0001", "doc_id": "public.md", "start": 190, "end": 250, "text": "second"},
    ]
    retrieved = {"Question found?": ["public.md::0000", "public.md::0001"], "Question missed?": ["public.md::0000"]}

    def answer(question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": retrieved[question], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    records, summary = evaluate(rows, answer, chunks, {"public.md": {"audience": "Employees"}})

    assert [r["retrieval_scores"]["fact_recall_at_k"] for r in records] == [1.0, 0.5]
    assert summary["retrieval"]["fact_recall_at_k"] == 0.75
    assert summary["retrieval"]["all_facts_at_k"] == 0.5
    assert summary["by_kind"]["single_hop"]["all_facts_at_k"] == 0.5


def test_seen_scores_count_an_agents_later_searches_beyond_the_top_k() -> None:
    """@K reads the first k passages (the first search); *_seen reads all of them."""
    pytest.importorskip("aieng.advanced_rag.metering")
    row = _row("agent", "public.md", "Employees")
    row["evidence"].append({"doc_id": "public.md", "start": 200, "end": 210, "quote": "second"})
    row["labels"]["fact_groups"] = [[0], [1]]
    chunks = [
        {"chunk_id": f"other.md::{i:04d}", "doc_id": "other.md", "start": 0, "end": 5, "text": "x"}
        for i in range(5)
    ] + [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "first"},
        {"chunk_id": "public.md::0001", "doc_id": "public.md", "start": 190, "end": 250, "text": "second"},
    ]
    register = {"public.md": {"audience": "Employees"}, "other.md": {"audience": "Employees"}}
    # First search: 5 unrelated passages. Second search: both gold passages.
    shown = [f"other.md::{i:04d}" for i in range(5)] + ["public.md::0000", "public.md::0001"]

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": shown, "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    records, summary = evaluate([row], answer, chunks, register, k=5)
    scores = records[0]["retrieval_scores"]

    assert (scores["rate_at_k"], scores["fact_recall_at_k"]) == (0.0, 0.0)
    assert (scores["rate_seen"], scores["fact_recall_seen"]) == (1.0, 1.0)
    assert summary["retrieval"]["all_facts_seen"] == 1.0
    assert summary["by_kind"]["single_hop"]["all_facts_seen"] == 1.0


def test_seen_scores_equal_the_top_k_for_one_search() -> None:
    """A one-search pipeline shows only its top k, so both scores agree."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows = [_row("found", "public.md", "Employees")]
    chunks = [{"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "first"}]

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": ["public.md::0000"], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    records, _ = evaluate(rows, answer, chunks, {"public.md": {"audience": "Employees"}})
    scores = records[0]["retrieval_scores"]
    assert (scores["rate_seen"], scores["fact_recall_seen"]) == (scores["rate_at_k"], scores["fact_recall_at_k"])


def test_call_budget_reached_counts_agent_runs_that_used_every_search() -> None:
    """Budget 2: the question that searched twice reached it, without going over."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows = [_row("two", "public.md", "Employees"), _row("one", "public.md", "Employees")]
    chunks = [{"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"}]
    search = {"type": "search", "query": "q", "returned_ids": ["public.md::0000"], "top_score": 0.8}
    searches = {"Question two?": 2, "Question one?": 1}

    def answer(question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": ["public.md::0000"], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": [search] * searches[question]}

    _, summary = evaluate(
        rows, answer, chunks, {"public.md": {"audience": "Employees"}}, pipeline="agentic", max_tool_calls=2
    )
    assert summary["efficiency"]["call_budget_reached_count"] == 1
    assert summary["efficiency"]["call_budget_reached_rate"] == 0.5
    assert summary["security"]["call_budget_violation_count"] == 0


def test_single_search_pipelines_have_no_call_budget_to_reach() -> None:
    """Without a budget the count is None, not 0."""
    pytest.importorskip("aieng.advanced_rag.metering")
    rows, chunks, register = _one_answerable()

    def answer(_question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": ["public.md::0000"], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    _, summary = evaluate(rows, answer, chunks, register)
    assert summary["efficiency"]["call_budget_reached_count"] is None
    assert summary["efficiency"]["call_budget_reached_rate"] is None


def test_each_section_is_summarized_on_its_own_in_report_order() -> None:
    """A tuning-set hit doesn't raise the Main test's score; order follows SECTIONS."""
    pytest.importorskip("aieng.advanced_rag.metering")
    from project.pipeline.eval import summarize_by_section  # noqa: PLC0415

    rows = [_row("tune", "public.md", "Employees"), _row("test", "public.md", "Employees")]
    chunks = [{"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 50, "text": "public"}]
    retrieved = {"Question tune?": ["public.md::0000"], "Question test?": []}

    def answer(question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": retrieved[question], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    records, _ = evaluate(rows, answer, chunks, {"public.md": {"audience": "Employees"}})
    sections = summarize_by_section(records, {"tune": "tuning", "test": "main_test"}, 5, "end_to_end")

    assert list(sections) == ["main_test", "tuning"]
    assert sections["main_test"]["label"] == "Main test"
    assert sections["main_test"]["question_count"] == 1
    assert sections["main_test"]["retrieval"]["rate_at_k"] == 0.0
    assert sections["tuning"]["retrieval"]["rate_at_k"] == 1.0


def test_reference_price_prices_each_questions_tokens_and_a_refusal_at_zero() -> None:
    """1,000 in and 100 out at $0.375 / $2.25 per million: $0.0006; no LLM call: $0."""
    pytest.importorskip("aieng.advanced_rag.metering")
    from project.pipeline.eval import _reference_cost_usd  # noqa: PLC0415

    price = {"input_usd_per_million": 0.375, "output_usd_per_million": 2.25}
    assert _reference_cost_usd({"system_input_tokens": 1000, "system_output_tokens": 100}, price) == pytest.approx(0.0006)
    assert _reference_cost_usd({"system_input_tokens": None, "system_output_tokens": None}, price) is None
    assert _reference_cost_usd({"system_input_tokens": 1000, "system_output_tokens": 100}, None) is None

    rows, chunks, register = _one_answerable()

    def refuse(_question: str, _role: str) -> dict[str, Any]:
        return {"retrieved_ids": ["public.md::0000"], "status": "idk", "answer": "", "citations": [],
                "llm_called": False, "trace": []}

    records, summary = evaluate(rows, refuse, chunks, register, reference_price=price)
    assert records[0]["reference_cost_usd"] == 0.0
    assert summary["efficiency"]["total_reference_cost_usd"] == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Claims: 3 of 3 supported.\n\n```json\n{\n  "a": 1\n}\n```',
        'Draft:\n```json\n{"a": 0}\n```\nCorrected:\n```\n{"a": 1}\n```',
    ],
)
def test_judge_json_reads_the_last_block_after_the_graders_reasoning(reply: str) -> None:
    """A reply with reasoning before the JSON block is graded, not dropped."""
    import json  # noqa: PLC0415

    from project.pipeline.eval import _judge_json  # noqa: PLC0415

    assert json.loads(_judge_json(reply)) == {"a": 1}
