"""Tests for the Day 1 evaluation entry point."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from project import config
from project.pipeline import eval as eval_module
from project.pipeline import index, run_eval, stage1
from project.pipeline.agent import agent
from project.pipeline.run_eval import DAY1_QUERY_IDS, select_day1_rows


def test_select_day1_rows_returns_only_the_required_cases() -> None:
    """Select all 15 documented Day 1 IDs and omit unrelated gold rows."""
    rows = [{"query_id": "unrelated"}] + [
        {"query_id": query_id} for query_id in reversed(DAY1_QUERY_IDS)
    ]

    selected = select_day1_rows(rows)

    assert len(selected) == 15
    assert {row["query_id"] for row in selected} == set(DAY1_QUERY_IDS)


@pytest.mark.parametrize(
    "rows",
    [
        [{"query_id": query_id} for query_id in DAY1_QUERY_IDS[:-1]],
        [{"query_id": query_id} for query_id in DAY1_QUERY_IDS]
        + [{"query_id": DAY1_QUERY_IDS[0]}],
    ],
)
def test_select_day1_rows_rejects_missing_or_duplicate_cases(rows: list[dict[str, str]]) -> None:
    """Fail clearly if the fixed Day 1 dataset is incomplete or duplicated."""
    with pytest.raises(ValueError, match="exactly 15 required rows"):
        select_day1_rows(rows)


def test_select_all_rows_excludes_french_and_cross_lingual_cases() -> None:
    """The all set includes every supported-language row and preserves dataset order."""
    from project.pipeline.run_eval import select_all_rows

    rows = [
        {"query_id": "first", "labels": {"tags": []}},
        {"query_id": "french", "labels": {"tags": ["french"]}},
        {"query_id": "middle", "labels": {"tags": ["null"]}},
        {"query_id": "cross-lingual", "labels": {"tags": ["cross_lingual"]}},
        {"query_id": "last", "labels": {"tags": []}},
    ]

    assert [row["query_id"] for row in select_all_rows(rows)] == ["first", "middle", "last"]


def test_select_split_rows_keeps_the_split_order() -> None:
    """Rows come back in the split's order, and only those rows."""
    from project.pipeline.run_eval import select_split_rows  # noqa: PLC0415

    rows = [{"query_id": q} for q in ("hr-1", "hr-2", "hr-3")]
    assert [r["query_id"] for r in select_split_rows(rows, ["hr-3", "hr-1"])] == ["hr-3", "hr-1"]


def test_select_split_rows_rejects_a_missing_row() -> None:
    """A split row that the gold set no longer has stops the run."""
    from project.pipeline.run_eval import select_split_rows  # noqa: PLC0415

    with pytest.raises(ValueError, match="hr-9"):
        select_split_rows([{"query_id": "hr-1"}], ["hr-1", "hr-9"])


def test_split_query_ids_builds_each_saved_row_set() -> None:
    """Stage 1 test half, Stage 3, and Day 3 as Stage 3 then the Stage 1 test half."""
    from project.pipeline.run_eval import split_query_ids  # noqa: PLC0415

    stage1_test, stage3 = ["hr-1", "hr-2"], ["hr-8", "hr-9"]
    assert split_query_ids("stage1-test", stage1_test, stage3) == ["hr-1", "hr-2"]
    assert split_query_ids("stage3", stage1_test, stage3) == ["hr-8", "hr-9"]
    assert split_query_ids("day3", stage1_test, stage3) == ["hr-8", "hr-9", "hr-1", "hr-2"]


def test_split_query_ids_rejects_overlap_and_unknown_sets() -> None:
    """A row in both lists would be scored twice; an unknown name is an error."""
    from project.pipeline.run_eval import split_query_ids  # noqa: PLC0415

    with pytest.raises(ValueError, match="repeats rows"):
        split_query_ids("day3", ["hr-1"], ["hr-1"])
    with pytest.raises(ValueError, match="not a saved row set"):
        split_query_ids("day1", ["hr-1"], [])


@pytest.mark.parametrize("require_complete_answer", [False, True])
def test_agentic_cli_routes_answer_and_records_budget(monkeypatch, tmp_path, require_complete_answer) -> None:
    """The CLI's runtime pipeline selection reaches the agent and shared evaluator."""
    row = {
        "query_id": "q",
        "question": "question",
        "reference": "answer",
        "kind": "single_hop",
        "evidence": [{"doc_id": "public.md", "start": 0, "end": 4}],
        "labels": {"asker": {"access_level": "Employees"}, "fact_groups": [[0]]},
    }
    chunk = {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 4, "text": "gold"}
    called = []

    def fake_agent(question, role, arm):
        called.append((question, role, arm))
        return {
            "retrieved_ids": [chunk["chunk_id"]], "status": "answered", "answer": "answer",
            "citations": [chunk["chunk_id"]], "llm_called": False, "tool_calls": 1,
            "retrieval_calls": 1,
        }

    saved = {}
    monkeypatch.setattr(config, "PIPELINE", "baseline")
    monkeypatch.setattr(config, "USE_REAL_LLM", False)
    monkeypatch.setattr(sys, "argv", ["run_eval", "--pipeline", "agentic", "--no-judge"])
    monkeypatch.setattr(stage1, "load_split", lambda: {"test": ["q"]})
    monkeypatch.setattr(eval_module, "load_dataset", lambda path: [row])
    monkeypatch.setattr(eval_module, "sha256_file", lambda path: "dataset-hash")
    monkeypatch.setattr(eval_module, "sha256_directory", lambda root, names: "corpus-hash")
    monkeypatch.setattr(index, "get_index", lambda: SimpleNamespace(chunks=[chunk]))
    monkeypatch.setattr(index, "load_register", lambda: {"public.md": {"audience": "Employees"}})
    monkeypatch.setattr(agent, "agent_answer", fake_agent)
    monkeypatch.setattr(agent, "AGENT_REQUIRE_COMPLETE_ANSWER", require_complete_answer)

    def save(records, summary, runs_dir, *, setup):
        saved.update(records=records, summary=summary, setup=setup)
        return tmp_path

    monkeypatch.setattr(eval_module, "save_run", save)
    run_eval.main()

    assert called == [("question", "Employee", config.AGENT_ARM)]
    assert saved["setup"]["pipeline"] == "agentic"
    assert saved["setup"]["max_tool_calls"] == config.AGENT_MAX_SEARCHES
    assert saved["setup"]["agent_arm"] == config.AGENT_ARM
    assert saved["setup"]["agent_require_complete_answer"] is require_complete_answer
    assert saved["summary"]["agent_require_complete_answer"] is require_complete_answer
    assert saved["summary"]["failed_count"] == 0
    assert saved["summary"]["security"]["pass"] is True


def test_agentic_cli_rejects_unsupported_no_threshold(monkeypatch) -> None:
    """Fail before running an unsupported agent threshold comparison."""
    monkeypatch.setattr(config, "PIPELINE", "baseline")
    monkeypatch.setattr(config, "USE_REAL_LLM", False)
    monkeypatch.setattr(sys, "argv", ["run_eval", "--pipeline", "agentic", "--no-judge", "--no-threshold"])
    with pytest.raises(SystemExit) as exc:
        run_eval.main()
    assert exc.value.code == 2
