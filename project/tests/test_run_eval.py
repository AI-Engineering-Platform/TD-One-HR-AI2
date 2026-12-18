"""Tests for the Day 1 evaluation entry point."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from project import config
from project.pipeline import eval as eval_module
from project.pipeline import index, run_eval, stage1
from project.pipeline.agent import agent, agent_tools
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


def test_all_rows_come_ordered_by_section_main_test_first() -> None:
    """The all-rows run holds every row but the French ones once, the 32 Main test rows first."""
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import load_dataset  # noqa: PLC0415
    from project.pipeline.run_eval import select_rows  # noqa: PLC0415
    from project.pipeline.stage1 import load_split  # noqa: PLC0415

    dataset = load_dataset(GOLD_SET_PATH)
    rows = select_rows(dataset, "all")
    ids = [row["query_id"] for row in rows]
    french = {"hr-036", "hr-037", "hr-038", "hr-039"}
    assert sorted(ids) == sorted({row["query_id"] for row in dataset} - french)
    assert len(ids) == 79
    assert set(ids[:32]) == set(load_split()["test"])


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
    monkeypatch.setattr(agent, "AGENT_STRICT_ANSWER", not require_complete_answer)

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
    assert saved["setup"]["agent_strict_answer"] is (not require_complete_answer)
    assert saved["summary"]["agent_strict_answer"] is (not require_complete_answer)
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


@pytest.mark.parametrize("arm", ["dense-around", "dense-around-old"])
def test_only_the_old_versions_arm_gives_the_eval_old_chunks(monkeypatch, tmp_path, arm) -> None:
    """The eval maps an old-version passage only when the arm can show one, and the run says so."""
    row = {
        "query_id": "q", "question": "question", "reference": "answer", "kind": "temporal",
        "evidence": [{"doc_id": "old.md", "start": 0, "end": 4}],
        "labels": {"asker": {"access_level": "Employees"}, "fact_groups": [[0]]},
    }
    current = {"chunk_id": "public.md::0000", "doc_id": "public.md", "start": 0, "end": 4, "text": "now"}
    old = {"chunk_id": "old.md::0000", "doc_id": "old.md", "start": 0, "end": 4, "text": "then",
           "audience": "Employee", "status": "Old version"}

    def fake_agent(question, role, arm):
        return {
            "retrieved_ids": [old["chunk_id"]], "status": "answered", "answer": "answer",
            "citations": [old["chunk_id"]], "llm_called": False, "tool_calls": 1, "retrieval_calls": 1,
        }

    saved = {}
    monkeypatch.setattr(config, "PIPELINE", "baseline")
    monkeypatch.setattr(config, "USE_REAL_LLM", False)
    monkeypatch.setattr(config, "AGENT_ARM", arm)
    monkeypatch.setattr(sys, "argv", ["run_eval", "--pipeline", "agentic", "--no-judge"])
    monkeypatch.setattr(stage1, "load_split", lambda: {"test": ["q"]})
    monkeypatch.setattr(eval_module, "load_dataset", lambda path: [row])
    monkeypatch.setattr(eval_module, "sha256_file", lambda path: "dataset-hash")
    monkeypatch.setattr(eval_module, "sha256_directory", lambda root, names: ",".join(names))
    monkeypatch.setattr(index, "get_index", lambda: SimpleNamespace(chunks=[current]))
    monkeypatch.setattr(agent_tools, "get_old_index", lambda: SimpleNamespace(chunks=[old]))
    monkeypatch.setattr(index, "load_register", lambda: {
        "public.md": {"audience": "Employees"}, "old.md": {"audience": "Employees"},
    })
    monkeypatch.setattr(agent, "agent_answer", fake_agent)
    monkeypatch.setattr(eval_module, "save_run", lambda records, summary, runs_dir, *, setup: (
        saved.update(records=records, setup=setup), tmp_path)[1])
    run_eval.main()

    record, setup = saved["records"][0], saved["setup"]
    assert setup["indexed_doc_ids"] == ["public.md"]  # the main index is unchanged
    if arm == "dense-around-old":
        assert setup["old_version_doc_ids"] == ["old.md"]
        assert "old.md" in setup["corpus_sha256"]
        assert record["gold_chunk_ids"] == ["old.md::0000"] and record["unknown_evidence_ids"] == []
    else:
        assert "old_version_doc_ids" not in setup
        assert setup["corpus_sha256"] == "public.md,policy_register.csv"
        assert record["unknown_evidence_ids"] == ["old.md::0000"]
