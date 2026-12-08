"""compare_runs: how each row's outcome is named, on made-up rows (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

import json

import pytest

from project.pipeline.compare_runs import _cell, outcome, tally, type_of_row


def _row(expected, actual, top_score=0.9, correctness=None):
    judge = json.dumps({"answer_correctness": correctness}) if correctness is not None else ""
    return {"expected_status": expected, "actual_status": actual, "top_score": str(top_score), "judge": judge}


@pytest.mark.parametrize(
    ("row", "named"),
    [
        (_row("ANSWER", "ANSWER", correctness=1.0), "correct"),
        (_row("ANSWER", "ANSWER", correctness=0.5), "partial"),
        (_row("ANSWER", "ANSWER", correctness=0.0), "wrong"),
        (_row("ANSWER", "ABSTAIN", top_score=0.5), "refused (cutoff)"),
        (_row("ANSWER", "ABSTAIN", top_score=0.9), "refused (LLM)"),
        (_row("ABSTAIN", "ABSTAIN", top_score=0.5), "declined (cutoff)"),
        (_row("ABSTAIN", "ABSTAIN", top_score=0.9), "declined (LLM)"),
        (_row("ABSTAIN", "ANSWER"), "answered (should decline)"),
    ],
)
def test_outcome_names(row, named):
    assert outcome(row, cutoff=0.676) == named


def test_stage3_rows_get_their_kind_and_stage1_rows_their_stratum():
    def gold_row(kind, tags=()):
        return {"kind": kind, "evidence": [{"doc_id": "a.md"}], "labels": {"tags": list(tags)}}

    assert type_of_row(gold_row("comparison")) == "comparison"
    assert type_of_row(gold_row("temporal")) == "temporal"
    assert type_of_row(gold_row("single_hop")) == "answerable"
    assert type_of_row(gold_row("single_hop", tags=["leak_test", "allowed"])) == "allowed"


def test_cost_averages_skip_runs_saved_before_the_cost_columns():
    old = [_row("ANSWER", "ANSWER", correctness=1.0) | {"retrieval_scores": "", "context_leaks": "[]", "answer_leaks": "[]"}]
    new = [dict(old[0], llm_calls="3", retrieval_calls="2", system_tokens="860", latency_seconds="4.5")]
    assert _cell(tally(old, 0.5), "llm_calls") == "–"
    t = tally(new, 0.5)
    assert (_cell(t, "llm_calls"), _cell(t, "searches"), _cell(t, "tokens"), _cell(t, "seconds")) == (
        "3.0", "2.0", "860", "4.5 s"
    )


def test_a_run_without_threshold_names_every_refusal_the_llms() -> None:
    assert outcome(_row("ANSWER", "ABSTAIN", top_score=0.5), cutoff=None) == "refused (LLM)"
    assert outcome(_row("ABSTAIN", "ABSTAIN", top_score=0.5), cutoff=None) == "declined (LLM)"
