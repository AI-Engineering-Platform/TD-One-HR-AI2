"""compare_runs: how each row's outcome is named, on made-up rows (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

import json

import pytest

from project.pipeline.compare_runs import outcome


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


def test_a_run_without_threshold_names_every_refusal_the_llms() -> None:
    assert outcome(_row("ANSWER", "ABSTAIN", top_score=0.5), cutoff=None) == "refused (LLM)"
    assert outcome(_row("ABSTAIN", "ABSTAIN", top_score=0.5), cutoff=None) == "declined (LLM)"
