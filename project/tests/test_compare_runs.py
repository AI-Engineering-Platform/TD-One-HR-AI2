"""compare_runs: how each row's outcome is named, on made-up rows (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

import json

import pytest

from project.pipeline import compare_runs
from project.pipeline.compare_runs import _cell, fact_recall, hit, outcome, tally, type_of_row


def _row(expected, actual, top_score=0.9, correctness=None):
    judge = json.dumps({"answer_correctness": correctness}) if correctness is not None else ""
    return {"expected_status": expected, "actual_status": actual, "top_score": str(top_score), "judge": judge}


@pytest.mark.parametrize(
    ("row", "named"),
    [
        (_row("ANSWER", "ANSWER", correctness=1.0), "correct"),
        (_row("ANSWER", "ANSWER", correctness=0.5), "partial"),
        (_row("ANSWER", "ANSWER", correctness=0.0), "wrong"),
        (_row("ANSWER", "ANSWER"), "not graded"),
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


def _scored(correctness=None, fact_recall=None):
    scores = {"rate_at_k": 1.0, "fact_recall_at_k": fact_recall}
    return _row("ANSWER", "ANSWER", correctness=correctness) | {
        "retrieval_scores": json.dumps(scores), "context_leaks": "[]", "answer_leaks": "[]"
    }


def test_answers_without_a_grade_are_counted_apart_from_wrong_ones() -> None:
    t = tally([_scored(1.0), _scored(0.0), _scored(None), _scored(None)], cutoff=0.5)
    assert _cell(t, "correct") == "1/4 (2 not graded)"


def test_fact_recall_cells_give_the_mean_and_the_rows_with_every_fact() -> None:
    rows = [_scored(1.0, fact_recall=1.0), _scored(1.0, fact_recall=0.5), _scored(1.0, fact_recall=None)]
    t = tally(rows, cutoff=0.5)
    assert (_cell(t, "fact_recall"), _cell(t, "all_facts")) == ("75%", "1/2")
    assert _cell(tally([_scored(1.0)], cutoff=0.5), "fact_recall") == "–"


def test_the_passages_shown_are_scored_with_the_seen_scores_when_saved() -> None:
    row = _row("ANSWER", "ANSWER") | {"retrieval_calls": "3", "retrieval_scores": json.dumps(
        {"rate_at_k": 0.0, "fact_recall_at_k": 0.5, "rate_seen": 1.0, "fact_recall_seen": 1.0})}
    assert (hit(row), fact_recall(row)) == (True, 1.0)


def test_an_older_run_falls_back_to_the_top_k_only_for_one_search() -> None:
    """Old runs: @K was every passage shown for one search, not for an agent."""
    scores = json.dumps({"rate_at_k": 1.0, "fact_recall_at_k": 0.5})
    one = _row("ANSWER", "ANSWER") | {"retrieval_calls": "1", "retrieval_scores": scores}
    agent = _row("ANSWER", "ANSWER") | {"retrieval_calls": "3", "retrieval_scores": scores}
    assert (hit(one), fact_recall(one)) == (True, 0.5)
    assert (hit(agent), fact_recall(agent)) == (None, None)


def _run(name, rows, sections):
    eff = {"latency_p50_seconds": 1.0, "latency_p95_seconds": 2.0}
    by_section = {key: {"efficiency": eff} for key in set(sections.values())}
    return {
        "name": name,
        "rows": rows,
        "summary": {"efficiency": eff, "by_section": by_section},
        "setup": {"pipeline": name, "threshold": 0.5, "judge_model": "j", "sections": sections},
    }


def test_runs_with_sections_are_reported_per_section_main_test_first():
    from project.pipeline.compare_runs import compare  # noqa: PLC0415

    rows = [_scored(1.0) | {"query_id": "u"}, _scored(0.0) | {"query_id": "t"}]
    sections = {"u": "tuning", "t": "main_test"}
    text = compare(_run("a", rows, sections), _run("b", rows, sections), {"u": "answerable", "t": "answerable"})

    main, tuning = text.index("### Main test (1 questions)"), text.index("### Tuning set (1 questions)")
    assert main < tuning
    # The Main test block counts only its own row: 0/1, not the tuning row's 1/1.
    assert "| Answered correctly | 0/1 | 0/1 |" in text[main:tuning]
    assert "| Answered correctly | 1/1 | 1/1 |" in text[tuning:]
    assert "| Answered correctly | 1/2 |" not in text


def test_runs_with_different_sections_are_refused():
    from project.pipeline.compare_runs import compare  # noqa: PLC0415

    rows = [_scored(1.0) | {"query_id": "u"}]
    with pytest.raises(ValueError, match="different sections"):
        compare(_run("a", rows, {"u": "tuning"}), _run("b", rows, {"u": "main_test"}), {"u": "answerable"})


PRICE = {"label": "Host X", "input_usd_per_million": 1.0, "output_usd_per_million": 2.0, "checked": "2026-12-08"}


def test_reference_cost_is_shown_next_to_the_actual_cost_and_its_price_named():
    from project.pipeline.compare_runs import compare  # noqa: PLC0415

    rows = [_scored(1.0) | {"query_id": "t", "system_cost_usd": "0.0", "reference_cost_usd": "0.0012"}]
    a, b = _run("a", rows, {"t": "main_test"}), _run("b", rows, {"t": "main_test"})
    a["setup"]["reference_price"] = b["setup"]["reference_price"] = PRICE
    text = compare(a, b, {"t": "answerable"})
    assert "| LLM cost per question (actual) | $0.0000 | $0.0000 |" in text
    assert "| LLM cost per question at the reference price | $0.0012 | $0.0012 |" in text
    assert "Reference price (not what we pay): Host X, $1.0 input / $2.0 output per million tokens" in text


def test_a_run_saved_before_the_reference_price_compares_with_one_after():
    from project.pipeline.compare_runs import compare  # noqa: PLC0415

    old = [_scored(1.0) | {"query_id": "t"}]
    new = [old[0] | {"reference_cost_usd": "0.0012"}]
    a, b = _run("a", old, {"t": "main_test"}), _run("b", new, {"t": "main_test"})
    b["setup"]["reference_price"] = PRICE
    assert "| LLM cost per question at the reference price | – | $0.0012 |" in compare(a, b, {"t": "answerable"})
    a["setup"]["reference_price"] = PRICE | {"input_usd_per_million": 5.0}
    with pytest.raises(ValueError, match="different reference prices"):
        compare(a, b, {"t": "answerable"})


def test_support_scores_sum_the_graders_counts_and_count_bad_citations_as_unsupported():
    rows = [
        {"judge": json.dumps({"grounded_claims": {"supported": 2, "total": 2},
                              "citation_pairs": {"supported": 1, "total": 2}}), "invalid_citations": "1"},
        {"judge": json.dumps({"grounded_claims": {"supported": 1, "total": 2},
                              "citation_pairs": {"supported": 2, "total": 2}}), "invalid_citations": "0"},
        {"judge": "", "invalid_citations": "3"},  # not graded: left out
    ]
    assert compare_runs.support(rows, "grounded_claims") == (3, 4)
    assert compare_runs.support(rows, "citation_pairs") == (3, 5)
    assert compare_runs.support([{"judge": ""}], "citation_pairs") is None
    assert compare_runs._cell({"cited": (3, 5)}, "cited") == "60% (3/5)"
    assert compare_runs._cell({"cited": None}, "cited") == "–"
