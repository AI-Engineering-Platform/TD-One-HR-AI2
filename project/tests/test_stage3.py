"""Tests for the Stage 3 row selection."""

from __future__ import annotations

from project.pipeline.stage3 import partition_stage3_rows


REGISTER = {
    "cur.md": {"status": "Current", "language": "English"},
    "cur2.md": {"status": "Current", "language": "English"},
    "old.md": {"status": "Superseded", "language": "English"},
    "draft.md": {"status": "Draft", "language": "English"},
}


def _row(qid: str, kind: str = "comparison", gold=("cur.md", "cur2.md"), extra=()) -> dict:
    evidence = [{"doc_id": d, "role": "gold"} for d in gold]
    evidence += [{"doc_id": d, "role": "equivalent"} for d in extra]
    return {"query_id": qid, "kind": kind, "evidence": evidence}


def test_keeps_stage3_kinds_with_current_gold_and_ignores_other_kinds() -> None:
    """Keep the four Stage 3 kinds when all gold is indexed; Stage 1 kinds are not Stage 3."""
    rows = [
        _row("a"),
        _row("b", kind="temporal", gold=("cur.md",)),
        _row("c", kind="causal_chain"),
        _row("d", kind="bridge"),
        _row("e", kind="single_hop", gold=("cur.md",)),
        _row("f", kind="unanswerable", gold=()),
    ]
    kept, moved = partition_stage3_rows(rows, REGISTER)
    assert [r["query_id"] for r in kept] == ["a", "b", "c", "d"]
    assert moved == []


def test_moves_rows_with_superseded_or_draft_gold_and_names_the_documents() -> None:
    """A gold document outside the corpus moves the row; non-gold evidence doesn't."""
    rows = [
        _row("old", kind="temporal", gold=("old.md", "cur.md")),
        _row("draft", kind="temporal", gold=("draft.md", "draft.md", "cur.md")),
        _row("equiv", extra=("old.md",)),
    ]
    kept, moved = partition_stage3_rows(rows, REGISTER)
    assert [r["query_id"] for r in kept] == ["equiv"]
    assert moved == [
        {"query_id": "old", "kind": "temporal", "outside": {"old.md": "Superseded"}},
        {"query_id": "draft", "kind": "temporal", "outside": {"draft.md": "Draft"}},
    ]
