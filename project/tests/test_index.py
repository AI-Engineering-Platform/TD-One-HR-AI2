"""The corpus check: gold quotes must still sit at their offsets (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

from types import SimpleNamespace

import pytest

from project.pipeline.index import check_gold_offsets


DOCS = [SimpleNamespace(doc_id="a.md", text="Carry over up to 5 days.")]


def _row(quote: str, doc_id: str = "a.md") -> dict:
    return {"query_id": "hr-001", "evidence": [{"doc_id": doc_id, "start": 0, "end": len(quote), "quote": quote}]}


def test_matching_quote_passes() -> None:
    check_gold_offsets(DOCS, [_row("Carry over")])


def test_moved_quote_stops_loading() -> None:
    with pytest.raises(ValueError, match="hr-001 a.md"):
        check_gold_offsets(DOCS, [_row("Carry ower")])


def test_evidence_in_a_document_not_loaded_is_skipped() -> None:
    check_gold_offsets(DOCS, [_row("anything", doc_id="other.md")])
