"""The corpus check: gold quotes must still sit at their offsets (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

from types import SimpleNamespace

import pytest

from project.pipeline.index import check_gold_offsets, in_old_corpus, load_register, status_label
from project.pipeline.stage1 import in_stage1_corpus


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


def test_the_old_versions_index_holds_the_8_superseded_and_2_draft_documents() -> None:
    register = load_register()
    old = sorted(doc for doc in register if in_old_corpus(doc, register))
    assert len(old) == 10
    assert sum(register[doc]["status"] == "Draft" for doc in old) == 2
    assert not any(in_stage1_corpus(doc, register) for doc in old)  # never in the main index


def test_status_labels_come_from_the_register() -> None:
    register = load_register()
    old = status_label(register["HR-ARC-006_parental-and-family-leave-policy-v5-0.md"])
    assert old.startswith("Old version 5.0 (effective 2024-11-01), no longer in force")
    assert "HR-POL-008 Parental and Family Leave Policy, version 5.1 (effective 2025-11-01)" in old
    draft = status_label(register["HR-DRAFT-001_proposed-compressed-four-day-work-week-pilot.md"])
    assert draft == "Draft version 0.3: a proposal, not approved and not in force."
