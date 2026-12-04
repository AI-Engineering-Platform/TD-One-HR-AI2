"""Tests for the Stage 1 row selection and the tuning/test split."""

from __future__ import annotations

from project.pipeline.stage1 import select_stage1_rows, split_rows


REGISTER = {
    "cur.md": {"status": "Current", "language": "English"},
    "fr.md": {"status": "Current", "language": "French"},
    "old.md": {"status": "Superseded", "language": "English"},
}


def _row(qid: str, kind: str = "single_hop", gold: str | None = "cur.md", group: str | None = None, tags=()) -> dict:
    evidence = [{"doc_id": gold, "role": "gold"}] if gold else []
    return {
        "query_id": qid,
        "kind": kind,
        "group_id": group or f"g-{qid}",
        "evidence": evidence,
        "labels": {"tags": list(tags)},
    }


def test_selection_keeps_stage1_kinds_with_current_english_gold() -> None:
    """Keep Stage 1 kinds; drop other kinds, and non-indexed gold."""
    rows = [
        _row("a"),
        _row("b", kind="unanswerable", gold=None),
        _row("c", kind="near_miss_null", gold=None),
        _row("d", kind="temporal"),
        _row("e", gold="fr.md"),
        _row("f", gold="old.md"),
    ]
    assert [r["query_id"] for r in select_stage1_rows(rows, REGISTER)] == ["a", "b", "c"]


def test_split_keeps_groups_together_and_balances_types() -> None:
    """Keep pairs in one half, give each half half of each type, ignore input order."""
    rows = [_row(f"ans{i}") for i in range(10)]
    rows += [_row(f"null{i}", kind="unanswerable", gold=None, tags=["null"]) for i in range(4)]
    for i in range(4):
        rows.append(_row(f"allow{i}", group=f"pair{i}", tags=["leak_test", "allowed"]))
        rows.append(_row(f"block{i}", kind="unanswerable", gold=None, group=f"pair{i}", tags=["leak_test", "blocked"]))

    split = split_rows(rows)

    assert sorted(split["tune"] + split["test"]) == sorted(r["query_id"] for r in rows)
    assert not set(split["tune"]) & set(split["test"])
    for i in range(4):
        assert (f"allow{i}" in split["tune"]) == (f"block{i}" in split["tune"])
    for prefix, total in (("ans", 10), ("null", 4), ("allow", 4)):
        assert sum(q.startswith(prefix) for q in split["tune"]) == total // 2
    assert split == split_rows(list(reversed(rows)))  # order of input doesn't matter
