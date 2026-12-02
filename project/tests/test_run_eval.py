"""Tests for the Day 1 evaluation entry point."""

from __future__ import annotations

import pytest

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
