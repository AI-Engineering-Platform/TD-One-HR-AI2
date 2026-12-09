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
    """The all-rows run holds every gold row once, the 32 Main test rows first."""
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import load_dataset  # noqa: PLC0415
    from project.pipeline.run_eval import select_rows  # noqa: PLC0415
    from project.pipeline.stage1 import load_split  # noqa: PLC0415

    dataset = load_dataset(GOLD_SET_PATH)
    rows = select_rows(dataset, "all")
    ids = [row["query_id"] for row in rows]
    assert sorted(ids) == sorted(row["query_id"] for row in dataset)
    assert len(set(ids)) == 83
    assert set(ids[:32]) == set(load_split()["test"])
