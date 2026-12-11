"""Sections of the all-rows run: every tested row in exactly one, in report order."""

# ruff: noqa: D103  (test names say what each test checks)

import pytest

from project.pipeline.sections import SECTIONS, assign_sections, counts, load_sections


def _gold(query_id: str, tags=()) -> dict:
    return {"query_id": query_id, "labels": {"tags": list(tags)}}


ROWS = [
    _gold("t1"), _gold("t2"), _gold("m1"), _gold("u1"), _gold("o1"),
    _gold("f1", tags=["french", "howto"]), _gold("f2", tags=["cross_lingual"]),
]
SPLIT = {"test": ["t1", "t2"], "tune": ["u1"]}


def test_each_row_gets_its_section_and_french_is_left_out_by_either_tag():
    section_of = assign_sections(ROWS, SPLIT, stage3_rows=["m1"], stage2_rows=["o1"])
    assert section_of == {
        "t1": "main_test", "t2": "main_test", "m1": "multi_document", "u1": "tuning",
        "o1": "old_and_draft",
    }
    assert list(counts(section_of)) == [key for key, _ in SECTIONS]
    assert next(iter(counts(section_of))) == "main_test"


def test_a_row_in_two_sections_is_an_error():
    with pytest.raises(ValueError, match="t1 is in both main_test and multi_document"):
        assign_sections(ROWS, SPLIT, stage3_rows=["m1", "t1"], stage2_rows=["o1"])


def test_a_french_row_listed_in_a_section_is_an_error():
    with pytest.raises(ValueError, match="f1 is French"):
        assign_sections(ROWS, SPLIT, stage3_rows=["m1", "f1"], stage2_rows=["o1"])


def test_a_gold_row_in_no_section_is_an_error():
    with pytest.raises(ValueError, match=r"in no section: \['o1'\]"):
        assign_sections(ROWS, SPLIT, stage3_rows=["m1"], stage2_rows=[])


def test_a_section_row_missing_from_the_gold_set_is_an_error():
    with pytest.raises(ValueError, match="missing from the gold set"):
        assign_sections(ROWS, SPLIT, stage3_rows=["m1", "hr-999"], stage2_rows=["o1"])


def test_the_saved_files_split_the_79_tested_rows_32_11_33_3():
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import load_dataset  # noqa: PLC0415

    section_of = load_sections(load_dataset(GOLD_SET_PATH))
    assert len(section_of) == 79
    assert counts(section_of) == {
        "main_test": 32, "multi_document": 11, "tuning": 33, "old_and_draft": 3,
    }
    assert sorted(q for q, s in section_of.items() if s == "old_and_draft") == ["hr-014", "hr-047", "hr-048"]
    assert not {"hr-036", "hr-037", "hr-038", "hr-039"} & set(section_of)
