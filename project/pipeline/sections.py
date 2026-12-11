"""Split the gold rows we test on (79 of 83) into the sections the final comparison reports separately.

The baseline and the agent both answer these rows (``run_eval --rows all``), and each
section is scored on its own so no number mixes rows that mean different things
(see project/docs/2week_plan.md, "How the versions are compared"):

- Main test (32): the Stage 1 test half. The headline: neither version was tuned on it.
- Multi-document (11): the Stage 3 rows, where the agent should do better.
- Tuning set (33): the Stage 1 tuning half. The cutoffs were picked on it, so its
  scores look better than they are. Shown for completeness, never in the headline.
- Old and draft policies (3): rows that need a superseded or draft document (Stage 2).

The 4 French rows (tagged ``french`` or ``cross_lingual``) are not tested: there are no
French documents.

The sections come from the saved split files, so they can't drift from the row sets
the earlier runs used. Every gold row except the French ones must land in exactly one
section.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


# Report order: Main test first, the tuning set after the sections that test something.
SECTIONS = (
    ("main_test", "Main test"),
    ("multi_document", "Multi-document"),
    ("tuning", "Tuning set"),
    ("old_and_draft", "Old and draft policies"),
)
# Rows with either tag are left out of every section.
FRENCH_TAGS = frozenset({"french", "cross_lingual"})


def assign_sections(
    rows: Sequence[Mapping[str, Any]],
    split: Mapping[str, Sequence[str]],
    stage3_rows: Sequence[str],
    stage2_rows: Sequence[str],
) -> dict[str, str]:
    """Map each tested row's query ID to its section, in report order.

    French rows are left out. Fails if a row lands in two sections, if a French row is
    listed in a section, if a listed row isn't in the gold set, or if any other gold
    row is in no section.
    """
    gold_ids = [row["query_id"] for row in rows]
    french = {row["query_id"] for row in rows if FRENCH_TAGS & set(row["labels"].get("tags") or [])}
    members = {
        "main_test": list(split["test"]),
        "multi_document": list(stage3_rows),
        "tuning": list(split["tune"]),
        "old_and_draft": list(stage2_rows),
    }
    section_of: dict[str, str] = {}
    for key, _ in SECTIONS:
        for query_id in members[key]:
            if query_id in section_of:
                raise ValueError(f"{query_id} is in both {section_of[query_id]} and {key}")
            if query_id in french:
                raise ValueError(f"{query_id} is French, which isn't tested, but is in {key}")
            section_of[query_id] = key
    unknown = sorted(set(section_of) - set(gold_ids))
    if unknown:
        raise ValueError(f"section rows missing from the gold set: {unknown}")
    unplaced = sorted(set(gold_ids) - set(section_of) - french)
    if unplaced:
        raise ValueError(f"gold rows in no section: {unplaced}")
    return section_of


def load_sections(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Assign the sections from the saved Stage 1 split and Stage 3 row files."""
    from project.pipeline.stage1 import load_split  # noqa: PLC0415
    from project.pipeline.stage3 import load_stage2_ids, load_stage3_ids  # noqa: PLC0415

    return assign_sections(rows, load_split(), load_stage3_ids(), load_stage2_ids())


def counts(section_of: Mapping[str, str]) -> dict[str, int]:
    """Count the rows of each section, in report order."""
    values = list(section_of.values())
    return {key: values.count(key) for key, _ in SECTIONS}
