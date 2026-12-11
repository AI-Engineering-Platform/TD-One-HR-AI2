"""Select the Stage 3 rows: the multi-hop, comparison and temporal questions for Day 3.

Day 3 scores agentic retrieval on these rows against the best version so far (see
project/docs/day3.md). A row is kept when every gold document is in the Stage 1
corpus (English ``Current``), since Day 3 adds no documents. Rows that need a
superseded or draft document move to Stage 2, which adds those documents together
with a document-status filter.

There is no tuning/test split: nothing is picked on these rows. The agent uses the
cutoffs already picked on the Stage 1 tuning half. The list is saved once, never redone.

Run once:  python -m project.pipeline.stage3
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from project.pipeline.stage1 import in_stage1_corpus


STAGE3_KINDS = frozenset({"temporal", "comparison", "causal_chain", "bridge"})

ROWS_PATH = Path(__file__).resolve().parents[1] / "eval" / "stage3_rows.json"


def _gold_docs(row: Mapping[str, Any]) -> list[str]:
    return list(dict.fromkeys(e["doc_id"] for e in row["evidence"] if e.get("role") == "gold"))


def partition_stage3_rows(
    rows: Sequence[Mapping[str, Any]], register: Mapping[str, Mapping[str, str]]
) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Split the Stage 3 kinds into rows scored on Day 3 and rows moved to Stage 2.

    Returns the kept rows, and for each moved row its query ID with the gold
    documents outside the Stage 1 corpus and their register status.
    """
    kept, moved = [], []
    for row in rows:
        if row["kind"] not in STAGE3_KINDS:
            continue
        outside = [doc for doc in _gold_docs(row) if not in_stage1_corpus(doc, register)]
        if not outside:
            kept.append(row)
        else:
            moved.append(
                {
                    "query_id": row["query_id"],
                    "kind": row["kind"],
                    "outside": {doc: (register.get(doc) or {}).get("status", "not in register") for doc in outside},
                }
            )
    return kept, moved


def load_stage3_ids(path: Path = ROWS_PATH) -> list[str]:
    """Read the saved Stage 3 query IDs."""
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def load_stage2_ids(path: Path = ROWS_PATH) -> list[str]:
    """Read the query IDs moved to Stage 2 (they need a superseded or draft doc)."""
    return [row["query_id"] for row in json.loads(path.read_text(encoding="utf-8"))["moved_to_stage2"]["rows"]]


def main() -> None:
    """Select the Stage 3 rows and save the list (never overwritten)."""
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import load_dataset, sha256_file  # noqa: PLC0415
    from project.pipeline.index import load_register  # noqa: PLC0415

    if ROWS_PATH.exists():
        raise FileExistsError(f"{ROWS_PATH} exists; the Stage 3 rows are fixed once saved")
    kept, moved = partition_stage3_rows(load_dataset(GOLD_SET_PATH), load_register())
    counts = {kind: sum(r["kind"] == kind for r in kept) for kind in sorted(STAGE3_KINDS)}
    record = {
        "dataset_sha256": sha256_file(GOLD_SET_PATH),
        "rule": "kind in temporal/comparison/causal_chain/bridge; gold evidence English Current",
        "counts": counts,
        "rows": sorted(r["query_id"] for r in kept),
        "moved_to_stage2": {
            "reason": "a gold document is superseded or draft; Stage 2 adds those with a document-status filter",
            "rows": moved,
        },
    }
    ROWS_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(kept)} rows kept, {len(moved)} moved to Stage 2 -> {ROWS_PATH}")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
