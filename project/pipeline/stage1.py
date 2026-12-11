"""Select the Stage 1 test set and split it into a tuning half and a test half.

Stage 1 indexes the 247 English ``Current`` documents and tests the single-hop,
access and null rows of the gold set (see project/docs/3day_dataset.md#full-scope).
The threshold is picked on the tuning half; every reported score comes from the
test half. The split is saved once, before any score is looked at, and never redone.

Run once:  python -m project.pipeline.stage1
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


STAGE1_KINDS = frozenset({"single_hop", "unanswerable", "near_miss_null"})


SPLIT_SEED = "stage1-2026-12"
SPLIT_PATH = Path(__file__).resolve().parents[1] / "eval" / "stage1_split.json"


def in_stage1_corpus(doc_id: str, register: Mapping[str, Mapping[str, str]]) -> bool:
    """Return whether Stage 1 indexes ``doc_id``: English and ``Current``."""
    entry = register.get(doc_id)
    return entry is not None and entry["status"] == "Current" and entry["language"] == "English"


def select_stage1_rows(
    rows: Sequence[Mapping[str, Any]], register: Mapping[str, Mapping[str, str]]
) -> list[Mapping[str, Any]]:
    """Keep single-hop, access and null rows whose gold evidence is all indexed."""
    selected = []
    for row in rows:
        if row["kind"] not in STAGE1_KINDS:
            continue
        gold_docs = [e["doc_id"] for e in row["evidence"] if e.get("role") == "gold"]
        if all(in_stage1_corpus(doc, register) for doc in gold_docs):
            selected.append(row)
    return selected


def stratum(row: Mapping[str, Any]) -> str:
    """Return the question type the split balances across halves."""
    tags = row["labels"].get("tags") or []
    if "blocked" in tags:
        return "blocked"
    if "allowed" in tags:
        return "allowed"
    if not row["evidence"]:
        return "null"
    return "answerable"


def split_rows(rows: Sequence[Mapping[str, Any]], seed: str = SPLIT_SEED) -> dict[str, list[str]]:
    """Split rows into ``tune`` and ``test`` halves.

    Rows sharing a ``group_id`` (an allowed/blocked pair, or one question asked by
    two personas) stay in the same half, so the threshold is never picked on the
    twin of a test question. Groups are ordered by a seeded hash and dealt
    alternately within each stratum, so both halves get a similar mix.
    """
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for group_id, members in groups.items():
        kinds = sorted({stratum(r) for r in members})
        by_stratum["+".join(kinds)].append(group_id)

    halves: dict[str, list[str]] = {"tune": [], "test": []}
    for key in sorted(by_stratum):
        ordered = sorted(by_stratum[key], key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
        # An odd stratum's spare group goes to the smaller half, keeping totals even.
        first = "tune" if len(halves["tune"]) <= len(halves["test"]) else "test"
        second = "test" if first == "tune" else "tune"
        for i, group_id in enumerate(ordered):
            halves[first if i % 2 == 0 else second].extend(r["query_id"] for r in groups[group_id])
    return {half: sorted(ids) for half, ids in halves.items()}


def load_split(path: Path = SPLIT_PATH) -> dict[str, list[str]]:
    """Read the saved split (``tune`` and ``test`` query IDs)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"tune": data["tune"], "test": data["test"]}


def main() -> None:
    """Select the Stage 1 rows, split them and save the split (never overwritten)."""
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import load_dataset, sha256_file  # noqa: PLC0415
    from project.pipeline.index import load_register  # noqa: PLC0415

    if SPLIT_PATH.exists():
        raise FileExistsError(f"{SPLIT_PATH} exists; the split is fixed once saved")
    rows = select_stage1_rows(load_dataset(GOLD_SET_PATH), load_register())
    split = split_rows(rows)
    strata = {r["query_id"]: stratum(r) for r in rows}
    counts = {
        half: {s: sum(strata[q] == s for q in ids) for s in sorted(set(strata.values()))} for half, ids in split.items()
    }
    record = {
        "seed": SPLIT_SEED,
        "dataset_sha256": sha256_file(GOLD_SET_PATH),
        "rule": "kind in single_hop/unanswerable/near_miss_null; gold evidence English Current",
        "counts": counts,
        **split,
    }
    SPLIT_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows: tune {len(split['tune'])}, test {len(split['test'])} -> {SPLIT_PATH}")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
