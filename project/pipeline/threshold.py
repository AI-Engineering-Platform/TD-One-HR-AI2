"""Pick the "I don't know" threshold on the Stage 1 tuning half, and save the evidence.

The rule: among the tuning rows that should be answered and whose gold evidence is in
the top k, take the lowest top-1 score and subtract THRESHOLD_MARGIN. "Gold evidence
in the top k" means a retrieved chunk overlaps a gold quote's offsets, not just a chunk
from the right document: a chunk of the right document can still miss the answer.
Rows whose evidence isn't retrieved are left out: the LLM can't answer them correctly
whatever the threshold, so protecting them would only let more "I don't know" rows
through.

It calls retrieve(), not answer(), so picking the threshold never calls the LLM and
doesn't depend on the current THRESHOLD. Only the tuning half is read; the test half
stays unseen until the scored run.

The same rule picks the reranker's cutoff for PIPELINE = "hybrid_rerank"
(RERANK_THRESHOLD, with RERANK_MARGIN), on the reranker's own scale, into its own file.

Run:  python -m project.pipeline.threshold                            # THRESHOLD
      python -m project.pipeline.threshold --pipeline hybrid_rerank   # RERANK_THRESHOLD
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


THRESHOLD_PATH = Path(__file__).resolve().parents[1] / "eval" / "stage1_threshold.json"
RERANK_THRESHOLD_PATH = THRESHOLD_PATH.with_name("stage1_rerank_threshold.json")


def pick_threshold(scores: Sequence[Mapping[str, Any]], margin: float) -> dict[str, Any]:
    """Return the threshold and what it does on these rows.

    Each score has query_id, top_score, expected ("ANSWER" or "ABSTAIN") and
    gold_chunk_in_top_k (True, False, or None for rows with no visible gold evidence).
    """
    base = [s for s in scores if s["expected"] == "ANSWER" and s["gold_chunk_in_top_k"]]
    if not base:
        raise ValueError("no answerable row with its gold evidence in the top k")
    lowest = min(base, key=lambda s: s["top_score"])
    threshold = round(lowest["top_score"] - margin, 3)
    below = [s for s in scores if s["top_score"] < threshold]
    return {
        "threshold": threshold,
        "margin": margin,
        "set_by": lowest["query_id"],
        "set_by_score": round(lowest["top_score"], 4),
        "abstain_rows": sum(s["expected"] == "ABSTAIN" for s in scores),
        "abstain_caught": sorted(s["query_id"] for s in below if s["expected"] == "ABSTAIN"),
        "answerable_rows": sum(s["expected"] == "ANSWER" for s in scores),
        "answerable_refused": sorted(s["query_id"] for s in below if s["expected"] == "ANSWER"),
    }


def tuning_scores() -> list[dict[str, Any]]:
    """Search each tuning row as its asker's role and record the top-1 score."""
    from project.config import GOLD_SET_PATH  # noqa: PLC0415
    from project.pipeline.eval import _case, _gold_chunks, load_dataset  # noqa: PLC0415
    from project.pipeline.index import load_register  # noqa: PLC0415
    from project.pipeline.search import retrieve  # noqa: PLC0415
    from project.pipeline.stage1 import load_split, stratum  # noqa: PLC0415

    register = load_register()
    rows = {r["query_id"]: r for r in load_dataset(GOLD_SET_PATH)}
    scores = []
    for query_id in load_split()["tune"]:
        row = rows[query_id]
        role, visible, _, expected, _ = _case(row, register)
        hits = retrieve(row["question"], role)
        gold = {e["doc_id"] for e in visible}
        scores.append(
            {
                "query_id": query_id,
                "type": stratum(row),
                "role": role,
                "expected": expected,
                "top_score": round(hits[0]["score"], 4) if hits else 0.0,
                "gold_doc_in_top_k": any(h["doc_id"] in gold for h in hits) if gold else None,
                "gold_chunk_in_top_k": (
                    bool(_gold_chunks(visible, {h["chunk_id"]: h for h in hits})) if gold else None
                ),
            }
        )
    return sorted(scores, key=lambda s: s["top_score"])


def main() -> None:
    """Score the tuning half with the chosen pipeline, pick its cutoff and save both."""
    from project import config  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    retrievers = ("baseline", "hybrid_rerank")
    parser.add_argument("--pipeline", choices=retrievers, default=config.PIPELINE)
    args = parser.parse_args()
    if args.pipeline not in retrievers:
        parser.error("threshold tuning requires the baseline or hybrid_rerank pipeline")
    config.PIPELINE = args.pipeline
    hybrid = args.pipeline == "hybrid_rerank"

    scores = tuning_scores()
    pick = pick_threshold(scores, config.RERANK_MARGIN if hybrid else config.THRESHOLD_MARGIN)
    answerable = [s for s in scores if s["gold_chunk_in_top_k"] is not None]
    record = {
        "half": "tune",
        "pipeline": args.pipeline,
        "doc_ids": "stage1" if config.DOC_IDS is None else config.DOC_IDS,
        "top_k": config.TOP_K,
        **(
            {
                "rerank_model": config.RERANK_MODEL,
                "rerank_candidates": config.RERANK_CANDIDATES,
                "fusion": {
                    "rrf_k": config.RRF_K,
                    "dense_weight": config.DENSE_WEIGHT,
                    "bm25_weight": config.BM25_WEIGHT,
                    "depth": config.FUSION_DEPTH,
                },
            }
            if hybrid
            else {}
        ),
        "gold_chunk_in_top_k": f"{sum(bool(s['gold_chunk_in_top_k']) for s in answerable)}/{len(answerable)}",
        **pick,
        "rows": scores,
    }
    path = RERANK_THRESHOLD_PATH if hybrid else THRESHOLD_PATH
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}, indent=2))
    setting = "RERANK_THRESHOLD" if hybrid else "THRESHOLD"
    print(f"-> {path}; copy the threshold into {setting} in project/config.py")


if __name__ == "__main__":
    main()
