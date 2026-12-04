"""Sweep the RRF weights and reranker candidates on the Stage 1 tuning half.

For each setting it searches the tuning rows with PIPELINE = "hybrid_rerank", picks
the reranker cutoff by the threshold rule, and records what that setting does. The
choice rule is fixed before the sweep runs (RULE below). Only the tuning half is read.

Run:  python -m project.pipeline.fusion_sweep
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SWEEP_PATH = Path(__file__).resolve().parents[1] / "eval" / "stage1_fusion_sweep.json"
DENSE_WEIGHTS = (0.2, 0.35, 0.5, 0.65, 0.8)  # BM25 gets 1 - dense
CANDIDATES = (20, 40)
MIN_CAUGHT = 5  # a cutoff catching fewer no-answer rows than this is out
RULE = (
    "Fixed before the sweep: most answerable rows with the gold passage in the top 5; "
    "ties -> more no-answer rows caught by the cutoff; then fewer candidates. "
    f"A cutoff catching fewer than {MIN_CAUGHT} of 14 is out."
)


def choose(settings: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Return the setting RULE picks, or None if every setting is out."""
    allowed = [s for s in settings if s["abstain_caught"] >= MIN_CAUGHT]
    if not allowed:
        return None
    return max(allowed, key=lambda s: (s["chunk_hit"], s["abstain_caught"], -s["candidates"]))


def main() -> None:
    """Run every setting, apply RULE and save the sweep."""
    from project import config  # noqa: PLC0415
    from project.pipeline.threshold import pick_threshold, tuning_scores  # noqa: PLC0415

    config.PIPELINE = "hybrid_rerank"
    settings = []
    for dense in DENSE_WEIGHTS:
        for candidates in CANDIDATES:
            config.DENSE_WEIGHT, config.BM25_WEIGHT = dense, round(1 - dense, 2)
            config.RERANK_CANDIDATES = candidates
            scores = tuning_scores()
            pick = pick_threshold(scores, config.RERANK_MARGIN)
            answerable = [s for s in scores if s["expected"] == "ANSWER"]
            setting = {
                "dense_weight": dense,
                "candidates": candidates,
                "chunk_hit": sum(bool(s["gold_chunk_in_top_k"]) for s in answerable),
                "doc_hit": sum(bool(s["gold_doc_in_top_k"]) for s in answerable),
                "answerable": len(answerable),
                "cutoff": pick["threshold"],
                "set_by": pick["set_by"],
                "abstain_caught": len(pick["abstain_caught"]),
                "answerable_refused": pick["answerable_refused"],
                "chunk_misses": sorted(s["query_id"] for s in answerable if not s["gold_chunk_in_top_k"]),
            }
            settings.append(setting)
            print(json.dumps(setting))
    chosen = choose(settings)
    record = {
        "half": "tune",
        "pipeline": "hybrid_rerank",
        "rerank_model": config.RERANK_MODEL,
        "margin": config.RERANK_MARGIN,
        "bm25": "standard (IDF once)",
        "rule": RULE,
        "chosen": chosen,
        "settings": settings,
    }
    SWEEP_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"chosen: {chosen}\n-> {SWEEP_PATH}")


if __name__ == "__main__":
    main()
