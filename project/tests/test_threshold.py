"""The threshold rule, on made-up scores (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

import sys

import pytest

from project import config
from project.pipeline import threshold
from project.pipeline.threshold import pick_threshold


def _s(qid: str, score: float, expected: str = "ANSWER", gold_chunk_in_top_k: bool | None = True) -> dict:
    return {"query_id": qid, "top_score": score, "expected": expected, "gold_chunk_in_top_k": gold_chunk_in_top_k}


def test_lowest_answerable_with_gold_retrieved_minus_margin() -> None:
    pick = pick_threshold([_s("a", 0.70), _s("b", 0.80)], margin=0.01)
    assert pick["threshold"] == 0.69
    assert pick["set_by"] == "a"


def test_retrieval_miss_does_not_set_the_threshold_and_is_refused() -> None:
    scores = [_s("miss", 0.60, gold_chunk_in_top_k=False), _s("hit", 0.70), _s("idk", 0.65, "ABSTAIN", None)]
    pick = pick_threshold(scores, margin=0.01)
    assert pick["threshold"] == 0.69
    assert pick["answerable_refused"] == ["miss"]
    assert pick["abstain_caught"] == ["idk"]


def test_right_document_but_wrong_chunk_does_not_set_the_threshold() -> None:
    wrong_chunk = {**_s("wrong_chunk", 0.60, gold_chunk_in_top_k=False), "gold_doc_in_top_k": True}
    pick = pick_threshold([wrong_chunk, _s("hit", 0.70)], margin=0.01)
    assert pick["threshold"] == 0.69
    assert pick["set_by"] == "hit"


@pytest.mark.parametrize("arguments", [[], ["--pipeline", "agentic"]])
def test_threshold_cli_rejects_agentic_pipeline(monkeypatch, arguments) -> None:
    monkeypatch.setattr(config, "PIPELINE", "agentic")
    monkeypatch.setattr(sys, "argv", ["threshold", *arguments])
    with pytest.raises(SystemExit) as exc:
        threshold.main()
    assert exc.value.code == 2
