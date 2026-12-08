"""The sweep's fixed choice rule, on made-up settings (no corpus needed)."""

# ruff: noqa: D103  (test names say what each test checks)

from project.pipeline.fusion_sweep import choose


def _s(dense: float, candidates: int, chunk_hit: int, caught: int) -> dict:
    return {"dense_weight": dense, "candidates": candidates, "chunk_hit": chunk_hit, "abstain_caught": caught}


def test_most_gold_hits_wins_then_most_caught_then_fewer_candidates() -> None:
    settings = [_s(0.2, 40, 19, 6), _s(0.35, 20, 19, 6), _s(0.5, 20, 19, 5), _s(0.8, 20, 18, 9)]
    assert choose(settings) == settings[1]


def test_a_cutoff_catching_too_few_is_out() -> None:
    assert choose([_s(0.2, 20, 19, 4), _s(0.5, 20, 18, 5)])["dense_weight"] == 0.5
    assert choose([_s(0.2, 20, 19, 4)]) is None
