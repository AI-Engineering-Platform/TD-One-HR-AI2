"""answer(): threshold, citation check and the returned dictionary.

Search and the LLM are replaced by fakes, so these need no corpus, model or API key.
"""

# ruff: noqa: D103  (test names say what each test checks)

import json

import pytest

from project import config
from project.config import IDK_ANSWER, THRESHOLD
from project.pipeline import answer as answer_module


CONTRACT = {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped", "trace"}
IDS = ["A.md::0000", "B.md::0003", "C.md::0001"]


def fake_hits(top_score):
    """Three search results, best first, the top one scoring top_score."""
    return [
        {
            "chunk_id": cid,
            "doc_id": cid.split("::")[0],
            "audience": "Employee",
            "text": f"passage {i}",
            "start": 0,
            "end": 9,
            "score": top_score - i / 100,
        }
        for i, cid in enumerate(IDS)
    ]


@pytest.fixture
def run(monkeypatch):
    """Run answer() with fake hits and a set LLM reply (None: LLM must not run)."""
    monkeypatch.setattr(config, "PIPELINE", "baseline")

    def _run(top_score, reply, **kwargs):
        def fake_llm(prompt):
            if reply is None:
                raise AssertionError("the LLM was called")
            return reply

        monkeypatch.setattr(answer_module, "retrieve", lambda question, role: fake_hits(top_score) if top_score else [])
        monkeypatch.setattr(answer_module, "USE_REAL_LLM", True)
        monkeypatch.setattr(answer_module, "call_real_llm", fake_llm)
        out = answer_module.answer("a question", "Employee", **kwargs)
        assert set(out) == CONTRACT
        return out

    return _run


def reply(citations, answer="Ten days.", not_stated=False):
    """Build an LLM reply in the JSON format llm.py asks for."""
    return json.dumps({"answer": answer, "citations": citations, "not_stated": not_stated})


def test_below_threshold_says_idk_without_calling_the_llm(run):
    out = run(THRESHOLD - 0.01, reply=None)
    assert (out["status"], out["answer"], out["llm_called"]) == ("idk", IDK_ANSWER, False)
    assert out["retrieved_ids"] == IDS


def test_without_threshold_a_low_score_still_reaches_the_llm(run):
    out = run(THRESHOLD - 0.01, reply([1]), use_threshold=False)
    assert (out["status"], out["llm_called"]) == ("answered", True)


def test_without_threshold_no_hits_still_says_idk(run):
    out = run(0, reply=None, use_threshold=False)
    assert (out["status"], out["llm_called"]) == ("idk", False)


def test_no_hits_says_idk_without_calling_the_llm(run):
    out = run(0, reply=None)
    assert (out["status"], out["llm_called"], out["retrieved_ids"]) == ("idk", False, [])


def test_valid_citation_is_answered(run):
    out = run(THRESHOLD + 0.05, reply([2]))
    assert (out["status"], out["answer"], out["llm_called"]) == ("answered", "Ten days.", True)
    assert out["citations"] == [IDS[1]]  # source number 2 maps to the second retrieved chunk


def test_made_up_citation_is_dropped_and_answer_refused(run):
    out = run(THRESHOLD + 0.05, reply([9]))
    assert (out["status"], out["answer"], out["citations"], out["dropped"]) == ("idk", IDK_ANSWER, [], [9])


def test_one_valid_one_made_up_citation_keeps_the_answer(run):
    out = run(THRESHOLD + 0.05, reply([1, 9]))
    assert (out["status"], out["citations"], out["dropped"]) == ("answered", [IDS[0]], [9])


@pytest.mark.parametrize(
    "raw",
    [
        "Sure! The answer is ten days.",  # not JSON
        "",  # API failure or timeout
        reply([], answer="", not_stated=True),  # the model declines
        reply([1], answer=""),  # empty answer
    ],
)
def test_bad_or_empty_reply_says_idk(run, raw):
    out = run(THRESHOLD + 0.05, raw)
    assert (out["status"], out["answer"], out["llm_called"], out["citations"]) == ("idk", IDK_ANSWER, True, [])


def test_hybrid_uses_the_reranker_cutoff(run, monkeypatch):
    # Under hybrid_rerank the top score is the reranker's, so RERANK_THRESHOLD applies.
    from project import config  # noqa: PLC0415

    monkeypatch.setattr(config, "PIPELINE", "hybrid_rerank")
    below = run(config.RERANK_THRESHOLD - 0.01, reply=None)
    assert below["status"] == "idk" and not below["llm_called"]
    # A reranker score below THRESHOLD but above its own cutoff reaches the LLM.
    assert config.RERANK_THRESHOLD < 0.5 < THRESHOLD
    above = run(0.5, reply([1]))
    assert above["llm_called"] and above["status"] == "answered"
