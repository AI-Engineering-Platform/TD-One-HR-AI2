"""answer(question, role): the one function the eval and the UI call.

Steps: role-filtered search (dense, or hybrid + reranker, by PIPELINE) -> threshold
(below it: "I don't know", no LLM call) -> one LLM call -> citation check
(no valid citation or bad JSON: "I don't know").
"""

from __future__ import annotations

import json
from typing import Any

from project import config
from project.config import IDK_ANSWER, USE_REAL_LLM
from project.pipeline.llm import build_grounded_prompt, call_real_llm, parse_grounded_response
from project.pipeline.search import retrieve, score_cutoff


def fake_llm_reply(passages: list[str]) -> str:
    """Stand in for the LLM when USE_REAL_LLM is False: answer from [1], cite it.

    It always answers, so it checks retrieval and the threshold, not answer quality.
    """
    return json.dumps(
        {"answer": f"[fake answer from passage 1: {passages[0][:60]}...]", "citations": [1], "not_stated": False}
    )


def answer(question: str, role: str, *, use_threshold: bool = True) -> dict[str, Any]:
    """Answer a question for a role, as the dictionary in project/pipeline/README.md.

    status is "answered" or "idk". On "idk", answer holds the IDK_ANSWER wording: the
    same for a question with no answer, a restricted one and a failed citation check,
    so it never reveals that a restricted document exists.

    use_threshold=False sends every question with a hit to the LLM. It exists only for
    the eval's with/without-threshold comparison (run_eval --no-threshold); the UI and
    the scored runs keep the default.
    """
    if config.PIPELINE == "agentic":
        if not use_threshold:
            raise ValueError("use_threshold=False is not supported by the agentic pipeline")
        from project.pipeline.agent.agent import agent_answer  # noqa: PLC0415

        return agent_answer(question, role=role, arm=config.AGENT_ARM)
    if config.PIPELINE not in ("baseline", "hybrid_rerank"):
        raise ValueError(f"Unknown pipeline: {config.PIPELINE!r}")

    return baseline_answer(question, role, use_threshold=use_threshold)


def baseline_answer(question: str, role: str, *, use_threshold: bool = True) -> dict[str, Any]:
    """Run single-search answering with the selected baseline or hybrid retriever."""
    hits = retrieve(question, role)
    retrieved_ids = [h["chunk_id"] for h in hits]
    result: dict[str, Any] = {
        "retrieved_ids": retrieved_ids,
        "top_score": hits[0]["score"] if hits else 0.0,
        "llm_called": False,
        "status": "idk",
        "answer": IDK_ANSWER,
        "citations": [],  # chunk IDs the answer cites, all of them in retrieved_ids
        "dropped": [],  # source numbers the LLM cited that match no retrieved passage
        "trace": [],  # empty in the baseline; the Day 3 agent records its steps here
    }
    # score_cutoff(): THRESHOLD, or RERANK_THRESHOLD in hybrid
    if not hits or (use_threshold and result["top_score"] < score_cutoff()):
        return result  # nothing relevant enough: skip the LLM

    passages = [h["text"] for h in hits]
    prompt = build_grounded_prompt(question, passages)
    raw_reply = call_real_llm(prompt) if USE_REAL_LLM else fake_llm_reply(passages)
    parsed = parse_grounded_response(raw_reply, retrieved_ids)

    result["llm_called"] = True
    result["dropped"] = list(parsed.dropped)
    if not parsed.not_stated:
        result.update(status="answered", answer=parsed.answer, citations=list(parsed.citations))
    return result
