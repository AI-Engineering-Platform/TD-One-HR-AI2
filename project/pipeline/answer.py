"""answer(question, role): the one function the eval and the UI call.

Steps: role-filtered search -> threshold (below it: "I don't know", no LLM call)
-> one LLM call -> citation check (no valid citation or bad JSON: "I don't know").
"""

from __future__ import annotations

import json
from typing import Any

from project.config import AGENT_ARM, IDK_ANSWER, PIPELINE, THRESHOLD, USE_REAL_LLM
from project.pipeline.llm import build_grounded_prompt, call_real_llm, parse_grounded_response
from project.pipeline.search import retrieve


def fake_llm_reply(passages: list[str]) -> str:
    """Stand in for the LLM when USE_REAL_LLM is False: answer from [1], cite it.

    It always answers, so it checks retrieval and the threshold, not answer quality.
    """
    return json.dumps(
        {"answer": f"[fake answer from passage 1: {passages[0][:60]}...]", "citations": [1], "not_stated": False}
    )


def answer(question: str, role: str) -> dict[str, Any]:
    """Answer a question for a role, as the dictionary in project/pipeline/README.md.

    status is "answered" or "idk". On "idk", answer holds the IDK_ANSWER wording: the
    same for a question with no answer, a restricted one and a failed citation check,
    so it never reveals that a restricted document exists.
    """
    if PIPELINE == "agentic":
        from project.pipeline.agent.agent import agent_answer

        return agent_answer(question, role=role, arm=AGENT_ARM)
    if PIPELINE != "baseline":
        raise ValueError(f"Unknown pipeline: {PIPELINE!r}")

    return baseline_answer(question, role)


def baseline_answer(question: str, role: str) -> dict[str, Any]:
    """Run the baseline independently of the selected pipeline."""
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
    if not hits or result["top_score"] < THRESHOLD:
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
