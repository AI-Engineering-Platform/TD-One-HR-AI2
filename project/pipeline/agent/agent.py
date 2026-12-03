"""Main agent-based retrieval pipeline.

Provides the high-level agent_answer() function that wraps agent arms
and integrates with the existing LLM and evaluation pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from project.agent.agent_arms import AGENT_ARMS, AgentExecutor
from project.config import IDK_ANSWER, THRESHOLD, USE_REAL_LLM
from project.pipeline.llm import (
    build_grounded_prompt,
    call_real_llm,
    parse_grounded_response,
)


def agent_answer(
    question: str,
    role: str = "employee",
    arm: Literal["dense", "dense-iterative", "grep", "grep-iterative", "hybrid"] = "dense",
) -> dict[str, Any]:
    """Answer a question using an agent arm from the agentic retrieval pipeline.

    Args:
        question: The question to answer
        role: The user role for access control ('employee', 'hr', etc.)
        arm: Which agent arm to use (see agent_arms.py for descriptions)

    Returns:
        Dictionary matching the baseline answer format with additions:
        - status: 'answered' or 'idk'
        - answer: The LLM-generated answer text
        - citations: Chunk IDs cited by the LLM
        - retrieved_ids: All chunks retrieved by agent
        - top_score: Highest score from retrieved chunks
        - trace: Reasoning steps showing which tools were called
        - tool_calls_made: Number of tool calls used
        - arm: Which agent arm was used
        - Plus standard fields: llm_called, dropped
    """
    if arm not in AGENT_ARMS:
        raise ValueError(
            f"Unknown arm: {arm!r}. Available: {list(AGENT_ARMS.keys())}"
        )

    agent_config = AGENT_ARMS[arm]
    executor = AgentExecutor(agent_config, role=role)
    retrieval_result = executor.execute(question)
    chunks = retrieval_result["retrieved_chunks"]

    result: dict[str, Any] = {
        "retrieved_ids": [
            c.get("chunk_id", c.get("doc_id")) for c in chunks
        ],
        "top_score": chunks[0]["score"] if chunks else 0.0,
        "llm_called": False,
        "status": "idk",
        "answer": IDK_ANSWER,
        "citations": [],
        "dropped": [],
        "trace": retrieval_result["reasoning"],
        "tool_calls_made": retrieval_result["tool_calls_made"],
        "arm": arm,
    }

    # Check if we have relevant results above threshold
    if not chunks or result["top_score"] < THRESHOLD:
        return result

    # Call LLM with retrieved passages
    passages = [c["text"] for c in chunks]
    prompt = build_grounded_prompt(question, passages)

    if USE_REAL_LLM:
        raw_reply = call_real_llm(prompt)
    else:
        # Fake LLM: just extract from top chunk
        raw_reply = json.dumps(
            {
                "answer": f"[agent answer from passage 1: {passages[0][:60]}...]",
                "citations": [1],
                "not_stated": False,
            }
        )

    parsed = parse_grounded_response(raw_reply, result["retrieved_ids"])

    result["llm_called"] = True
    result["dropped"] = list(parsed.dropped)
    if not parsed.not_stated:
        result.update(
            status="answered", answer=parsed.answer, citations=list(parsed.citations)
        )

    return result
