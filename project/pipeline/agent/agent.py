"""Main agent-based retrieval pipeline.

Provides the high-level agent_answer() function that wraps agent arms
and integrates with the existing LLM and evaluation pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from project.pipeline.agent.agent_arms import AGENT_ARMS, AgentExecutor
from project.pipeline.agent.agent_tools import SearchResult
from project.config import IDK_ANSWER, THRESHOLD, USE_REAL_LLM
from project.pipeline.llm import (
    build_grounded_prompt,
    call_real_llm,
    parse_grounded_response,
)


def agent_answer(
    question: str,
    role: str = "Employee",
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
    parsed = None
    final_context_ids: list[str] = []
    checked_contexts: set[tuple[str, ...]] = set()

    def check_evidence(chunks: list[dict[str, Any]], search: SearchResult) -> bool:
        nonlocal parsed, final_context_ids
        if not search.hits or (
            search.tool_used == "dense" and search.hits[0]["score"] < THRESHOLD
        ):
            return False
        ids = [chunk["chunk_id"] for chunk in chunks]
        context_key = tuple(ids)
        if context_key in checked_contexts:
            return False
        checked_contexts.add(context_key)
        passages = [chunk["text"] for chunk in chunks]
        prompt = build_grounded_prompt(question, passages)
        if USE_REAL_LLM:
            raw_reply = call_real_llm(prompt)
        else:
            # The fake LLM tests retrieval, not evidence sufficiency.
            raw_reply = json.dumps(
                {
                    "answer": f"[agent answer from passage 1: {passages[0][:60]}...]",
                    "citations": [1],
                    "not_stated": False,
                }
            )
        final_context_ids = ids
        parsed = parse_grounded_response(raw_reply, ids)
        return not parsed.not_stated

    retrieval_result = executor.execute(question, evidence_checker=check_evidence)
    chunks = retrieval_result["retrieved_chunks"]

    result: dict[str, Any] = {
        "retrieved_ids": [
            c.get("chunk_id", c.get("doc_id")) for c in chunks
        ],
        "top_score": chunks[0]["score"] if chunks else 0.0,
        "llm_called": bool(checked_contexts),
        "status": "idk",
        "answer": IDK_ANSWER,
        "citations": [],
        "dropped": [],
        "trace": [
            {
                "type": "retrieval",
                "tool": search.tool_used,
                "query": search.query,
                "evidence_ids": [hit["chunk_id"] for hit in search.hits],
                "retrieval_calls": 1,
                "tool_calls": 1,
            }
            for search in retrieval_result["search_history"]
        ],
        "tool_calls_made": retrieval_result["tool_calls_made"],
        "tool_calls": retrieval_result["tool_calls_made"],
        "retrieval_calls": retrieval_result["tool_calls_made"],
        "final_context_ids": final_context_ids,
        "arm": arm,
    }

    if parsed is not None:
        result["dropped"] = list(parsed.dropped)
        if not parsed.not_stated:
            result.update(
                status="answered", answer=parsed.answer, citations=list(parsed.citations)
            )

    return result
