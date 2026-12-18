"""Main agent-based retrieval pipeline.

Provides the high-level agent_answer() function that wraps agent arms
and integrates with the existing LLM and evaluation pipeline.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from project.pipeline.agent.agent_arms import AGENT_ARMS, AgentExecutor
from project.pipeline.agent.agent_tools import DRAFT_ARMS, OLD_VERSION_ARMS, AgentToolSession, SearchResult
from project.config import (
    AGENT_MAX_MODEL_CALLS, AGENT_REQUIRE_COMPLETE_ANSWER, AGENT_STRICT_ANSWER, AGENT_TIMEOUT_SECONDS,
    IDK_ANSWER, LLM_MAX_TOKENS, LLM_MODEL, RERANK_THRESHOLD, THRESHOLD, USE_REAL_LLM,
)
from project.pipeline.llm import (
    build_grounded_prompt,
    call_real_llm,
    find_json_object,
    parse_grounded_response,
)


def build_format_repair_prompt(question: str, reply: str, source_count: int) -> str:
    """Ask the model to restate its own final reply as the JSON the parser reads.

    The agent loop asks for JSON, but when the model stops searching on its own it
    sometimes answers in prose with a "Citations" list. This turns that reply into
    JSON without adding facts; the citation check then runs as usual.
    """
    return (
        "Below is a draft answer to an HR question. It cites numbered sources.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Draft answer:\n{reply.strip()}\n\n"
        "Rewrite the draft as JSON. Rules:\n"
        "- Keep the draft's answer. Do not add, remove or change any fact.\n"
        f"- citations: the source numbers the draft cites, each from 1 to {source_count}.\n"
        "- If the draft does not answer the question, or cites no source number, "
        "set not_stated to true, answer to an empty string and citations to [].\n\n"
        "Return exactly one JSON object and nothing else:\n"
        '{"answer": "answer text or empty string", "citations": [1, 2], "not_stated": false}\n'
    )


def _final_reply(question: str, reply: str, source_count: int) -> tuple[str, bool]:
    """Return the reply to parse, and whether a format-repair call made it.

    A reply with no JSON object would otherwise read as "I don't know". One extra
    model call restates it as JSON. Nothing to repair when the reply is empty or no
    source was shown (no citation could be valid).
    """
    if not reply.strip() or source_count == 0 or find_json_object(reply) is not None:
        return reply, False
    return call_real_llm(build_format_repair_prompt(question, reply, source_count)), True


# Feature B, step 1 (AGENT_STRICT_ANSWER). Aimed at two failures: answering a
# question about one detail with a related one (asked what is due within 2 days,
# answered with the 5-day item), and a correct answer with no source numbers,
# which the citation check must refuse.
STRICT_ANSWER_RULES = (
    "Answer only if a passage states the answer to the question as asked. "
    "If the question asks for a specific detail (a number, deadline, name, approver "
    "or condition) and no passage states that detail, do not answer with a related "
    "detail instead: set not_stated to true. "
    "List in citations the source number of every passage your answer relies on; "
    "an answer without citations is discarded. "
)


# Feature A: only for arms with search_old_versions. Old and draft documents are not
# in force, so the agent must never give one as the current rule.
OLD_VERSIONS_RULES = (
    "Search current policies first. Use search_old_versions only when the question asks "
    "about a past rule, an earlier version, or a proposal or draft. Never present an old "
    "or draft document as the current rule: say which old version or draft it is, and "
    "give the current rule from a current policy if you found one. "
)

# Feature A, step 2: dense search results may carry matching drafts.
DRAFT_RULES = (
    "A dense search may also return drafts: proposals that are not approved and not in "
    "force. If a draft is about what the question asks, mention it, cite it, and say it is "
    "a proposal that is not approved; never give it as the current rule. "
)

# Only this arm gets DRAFT_RULES. dense-around-drafts adds no instruction line, so
# for a question with no matching draft its prompt is exactly dense-around's.
DRAFT_RULE_ARMS = frozenset({"dense-around-old-drafts"})

AROUND_ARMS = frozenset({"dense-around", *OLD_VERSION_ARMS, *DRAFT_ARMS})


def _run_agent_loop(question: str, session: AgentToolSession) -> Any:
    from aieng.advanced_rag.agents.loop import AgentLoop

    tools = []
    if session.arm in ("dense", "dense-grep-open", *AROUND_ARMS):
        tools.append(session.dense_search)
    if session.arm == "hybrid-rerank":
        tools.append(session.hybrid_rerank_search)
    if session.arm in ("grep", "grep-open", "dense-grep-open"):
        tools.append(session.grep_search)
    if session.arm in ("grep-open", "dense-grep-open"):
        tools.append(session.open_chunk)
    if session.arm in AROUND_ARMS:
        tools.append(session.read_around)
    if session.arm in OLD_VERSION_ARMS:
        tools.append(session.search_old_versions)
    read_around_hint = (
        "If a source is from the right document but does not state the answer, "
        "read around it before searching again. "
        if session.arm in AROUND_ARMS else ""
    )
    completeness_instruction = (
        "Answer only if the evidence supports every part of the question. "
        "If any requested part is not supported, do not give a partial answer: "
        'set not_stated to true, answer to an empty string, and citations to []. '
        if AGENT_REQUIRE_COMPLETE_ANSWER else ""
    )
    instruction = (
        "Answer the question using only information returned by your tools. "
        "Search before answering; choose queries and search again if needed. "
        "Grep accepts a regex; use a distinctive term, not a whole question. "
        "For sources returned as previews, open the sources before relying on them. "
        f"{read_around_hint}"
        f"{OLD_VERSIONS_RULES if session.arm in OLD_VERSION_ARMS else ''}"
        f"{DRAFT_RULES if session.arm in DRAFT_RULE_ARMS else ''}"
        "Cite source numbers returned by the tools, never invent a source. "
        f"{completeness_instruction}"
        f"{STRICT_ANSWER_RULES if AGENT_STRICT_ANSWER else ''}"
        "If the evidence is insufficient, set not_stated to true and answer to an empty string. "
        'Return only JSON: {"answer": "text", "citations": [1], "not_stated": false}.'
    )
    final_instruction = (
        "The call budget is exhausted. Answer only from evidence already read. "
        f"{completeness_instruction}"
        f"{STRICT_ANSWER_RULES if AGENT_STRICT_ANSWER else ''}"
        'Return JSON: {"answer": "text or empty", "citations": [1], "not_stated": false}. '
        "If insufficient, use an empty answer and set not_stated to true."
    )
    loop = AgentLoop(
        tools, model=LLM_MODEL, instruction=instruction, max_tokens=LLM_MAX_TOKENS,
        max_model_calls=AGENT_MAX_MODEL_CALLS, on_limit="answer", max_prompt_tokens=60000,
        cache=False, max_retries=1, budget_message=final_instruction,
        read_first=(lambda: bool(session.opened)) if session.arm in ("grep-open", "dense-grep-open") else None,
        read_first_message=(
            "Open the sources you rely on before answering. If no sources are available, "
            'return JSON with an empty answer, empty citations and "not_stated": true.'
        ),
    )

    async def run() -> Any:
        return await asyncio.wait_for(loop.arun(question), timeout=AGENT_TIMEOUT_SECONDS)

    return asyncio.run(run())


def _real_agent_answer(question: str, role: str, arm: str) -> dict[str, Any]:
    session = AgentToolSession(role, arm, AGENT_ARMS[arm].max_tool_calls)
    response = _run_agent_loop(question, session)
    ids = list(session.sources)
    raw_reply = response.final_text or response.text or ""
    reply, repaired = _final_reply(question, raw_reply, len(ids))
    parsed = parse_grounded_response(reply, ids)
    # Saved with the run so a refusal can be traced to the model's own words.
    session.trace.append({
        "type": "final_reply", "text": raw_reply, "format_repair": repaired,
        "repaired_text": reply if repaired else None,
        "evidence_ids": [], "tool_calls": 0, "retrieval_calls": 0,
    })
    citations = list(parsed.citations)
    answered = not parsed.not_stated and (
        arm not in ("grep-open", "dense-grep-open") or all(cid in session.opened for cid in citations)
    )
    return {
        "retrieved_ids": ids,
        "top_score": session.top_score,
        "llm_called": True,
        "status": "answered" if answered else "idk",
        "answer": parsed.answer if answered else IDK_ANSWER,
        "citations": citations if answered else [],
        "dropped": list(parsed.dropped),
        "trace": session.trace,
        "tool_calls_made": session.calls,
        "tool_calls": session.calls,
        "retrieval_calls": session.retrieval_calls,
        "final_context_ids": ids,
        "arm": arm,
        "model_calls": response.model_calls + repaired,
    }


def agent_answer(
    question: str,
    role: str = "Employee",
    arm: str = "dense",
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

    if USE_REAL_LLM:
        return _real_agent_answer(question, role, arm)

    agent_config = AGENT_ARMS[arm]
    executor = AgentExecutor(agent_config, role=role)
    parsed = None
    final_context_ids: list[str] = []
    checked_contexts: set[tuple[str, ...]] = set()

    def check_evidence(chunks: list[dict[str, Any]], search: SearchResult) -> bool:
        nonlocal parsed, final_context_ids
        threshold = RERANK_THRESHOLD if search.tool_used == "hybrid_rerank" else THRESHOLD
        if not search.hits or (
            search.tool_used in ("dense", "hybrid_rerank")
            and search.hits[0]["score"] < threshold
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
        "top_score": max(
            (search.hits[0]["score"] for search in retrieval_result["search_history"] if search.hits),
            default=0.0,
        ),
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
