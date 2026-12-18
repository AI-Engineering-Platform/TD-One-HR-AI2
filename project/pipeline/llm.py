"""LLM connection and grounded-response parsing for the baseline pipeline.

The pipeline deliberately gives the model numbered passages instead of opaque
chunk IDs.  This makes the JSON citations easy for the model to produce and lets
the pipeline map them back to the exact retrieved chunk IDs in ``answer.py``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from project.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TIMEOUT_SECONDS

@dataclass(frozen=True)
class GroundedLLMResult:
    """Validated LLM answer fields used by the baseline answer pipeline."""

    answer: str
    citations: tuple[str, ...]
    dropped: tuple[int, ...]
    not_stated: bool


def build_grounded_prompt(question: str, passages: Sequence[str]) -> str:
    """Build a strict, role-filtered evidence prompt with numbered sources."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if not passages:
        raise ValueError("at least one retrieved passage is required")

    sources = "\n\n".join(
        f"[{number}] {passage}"
        for number, passage in enumerate(passages, start=1)
    )
    return (
        "Answer the question using only the numbered retrieved passages below.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Passages:\n{sources}\n\n"
        "Rules:\n"
        "- Use only what the passages state. Do not add outside information.\n"
        "- If the passages do not answer the question, set not_stated to true "
        "and leave answer empty.\n"
        "- Cite every passage used with its source number.\n"
        "- Never reveal or mention an unavailable or restricted passage.\n\n"
        'Return exactly one JSON object and nothing else:\n'
        '{"answer": "answer text or empty string", '
        '"citations": [1, 2], "not_stated": false}\n'
    )


def find_json_object(raw_response: str) -> dict[str, Any] | None:
    """Return the reply's JSON object, even inside prose or code fences, or None."""
    if not isinstance(raw_response, str):
        return None
    try:
        payload: Any = json.loads(raw_response)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for start, character in enumerate(raw_response):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(raw_response[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                return candidate
        return None
    return payload if isinstance(payload, dict) else None


def parse_grounded_response(
    raw_response: str,
    retrieved_chunk_ids: Sequence[str],
) -> GroundedLLMResult:
    """Map valid source numbers to chunk IDs and reject malformed citations."""
    payload = find_json_object(raw_response)
    if payload is None:
        return GroundedLLMResult("", (), (), True)

    answer = payload.get("answer")
    citations = payload.get("citations")
    not_stated = payload.get("not_stated")
    if not isinstance(answer, str) or not isinstance(citations, list):
        return GroundedLLMResult("", (), (), True)
    if not isinstance(not_stated, bool):
        return GroundedLLMResult("", (), (), True)

    valid_citations: list[str] = []
    dropped: list[int] = []
    for source_number in citations:
        if isinstance(source_number, bool) or not isinstance(source_number, int):
            return GroundedLLMResult("", (), tuple(dropped), True)
        number = source_number
        if 1 <= number <= len(retrieved_chunk_ids):
            chunk_id = retrieved_chunk_ids[number - 1]
            if chunk_id not in valid_citations:
                valid_citations.append(chunk_id)
        else:
            dropped.append(number)

    if not_stated or not answer.strip() or not valid_citations:
        return GroundedLLMResult("", (), tuple(dropped), True)

    return GroundedLLMResult(
        answer.strip(),
        tuple(valid_citations),
        tuple(dropped),
        False,
    )


def call_real_llm(prompt: str, model: str = LLM_MODEL, max_tokens: int = LLM_MAX_TOKENS) -> str:
    """Send one prompt and return text, or ``""`` for an API failure.

    The answer pipeline uses the defaults (LLM_MODEL); the eval's grader passes
    JUDGE_MODEL and its own token limit.
    """
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    from openai import OpenAI, OpenAIError

    from aieng.advanced_rag.pipeline.generate import ChatCompleter
    from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url

    client_kwargs: dict[str, Any] = {
        "base_url": resolve_base_url(),
        "api_key": resolve_api_key(),
        "max_retries": 1,
        "timeout": LLM_TIMEOUT_SECONDS,
    }
    try:
        with OpenAI(**client_kwargs) as client:
            complete = ChatCompleter(
                client,
                model,
                max_tokens=max_tokens,
                temperature=0.0,
                disable_reasoning=True,
            )
            return complete(prompt).strip()
    except (OpenAIError, TimeoutError):
        # The answer pipeline converts this into the project-wide abstention.
        return ""
