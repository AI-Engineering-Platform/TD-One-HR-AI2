"""LLM connection and grounded-response parsing for the baseline pipeline.

The pipeline deliberately gives the model numbered passages instead of opaque
chunk IDs.  This makes the JSON citations easy for the model to produce and lets
the pipeline map them back to the exact retrieved chunk IDs in ``answer.py``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from openai import OpenAI, OpenAIError

from aieng.advanced_rag.models import request_params
from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url

from project.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TIMEOUT_SECONDS


ABSTENTION_MESSAGE = "I couldn't find an answer in the documents available to your role."

# The JSON object may be surrounded by prose or markdown fences.  This matcher
# starts at the first object and the parser validates its key types below.
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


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


def parse_grounded_response(
    raw_response: str,
    retrieved_chunk_ids: Sequence[str],
) -> GroundedLLMResult:
    """Parse JSON, map source numbers to chunk IDs, and drop invalid citations."""
    match = _JSON_OBJECT_RE.search(raw_response or "")
    if match is None:
        return GroundedLLMResult("", (), (), True)

    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return GroundedLLMResult("", (), (), True)
    if not isinstance(payload, dict):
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
        if isinstance(source_number, bool):
            dropped.append(source_number)
            continue
        try:
            number = int(source_number)
        except (TypeError, ValueError):
            continue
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


def call_real_llm(prompt: str) -> str:
    """Send one prompt and return text, or ``""`` for an API failure."""
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    client_kwargs: dict[str, Any] = {
        "base_url": resolve_base_url(),
        "api_key": resolve_api_key(),
        "max_retries": 1,
        "timeout": LLM_TIMEOUT_SECONDS,
    }
    client = OpenAI(**client_kwargs)
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            **request_params(
                LLM_MODEL,
                max_tokens=LLM_MAX_TOKENS,
                temperature=0.0,
                thinking=False,
            ),
        )
    except (OpenAIError, TimeoutError):
        # The answer pipeline converts this into the project-wide abstention.
        return ""

    reply = (response.choices[0].message.content or "").strip()
    if not reply:
        return ""
    return reply
