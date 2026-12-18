"""Connect the chat UI to the configured answer pipeline."""

from threading import Lock
from typing import Any

from project import config
from project.pipeline.answer import answer


_pipeline_lock = Lock()


def answer_question(question: str, role: str, pipeline: str) -> dict[str, Any]:
    """Run one answer with the selected pipeline without changing the default."""
    if not question.strip():
        raise ValueError("Question must not be empty")
    if role not in config.ROLES:
        raise ValueError(f"Unknown role: {role}")
    if pipeline not in config.PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")

    with _pipeline_lock:
        previous_pipeline = config.PIPELINE
        try:
            config.PIPELINE = pipeline
            return answer(question.strip(), role)
        finally:
            config.PIPELINE = previous_pipeline
