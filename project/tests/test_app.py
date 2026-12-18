"""Tests for the local chat interface."""

# ruff: noqa: D103

import threading
from pathlib import Path

import pytest

from project import config
from project.app import service


AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_answer_question_uses_selection_and_restores_default(monkeypatch):
    seen = []
    monkeypatch.setattr(config, "PIPELINE", "baseline")

    def fake_answer(question, role):
        seen.append((question, role, config.PIPELINE))
        return {"answer": "Answer", "citations": []}

    monkeypatch.setattr(service, "answer", fake_answer)
    assert service.answer_question(" Question? ", "Manager", "hybrid_rerank")["answer"] == "Answer"
    assert seen == [("Question?", "Manager", "hybrid_rerank")]
    assert config.PIPELINE == "baseline"


def test_answer_question_restores_default_on_error(monkeypatch):
    monkeypatch.setattr(config, "PIPELINE", "baseline")

    def fail(question, role):
        raise RuntimeError("model failed")

    monkeypatch.setattr(service, "answer", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        service.answer_question("Question?", "Employee", "agentic")
    assert config.PIPELINE == "baseline"


@pytest.mark.parametrize(
    ("question", "role", "pipeline"),
    [(" ", "Employee", "baseline"), ("Question?", "Unknown", "baseline"), ("Question?", "Employee", "unknown")],
)
def test_answer_question_rejects_invalid_input(question, role, pipeline):
    with pytest.raises(ValueError):
        service.answer_question(question, role, pipeline)


def test_chat_uses_session_role_and_clears_history_on_role_change(monkeypatch):
    calls = []

    def fake_answer(question, role, pipeline):
        calls.append((question, role, pipeline))
        return {"answer": "Fifteen days.", "citations": ["policy.md::0001"]}

    monkeypatch.setattr(service, "answer_question", fake_answer)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "pipeline" / "hr_kms_ui.py").run()
    assert len(app.chat_input) == 0
    app.selectbox[0].select("Manager").run()
    app.button[0].click().run()
    app.selectbox[0].select("hybrid_rerank").run()
    app.chat_input[0].set_value("How much leave?").run()

    assert calls == [("How much leave?", "Manager", "hybrid_rerank")]
    assert app.chat_message[1].markdown[0].value == "Fifteen days."
    assert "policy.md::0001" in app.chat_message[1].caption[0].value
    app.chat_input[0].set_value("Another question?").run()
    assert calls[1] == ("Another question?", "Manager", "hybrid_rerank")
    app.button[0].click().run()
    assert len(app.chat_input) == 0
    assert len(app.chat_message) == 0
    app.selectbox[0].select("Employee").run()
    app.button[0].click().run()
    assert len(app.chat_message) == 0
    selected_pipeline = app.selectbox[0].value
    app.chat_input[0].set_value("How much leave?").run()
    assert calls[-1] == ("How much leave?", "Employee", selected_pipeline)


def test_chat_shows_an_error_when_answer_fails(monkeypatch):
    def fail(question, role, pipeline):
        raise RuntimeError("model failed")

    monkeypatch.setattr(service, "answer_question", fail)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "pipeline" / "hr_kms_ui.py").run()
    app.button[0].click().run()
    app.chat_input[0].set_value("Question?").run()
    assert "Unable to answer" in app.error[0].value


def test_pipeline_selection_is_serialized(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    seen = []
    monkeypatch.setattr(config, "PIPELINE", "baseline")

    def fake_answer(question, role):
        seen.append((question, config.PIPELINE))
        if question == "first":
            entered.set()
            assert release.wait(timeout=5)
        seen.append((question, config.PIPELINE))
        return {"answer": "ok", "citations": []}

    monkeypatch.setattr(service, "answer", fake_answer)
    first = threading.Thread(target=service.answer_question, args=("first", "Employee", "hybrid_rerank"))
    second = threading.Thread(target=service.answer_question, args=("second", "Employee", "agentic"))
    first.start()
    assert entered.wait(timeout=5)
    second.start()
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert seen == [
        ("first", "hybrid_rerank"),
        ("first", "hybrid_rerank"),
        ("second", "agentic"),
        ("second", "agentic"),
    ]
    assert config.PIPELINE == "baseline"
