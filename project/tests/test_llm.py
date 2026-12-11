"""Focused tests for grounded LLM prompt and response handling."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "llm.py"


def _install_fake_llm_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    api_error: bool = False,
    timeout_error: bool = False,
    completion: str = "",
    missing_key: bool = False,
) -> dict[str, Any]:
    """Provide minimal API clients so call behavior can be tested offline."""
    observed: dict[str, Any] = {}
    openai_module = ModuleType("openai")

    class FakeOpenAIError(Exception):
        pass

    class FakeMissingProxyKeyError(Exception):
        pass

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            observed["client_kwargs"] = kwargs

        def __enter__(self) -> FakeOpenAI:
            return self

        def __exit__(self, *args: Any) -> None:
            observed["client_closed"] = True
            return None

    openai_module.OpenAI = FakeOpenAI
    openai_module.OpenAIError = FakeOpenAIError
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    for name in (
        "aieng",
        "aieng.advanced_rag",
        "aieng.advanced_rag.pipeline",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    generate_module = ModuleType("aieng.advanced_rag.pipeline.generate")

    class FakeChatCompleter:
        def __init__(self, client: Any, model: str, **kwargs: Any) -> None:
            observed["model"] = model
            observed["completer_kwargs"] = kwargs

        def __call__(self, prompt: str) -> str:
            observed["prompt"] = prompt
            if api_error:
                raise FakeOpenAIError("request failed")
            if timeout_error:
                raise TimeoutError("request timed out")
            return completion

    generate_module.ChatCompleter = FakeChatCompleter
    monkeypatch.setitem(
        sys.modules, "aieng.advanced_rag.pipeline.generate", generate_module
    )

    proxy_module = ModuleType("aieng.advanced_rag.proxy")

    def resolve_api_key() -> str:
        if missing_key:
            raise FakeMissingProxyKeyError("missing proxy key")
        return "test-key"

    def resolve_base_url() -> str:
        return "https://proxy.invalid"

    proxy_module.resolve_api_key = resolve_api_key
    proxy_module.resolve_base_url = resolve_base_url
    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.proxy", proxy_module)
    observed["missing_key_error"] = FakeMissingProxyKeyError
    return observed


@pytest.fixture
def llm_call_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load the module with a test config before the shared config branch lands."""
    config = ModuleType("project.config")
    config.LLM_MAX_TOKENS = 512
    config.LLM_MODEL = "Qwen3_6-35B-A3B"
    config.LLM_TIMEOUT_SECONDS = 30
    monkeypatch.setitem(sys.modules, "project.config", config)

    spec = importlib.util.spec_from_file_location(
        "project.pipeline.llm_test", MODULE_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("wrapped", [False, True])
def test_parser_extracts_json_with_braces_inside_answer(
    llm_call_module: Any,
    wrapped: bool,
) -> None:
    """Direct and wrapped JSON parse correctly when the answer contains braces."""
    response = json.dumps(
        {
            "answer": "Use {A} format.",
            "citations": [1],
            "not_stated": False,
        }
    )
    if wrapped:
        response = f"Result: ```json\n{response}\n```"

    result = llm_call_module.parse_grounded_response(
        response,
        ["policy::0001"],
    )

    assert result.answer == "Use {A} format."
    assert result.citations == ("policy::0001",)
    assert result.not_stated is False


@pytest.mark.parametrize(
    "citations",
    [[1.9], ["1"], [True], ["invalid"], [1, 1.9]],
)
def test_parser_abstains_on_non_integer_citations(
    llm_call_module: Any,
    citations: list[object],
) -> None:
    """Malformed citation types are never coerced into valid source numbers."""
    response = (
        '{"answer":"Unsupported claim","citations":'
        f"{json.dumps(citations)},"
        '"not_stated":false}'
    )

    result = llm_call_module.parse_grounded_response(response, ["policy::0001"])

    assert result.answer == ""
    assert result.citations == ()
    assert result.not_stated is True


def test_parser_keeps_valid_citations_and_reports_out_of_range_numbers(
    llm_call_module: Any,
) -> None:
    """A real citation remains usable while an out-of-range number is dropped."""
    result = llm_call_module.parse_grounded_response(
        '{"answer":"Supported","citations":[1,4],"not_stated":false}',
        ["policy::0001"],
    )

    assert result.answer == "Supported"
    assert result.citations == ("policy::0001",)
    assert result.dropped == (4,)


def test_parser_abstains_on_malformed_json(llm_call_module: Any) -> None:
    """Malformed model output produces the standard abstention state."""
    result = llm_call_module.parse_grounded_response(
        '{"answer":"Unclosed","citations":[1],"not_stated":false',
        ["policy::0001"],
    )

    assert result.answer == ""
    assert result.not_stated is True


def test_call_real_llm_returns_empty_result_for_empty_completion(
    llm_call_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The completer's empty-content result stays an abstention-safe empty string."""
    observed = _install_fake_llm_modules(monkeypatch)

    assert llm_call_module.call_real_llm("test prompt") == ""
    assert observed["client_closed"] is True
    assert observed["model"] == "Qwen3_6-35B-A3B"
    assert observed["completer_kwargs"] == {
        "max_tokens": 512,
        "temperature": 0.0,
        "disable_reasoning": True,
    }


def test_call_real_llm_trims_successful_reply(
    llm_call_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful replies are returned trimmed with metering-aware completion."""
    observed = _install_fake_llm_modules(monkeypatch, completion="  grounded  ")

    assert llm_call_module.call_real_llm("test prompt") == "grounded"
    assert observed["prompt"] == "test prompt"
    assert observed["client_kwargs"]["api_key"] == "test-key"
    assert observed["client_kwargs"]["base_url"] == "https://proxy.invalid"


@pytest.mark.parametrize("failure", ["api", "timeout"])
def test_call_real_llm_converts_request_failures_to_empty_result(
    llm_call_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """API failures and timeouts become an empty result instead of escaping."""
    observed = _install_fake_llm_modules(
        monkeypatch,
        api_error=failure == "api",
        timeout_error=failure == "timeout",
    )

    assert llm_call_module.call_real_llm("test prompt") == ""
    assert observed["client_closed"] is True


def test_call_real_llm_surfaces_missing_credentials(
    llm_call_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing credentials remain an explicit setup error, not a false abstention."""
    observed = _install_fake_llm_modules(monkeypatch, missing_key=True)

    with pytest.raises(observed["missing_key_error"], match="missing proxy key"):
        llm_call_module.call_real_llm("test prompt")

    assert "client_closed" not in observed


def test_call_real_llm_uses_the_model_and_limit_it_is_given(
    llm_call_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grader can call a different model with a larger token limit."""
    observed = _install_fake_llm_modules(monkeypatch, completion="{}")

    llm_call_module.call_real_llm("grade this", model="claude-sonnet-5-5", max_tokens=1024)
    assert observed["model"] == "claude-sonnet-5-5"
    assert observed["completer_kwargs"]["max_tokens"] == 1024
