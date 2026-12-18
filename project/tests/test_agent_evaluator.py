"""Regression tests for agent retrieval and baseline-compatible evaluation."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from project import config
from project.pipeline import answer as baseline_module
from project.pipeline import search as baseline_search
from project.pipeline.agent import agent as agent_module
from project.pipeline.agent import agent_evaluator, agent_tools
from project.pipeline.agent.agent import agent_answer
from project.pipeline.agent.agent_tools import GrepSearchTool, SearchResult
from project.pipeline.eval import evaluate


@pytest.fixture
def indexed_corpus(monkeypatch):
    """Provide indexed chunks and deterministic vectors without external models."""
    chunks = [
        {"chunk_id": "public.md::0000", "doc_id": "public.md", "audience": "Employee",
         "start": 0, "end": 10, "text": "first text"},
        {"chunk_id": "public.md::0001", "doc_id": "public.md", "audience": "Employee",
         "start": 10, "end": 20, "text": "gold chunk"},
        {"chunk_id": "secret.md::0000", "doc_id": "secret.md", "audience": "HR",
         "start": 0, "end": 10, "text": "secret gold"},
    ]

    class Embedder:
        def encode_queries(self, questions):
            return [[0.0, 1.0] if "secret" in questions[0] else [1.0, 0.0]]

    index = SimpleNamespace(
        chunks=chunks,
        vectors=np.array([[0.7, 0.1], [1.0, 0.2], [0.1, 1.0]]),
        embedder=Embedder(),
    )
    register = {
        "public.md": {"audience": "Employees"}, "secret.md": {"audience": "HR only"},
        "old.md": {"audience": "Employees"}, "draft.md": {"audience": "HR leadership"},
    }
    # The separate old-versions index (feature A): an old Employee policy, a leadership draft.
    old_label, draft_label = "Old version 1.0, replaced by public.md", "Draft version 0.2: not approved"
    old_index = SimpleNamespace(
        chunks=[
            {"chunk_id": "old.md::0000", "doc_id": "old.md", "audience": "Employee",
             "start": 0, "end": 10, "text": "old rule", "status": old_label, "register_status": "Superseded"},
            {"chunk_id": "old.md::0001", "doc_id": "old.md", "audience": "Employee",
             "start": 10, "end": 20, "text": "old detail", "status": old_label,
             "register_status": "Superseded"},
            {"chunk_id": "draft.md::0000", "doc_id": "draft.md", "audience": "HR leadership",
             "start": 0, "end": 10, "text": "draft proposal", "status": draft_label,
             "register_status": "Draft"},
        ],
        vectors=np.array([[0.9, 0.1], [0.2, 0.1], [1.0, 0.0]]),
        embedder=Embedder(),
    )
    monkeypatch.setattr(agent_tools, "get_old_index", lambda: old_index)
    monkeypatch.setattr(agent_evaluator, "get_index", lambda: index)
    monkeypatch.setattr(agent_evaluator, "load_register", lambda: register)
    monkeypatch.setattr(agent_tools, "get_index", lambda: index)
    monkeypatch.setattr(baseline_search, "get_index", lambda: index)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", False)
    monkeypatch.setattr(baseline_module, "USE_REAL_LLM", False)
    monkeypatch.setattr(config, "PIPELINE", "baseline")
    return index, register


def _row(query_id, question, doc_id, start, end, access):
    return {
        "query_id": query_id,
        "question": question,
        "reference": "answer",
        "kind": "single_hop",
        "evidence": [{"doc_id": doc_id, "start": start, "end": end}],
        "labels": {"asker": {"access_level": access}, "fact_groups": [[0]], "tags": []},
    }


def test_dense_arm_matches_baseline_scores_and_uses_gold_roles(indexed_corpus):
    """Dense and baseline score the same chunks, with HR-only and blocked cases."""
    index, register = indexed_corpus
    rows = [
        _row("public", "public question", "public.md", 10, 20, "Employees"),
        _row("allowed", "secret question", "secret.md", 0, 10, "HR only"),
        _row("blocked", "secret question", "secret.md", 0, 10, "Employees"),
    ]
    expected_records, expected = evaluate(rows, baseline_module.answer, index.chunks, register, k=5)

    records, summary = agent_evaluator._run_arm("dense", rows, index.chunks, register)

    assert [r["retrieved_ids"] for r in records] == [r["retrieved_ids"] for r in expected_records]
    assert [r["role"] for r in records] == ["Employee", "HR", "Employee"]
    assert [r["expected_status"] for r in records] == ["ANSWER", "ANSWER", "ABSTAIN"]
    assert summary["retrieval"] == expected["retrieval"]
    assert summary["reliability"] == expected["reliability"]
    assert summary["security"]["pass"] is True
    assert records[0]["tool_calls"] == 1
    assert records[1]["trace"][0]["evidence_ids"] == records[1]["retrieved_ids"]


def test_hybrid_rerank_arm_uses_reranked_scores_and_threshold(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    calls = []

    def retrieve(query, role, k):
        calls.append((query, role, k))
        return [{**index.chunks[1], "score": 0.9, "rrf_score": 0.04}]

    monkeypatch.setattr(agent_tools, "hybrid_retrieve", retrieve)
    result = agent_answer("gold question", "Employee", "hybrid-rerank")

    assert calls == [("gold question", "Employee", config.TOP_K)]
    assert result["status"] == "answered"
    assert result["retrieved_ids"] == ["public.md::0001"]
    assert result["trace"][0]["tool"] == "hybrid_rerank"
    assert result["top_score"] == 0.9

    session = agent_tools.AgentToolSession("Employee", "hybrid-rerank", max_tool_calls=1)
    match = session.hybrid_rerank_search("gold question")["matches"][0]
    assert match["chunk_id"] == "public.md::0001"
    assert match["score"] == 0.9
    assert match["rrf_score"] == 0.04

    monkeypatch.setattr(
        agent_tools,
        "hybrid_retrieve",
        lambda query, role, k: [{**index.chunks[1], "score": config.RERANK_THRESHOLD - 0.01,
                                "rrf_score": 0.04}],
    )
    live_below_cutoff = agent_tools.AgentToolSession(
        "Employee", "hybrid-rerank", max_tool_calls=1
    ).hybrid_rerank_search("weak question")
    assert live_below_cutoff["matches"] == []
    assert live_below_cutoff["total_hits"] == 0

    below_cutoff = agent_answer("weak question", "Employee", "hybrid-rerank")
    assert below_cutoff["status"] == "idk"
    assert below_cutoff["llm_called"] is False


def test_grep_returns_real_indexed_chunks_and_filters_permissions(indexed_corpus):
    """A same-document wrong chunk is not counted as gold evidence."""
    index, register = indexed_corpus
    employee_hits = GrepSearchTool(role="Employee").search("first").hits
    assert [hit["chunk_id"] for hit in employee_hits] == ["public.md::0000"]
    assert GrepSearchTool(role="Employee").search("secret").hits == []
    assert GrepSearchTool(role="HR").search("secret").hits[0]["chunk_id"] == "secret.md::0000"

    rows = [_row("public", "first", "public.md", 10, 20, "Employees")]
    records, _ = evaluate(rows, lambda question, role: agent_answer(question, role, "grep"),
                          index.chunks, register, k=5, pipeline="agent", max_tool_calls=1)
    assert records[0]["retrieval_scores"]["rate_at_k"] == 0
    assert records[0]["unknown_evidence_ids"] == []


def test_grep_regex_filters_before_matching_and_reports_total(indexed_corpus):
    employee = GrepSearchTool(role="Employee", k=1).search(r"gold|secret")
    hr = GrepSearchTool(role="HR", k=1).search(r"gold|secret")

    assert employee.total_hits == 1
    assert hr.total_hits == 2
    assert [hit["chunk_id"] for hit in employee.hits] == ["public.md::0001"]
    assert [hit["chunk_id"] for hit in hr.hits] == ["public.md::0001"]
    assert hr.hits[0]["line"] == 1
    assert "gold" in hr.hits[0]["preview"]
    assert hr.hits[0]["match_count"] == 1
    assert GrepSearchTool(role="HR").search(r"SECRET\s+gold").hits[0]["chunk_id"] == "secret.md::0000"


@pytest.mark.parametrize("pattern", ["", "["])
def test_grep_rejects_empty_or_invalid_patterns(indexed_corpus, pattern):
    with pytest.raises(ValueError):
        GrepSearchTool().search(pattern)


def test_grep_arm_selects_a_term_from_question(indexed_corpus):
    result = agent_answer("What is the gold policy?", "Employee", "grep")

    assert result["trace"][0]["query"] == "gold"
    assert result["retrieved_ids"] == ["public.md::0001"]
    assert result["tool_calls"] == 1


def test_every_tool_call_is_audited_even_if_not_in_final_results(indexed_corpus, monkeypatch):
    """An unauthorized intermediate result fails the baseline access audit."""
    index, register = indexed_corpus
    rows = [_row("public", "public question", "public.md", 10, 20, "Employees")]
    monkeypatch.setattr(agent_evaluator, "agent_answer", lambda question, role, arm: {
        "retrieved_ids": ["public.md::0001"],
        "status": "answered",
        "answer": "answer",
        "citations": ["public.md::0001"],
        "llm_called": False,
        "tool_calls": 2,
        "retrieval_calls": 2,
        "trace": [
            {"type": "retrieval", "evidence_ids": ["secret.md::0000"]},
            {"type": "retrieval", "evidence_ids": ["public.md::0001"]},
        ],
    })
    records, summary = agent_evaluator._run_arm("dense", rows, index.chunks, register)
    assert records[0]["access_violation"] is True
    assert summary["security"]["pass"] is False


@pytest.mark.parametrize("require_complete_answer", [False, True])
def test_saved_arm_run_uses_standard_artifacts(indexed_corpus, monkeypatch, tmp_path, require_complete_answer):
    """Persist the shared evaluator's scores, traces and setup for an arm."""
    rows = [_row("public", "public question", "public.md", 10, 20, "Employees")]
    monkeypatch.setattr(agent_evaluator, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(agent_evaluator, "sha256_file", lambda path: "dataset-hash")
    monkeypatch.setattr(agent_evaluator, "sha256_directory", lambda path, files: "corpus-hash")
    monkeypatch.setattr(agent_module, "AGENT_REQUIRE_COMPLETE_ANSWER", require_complete_answer)
    monkeypatch.setattr(agent_module, "AGENT_STRICT_ANSWER", not require_complete_answer)

    results = agent_evaluator.evaluate_all_arms(arms=["dense"], questions=rows, save_to_runs=True)

    run_dir = next(tmp_path.iterdir())
    assert {file.name for file in run_dir.iterdir()} == {
        "per_question.csv", "traces.jsonl", "summary.json", "summary.txt", "setup.json"
    }
    assert results["dense"]["retrieval"]["rate_at_k"] == 1
    assert '"rate_at_k"' in (run_dir / "summary.json").read_text(encoding="utf-8")
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))[
        "agent_require_complete_answer"
    ] is require_complete_answer
    assert json.loads((run_dir / "setup.json").read_text(encoding="utf-8"))[
        "agent_require_complete_answer"
    ] is require_complete_answer
    for name in ("summary.json", "setup.json"):
        saved = json.loads((run_dir / name).read_text(encoding="utf-8"))
        assert saved["agent_strict_answer"] is (not require_complete_answer)


def test_real_agent_uses_model_selected_queries_and_tracks_all_hits(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus

    def search(self, query):
        chunk = index.chunks[0 if query == "first query" else 1]
        score = 0.8 if query == "first query" else 0.9
        return SearchResult(query, "dense", [{**chunk, "score": score}], 1, "dense")

    def run(question, session):
        session.dense_search("first query")
        session.dense_search("reworded query")
        return SimpleNamespace(
            final_text='{"answer":"found","citations":[2],"not_stated":false}',
            text="", model_calls=3,
        )

    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", search)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    result = agent_answer("question", "Employee", "dense")

    searches = [event for event in result["trace"] if event["type"] == "retrieval"]
    assert [event["query"] for event in searches] == ["first query", "reworded query"]
    assert result["retrieved_ids"] == ["public.md::0000", "public.md::0001"]
    assert result["top_score"] == 0.9
    assert result["citations"] == ["public.md::0001"]
    assert result["model_calls"] == 3


def test_agent_tools_scope_and_open_enforce_access(indexed_corpus):
    session = agent_tools.AgentToolSession("Employee", "dense-grep-open", max_tool_calls=3)
    assert session.dense_search("public")["matches"]
    assert session.grep_search("secret")["matches"] == []
    assert session.open_chunk(99)["error"]
    assert "secret.md::0000" not in session.sources
    assert session.dense_search("public")["error"]
    assert session.calls == 3


def test_grep_and_open_recheck_employee_manager_hr_access(indexed_corpus):
    index, _ = indexed_corpus
    index.chunks.append({
        "chunk_id": "manager.md::0000", "doc_id": "manager.md", "audience": "Manager",
        "start": 0, "end": 10, "text": "secret manager",
    })
    for role, expected in [
        ("Employee", set()),
        ("Manager", {"manager.md::0000"}),
        ("HR", {"manager.md::0000", "secret.md::0000"}),
    ]:
        session = agent_tools.AgentToolSession(role, "grep-open", max_tool_calls=3)
        matches = session.grep_search("secret")["matches"]
        assert {hit["chunk_id"] for hit in matches} == expected
        for hit in matches:
            assert session.open_chunk(hit["source"])["chunk_id"] in expected

    session = agent_tools.AgentToolSession("Employee", "grep-open", max_tool_calls=1)
    session.sources["secret.md::0000"] = 1
    with pytest.raises(ValueError, match="no longer available"):
        session.open_chunk(1)


def test_agent_tools_restrict_leadership_documents(indexed_corpus):
    """Only HR leadership can retrieve and open leadership-only chunks."""
    index, _ = indexed_corpus
    index.chunks.append({
        "chunk_id": "leadership.md::0000", "doc_id": "leadership.md", "audience": "HR leadership",
        "start": 0, "end": 10, "text": "leadership",
    })
    index.vectors = np.vstack([index.vectors, [1.0, 0.1]])
    assert GrepSearchTool(role="HR").search("leadership").hits == []
    assert all(hit["doc_id"] != "leadership.md" for hit in agent_tools.DenseSearchTool(role="HR").search("q").hits)
    session = agent_tools.AgentToolSession("HR leadership", "grep-open", max_tool_calls=2)
    hit = session.grep_search("leadership")["matches"][0]
    assert hit["chunk_id"] == "leadership.md::0000"
    assert session.open_chunk(hit["source"])["chunk_id"] == hit["chunk_id"]


def test_agent_dense_threshold_and_grep_open_guards(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    session = agent_tools.AgentToolSession("Employee", "grep-open", max_tool_calls=3)
    matches = session.grep_search("gold")["matches"]
    assert matches[0]["chunk_id"] == "public.md::0001"
    assert session.open_chunk(matches[0]["source"])["text"] == "gold chunk"
    assert "already been opened" in session.open_chunk(matches[0]["source"])["note"]

    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", lambda self, query: SearchResult(
        query, "dense", [{**index.chunks[0], "score": 0.1}], 1, "dense"
    ))
    dense = agent_tools.AgentToolSession("Employee", "dense", max_tool_calls=1)
    assert dense.dense_search("weak")["matches"] == []
    assert dense.sources == {}
    assert dense.trace[0]["evidence_ids"] == ["public.md::0000"]


def _prose_agent(monkeypatch, index, final_text):
    """Run the real-agent path with one search and a fixed final reply."""
    def search(self, query):
        return SearchResult(query, "dense", [{**index.chunks[1], "score": 0.9}], 1, "dense")

    def run(question, session):
        session.dense_search("query")
        return SimpleNamespace(final_text=final_text, text="", model_calls=2)

    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", search)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)


def test_a_prose_final_reply_is_restated_as_json_not_dropped(indexed_corpus, monkeypatch):
    """The model sometimes answers in prose after a search; that answer must count."""
    index, _ = indexed_corpus
    _prose_agent(monkeypatch, index, "It is **8 hours**.\n\n**Citations:**\n- Source 1: gold chunk")
    prompts = []

    def repair(prompt):
        prompts.append(prompt)
        return '{"answer": "It is 8 hours.", "citations": [1], "not_stated": false}'

    monkeypatch.setattr(agent_module, "call_real_llm", repair)
    result = agent_answer("How many hours?", "Employee", "dense")

    assert result["status"] == "answered"
    assert result["answer"] == "It is 8 hours."
    assert result["citations"] == ["public.md::0001"]
    assert result["model_calls"] == 3  # the loop's 2 and the repair call
    assert len(prompts) == 1 and "It is **8 hours**." in prompts[0] and "from 1 to 1" in prompts[0]
    final = result["trace"][-1]
    assert final["type"] == "final_reply" and final["format_repair"] is True
    assert final["text"].startswith("It is **8 hours**.")


def test_a_json_final_reply_makes_no_repair_call(indexed_corpus, monkeypatch):
    """A reply already in JSON is parsed as it is, with no extra model call."""
    index, _ = indexed_corpus
    _prose_agent(monkeypatch, index, '{"answer": "found", "citations": [1], "not_stated": false}')
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt: pytest.fail("no repair expected"))
    result = agent_answer("question", "Employee", "dense")

    assert result["status"] == "answered" and result["model_calls"] == 2
    assert result["trace"][-1]["format_repair"] is False


@pytest.mark.parametrize(
    "repaired",
    [
        "",  # the repair call failed
        "Still prose.",  # no JSON again
        '{"answer": "", "citations": [], "not_stated": true}',  # the draft had no answer
        '{"answer": "made up", "citations": [7], "not_stated": false}',  # a source never shown
    ],
)
def test_a_repair_that_gives_no_valid_cited_answer_is_i_dont_know(indexed_corpus, monkeypatch, repaired):
    """The repair never bypasses the citation check: no valid citation, no answer."""
    index, _ = indexed_corpus
    _prose_agent(monkeypatch, index, "Some prose answer.")
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt: repaired)
    result = agent_answer("question", "Employee", "dense")

    assert result["status"] == "idk" and result["citations"] == []
    assert result["answer"] == config.IDK_ANSWER


def test_no_repair_call_when_no_source_was_shown(indexed_corpus, monkeypatch):
    """Without a source no citation can be valid, so a repair call would be wasted."""
    def run(question, session):
        return SimpleNamespace(final_text="I could not find it.", text="", model_calls=1)

    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    monkeypatch.setattr(agent_module, "call_real_llm", lambda prompt: pytest.fail("no repair expected"))
    assert agent_answer("question", "Employee", "dense")["status"] == "idk"


def test_agent_rejects_answer_citing_unopened_preview(indexed_corpus, monkeypatch):
    def run(question, session):
        session.grep_search("gold")
        return SimpleNamespace(
            final_text='{"answer":"found","citations":[1],"not_stated":false}',
            text="", model_calls=2,
        )

    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    assert agent_answer("gold", "Employee", "grep-open")["status"] == "idk"


def test_answer_dispatches_agent_with_configured_role_and_arm(monkeypatch):
    monkeypatch.setattr(config, "PIPELINE", "agentic")
    monkeypatch.setattr(config, "AGENT_ARM", "dense-grep-open")
    monkeypatch.setattr(agent_module, "agent_answer", lambda question, role, arm: {
        "question": question, "role": role, "arm": arm,
    })
    assert baseline_module.answer("question", "HR") == {
        "question": "question", "role": "HR", "arm": "dense-grep-open",
    }


def test_agentic_rejects_disabling_its_threshold(monkeypatch):
    """Reject disabling a cutoff the agent's tools still enforce."""
    monkeypatch.setattr(config, "PIPELINE", "agentic")
    with pytest.raises(ValueError, match="use_threshold=False"):
        baseline_module.answer("question", "Employee", use_threshold=False)


@pytest.mark.parametrize("enabled", [False, True])
def test_complete_answer_rule_is_optional_and_applies_at_budget_limit(indexed_corpus, monkeypatch, enabled):
    class FakeLoop:
        def __init__(self, tools, **options):
            for key in ("instruction", "budget_message"):
                assert ("do not give a partial answer" in options[key]) is enabled
                if enabled:
                    assert "every part of the question" in options[key]
                    assert "citations to []" in options[key]

        async def arun(self, question):
            return SimpleNamespace(
                final_text='{"answer":"","citations":[],"not_stated":true}',
                text="", model_calls=1,
            )

    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", SimpleNamespace(AgentLoop=FakeLoop))
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "AGENT_REQUIRE_COMPLETE_ANSWER", enabled)
    result = agent_answer("Who approves and how long does it take?", "Employee", "hybrid-rerank")
    assert result["status"] == "idk"
    assert result["citations"] == []


@pytest.mark.parametrize("arm,expected", [
    ("dense", {"dense_search"}),
    ("grep", {"grep_search"}),
    ("grep-open", {"grep_search", "open_chunk"}),
    ("dense-grep-open", {"dense_search", "grep_search", "open_chunk"}),
    ("hybrid-rerank", {"hybrid_rerank_search"}),
    ("dense-around", {"dense_search", "read_around"}),
    ("dense-around-old", {"dense_search", "read_around", "search_old_versions"}),
    ("dense-around-old-drafts", {"dense_search", "read_around", "search_old_versions"}),
    ("dense-around-drafts", {"dense_search", "read_around"}),
])
def test_real_agent_loop_receives_only_arm_tools_and_limits(indexed_corpus, monkeypatch, arm, expected):
    index, _ = indexed_corpus
    if arm == "hybrid-rerank":
        monkeypatch.setattr(
            agent_tools,
            "hybrid_retrieve",
            lambda query, role, k: [{**index.chunks[1], "score": 0.9, "rrf_score": 0.04}],
        )

    class FakeLoop:
        def __init__(self, tools, **options):
            self.tools = {tool.__name__: tool for tool in tools}
            assert set(self.tools) == expected
            assert options["max_model_calls"] == 4
            assert options["on_limit"] == "answer"
            assert options["max_prompt_tokens"] == 60000
            assert options["cache"] is False
            assert bool(options["read_first"]) == ("open_chunk" in expected)

        async def arun(self, question):
            if "dense_search" in self.tools:
                self.tools["dense_search"]("public")
            if "grep_search" in self.tools:
                matches = self.tools["grep_search"]("gold")["matches"]
            elif "hybrid_rerank_search" in self.tools:
                matches = self.tools["hybrid_rerank_search"]("gold")["matches"]
            else:
                matches = [{"source": 1}]
            if "open_chunk" in self.tools:
                self.tools["open_chunk"](matches[0]["source"])
            source = matches[0]["source"]
            return SimpleNamespace(
                final_text=json.dumps({"answer": "found", "citations": [source], "not_stated": False}),
                text="", model_calls=4,
            )

    module = SimpleNamespace(AgentLoop=FakeLoop)
    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", module)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    result = agent_answer("gold", "Employee", arm)
    assert result["status"] == "answered"
    assert result["tool_calls"] <= 3
    assert all(not chunk_id.startswith("secret") for chunk_id in result["retrieved_ids"])


def test_tool_output_cap_and_broad_grep_guard(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    index.chunks[0]["text"] = "a" * 30000
    session = agent_tools.AgentToolSession("Employee", "grep-open", max_tool_calls=3)
    monkeypatch.setattr(session.grep, "search", lambda pattern, **kwargs: SearchResult(
        pattern, "grep", [], 201, "grep"
    ))
    assert "narrow" in session.grep_search("a")["note"]
    session.sources["public.md::0000"] = 1
    opened = session.open_chunk(1)
    assert len(json.dumps(opened)) <= 16000
    assert "truncated" in opened["note"].lower()


def test_reference_loop_makes_model_selected_retry_without_network(indexed_corpus, monkeypatch):
    pytest.importorskip("google.adk")
    from aieng.advanced_rag.agents.loop import AgentLoop

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            count = sum(message.get("role") == "tool" for message in body["messages"])
            if count < 2:
                message = {
                    "role": "assistant", "content": None,
                    "tool_calls": [{
                        "id": f"call_{count}", "type": "function",
                        "function": {
                            "name": "dense_search",
                            "arguments": json.dumps({"query": "secret" if count == 0 else "public"}),
                        },
                    }],
                }
                finish = "tool_calls"
            else:
                message = {"role": "assistant", "content": json.dumps({
                    "answer": "found", "citations": [1], "not_stated": False,
                })}
                finish = "stop"
            payload = json.dumps({
                "id": "test", "object": "chat.completion", "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original_init = AgentLoop.__init__

    def init_local(self, tools, **kwargs):
        kwargs["base_url"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
        kwargs["api_key"] = "test-key-not-real"
        original_init(self, tools, **kwargs)

    monkeypatch.setattr(AgentLoop, "__init__", init_local)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    try:
        result = agent_answer("question", "Employee", "dense")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert [event["query"] for event in result["trace"] if event["type"] == "retrieval"] == ["secret", "public"]
    assert result["trace"][-1]["type"] == "final_reply"
    assert result["trace"][0]["evidence_ids"] == ["public.md::0001", "public.md::0000"]
    assert result["retrieved_ids"][0] == "public.md::0001"
    assert result["status"] == "answered"
    assert result["model_calls"] == 3
    assert all("secret.md::0000" not in json.dumps(request) for request in requests)


def _add_third_public_chunk(index, audience="Employee"):
    index.chunks.append({
        "chunk_id": "public.md::0002", "doc_id": "public.md", "audience": audience,
        "start": 20, "end": 30, "text": "third text",
    })


def test_read_around_shows_both_neighbours_as_new_citable_sources(indexed_corpus):
    index, _ = indexed_corpus
    _add_third_public_chunk(index)
    session = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=3)
    session.sources["public.md::0001"] = 1
    result = session.read_around(1)
    assert [(item["position"], item["source"], item["text"]) for item in result["passages"]] == [
        ("before", 2, "first text"), ("after", 3, "third text"),
    ]
    assert session.sources == {"public.md::0001": 1, "public.md::0000": 2, "public.md::0002": 3}
    assert session.trace[-1]["evidence_ids"] == ["public.md::0000", "public.md::0002"]
    assert session.calls == 1 and session.retrieval_calls == 0


def test_read_around_at_a_document_edge_and_beside_seen_passages(indexed_corpus):
    session = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=3)
    session.sources.update({"public.md::0000": 1, "public.md::0001": 2})
    result = session.read_around(1)
    # No chunk before the first one; the one after was already shown, so no text again.
    assert result["passages"] == [{"source": 2, "position": "after", "note": "Already shown above."}]
    assert session.trace[-1]["evidence_ids"] == []
    assert session.read_around(2)["passages"][0]["position"] == "before"


def test_read_around_hides_passages_the_role_cannot_see(indexed_corpus):
    index, _ = indexed_corpus
    _add_third_public_chunk(index, audience="HR")
    employee = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=3)
    employee.sources["public.md::0001"] = 1
    result = employee.read_around(1)
    assert [item["position"] for item in result["passages"]] == ["before"]
    assert "public.md::0002" not in employee.sources
    assert "public.md::0002" not in json.dumps(result)
    hr = agent_tools.AgentToolSession("HR", "dense-around", max_tool_calls=3)
    hr.sources["public.md::0001"] = 1
    assert [item["position"] for item in hr.read_around(1)["passages"]] == ["before", "after"]

    stale = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=3)
    stale.sources["secret.md::0000"] = 1
    with pytest.raises(ValueError, match="no longer available"):
        stale.read_around(1)


def test_read_around_needs_a_shown_source_and_counts_against_the_budget(indexed_corpus):
    session = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=2)
    assert "not returned by a search" in session.read_around(1)["error"]
    session.sources["public.md::0000"] = 1
    assert session.read_around(1)["passages"]
    assert "budget exhausted" in session.read_around(1)["error"]
    assert session.trace[-1]["type"] == "tool_limit"


def test_agent_can_cite_a_passage_only_read_around_showed(indexed_corpus, monkeypatch):
    index, _ = indexed_corpus
    _add_third_public_chunk(index)

    def search(self, query):
        return SearchResult(query, "dense", [{**index.chunks[1], "score": 0.9}], 1, "dense")

    def run(question, session):
        session.dense_search("query")
        session.read_around(1)
        return SimpleNamespace(
            final_text='{"answer":"found","citations":[3],"not_stated":false}', text="", model_calls=3,
        )

    monkeypatch.setattr(agent_tools.DenseSearchTool, "search", search)
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    result = agent_answer("question", "Employee", "dense-around")
    assert result["status"] == "answered"
    assert result["citations"] == ["public.md::0002"]
    assert result["retrieved_ids"] == ["public.md::0001", "public.md::0000", "public.md::0002"]
    assert result["tool_calls"] == 2 and result["retrieval_calls"] == 1


@pytest.mark.parametrize("strict", [False, True])
def test_strict_answer_rules_reach_the_agent_only_when_enabled(indexed_corpus, monkeypatch, strict):
    seen = {}

    class FakeLoop:
        def __init__(self, tools, **options):
            seen.update(options)

        async def arun(self, question):
            return SimpleNamespace(final_text="", text="", model_calls=1)

    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", SimpleNamespace(AgentLoop=FakeLoop))
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "AGENT_STRICT_ANSWER", strict)
    agent_answer("question", "Employee", "dense-around")
    for key in ("instruction", "budget_message"):
        assert (agent_module.STRICT_ANSWER_RULES in seen[key]) is strict
    assert seen["instruction"].rstrip().endswith('"not_stated": false}.')


# --- Feature A: old and draft policies (arm dense-around-old) -----------------------


def test_the_default_arm_is_hybrid_rerank_and_other_arms_never_load_old_versions(monkeypatch):
    assert config.AGENT_ARM == "hybrid-rerank"
    monkeypatch.setattr(agent_tools, "get_old_index", lambda: pytest.fail("old index loaded"))
    for arm in ("dense", "grep", "grep-open", "dense-grep-open", "dense-around", "hybrid-rerank"):
        assert agent_tools.old_version_chunks(arm) == []


def test_search_old_versions_never_shows_an_employee_a_draft(indexed_corpus):
    employee = agent_tools.AgentToolSession("Employee", "dense-around-old", max_tool_calls=3)
    result = employee.search_old_versions("vacation")
    assert [m["chunk_id"] for m in result["matches"]] == ["old.md::0000", "old.md::0001"]
    assert "draft" not in json.dumps(result)
    leadership = agent_tools.AgentToolSession("HR leadership", "dense-around-old", max_tool_calls=3)
    assert leadership.search_old_versions("vacation")["matches"][0]["chunk_id"] == "draft.md::0000"


def test_old_version_results_are_labelled_citable_and_audited(indexed_corpus):
    session = agent_tools.AgentToolSession("HR leadership", "dense-around-old", max_tool_calls=3)
    match = session.search_old_versions("vacation")["matches"][0]
    # The label comes before the text, so the model reads it first.
    assert list(match) == ["source", "chunk_id", "document_status", "text", "score"]
    assert match["document_status"] == "Draft version 0.2: not approved"
    assert session.sources["draft.md::0000"] == match["source"] == 1
    assert session.trace[-1]["tool"] == "old_versions"
    assert session.trace[-1]["evidence_ids"] == ["draft.md::0000", "old.md::0000", "old.md::0001"]
    assert session.calls == 1 and session.retrieval_calls == 1


def test_search_old_versions_keeps_the_threshold_and_the_budget(indexed_corpus):
    session = agent_tools.AgentToolSession("HR leadership", "dense-around-old", max_tool_calls=1)
    # "secret" queries embed as [0, 1]: every old chunk scores far below THRESHOLD.
    assert session.search_old_versions("secret") == {"matches": [], "total_hits": 0}
    assert session.sources == {}
    assert "budget exhausted" in session.search_old_versions("vacation")["error"]


def test_read_around_reads_on_in_an_old_document_and_rechecks_access(indexed_corpus):
    session = agent_tools.AgentToolSession("Employee", "dense-around-old", max_tool_calls=3)
    session.search_old_versions("vacation")
    session.sources.pop("old.md::0001")  # pretend only the first passage was shown
    passage = session.read_around(1)["passages"][0]
    assert (passage["position"], passage["chunk_id"]) == ("after", "old.md::0001")
    assert passage["document_status"] == "Old version 1.0, replaced by public.md"

    stale = agent_tools.AgentToolSession("Employee", "dense-around-old", max_tool_calls=3)
    stale.sources["draft.md::0000"] = 1
    with pytest.raises(ValueError, match="no longer available"):
        stale.read_around(1)
    # An arm without old versions doesn't know old chunks at all.
    plain = agent_tools.AgentToolSession("Employee", "dense-around", max_tool_calls=3)
    plain.sources["old.md::0000"] = 1
    with pytest.raises(ValueError, match="no longer available"):
        plain.read_around(1)


def test_agent_can_cite_an_old_version_and_the_eval_maps_it(indexed_corpus, monkeypatch):
    index, register = indexed_corpus

    def run(question, session):
        session.search_old_versions(question)
        return SimpleNamespace(
            final_text='{"answer":"it was 6 weeks","citations":[1],"not_stated":false}', text="", model_calls=2,
        )

    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    result = agent_answer("old rule", "Employee", "dense-around-old")
    assert result["status"] == "answered" and result["citations"] == ["old.md::0000"]

    rows = [_row("old", "old rule", "old.md", 0, 10, "Employees")]
    chunks = [*index.chunks, *agent_tools.old_version_chunks("dense-around-old")]
    records, summary = agent_evaluator._run_arm("dense-around-old", rows, chunks, register)
    assert records[0]["gold_chunk_ids"] == ["old.md::0000"]
    assert records[0]["unknown_evidence_ids"] == []
    assert records[0]["retrieval_scores"]["rate_at_k"] == 1
    assert summary["security"]["pass"] is True
    # Without the old chunks the eval could neither place nor credit them.
    records, _ = agent_evaluator._run_arm("dense-around-old", rows, index.chunks, register)
    assert records[0]["gold_chunk_ids"] == []
    assert "old.md::0000" in records[0]["unknown_evidence_ids"]


@pytest.mark.parametrize("arm", ["dense-around", "dense-around-old"])
def test_old_version_rules_reach_only_the_old_versions_arm(indexed_corpus, monkeypatch, arm):
    seen = {}

    class FakeLoop:
        def __init__(self, tools, **options):
            seen.update(options)

        async def arun(self, question):
            return SimpleNamespace(final_text="", text="", model_calls=1)

    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", SimpleNamespace(AgentLoop=FakeLoop))
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    agent_answer("question", "Employee", arm)
    assert (agent_module.OLD_VERSIONS_RULES in seen["instruction"]) is (arm == "dense-around-old")


# --- Feature A, step 2: drafts attached to dense search (arm dense-around-old-drafts) ---


def test_dense_search_attaches_a_matching_draft_as_a_labelled_citable_source(indexed_corpus):
    session = agent_tools.AgentToolSession("HR leadership", "dense-around-old-drafts", max_tool_calls=3)
    result = session.dense_search("vacation")
    assert [m["chunk_id"] for m in result["matches"]][:1] == ["public.md::0001"]
    (draft,) = result["drafts"]
    assert draft["chunk_id"] == "draft.md::0000"
    assert draft["document_status"] == "Draft version 0.2: not approved"
    assert "not approved" in result["drafts_note"].lower()
    assert session.sources["draft.md::0000"] == draft["source"] == len(result["matches"]) + 1
    assert session.trace[-1]["type"] == "drafts_attached"
    assert session.trace[-1]["evidence_ids"] == ["draft.md::0000"]
    assert session.calls == 1 and session.retrieval_calls == 1  # no extra tool call
    # Shown once only: the next search doesn't attach it again.
    assert "drafts" not in session.dense_search("vacation again")


def test_no_drafts_for_other_roles_other_arms_or_weak_matches(indexed_corpus):
    for role in ("Employee", "Manager", "HR"):
        session = agent_tools.AgentToolSession(role, "dense-around-old-drafts", max_tool_calls=3)
        result = session.dense_search("vacation")
        assert "drafts" not in result and "draft.md" not in json.dumps(result)
        assert not any(event["type"] == "drafts_attached" for event in session.trace)
    plain = agent_tools.AgentToolSession("HR leadership", "dense-around-old", max_tool_calls=3)
    assert "drafts" not in plain.dense_search("vacation")
    weak = agent_tools.AgentToolSession("HR leadership", "dense-around-old-drafts", max_tool_calls=3)
    assert "drafts" not in weak.dense_search("secret")  # the draft scores 0.0, below THRESHOLD
    # Superseded documents never come along on their own.
    leadership = agent_tools.AgentToolSession("HR leadership", "dense-around-old-drafts", max_tool_calls=3)
    assert "old.md" not in json.dumps(leadership.dense_search("vacation"))


def test_agent_can_cite_an_attached_draft_and_the_eval_maps_it(indexed_corpus, monkeypatch):
    index, register = indexed_corpus

    def run(question, session):
        result = session.dense_search(question)
        number = result["drafts"][0]["source"]
        return SimpleNamespace(
            final_text=json.dumps({"answer": "No; a draft proposes it", "citations": [number], "not_stated": False}),
            text="", model_calls=2,
        )

    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    monkeypatch.setattr(agent_module, "_run_agent_loop", run)
    rows = [_row("draft", "vacation", "draft.md", 0, 10, "HR leadership")]
    chunks = [*index.chunks, *agent_tools.old_version_chunks("dense-around-old-drafts")]
    records, summary = agent_evaluator._run_arm("dense-around-old-drafts", rows, chunks, register)
    assert records[0]["citations"] == ["draft.md::0000"]
    assert records[0]["unknown_evidence_ids"] == []
    assert records[0]["tool_calls"] == 1
    assert summary["security"]["pass"] is True


@pytest.mark.parametrize("arm", ["dense-around-old", "dense-around-old-drafts"])
def test_draft_rules_reach_only_the_drafts_arm(indexed_corpus, monkeypatch, arm):
    seen = {}

    class FakeLoop:
        def __init__(self, tools, **options):
            seen.update(options)

        async def arun(self, question):
            return SimpleNamespace(final_text="", text="", model_calls=1)

    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", SimpleNamespace(AgentLoop=FakeLoop))
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    agent_answer("question", "Employee", arm)
    assert agent_module.OLD_VERSIONS_RULES in seen["instruction"]
    assert (agent_module.DRAFT_RULES in seen["instruction"]) is (arm == "dense-around-old-drafts")


# --- Feature A, step 3: drafts only, nothing else changed (arm dense-around-drafts) ---


def _prompt_seen(monkeypatch, arm):
    seen = {}

    class FakeLoop:
        def __init__(self, tools, **options):
            seen["tools"] = [(tool.__name__, tool.__doc__) for tool in tools]
            seen.update(options)

        async def arun(self, question):
            return SimpleNamespace(final_text="", text="", model_calls=1)

    monkeypatch.setitem(sys.modules, "aieng.advanced_rag.agents.loop", SimpleNamespace(AgentLoop=FakeLoop))
    monkeypatch.setattr(agent_module, "USE_REAL_LLM", True)
    agent_answer("question", "Employee", arm)
    return seen


def test_drafts_only_arm_gives_the_model_exactly_the_read_around_prompt(indexed_corpus, monkeypatch):
    assert _prompt_seen(monkeypatch, "dense-around-drafts") == _prompt_seen(monkeypatch, "dense-around")


@pytest.mark.parametrize("role", ["Employee", "Manager", "HR", "HR leadership"])
def test_without_a_matching_draft_results_equal_read_around(indexed_corpus, role):
    def results(arm):
        session = agent_tools.AgentToolSession(role, arm, max_tool_calls=3)
        # "secret" scores every draft 0.0, so none is attached.
        return [session.dense_search("secret"), session.dense_search("vacation") if role != "HR leadership" else None,
                session.read_around(1), session.trace, session.sources]

    assert results("dense-around-drafts") == results("dense-around")


def test_drafts_only_arm_attaches_a_draft_reads_around_it_and_the_eval_maps_it(indexed_corpus):
    session = agent_tools.AgentToolSession("HR leadership", "dense-around-drafts", max_tool_calls=3)
    draft = session.dense_search("vacation")["drafts"][0]
    assert draft["document_status"] == "Draft version 0.2: not approved"
    assert "error" not in session.read_around(draft["source"])
    assert [c["chunk_id"] for c in agent_tools.old_version_chunks("dense-around-drafts")][-1] == "draft.md::0000"
