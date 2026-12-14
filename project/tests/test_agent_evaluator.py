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
    register = {"public.md": {"audience": "Employees"}, "secret.md": {"audience": "HR only"}}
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


def test_saved_arm_run_uses_standard_artifacts(indexed_corpus, monkeypatch, tmp_path):
    """Persist the shared evaluator's scores, traces and setup for an arm."""
    rows = [_row("public", "public question", "public.md", 10, 20, "Employees")]
    monkeypatch.setattr(agent_evaluator, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(agent_evaluator, "sha256_file", lambda path: "dataset-hash")
    monkeypatch.setattr(agent_evaluator, "sha256_directory", lambda path, files: "corpus-hash")

    results = agent_evaluator.evaluate_all_arms(arms=["dense"], questions=rows, save_to_runs=True)

    run_dir = next(tmp_path.iterdir())
    assert {file.name for file in run_dir.iterdir()} == {
        "per_question.csv", "traces.jsonl", "summary.json", "summary.txt", "setup.json"
    }
    assert results["dense"]["retrieval"]["rate_at_k"] == 1
    assert '"rate_at_k"' in (run_dir / "summary.json").read_text(encoding="utf-8")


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


@pytest.mark.parametrize("arm,expected", [
    ("dense", {"dense_search"}),
    ("grep", {"grep_search"}),
    ("grep-open", {"grep_search", "open_chunk"}),
    ("dense-grep-open", {"dense_search", "grep_search", "open_chunk"}),
    ("dense-around", {"dense_search", "read_around"}),
])
def test_real_agent_loop_receives_only_arm_tools_and_limits(indexed_corpus, monkeypatch, arm, expected):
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
