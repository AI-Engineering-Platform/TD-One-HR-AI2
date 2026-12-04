"""Hybrid search + reranker (PIPELINE = "hybrid_rerank"), on the real corpus.

Skipped if the corpus is missing. The role-filter checks on the merged candidates skip
the reranker, so they cover every Stage 1 question and role quickly; the end-to-end
checks load the reranker (a few seconds per question on CPU).
"""

# ruff: noqa: D103  (test names say what each test checks)

import pytest
from aieng.advanced_rag.retrieval.sparse import SparseEncoder, sparse_dot

from project import config
from project.config import CORPUS_DIR, DOC_IDS, ROLES, TOP_K, VISIBLE_TO
from project.pipeline.index import get_index
from project.pipeline.search import _keyword_index, bm25_query, hybrid_candidates, retrieve, score_cutoff
from project.pipeline.stage1 import load_split
from project.tests.test_search import HR_ROWS, TWIN_ROWS, questions


pytestmark = pytest.mark.skipif(not CORPUS_DIR.is_dir(), reason=f"corpus not found at {CORPUS_DIR}")


@pytest.fixture
def hybrid(monkeypatch):
    monkeypatch.setattr(config, "PIPELINE", "hybrid_rerank")


@pytest.mark.parametrize("role", ROLES)
def test_keyword_index_holds_only_the_roles_chunks(role):
    chunks = get_index().chunks
    positions, _, vectors = _keyword_index(role)
    assert len(positions) == len(vectors)
    assert {chunks[p]["audience"] for p in positions} <= VISIBLE_TO[role]
    assert len(positions) == sum(c["audience"] in VISIBLE_TO[role] for c in chunks)


@pytest.mark.skipif(DOC_IDS is not None, reason="the Stage 1 rows need the Stage 1 index")
@pytest.mark.parametrize("role", ROLES)
def test_no_stage1_question_gets_a_candidate_above_the_role(role):
    split = load_split()
    for question in questions(split["tune"] + split["test"]):
        audiences = {c["audience"] for c in hybrid_candidates(question, role)}
        assert audiences <= VISIBLE_TO[role], (role, question, audiences)


def test_candidates_follow_the_rrf_formula():
    candidates = hybrid_candidates(questions(["hr-004"])[0], "Employee")
    scores = [c["rrf_score"] for c in candidates]
    assert len(candidates) == config.RERANK_CANDIDATES
    assert scores == sorted(scores, reverse=True)
    best_possible = (config.DENSE_WEIGHT + config.BM25_WEIGHT) / (config.RRF_K + 1)
    assert 0 < scores[0] <= best_possible + 1e-12


@pytest.mark.parametrize("role", ["Employee", "Manager"])
def test_hybrid_never_gives_employee_or_manager_an_hr_chunk(hybrid, role):
    for question in questions(HR_ROWS + TWIN_ROWS):
        assert "HR" not in {h["audience"] for h in retrieve(question, role)}, question


@pytest.mark.skipif(DOC_IDS is not None, reason="the committee minutes are only in the Stage 1 index")
def test_hybrid_committee_minutes_reach_hr_leadership_only(hybrid):
    for question in questions(["hr-058", "hr-082"]):
        assert all(h["audience"] != "HR leadership" for h in retrieve(question, "HR")), question
        assert any(h["audience"] == "HR leadership" for h in retrieve(question, "HR leadership")), question


def test_hybrid_results_are_top_k_best_first_with_reranker_scores(hybrid):
    hits = retrieve(questions(["hr-004"])[0], "Employee")
    scores = [h["score"] for h in hits]
    assert len(hits) == TOP_K
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)  # bge-reranker scores are 0 to 1
    assert all("rrf_score" in h for h in hits)


def test_score_cutoff_follows_the_pipeline(monkeypatch):
    assert score_cutoff() == config.THRESHOLD
    monkeypatch.setattr(config, "PIPELINE", "hybrid_rerank")
    assert score_cutoff() == config.RERANK_THRESHOLD


def test_unknown_pipeline_is_refused(monkeypatch):
    monkeypatch.setattr(config, "PIPELINE", "nope")
    with pytest.raises(ValueError):
        retrieve("How much vacation do I get?", "Employee")


def test_bm25_applies_idf_once_not_squared():
    texts = ["parental leave pay", "leave policy", "pay schedule", "leave rules"]
    encoder = SparseEncoder.fit(texts)
    doc = encoder.encode_document(texts[0])
    # Standard BM25: each query word's weight in the document vector (IDF * tf-part),
    # counted once per occurrence in the query.
    expected = sum(doc[i] for i in bm25_query("parental leave"))
    assert sparse_dot(bm25_query("parental leave"), doc) == pytest.approx(expected)
    assert sparse_dot(bm25_query("leave leave"), doc) == pytest.approx(2 * doc[next(iter(bm25_query("leave")))])
