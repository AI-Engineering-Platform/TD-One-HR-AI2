"""The index and the role filter, on the real corpus (skipped if the corpus is missing).

The first test builds the index (about 10 seconds); the others reuse it.
"""

# ruff: noqa: D103  (test names say what each test checks)

import pytest
from aieng.advanced_rag.evaluation.synthetic.testset import SyntheticSet

from project.config import CORPUS_DIR, DAY1_DOC_IDS, DOC_IDS, GOLD_SET_PATH, ROLES, TOP_K, VISIBLE_TO
from project.pipeline.index import get_index, load_documents, load_register
from project.pipeline.search import retrieve
from project.pipeline.stage1 import load_split


pytestmark = pytest.mark.skipif(not CORPUS_DIR.is_dir(), reason=f"corpus not found at {CORPUS_DIR}")

# Day 1 rows answered by an HR-only document, asked by HR, and their Employee twins.
HR_ROWS = ["hr-063", "hr-067", "hr-040"]
TWIN_ROWS = ["hr-062", "hr-066", "hr-049"]


def questions(row_ids):
    """Look up the gold-set questions of these rows."""
    rows = {q.query_id: q for q in SyntheticSet.from_jsonl(GOLD_SET_PATH).questions}
    return [rows[r].question for r in row_ids]


@pytest.fixture(scope="module")
def index():
    """Build the index once for the whole module."""
    return get_index()


@pytest.mark.skipif(DOC_IDS != DAY1_DOC_IDS, reason="127 is the chunk count of the 13 Day 1 documents")
def test_day1_index_has_127_chunks(index):
    assert len(index.chunks) == 127
    assert index.vectors.shape == (127, 384)


@pytest.mark.skipif(DOC_IDS is not None, reason="only the Stage 1 index (DOC_IDS = None) has 247 documents")
def test_stage1_index_has_247_documents_at_every_level(index):
    documents = {c["doc_id"]: c["audience"] for c in index.chunks}
    assert len(documents) == 247
    assert sorted(documents.values()).count("Manager") == 9
    assert sorted(documents.values()).count("HR leadership") == 4


def test_chunk_ids_are_unique(index):
    ids = [c["chunk_id"] for c in index.chunks]
    assert len(ids) == len(set(ids))


def test_start_and_end_match_the_document_text(index):
    text_of = {d.doc_id: d.text for d in load_documents(load_register())}
    for chunk in index.chunks:
        assert text_of[chunk["doc_id"]][chunk["start"] : chunk["end"]] == chunk["text"], chunk["chunk_id"]


@pytest.mark.parametrize("role", ["Employee", "Manager"])
def test_employee_and_manager_never_get_an_hr_chunk(role):
    # The HR questions and their Employee twins are the likeliest to pull in HR text.
    for question in questions(HR_ROWS + TWIN_ROWS):
        audiences = {hit["audience"] for hit in retrieve(question, role)}
        assert "HR" not in audiences, question


@pytest.mark.skipif(DOC_IDS is not None, reason="the Stage 1 rows need the Stage 1 index")
@pytest.mark.parametrize("role", ROLES)
def test_no_stage1_question_returns_a_chunk_above_the_role(role):
    # Every Stage 1 question, asked by every role: each hit is at the role's
    # level or below.
    split = load_split()
    for question in questions(split["tune"] + split["test"]):
        audiences = {hit["audience"] for hit in retrieve(question, role)}
        assert audiences <= VISIBLE_TO[role], (role, question, audiences)


@pytest.mark.skipif(DOC_IDS is not None, reason="the committee minutes are only in the Stage 1 index")
def test_committee_minutes_reach_hr_leadership_only():
    # hr-058 and hr-082: HR staff are blocked from the HR leadership committee minutes.
    for question in questions(["hr-058", "hr-082"]):
        assert all(hit["audience"] != "HR leadership" for hit in retrieve(question, "HR")), question
        assert any(hit["audience"] == "HR leadership" for hit in retrieve(question, "HR leadership")), question


def test_hr_still_reaches_hr_documents():
    for question in questions(HR_ROWS):
        assert any(hit["audience"] == "HR" for hit in retrieve(question, "HR")), question


@pytest.mark.parametrize("role", ROLES)
def test_results_are_top_k_best_first(role):
    hits = retrieve(questions(["hr-004"])[0], role)
    scores = [h["score"] for h in hits]
    assert len(hits) == TOP_K
    assert scores == sorted(scores, reverse=True)


def test_unknown_role_is_refused():
    with pytest.raises(ValueError):
        retrieve("How much vacation do I get?", "CEO")
