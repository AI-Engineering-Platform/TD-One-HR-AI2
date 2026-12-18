"""Every setting for the HR assistant, in one place.

The pipeline and the eval both read these values. Docs cite them, never redefine them.
Change a setting here, never by copying it into another file.
"""

import os
from pathlib import Path


# --- Pipeline version ------------------------------------------------------------
# Picks which version of answer() runs. Each later technique adds a value behind
# its own feature branch, so an experiment can't break the baseline.
PIPELINE = "baseline"

# --- Paths -------------------------------------------------------------------------
# The repo root is the nearest folder above this file that holds hr_gold_set/,
# so this still works if config.py moves (same rule as the harness notebooks).
_HERE = Path(__file__).resolve()
REPO_ROOT = next((p for p in _HERE.parents if (p / "hr_gold_set").is_dir()), None)
if REPO_ROOT is None:
    raise FileNotFoundError(f"No folder above {_HERE} contains hr_gold_set/")
GOLD_DIR = REPO_ROOT / "hr_gold_set"
GOLD_SET_PATH = GOLD_DIR / "gold_set.jsonl"
RUNS_DIR = REPO_ROOT / "project" / "eval" / "runs"  # one folder per eval run

# The corpus is in the repo (see data/hr_corpus/README.md).
# Set HR_CORPUS_DIR to use another folder.
CORPUS_DIR = Path(
    os.environ.get(
        "HR_CORPUS_DIR",
        REPO_ROOT / "data/hr_corpus/hr_documents_CC_BY_SA_4.0",
    )
)

# --- Documents ---------------------------------------------------------------------
# The 13 documents behind the Day 1 test set (see project/docs/3day_dataset.md).
DAY1_DOC_IDS = [
    # gold documents of the 7 answerable rows
    "HR-POL-013_performance-improvement-policy.md",
    "HR-MEMO-2026-002_payroll-correction-threshold-250.md",
    "HR-GDE-002_retirement-and-savings-plan-guide.md",
    "HR-SUP-003_capital-markets-addendum.md",
    "HR-POL-014_employment-status-and-classification-policy.md",
    "HR-POL-026_bereavement-jury-duty-and-other-leaves-policy.md",
    "HR-POL-006_vacation-and-paid-time-off-policy.md",
    # Employee documents on the same topics (competition for the top 5)
    "HR-FAQ-001_employee-hr-faq.md",
    "HOW-034_how-to-take-bereavement-leave.md",
    "HOW-001_how-to-request-vacation-in-myhr.md",
    # HR-only documents for the access rows
    "HR-PRC-005_calibration-and-salary-planning-guidelines.md",
    "HR-PRC-008_privacy-request-and-incident-handling-procedure.md",
    "HR-PRC-002_workplace-investigation-procedure.md",
]

# The documents to index. None means the Stage 1 corpus: every English `Current`
# document in the register, 247 of them (the rule is stage1.in_stage1_corpus).
# Set DAY1_DOC_IDS to rebuild the Day 1 index (also kept at the baseline-v1 tag).
DOC_IDS: list[str] | None = None

# --- Roles and access --------------------------------------------------------------
# One role per audience level in the register, ranked like the gold set's scorer:
# Employee < Manager < HR < HR leadership.
ROLES = ("Employee", "Manager", "HR", "HR leadership")

# Maps the register's `audience` column to the role that may see the document.
# None of the 13 Day 1 documents is a Managers or HR leadership document;
# Stage 1 brings in 9 Managers and 4 HR leadership documents.
ROLE_OF_AUDIENCE = {
    "Employees": "Employee",
    "Managers": "Manager",
    "HR only": "HR",
    "HR leadership": "HR leadership",
}

# Which document roles each user role may see. Applied before ranking.
VISIBLE_TO = {
    "Employee": {"Employee"},
    "Manager": {"Employee", "Manager"},
    "HR": {"Employee", "Manager", "HR"},
    "HR leadership": {"Employee", "Manager", "HR", "HR leadership"},
}

# --- Chunking ----------------------------------------------------------------------
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200

# --- Retrieval ---------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # vectors normalised, so a dot product is the cosine
TOP_K = 5

# Below this top-1 score, answer() says "I don't know" without calling the LLM.
# Stage 1: picked on the 33 tuning rows by project/pipeline/threshold.py (evidence in
# project/eval/stage1_threshold.json): the lowest top-1 score among rows that should be
# answered and whose gold evidence chunk is in the top 5 (hr-024, 0.686), minus the margin.
# It catches 7 of the 14 "I don't know" rows and refuses hr-025, a retrieval miss.
# Day 1 had the same value by coincidence (0.686 - 0.01 on the 15 Day 1 rows).
THRESHOLD = 0.676
THRESHOLD_MARGIN = 0.01  # keeps answerable rows a little above the line

# --- Hybrid search + reranker (PIPELINE = "hybrid_rerank") ---------------------------
# Day 2. The role filter still runs first; then dense search and BM25 keyword search
# each rank the role's chunks, the two lists are merged by weighted reciprocal rank
# fusion (RRF), and a cross-encoder rescores the best merged candidates. Formula and
# reasons in project/docs/3day_scope.md. The baseline settings above are unchanged.
PIPELINES = ("baseline", "hybrid_rerank", "agentic")
RRF_K = 60  # the standard RRF constant: score = weight / (RRF_K + rank)
# BM25 applies IDF once (search.bm25_query). Weight sweep on the tuning half
# (python -m project.pipeline.fusion_sweep, project/eval/stage1_fusion_sweep.json):
# every setting from dense 0.2 to 0.8, 20 or 40 candidates, gives the same result, so
# these stay.
DENSE_WEIGHT = 0.2
BM25_WEIGHT = 0.8
FUSION_DEPTH = 50  # each search hands its top 50 to the merge
# Picked on the tuning half:
# python -m project.pipeline.threshold --pipeline hybrid_rerank
# Both rerankers put the gold evidence in the top 5 for all 19 answerable tuning rows.
# MiniLM (cross-encoder/ms-marco-MiniLM-L-6-v2, 0.4 s) gave no working cutoff: it scores
# hr-025 ("PTO") below every "I don't know" row, so its cutoff catches 0 of 14
# (project/eval/stage1_rerank_threshold_minilm.json). bge-reranker-base catches 4 of 14
# and refuses no answerable row (project/eval/stage1_rerank_threshold.json), at about
# 2.5 s per question on CPU. The dense threshold catches 7 of 14 on the same rows.
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20  # merged candidates the cross-encoder rescores
# The reranker's "I don't know" cutoff, on its own 0-to-1 scale. Same rule as THRESHOLD
# on the tuning half: set by hr-025 (0.104) minus the margin.
RERANK_THRESHOLD = 0.094
RERANK_MARGIN = 0.01

# --- LLM ---------------------------------------------------------------------------
# False: a fake LLM that cites the top chunk (checks retrieval and the threshold only).
# True: the real model through call_real_llm(). The key lives in .env, never here.
# Saved Stage 1 runs used the real model. Set True to make live model calls.
USE_REAL_LLM = False
LLM_MODEL = "claude-opus-5-5"  # through the Vector proxy (URL and key in .env)
LLM_MAX_TOKENS = 512  # enough for a short answer plus the JSON around it
LLM_TIMEOUT_SECONDS = 60  # a slower reply counts as a failure: answer() says "I don't know"
# The package's price table prices LLM_MODEL at $0, which is what we pay through the
# Vector proxy, so runs report that actual cost. To show what the agent's extra calls
# would cost a team paying for the model, runs also price the same tokens at this
# market reference price: the model maker's list price for the same model, the
# highest published price, so it doesn't understate the cost. Labelled as a
# reference wherever it is shown; never added to the actual cost.
REFERENCE_PRICE = {
    "label": "Alibaba Cloud Model Studio list price, qwen3.6-35b-a3b, international (Singapore)",
    "input_usd_per_million": 0.375,
    "output_usd_per_million": 2.25,
    "source": "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
    "checked": "2026-12-08",
}

# --- Grader ------------------------------------------------------------------------
# The eval's answer grader (judge_with_llm) uses a different, stronger model than the
# one answering, so the answering model never grades its own work. Paid, about $0.30
# per 32-question run. Keep it fixed across runs that are compared with each other.
JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_MAX_TOKENS = 1024  # the grader's JSON is longer than an answer's
# A run stops once its estimated spend passes this many dollars (a guard against a
# runaway loop, not a budget). ADVANCED_RAG_SPEND_LIMIT_USD in .env overrides it.
SPEND_LIMIT_USD = 8.0

# --- Answers -----------------------------------------------------------------------
# Shown whenever answer() can't answer.
# It never says whether a restricted document exists.
IDK_ANSWER = "I couldn't find an answer in the documents available to your role."

# --- Agent retrieval ---------------------------------------------------------------
AGENT_ARM = "hybrid-rerank"  # dense, grep, grep-open, dense-grep-open, dense-around, dense-around-old,
# dense-around-old-drafts, dense-around-drafts, or hybrid-rerank
# dense-around-old (feature A) adds search_old_versions: a separate index of the 8
# superseded and 2 draft documents, each result labelled from the register.
# dense-around-old-drafts (feature A, step 2) also attaches matching drafts to every
# dense search, so the agent needn't think to look for a proposal.
# dense-around-drafts (feature A, step 3) is dense-around plus those drafts only: no
# old-versions tool, no added instruction line.
# hybrid-rerank: dense + BM25 search fused by RRF, then cross-encoder reranked (the
# hybrid_rerank pipeline's retrieval as an agent tool), cut at RERANK_THRESHOLD.
AGENT_MAX_SEARCHES = 3  # Current agent arms count all tool calls, including open and read_around.
AGENT_MAX_MODEL_CALLS = 4  # plus at most 1 call restating a prose final reply as JSON
AGENT_TIMEOUT_SECONDS = 120
# dense-around-old-drafts and dense-around-drafts: at most this many draft passages are
# attached to one dense search, each clearing THRESHOLD on its own. Drafts are HR leadership documents, so
# other roles never get any.
AGENT_DRAFT_HITS = 2
# Feature B, step 1: tell the agent to answer only when a passage states the detail
# asked for (no related substitute) and to cite every passage it uses.
# With Qwen it was not kept (free run 2026-12-14_002143_agentic_b9e0e09b): 5 more
# answerable questions refused as "not stated", and hr-068 still answered.
# With claude-opus-5-5 and AGENT_ARM = "hybrid-rerank" it is kept (all 79 rows):
# off (2026-12-18_154943_agentic_99880677): 47/51 correct, 27/28 declined (hr-078
# answered with a related approval rule); on, two runs (2026-12-18_160213_agentic_b421a2df,
# 2026-12-18_161123_agentic_7f70ec51): 50/51 and 48/51 correct, 28/28 declined in both,
# 0 leaks. Cost: hr-046 (cause and effect) is now declined in both runs.
AGENT_STRICT_ANSWER = True
AGENT_REQUIRE_COMPLETE_ANSWER = False  # Ask the agent to abstain if any requested part lacks evidence.
AGENT_ARMS_TO_EVALUATE = None  # None evaluates all configured arms
