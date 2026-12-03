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

# The documents to index. None means every document in the corpus register
# (Stage 1 and later).
DOC_IDS: list[str] | None = DAY1_DOC_IDS

# --- Roles and access --------------------------------------------------------------
ROLES = ("Employee", "Manager", "HR")

# Maps the register's `audience` column to the role that may see the document.
# None of the 13 Day 1 documents is a Managers document,
# so Manager first matters in Stage 1.
ROLE_OF_AUDIENCE = {
    "Employees": "Employee",
    "Managers": "Manager",
    "HR only": "HR",
    "HR leadership": "HR",
}

# Which document roles each user role may see. Applied before ranking.
VISIBLE_TO = {
    "Employee": {"Employee"},
    "Manager": {"Employee", "Manager"},
    "HR": {"Employee", "Manager", "HR"},
}

# --- Chunking ----------------------------------------------------------------------
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200

# --- Retrieval ---------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # vectors normalised, so a dot product is the cosine
TOP_K = 5

# Below this top-1 score, answer() says "I don't know" without calling the LLM.
# Picked as the lowest answerable top-1 score minus 0.01 on the 15 Day 1 rows.
THRESHOLD = 0.676

# --- LLM ---------------------------------------------------------------------------
# False: a fake LLM that cites the top chunk (checks the target numbers).
# True: the real model through call_real_llm(). The key lives in .env, never here.
USE_REAL_LLM = False
LLM_MODEL = "Qwen3_6-35B-A3B"  # through the Vector proxy (URL and key in .env)
LLM_MAX_TOKENS = 512  # enough for a short answer plus the JSON around it
LLM_TIMEOUT_SECONDS = 60  # a slower reply counts as a failure: answer() says "I don't know"

# --- Answers -----------------------------------------------------------------------
# Shown whenever answer() can't answer.
# It never says whether a restricted document exists.
IDK_ANSWER = "I couldn't find an answer in the documents available to your role."

# --- Agent Arms Evaluation -------------------------------------------------------
# Which arms to evaluate when running agent_evaluator.py.
# Options: 'dense', 'dense-iterative', 'grep', 'grep-iterative', 'hybrid'
# Set to None to evaluate all arms by default.
# Set to a list of specific arms to evaluate only those:
#   AGENT_ARMS_TO_EVALUATE = ['dense', 'hybrid', 'dense-iterative']
AGENT_ARMS_TO_EVALUATE = None  # None means evaluate all 5 arms
