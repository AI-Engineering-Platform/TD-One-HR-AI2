"""Lets `pytest project/tests` import `project` and the gold set from the repository root."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "hr_gold_set"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
