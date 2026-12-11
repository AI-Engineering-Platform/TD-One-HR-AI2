# eval/runs/

One folder per eval run, never overwritten. Name each folder by date and pipeline version, for example `YYYY-MM-DD_baseline/`.

Each run folder holds:

| File | What it holds |
| --- | --- |
| `per_question.csv` | One row per question: retrieved IDs, top score, status, answer, citations, scores |
| `traces.jsonl` | Evidence, citations and access findings for each question |
| `summary.txt` / `summary.json` | Aggregate metrics, security result, efficiency and any baseline differences |
| `setup.json` | The settings used, including dataset and corpus SHA-256 hashes, permissions, budgets and judge model |

Commit every run you report: the saved runs are the evidence for the presentation, and the baseline run is the one later versions are compared with.

Results of the Day 1 baseline runs, question by question: [day1_runs.md](day1_runs.md).

Stage 1 results with and without the threshold, and the gold-chunk threshold rule: [stage1_threshold_comparison.md](stage1_threshold_comparison.md).
