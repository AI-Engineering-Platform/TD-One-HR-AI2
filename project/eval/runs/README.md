# eval/runs/

One folder per eval run, never overwritten. Name each folder by date and pipeline version, for example `YYYY-MM-DD_baseline/`.

Each run folder holds:

| File | What it holds |
| --- | --- |
| `per_question.csv` | One row per question: retrieved IDs, top score, status, answer, citations, scores |
| `summary.txt` | The totals: hit@5, context and answer leaks, threshold, no-answer rows caught, answerable rows refused, scores per question type |
| `setup.json` | The settings used, including `PIPELINE`, and the corpus sha256 |

Commit every run you report: the saved runs are the evidence for the presentation, and the baseline run is the one later versions are compared with.
