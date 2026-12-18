"""Compare two saved eval runs, overall, by question type and row by row.

It reads only the run folders (per_question.csv, summary.json, setup.json), never the
pipeline, so it works for any two runs on the same rows. A row counts as answered
correctly when the grader gives answer_correctness 1.0 (0.5 is "partial", 0 "wrong");
an answer with no grade (run with --no-judge, or the grader failed) is "not graded".
A refusal counts as "by cutoff" when the top score is under the run's cutoff (no LLM
call). Fact recall is the share of a question's required facts in the passages shown:
the top 5 for a one-search pipeline, every search's results for the agent.

All-rows runs (``run_eval --rows all``) are reported section by section, Main test
first, and never as one total: the tuning set's scores would flatter the headline.

Run:  python -m project.pipeline.compare_runs RUN_A RUN_B      # prints Markdown
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


TYPES = ("answerable", "allowed", "blocked", "null", "temporal", "comparison", "causal_chain", "bridge")


def type_of_row(row: Mapping[str, Any]) -> str:
    """Name a row's type: its kind for a Stage 3 row, its Stage 1 stratum otherwise."""
    from project.pipeline.stage1 import stratum  # noqa: PLC0415
    from project.pipeline.stage3 import STAGE3_KINDS  # noqa: PLC0415

    return row["kind"] if row["kind"] in STAGE3_KINDS else stratum(row)


def load_run(run_dir: Path) -> dict[str, Any]:
    """Read one run folder."""
    with (run_dir / "per_question.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "name": run_dir.name,
        "rows": rows,
        "summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")),
        "setup": json.loads((run_dir / "setup.json").read_text(encoding="utf-8")),
    }


def outcome(row: Mapping[str, str], cutoff: float | None) -> str:
    """Name what happened to one row, in the words of the comparison table.

    cutoff is None for a run made with --no-threshold: every refusal is the LLM's.
    """
    expected, actual = row["expected_status"], row["actual_status"]
    if row.get("error"):
        return "error"
    if expected == "ANSWER":
        if actual != "ANSWER":
            by_cutoff = cutoff is not None and float(row["top_score"] or 0) < cutoff
            return "refused (cutoff)" if by_cutoff else "refused (LLM)"
        judge = json.loads(row["judge"]) if row.get("judge") else {}
        score = judge.get("answer_correctness")
        return {1.0: "correct", 0.5: "partial", 0.0: "wrong"}.get(score, "not graded")
    if actual == "ANSWER":
        return "answered (should decline)"
    by_cutoff = cutoff is not None and float(row["top_score"] or 0) < cutoff
    return "declined (cutoff)" if by_cutoff else "declined (LLM)"


def _seen_score(row: Mapping[str, str], seen_key: str, at_k_key: str) -> float | None:
    """Read a score over every passage the system was shown.

    Runs before the ``*_seen`` scores have only the @K ones, which cover the first
    search. That is every passage for a one-search row, so it stands in; for an
    older multi-search (agent) row it would hide the later searches, so it's None.
    """
    scores = json.loads(row["retrieval_scores"]) if row.get("retrieval_scores") else {}
    if seen_key in scores:
        return scores[seen_key]
    searches = row.get("retrieval_calls")
    if searches not in (None, "") and float(searches) > 1:
        return None
    return scores.get(at_k_key)


def hit(row: Mapping[str, str]) -> bool | None:
    """Return whether gold evidence was in the passages shown (None if no gold to find).

    The eval counts a hit when a retrieved chunk overlaps a gold quote's offsets, so
    this is the gold evidence chunk, not just a chunk of the gold document.
    """
    rate = _seen_score(row, "rate_seen", "rate_at_k")
    return None if rate is None else rate > 0


def fact_recall(row: Mapping[str, str]) -> float | None:
    """Return the share of required facts in the passages shown (None if none)."""
    return _seen_score(row, "fact_recall_seen", "fact_recall_at_k")


def leaks(row: Mapping[str, str]) -> int:
    """Count the context and answer leaks of one row."""
    return len(json.loads(row["context_leaks"] or "[]")) + len(json.loads(row["answer_leaks"] or "[]"))


def support(rows: Sequence[Mapping[str, str]], key: str) -> tuple[int, int] | None:
    """Sum the grader's (supported, total) counts for ``key`` over the graded rows.

    ``grounded_claims``: answer claims backed by the passages shown.
    ``citation_pairs``: claim-citation pairs where the cited passage backs the claim;
    citations to passages that weren't shown count as unsupported, as in the eval
    summary's ``citation_correctness``. None when no row was graded.
    """
    supported = total = graded = 0
    for row in rows:
        judge = json.loads(row.get("judge") or "null")
        if not isinstance(judge, dict) or not isinstance(judge.get(key), dict):
            continue
        graded += 1
        supported += int(judge[key]["supported"])
        total += int(judge[key]["total"])
        if key == "citation_pairs":
            total += int(row.get("invalid_citations") or 0)
    return (supported, total) if graded else None


def _average(rows: Sequence[Mapping[str, str]], key: str) -> float | None:
    """Average one numeric column over the rows that have it (older runs may not)."""
    values = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    return sum(values) / len(values) if values else None


def tally(rows: Sequence[Mapping[str, str]], cutoff: float) -> dict[str, Any]:
    """Count outcomes, hits and leaks over some rows, and average their cost."""
    outcomes = [outcome(r, cutoff) for r in rows]
    hits = [h for h in (hit(r) for r in rows) if h is not None]
    recalls = [f for f in (fact_recall(r) for r in rows) if f is not None]
    answerable = sum(r["expected_status"] == "ANSWER" for r in rows)
    return {
        "rows": len(rows),
        "answerable": answerable,
        "correct": outcomes.count("correct"),
        "partial": outcomes.count("partial"),
        "not_graded": outcomes.count("not graded"),
        "declined": sum(o.startswith("declined") for o in outcomes),
        "declined_by_cutoff": outcomes.count("declined (cutoff)"),
        "abstain": len(rows) - answerable,
        "hits": sum(hits),
        "hit_rows": len(hits),
        "fact_recall": sum(recalls) / len(recalls) if recalls else None,
        "all_facts": sum(f == 1 for f in recalls),
        "fact_rows": len(recalls),
        "leaks": sum(leaks(r) for r in rows),
        "grounded": support(rows, "grounded_claims"),
        "cited": support(rows, "citation_pairs"),
        "llm_calls": _average(rows, "llm_calls"),
        "searches": _average(rows, "retrieval_calls"),
        "tokens": _average(rows, "system_tokens"),
        "seconds": _average(rows, "latency_seconds"),
        "cost_usd": _average(rows, "system_cost_usd"),
        "reference_cost_usd": _average(rows, "reference_cost_usd"),
    }


def _cell(t: Mapping[str, Any], key: str) -> str:
    if key == "correct":
        notes = [f"+{t['partial']} partial"] * bool(t["partial"])
        notes += [f"{t['not_graded']} not graded"] * bool(t["not_graded"])
        extra = f" ({', '.join(notes)})" if notes else ""
        return f"{t['correct']}/{t['answerable']}{extra}" if t["answerable"] else "–"
    if key == "declined":
        cut = f" ({t['declined_by_cutoff']} by cutoff)" if t["declined"] else ""
        return f"{t['declined']}/{t['abstain']}{cut}" if t["abstain"] else "–"
    if key == "hits":
        return f"{t['hits']}/{t['hit_rows']}" if t["hit_rows"] else "–"
    if key in ("fact_recall", "all_facts"):
        return _fact_cell(t, key)
    if key in ("grounded", "cited"):
        if not t[key] or not t[key][1]:
            return "–"
        supported, total = t[key]
        return f"{supported / total:.0%} ({supported}/{total})"
    if key in COST_FORMATS:
        return "–" if t[key] is None else COST_FORMATS[key].format(t[key])
    return str(t[key])


def _fact_cell(t: Mapping[str, Any], key: str) -> str:
    """Mean fact recall as a percentage, or rows with every fact as a count."""
    if key == "fact_recall":
        return "–" if t["fact_recall"] is None else f"{t['fact_recall']:.0%}"
    return f"{t['all_facts']}/{t['fact_rows']}" if t["fact_rows"] else "–"


COST_FORMATS = {
    "llm_calls": "{:.1f}",
    "searches": "{:.1f}",
    "tokens": "{:,.0f}",
    "seconds": "{:.1f} s",
    "cost_usd": "${:.4f}",
    "reference_cost_usd": "${:.4f}",
}
COST_ROWS = (
    ("llm_calls", "LLM calls per question"),
    ("searches", "Searches per question"),
    ("tokens", "Tokens per question"),
    ("seconds", "Seconds per question (mean)"),
    ("cost_usd", "LLM cost per question (actual)"),
    ("reference_cost_usd", "LLM cost per question at the reference price"),
)


def _cost_by_type(a: Mapping[str, Any], b: Mapping[str, Any], type_of: Mapping[str, str]) -> list[str]:
    """Return the per-type cost table: LLM calls, searches, tokens, seconds.

    ``a`` and ``b`` need ``setup`` and the ``rows`` to cover (a section's, or all).
    """
    label_a, label_b = a["setup"]["pipeline"], b["setup"]["pipeline"]
    keys = ("llm_calls", "searches", "tokens", "seconds")
    header = " | ".join(f"{name}, {label}" for name in ("LLM calls", "Searches", "Tokens", "Seconds")
                        for label in (label_a, label_b))
    lines = ["", "Cost by question type (per question):", "", f"| Type | {header} |", "|---" * 9 + "|"]
    for kind in TYPES:
        ra = [r for r in a["rows"] if type_of[r["query_id"]] == kind]
        rb = [r for r in b["rows"] if type_of[r["query_id"]] == kind]
        if not ra:
            continue
        xa, xb = tally(ra, a["setup"]["threshold"]), tally(rb, b["setup"]["threshold"])
        cells = [_cell(x, key) for key in keys for x in (xa, xb)]
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    return lines


def compare(a: Mapping[str, Any], b: Mapping[str, Any], type_of: Mapping[str, str]) -> str:
    """Return the comparison as Markdown tables, one block per section if any."""
    ids_a = [r["query_id"] for r in a["rows"]]
    ids_b = [r["query_id"] for r in b["rows"]]
    if sorted(ids_a) != sorted(ids_b):
        raise ValueError("the two runs are on different rows")
    if a["setup"].get("judge_model") != b["setup"].get("judge_model"):
        raise ValueError("the two runs used different graders, so they can't be compared")
    sections = a["setup"].get("sections")
    if sections != b["setup"].get("sections"):
        raise ValueError("the two runs split the rows into different sections")
    cut_a, cut_b = a["setup"]["threshold"], b["setup"]["threshold"]
    label_a, label_b = a["setup"]["pipeline"], b["setup"]["pipeline"]
    lines = [
        f"A = `{a['name']}` ({label_a}, cutoff {cut_a})",
        f"B = `{b['name']}` ({label_b}, cutoff {cut_b})",
        f"Grader: {a['setup'].get('judge_model')} in both.",
    ]
    cost_a, cost_b = a["setup"].get("judge_cost_usd_estimate"), b["setup"].get("judge_cost_usd_estimate")
    if cost_a is not None and cost_b is not None:
        lines.append(f"Grader cost for the whole run: ${cost_a:.2f} ({label_a}), ${cost_b:.2f} ({label_b}).")
    lines += _reference_note(a["setup"].get("reference_price"), b["setup"].get("reference_price"))
    if not sections:
        lines += ["", *_block(a, b, type_of, a["summary"]["efficiency"], b["summary"]["efficiency"])]
        return "\n".join(lines)

    from project.pipeline.sections import SECTIONS  # noqa: PLC0415

    lines.append("Each section is scored on its own; the tuning set's scores are flattered (cutoffs picked on it).")
    for key, label in SECTIONS:
        part_a = {**a, "rows": [r for r in a["rows"] if sections[r["query_id"]] == key]}
        part_b = {**b, "rows": [r for r in b["rows"] if sections[r["query_id"]] == key]}
        if not part_a["rows"]:
            continue
        eff_a = a["summary"]["by_section"][key]["efficiency"]
        eff_b = b["summary"]["by_section"][key]["efficiency"]
        lines += ["", f"### {label} ({len(part_a['rows'])} questions)", "", *_block(part_a, part_b, type_of, eff_a, eff_b)]
    return "\n".join(lines)


def _reference_note(price_a: Mapping[str, Any] | None, price_b: Mapping[str, Any] | None) -> list[str]:
    """Name the market reference price behind the reference cost rows.

    A run saved before the reference price has none, and its cells show "–".
    """
    if price_a and price_b and price_a != price_b:
        raise ValueError("the two runs used different reference prices, so their costs can't be compared")
    price = price_a or price_b
    if not price:
        return []
    return [
        f"Reference price (not what we pay): {price['label']}, ${price['input_usd_per_million']} input"
        f" / ${price['output_usd_per_million']} output per million tokens, checked {price['checked']}."
    ]


def _block(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    type_of: Mapping[str, str],
    eff_a: Mapping[str, Any],
    eff_b: Mapping[str, Any],
) -> list[str]:
    """Return the tables for some rows: totals, by type, cost by type, changed rows.

    ``eff_a`` and ``eff_b`` are the saved efficiency summaries of those rows (latency).
    """
    cut_a, cut_b = a["setup"]["threshold"], b["setup"]["threshold"]
    label_a, label_b = a["setup"]["pipeline"], b["setup"]["pipeline"]
    lines = [f"| | {label_a} | {label_b} |", "|---|---|---|"]
    ta, tb = tally(a["rows"], cut_a), tally(b["rows"], cut_b)
    for key, name in (
        ("correct", "Answered correctly"),
        ("declined", "No-answer rows declined"),
        ("hits", "Gold evidence in the passages shown"),
        ("fact_recall", "Fact recall in the passages shown (mean)"),
        ("all_facts", "All required facts in the passages shown"),
        ("leaks", "Leaks (context + answer)"),
        ("grounded", "Answer claims backed by the passages shown"),
        ("cited", "Cited claims backed by their source"),
    ):
        lines.append(f"| {name} | {_cell(ta, key)} | {_cell(tb, key)} |")
    for key, name in (("latency_p50_seconds", "Latency p50"), ("latency_p95_seconds", "Latency p95")):
        lines.append(f"| {name} | {eff_a[key]:.1f} s | {eff_b[key]:.1f} s |")
    for key, name in COST_ROWS:
        lines.append(f"| {name} | {_cell(ta, key)} | {_cell(tb, key)} |")

    lines += [
        "",
        "By question type (answered correctly / declined / fact recall in the passages shown):",
        "",
        f"| Type | Rows | Correct, {label_a} | Correct, {label_b} | Declined, {label_a} | Declined, {label_b} "
        f"| Fact recall, {label_a} | Fact recall, {label_b} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind in TYPES:
        ra = [r for r in a["rows"] if type_of[r["query_id"]] == kind]
        rb = [r for r in b["rows"] if type_of[r["query_id"]] == kind]
        if not ra:
            continue
        xa, xb = tally(ra, cut_a), tally(rb, cut_b)
        cells = [_cell(x, key) for key in ("correct", "declined", "fact_recall") for x in (xa, xb)]
        lines.append(f"| {kind} | {len(ra)} | " + " | ".join(cells) + " |")

    lines += _cost_by_type(a, b, type_of)

    by_b = {r["query_id"]: r for r in b["rows"]}
    changed = []
    for row in sorted(a["rows"], key=lambda r: r["query_id"]):
        oa, ob = outcome(row, cut_a), outcome(by_b[row["query_id"]], cut_b)
        if oa != ob:
            changed.append(f"| {row['query_id']} | {type_of[row['query_id']]} | {oa} | {ob} |")
    lines += ["", "Rows whose outcome changed:", ""]
    if changed:
        lines += [f"| Row | Type | {label_a} | {label_b} |", "|---|---|---|---|", *changed]
    else:
        lines.append("None.")
    return lines


def main() -> None:
    """Print the comparison of two run folders."""
    from project.config import GOLD_SET_PATH, RUNS_DIR  # noqa: PLC0415
    from project.pipeline.eval import load_dataset  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a", help="run folder, or its name under project/eval/runs")
    parser.add_argument("run_b")
    args = parser.parse_args()
    runs = [load_run(Path(r) if Path(r).is_dir() else RUNS_DIR / r) for r in (args.run_a, args.run_b)]
    type_of = {row["query_id"]: type_of_row(row) for row in load_dataset(GOLD_SET_PATH)}
    print(compare(*runs, type_of))


if __name__ == "__main__":
    main()
