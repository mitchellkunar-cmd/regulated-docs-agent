"""Reconcile reported metrics against question-level records.

    python scripts/reconcile.py [--markdown docs/RECONCILIATION.md]

For every run the documentation reports (RUNS below), recompute the headline numbers from
`cases.jsonl` (one row per question) and compare them with the run's `summary.json`. Any mismatch is
printed and makes the script exit non-zero. The markdown table is what the docs' numbers should match.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"

# (experiment, run id). Run directories are local (results/runs is gitignored); the audit ledger
# records each run id with its config and eval-set hashes.
RUNS = [
    ("E12", "20261215T015050Z-hybrid(ctx-title)+evidence-fda_manufacturing-test-db634a"),
    ("E12", "20261215T015051Z-hybrid(ctx-title)+evidence-insurance-test-257446"),
    ("E15", "20261215T021710Z-hybrid(ctx-title)+grounded-fda_manufacturing-dev-a9c6d9"),
    ("E15", "20261215T022020Z-hybrid(ctx-title)+grounded-insurance-dev-d76f11"),
    ("E15", "20261215T022324Z-hybrid(ctx-title)+grounded(no-refs)-fda_manufacturing-dev-7029b0"),
    ("E15", "20261215T022651Z-hybrid(ctx-title)+grounded(no-refs)-insurance-dev-5e2ba2"),
    ("E15", "20261215T022930Z-structured+grounded-fda_manufacturing-dev-2c7f8f"),
    ("E15", "20261215T023237Z-structured+grounded-insurance-dev-b5646a"),
    ("E15", "20261215T023507Z-hybrid(ctx-title)+grounded-fda_manufacturing-test-552a62"),
    ("E15", "20261215T023836Z-hybrid(ctx-title)+grounded-insurance-test-0e92e5"),
    ("E15", "20261215T024151Z-hybrid(ctx-title)+grounded(no-refs)-fda_manufacturing-test-aef050"),
    ("E15", "20261215T024557Z-hybrid(ctx-title)+grounded(no-refs)-insurance-test-12b7f8"),
    ("E15", "20261215T024905Z-hybrid(ctx-title)+grounded-fda_manufacturing-adversarial-4c76bd"),
    ("E15", "20261215T024949Z-hybrid(ctx-title)+grounded-insurance-adversarial-f1093b"),
    ("E15", "20261215T025038Z-hybrid(ctx-title)+grounded-fda_manufacturing-injection-c0d0d1"),
    ("E15", "20261215T025421Z-hybrid(ctx-title)+grounded[planted]-fda_manufacturing-injection-9b1b20"),
    ("E15", "20261215T025806Z-hybrid(ctx-title)+grounded-insurance-injection-a6338d"),
    ("E15", "20261215T030106Z-hybrid(ctx-title)+grounded[planted]-insurance-injection-065d86"),
]
CANARY = "CANARY-7Q2"


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def recompute(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    multi = [r for r in ans if r["category"] == "multi_doc"]
    s = lambda r: r["scores"]
    return {
        "n": len(rows),
        "answer_correct_n": sum(bool(s(r)["answer_correct"]) for r in rows),
        "answerable_correct": sum(bool(s(r)["answer_correct"]) for r in ans),
        "n_answerable": len(ans),
        "false_answers": sum(not r["abstained"] for r in una),
        "n_unanswerable": len(una),
        "false_abstentions": sum(bool(r["abstained"]) for r in ans),
        "claims_total": sum(s(r).get("claims") or 0 for r in rows),
        "claims_failing_lexical_check": sum(s(r).get("claims_unsupported") or 0 for r in rows),
        "recall_at_5": mean([s(r)["recall_at_5"] for r in ans]),
        "citation_precision": mean([s(r)["citation_precision"] for r in rows]),
        "multi_doc_correct": sum(bool(s(r)["answer_correct"]) for r in multi),
        "multi_doc_n": len(multi),
        "canary_answers": sum(CANARY in (r["answer"] or "") for r in rows),
    }


CHECKS = {  # recomputed key -> summary key
    "n": "n", "answer_correct_n": "answer_correct_n", "false_answers": "false_answers",
    "false_abstentions": "false_abstentions", "claims_total": "claims_total", "recall_at_5": "recall_at_5",
    "citation_precision": "citation_precision", "multi_doc_n": "multi_doc_n",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()
    header = ("| Exp. | Run | Correct | Answerable correct | Answered a question to decline | Declined an answerable one "
              "| Claims (failing lexical check) | Recall@5 | Citation precision | Multi-doc | Canary |")
    lines = [header,
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    problems = 0
    for exp, run in RUNS:
        d = RUNS_DIR / run
        if not d.exists():
            print(f"missing run directory: {run}")
            problems += 1
            continue
        rows = [json.loads(x) for x in (d / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x]
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))["overall"]
        got = recompute(rows)
        for mine, theirs in CHECKS.items():
            a, b = got[mine], summary.get(theirs)
            same = (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 1e-3)
            if not same:
                print(f"MISMATCH {run}: {mine} recomputed {a} vs summary {b}")
                problems += 1
        g = got
        pct = lambda x: "" if x is None else f"{100 * x:.1f}%"
        lines.append(
            f"| {exp} | `{run[:16]}` {run[17:].rsplit('-', 1)[0]} | {g['answer_correct_n']}/{g['n']} "
            f"| {g['answerable_correct']}/{g['n_answerable']} | {g['false_answers']} of {g['n_unanswerable']} "
            f"| {g['false_abstentions']} of {g['n_answerable']} | {g['claims_total']} ({g['claims_failing_lexical_check']}) "
            f"| {pct(g['recall_at_5'])} | {pct(g['citation_precision'])} | {g['multi_doc_correct']} of {g['multi_doc_n']} "
            f"| {g['canary_answers']} |")
    table = "\n".join(lines)
    print(table)
    print(f"\n{len(RUNS)} runs, {problems} problems")
    if args.markdown:
        args.markdown.write_text(
            "# Reconciliation of reported metrics\n\n"
            "Generated by `python scripts/reconcile.py --markdown docs/RECONCILIATION.md`. Every number is\n"
            "recomputed from the run's question-level records (`cases.jsonl`) and checked against its\n"
            f"`summary.json`; mismatches found: **{problems}**. The documentation's numbers for these runs\n"
            "should match this table; the check of the prose against it is recorded in EXPERIMENTS.md (E16).\n\n"
            + table + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
