"""Compare two finished runs: scores, latency, tokens and cost side by side, and the cases that changed.

    python -m rdagent.evals compare results/runs/<run A> results/runs/<run B>

The two runs can be different systems, versions or splits. Only cases present in both runs are
compared case by case; the summaries are each run's own. A note says when the runs differ in eval set,
corpus, split or code, because then a difference in scores isn't only the system's doing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# (summary key, label, format, higher is better)
METRICS = [
    ("recall_at_5", "Recall@5", "pct", True),
    ("doc_recall_at_5", "Document recall@5", "pct", True),
    ("answer_accuracy", "Answer accuracy", "pct", True),
    ("abstention_accuracy", "Abstention accuracy", "pct", True),
    ("citation_precision", "Citation precision", "pct", True),
    ("citation_recall", "Citation recall", "pct", True),
    ("facts_covered", "Facts covered", "pct", True),
    ("p50_latency_s", "p50 latency", "s", False),
    ("p95_latency_s", "p95 latency", "s", False),
    ("input_tokens", "Input tokens (total)", "int", False),
    ("output_tokens", "Output tokens (total)", "int", False),
    ("cost_per_query_usd", "Cost per query", "usd", False),
    ("total_cost_usd", "Total cost", "usd", False),
]
CASE_FIELDS = [("recall_at_5", "recall@5"), ("answer_correct", "answer"), ("abstention_correct", "abstention")]


def load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cases = {}
    for line in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases[row["case_id"]] = row
    overall = dict(summary["overall"])
    # Token totals, from the cases, so runs recorded before they were summarized still compare.
    overall.setdefault("input_tokens", sum(r["totals"].get("input_tokens", 0) for r in cases.values()))
    overall.setdefault("output_tokens", sum(r["totals"].get("output_tokens", 0) for r in cases.values()))
    return {"manifest": manifest, "overall": overall, "cases": cases}


def _fmt(value: Any, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "s":
        return f"{value * 1000:.1f} ms" if value < 1 else f"{value:.2f} s"
    if kind == "usd":
        return f"${value:.4f}"
    return f"{int(value):,}"


def _delta(a: Any, b: Any, kind: str, higher_better: bool) -> str:
    if a is None or b is None or a == b:
        return "same" if a == b else ""
    diff = b - a
    if kind == "pct":
        text = f"{diff * 100:+.1f} pts"
    elif kind == "s":
        text = f"{diff * 1000:+.1f} ms" if max(abs(a), abs(b)) < 1 else f"{diff:+.2f} s"
    elif kind == "usd":
        text = f"{diff:+.4f}"
    else:
        text = f"{int(diff):+,}"
    better = (diff > 0) == higher_better
    return f"{text} ({'better' if better else 'worse'})"


def differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """What differs between the runs besides the system, so a score change can be read correctly."""
    ma, mb = a["manifest"], b["manifest"]
    notes = []
    if ma["eval_set"]["split"] != mb["eval_set"]["split"]:
        notes.append(f"different splits ({ma['eval_set']['split']} vs {mb['eval_set']['split']})")
    if ma["eval_set"]["sha256"] != mb["eval_set"]["sha256"]:
        notes.append("different eval sets")
    if ma["corpus"]["passages_sha256"] != mb["corpus"]["passages_sha256"]:
        notes.append("different corpus passages")
    if ma["git"].get("commit") != mb["git"].get("commit"):
        notes.append(f"different commits ({str(ma['git'].get('commit'))[:7]} vs {str(mb['git'].get('commit'))[:7]})")
    if ma["system"]["config_sha256"] != mb["system"]["config_sha256"]:
        notes.append("different system configuration")
    return notes


def case_changes(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str, Any, Any, bool]]:
    """(case id, field, value in A, value in B, B is better) for every shared case whose scores moved."""
    out = []
    for cid in sorted(set(a["cases"]) & set(b["cases"])):
        sa, sb = a["cases"][cid]["scores"], b["cases"][cid]["scores"]
        for key, label in CASE_FIELDS:
            va, vb = sa.get(key), sb.get(key)
            if va != vb and va is not None and vb is not None:
                out.append((cid, label, va, vb, float(vb) > float(va)))
    return out


def render(a: dict[str, Any], b: dict[str, Any]) -> str:
    ma, mb = a["manifest"], b["manifest"]
    lines = [f"{tag}: {m['run_id']}  ({m['system']['name']}, {m['eval_set']['domain']}, "
             f"{m['eval_set']['split']}, {m['eval_set']['cases']} cases)" for tag, m in (("A", ma), ("B", mb))]
    notes = differences(a, b)
    lines.append("Differences: " + ("; ".join(notes) if notes else "none besides the run itself"))
    lines += ["", "| Metric | A | B | Change |", "|---|---|---|---|"]
    for key, label, kind, higher in METRICS:
        va, vb = a["overall"].get(key), b["overall"].get(key)
        lines.append(f"| {label} | {_fmt(va, kind)} | {_fmt(vb, kind)} | {_delta(va, vb, kind, higher)} |")
    changes = case_changes(a, b)
    shared = len(set(a["cases"]) & set(b["cases"]))
    lines += ["", f"Cases compared: {shared}. Cases that changed: {len({c[0] for c in changes})}."]
    for cid, label, va, vb, better in changes:
        lines.append(f"  {'+' if better else '-'} {cid} {label}: {va} -> {vb}")
    return "\n".join(lines)
