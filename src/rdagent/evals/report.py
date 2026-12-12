"""Aggregate per-case scores into summaries and the README comparison table."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from rdagent.evals.metrics import percentile

GATED_METRICS = ["answer_accuracy", "recall_at_5", "citation_precision", "abstention_accuracy"]


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """rows: one dict per case with `scores`, `totals`, `category`, `difficulty` and `status`."""
    if not rows:
        raise ValueError("no cases to summarize")
    s = [r["scores"] for r in rows]
    lat = [r["totals"]["latency_s"] for r in rows]
    return {
        "n": len(rows),
        "errors": sum(r["status"] == "error" for r in rows),
        "answer_accuracy": _mean(float(x["answer_correct"]) for x in s),
        "recall_at_5": _mean(x["recall_at_5"] for x in s),
        "doc_recall_at_5": _mean(x["doc_recall_at_5"] for x in s),
        "citation_precision": _mean(x["citation_precision"] for x in s),
        "citation_recall": _mean(x["citation_recall"] for x in s),
        "facts_covered": _mean(x["facts_covered"] for x in s),
        "abstention_accuracy": _mean(float(x["abstention_correct"]) for x in s),
        "p50_latency_s": round(percentile(lat, 50), 4),
        "p95_latency_s": round(percentile(lat, 95), 4),
        "input_tokens": sum(r["totals"].get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r["totals"].get("output_tokens", 0) for r in rows),
        "cost_per_query_usd": round(sum(r["totals"]["cost_usd"] for r in rows) / len(rows), 6),
        "total_cost_usd": round(sum(r["totals"]["cost_usd"] for r in rows), 6),
    }


def breakdown(rows: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def markdown_table(summaries: dict[str, dict[str, Any]], label: str = "System") -> str:
    lines = [
        (f"| {label} | Cases | Answer accuracy | Recall@5 | Citation precision | Abstention accuracy "
         "| p50 latency | p95 latency | Cost per query |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['n']} | {_pct(s['answer_accuracy'])} | {_pct(s['recall_at_5'])} | "
            f"{_pct(s['citation_precision'])} | {_pct(s['abstention_accuracy'])} | {s['p50_latency_s']:.2f}s | "
            f"{s['p95_latency_s']:.2f}s | ${s['cost_per_query_usd']:.4f} |"
        )
    return "\n".join(lines) + "\n"
