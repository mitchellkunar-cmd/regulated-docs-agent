"""Aggregate per-case results into the comparison table that goes at the top of the README."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rdagent.evals.metrics import percentile


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    strategy: str  # "vector", "vectorless" or "hybrid"
    answerable: bool
    recall_at_5: float | None  # None for unanswerable cases
    answer_correct: bool
    citation_precision: float
    abstention_correct: bool
    latency_s: float
    cost_usd: float


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    n: int
    recall_at_5: float
    answer_accuracy: float
    citation_precision: float
    abstention_accuracy: float
    p50_latency_s: float
    p95_latency_s: float
    cost_per_query_usd: float


def summarize(results: Iterable[CaseResult]) -> list[StrategySummary]:
    by_strategy: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_strategy[r.strategy].append(r)

    summaries = []
    for strategy, rows in sorted(by_strategy.items()):
        recalls = [r.recall_at_5 for r in rows if r.recall_at_5 is not None]
        latencies = [r.latency_s for r in rows]
        summaries.append(
            StrategySummary(
                strategy=strategy,
                n=len(rows),
                recall_at_5=sum(recalls) / len(recalls) if recalls else 0.0,
                answer_accuracy=sum(r.answer_correct for r in rows) / len(rows),
                citation_precision=sum(r.citation_precision for r in rows) / len(rows),
                abstention_accuracy=sum(r.abstention_correct for r in rows) / len(rows),
                p50_latency_s=percentile(latencies, 50),
                p95_latency_s=percentile(latencies, 95),
                cost_per_query_usd=sum(r.cost_usd for r in rows) / len(rows),
            )
        )
    return summaries


def markdown_table(summaries: Sequence[StrategySummary]) -> str:
    header = (
        "| Strategy | Cases | Recall@5 | Answer accuracy | Citation precision | Abstention accuracy "
        "| p50 latency | p95 latency | Cost per query |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = [
        f"| {s.strategy} | {s.n} | {s.recall_at_5:.1%} | {s.answer_accuracy:.1%} | "
        f"{s.citation_precision:.1%} | {s.abstention_accuracy:.1%} | {s.p50_latency_s:.2f}s | "
        f"{s.p95_latency_s:.2f}s | ${s.cost_per_query_usd:.4f} |"
        for s in summaries
    ]
    return header + "\n".join(rows) + "\n"
