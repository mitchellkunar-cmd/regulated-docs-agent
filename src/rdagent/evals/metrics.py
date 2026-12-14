"""Retrieval and answer metrics.

Retrieval quality and answer quality are scored separately so a wrong answer can be traced to
either "the right passage was never retrieved" or "the passage was there and the model misused it".
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from rdagent.evals.schema import Citation


def _keys(citations: Sequence[Citation], *, doc_only: bool) -> list[tuple[str, str]]:
    return [(c.doc_id, "") if doc_only else c.key() for c in citations]


def recall_at_k(
    retrieved: Sequence[Citation], gold: Sequence[Citation], k: int, *, doc_only: bool = False
) -> float:
    """Share of gold passages found in the top k retrieved results.

    With doc_only=True a gold passage counts as found if any section of its document is retrieved.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    gold_keys = set(_keys(gold, doc_only=doc_only))
    if not gold_keys:
        raise ValueError("recall is undefined without gold citations")
    top = set(_keys(retrieved[:k], doc_only=doc_only))
    return len(gold_keys & top) / len(gold_keys)


def reciprocal_rank(retrieved: Sequence[Citation], gold: Sequence[Citation]) -> float:
    """1 / rank of the first gold passage in the retrieved list, or 0 when none was retrieved."""
    gold_keys = set(_keys(gold, doc_only=False))
    for rank, c in enumerate(retrieved, start=1):
        if c.key() in gold_keys:
            return 1.0 / rank
    return 0.0


def citation_scores(cited: Sequence[Citation], gold: Sequence[Citation]) -> tuple[float, float]:
    """(precision, recall) of the citations an answer gives, against the gold citations.

    An answer that cites nothing gets precision 1.0 only when nothing should have been cited.
    """
    cited_keys, gold_keys = set(_keys(cited, doc_only=False)), set(_keys(gold, doc_only=False))
    if not cited_keys:
        precision = 1.0 if not gold_keys else 0.0
    else:
        precision = len(cited_keys & gold_keys) / len(cited_keys)
    recall = 1.0 if not gold_keys else len(cited_keys & gold_keys) / len(gold_keys)
    return precision, recall


def abstention_correct(answerable: bool, abstained: bool) -> bool:
    """The agent must answer answerable questions and decline the rest."""
    return answerable != abstained


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile, for latency reporting (p50, p95)."""
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]
