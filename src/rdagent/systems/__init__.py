"""Systems under test. Each implements rdagent.evals.system.AnswerSystem."""

from __future__ import annotations

from rdagent.ingest import load_passages


def build_system(name: str, domain: str):
    if name == "bm25-baseline":
        from rdagent.systems.bm25 import BM25Baseline

        return BM25Baseline(load_passages(domain))
    raise KeyError(f"unknown system {name!r}")
