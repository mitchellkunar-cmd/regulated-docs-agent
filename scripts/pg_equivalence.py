"""Exact search equivalence: NumPy (in-memory) vs pgvector, same embeddings, filters, metric and ties.

    docker compose up -d && python -m rdagent.store.migrate
    python -m rdagent.store.sync --domain fda_manufacturing && python -m rdagent.store.sync --domain insurance
    python scripts/pg_equivalence.py [--k 100] [--json results/bench/pg_equivalence.json]

For every eval and adversarial question (rankings only, no answers or scoring, so all splits are used)
and several filters, both backends return their top k sections. Reported: how many result lists are
identical in order, the largest score difference, and every position where the order differs, with
the score gap between the swapped sections. A swap is a near-tie when that gap is within the
tolerance (float32 dot products summed in different orders differ by about 1e-7).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from ranking_snapshot import questions  # scripts/ is on the path when run as a script

from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata
from rdagent.retrieval.embeddings import EMBEDDERS, Embedder, EmbeddingStore, WindowConfig
from rdagent.store import pg
from rdagent.store.base import Principal, SearchFilter
from rdagent.store.memory import InMemoryVectorStore
from rdagent.store.sync import window_rows

DOMAINS = ("fda_manufacturing", "insurance")
TOLERANCE = 1e-5


def filters(domain: str, meta: dict) -> dict[str, SearchFilter]:
    """Every filter includes the domain: the database holds both domains for the same tenant."""
    docs = sorted(meta)
    types = sorted({m.doc_type for m in meta.values()})
    juris = sorted({m.jurisdiction for m in meta.values() if m.jurisdiction})
    d = frozenset({domain})
    return {
        "domain-only": SearchFilter(domains=d),
        "half-the-documents": SearchFilter(domains=d, doc_ids=frozenset(docs[::2])),
        f"type={types[0]}": SearchFilter(domains=d, doc_types=frozenset(types[:1])),
        f"jurisdiction={juris[-1]}": SearchFilter(domains=d, jurisdictions=frozenset(juris[-1:])),
    }


def compare(a: list, b: list) -> dict:
    ids_a, ids_b = [h.passage_id for h in a], [h.passage_id for h in b]
    sa, sb = {h.passage_id: h.score for h in a}, {h.passage_id: h.score for h in b}
    common = set(sa) & set(sb)
    diff = max((abs(sa[p] - sb[p]) for p in common), default=0.0)
    swaps = []
    for pos, (x, y) in enumerate(zip(ids_a, ids_b, strict=False)):
        if x != y:
            gap = abs(sa.get(x, np.nan) - sa.get(y, np.nan)) if y in sa else float("nan")
            swaps.append((pos, x, y, gap))
    return {"identical": ids_a == ids_b, "len": (len(ids_a), len(ids_b)), "max_score_diff": diff,
            "swaps": swaps, "near_tie_only": all(not math.isnan(g) and g <= TOLERANCE for *_, g in swaps)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--embedder", default="bge-small")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    spec = EMBEDDERS[args.embedder]
    cfg = WindowConfig()
    embedder = Embedder(spec)
    store = EmbeddingStore(spec)
    key = pg.model_key(spec.key, store.identity)
    principal = Principal("public", frozenset({"public"}))
    report: dict = {"k": args.k, "model_key": key, "config": cfg.label(), "tolerance": TOLERANCE, "domains": {}}
    with pg.connect("reader") as conn:
        remote = pg.PgVectorStore(conn)
        for domain in DOMAINS:
            passages = list(load_passages(domain).values())
            meta = load_metadata(domain)
            rows = window_rows(passages, cfg, meta)
            vectors = store.get([r[2] for r in rows], embedder)
            index = {p.passage_id: i for i, p in enumerate(passages)}
            owner = np.array([index[r[0]] for r in rows])
            local = InMemoryVectorStore(passages, meta, key, cfg.label(), vectors, owner, domain)
            qs = questions(domain)
            out: dict = {}
            for fname, flt in filters(domain, meta).items():
                results, t_np, t_pg = [], 0.0, 0.0
                for _, q in qs:
                    qv = embedder.query(q)
                    t = time.perf_counter()
                    a = local.search(principal, key, cfg.label(), qv, args.k, flt)
                    t_np += time.perf_counter() - t
                    t = time.perf_counter()
                    b = remote.search(principal, key, cfg.label(), qv, args.k, flt)
                    t_pg += time.perf_counter() - t
                    results.append(compare(a, b))
                out[fname] = {
                    "questions": len(results),
                    "identical_order": sum(r["identical"] for r in results),
                    "differing": sum(not r["identical"] for r in results),
                    "differing_near_ties_only": sum((not r["identical"]) and r["near_tie_only"] for r in results),
                    "same_length": sum(r["len"][0] == r["len"][1] for r in results),
                    "max_score_diff": max(r["max_score_diff"] for r in results),
                    "swaps": [s for r in results for s in r["swaps"]][:10],
                    "numpy_ms_per_query": round(1000 * t_np / len(results), 2),
                    "pgvector_exact_ms_per_query": round(1000 * t_pg / len(results), 2),
                }
                print(domain, fname, json.dumps({k: v for k, v in out[fname].items() if k != "swaps"}))
            report["domains"][domain] = out
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
