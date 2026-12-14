"""Approximate (HNSW) vs exact vector search in pgvector: recall, latency, build time and size.

    python scripts/pg_ann_benchmark.py real                 # real vectors of real text
    python scripts/pg_ann_benchmark.py synthetic 100000     # computational: random vectors

`real`: every distinct vector in the bge-small embedding cache (windows of the real corpus at every
window size and context tried in the chunking experiments: real text, real embeddings), loaded as
one-window sections of a benchmark tenant; queries are the real eval and adversarial questions.
Recall here is representative of this corpus's geometry, at a modest size.

`synthetic N`: N sections of 3 windows of random unit vectors; queries are data vectors plus a little
noise. Random high-dimensional vectors are the hard case for HNSW, so recall is pessimistic; the
latency, build time and size are what this mode is for.

Both go through the real query path (reader role, row-level security, joins, section aggregation)
and report recall@10 of sections against exact search for several ef_search values. The benchmark
tenant and its index are removed at the end (--keep to leave them).
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np

from rdagent.retrieval.embeddings import EMBEDDERS, Embedder, EmbeddingStore
from rdagent.store import pg
from rdagent.store.base import Principal

ROOT = Path(__file__).resolve().parents[1]
EF_VALUES = [10, 20, 40, 80, 160, 320]
K = 10


def load(tenant: str, key: str, config: str, vectors: np.ndarray, owner: np.ndarray, per_doc: int = 50) -> float:
    """Bulk-load as the bootstrap user (COPY; the benchmark measures search, not ingestion)."""
    n_sections = int(owner.max()) + 1
    t = time.perf_counter()
    with pg.connect("admin") as conn:
        conn.execute("SET synchronous_commit = off")
        docs = (n_sections + per_doc - 1) // per_doc
        with conn.cursor().copy("COPY rda.documents (tenant_id, doc_id, domain, title, doc_type) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", "bench", f"Doc {d}", "bench"))
        with conn.cursor().copy("COPY rda.document_access (tenant_id, doc_id, group_id) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", "bench"))
        version = {}
        with conn.cursor().copy("COPY rda.document_versions (tenant_id, doc_id, content_sha256) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", f"bench-{d}"))
        for vid, doc in conn.execute("SELECT version_id, doc_id FROM rda.document_versions WHERE tenant_id = %s", (tenant,)):
            version[doc] = vid
        with conn.cursor().copy("COPY rda.sections (version_id, tenant_id, doc_id, passage_id, section, ordinal, body, sha256) FROM STDIN") as cp:
            for s in range(n_sections):
                doc = f"d{s // per_doc}"
                cp.write_row((version[doc], tenant, doc, f"{doc}#s{s:08d}", f"s{s}", s % per_doc, "", ""))
        pk = {pid: spk for spk, pid in conn.execute("SELECT section_pk, passage_id FROM rda.sections WHERE tenant_id = %s", (tenant,))}
        with conn.cursor().copy("COPY rda.embedding_windows (section_pk, tenant_id, doc_id, model_key, config, ordinal, text_sha256, embedding) "
                                "FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["bigint", "text", "text", "text", "text", "integer", "text", "vector"])
            for w, s in enumerate(owner.tolist()):
                doc = f"d{s // per_doc}"
                cp.write_row((pk[f"{doc}#s{s:08d}"], tenant, doc, key, config, w, "", vectors[w]))
        conn.commit()
        conn.execute("ANALYZE rda.embedding_windows")
        conn.commit()
    return time.perf_counter() - t


def run(mode: str, n: int, keep: bool) -> dict:
    tenant = f"bench-{uuid.uuid4().hex[:6]}"
    rng = np.random.default_rng(0)
    if mode == "real":
        spec = EMBEDDERS["bge-small"]
        store = EmbeddingStore(spec)
        vectors = store.vectors.astype(np.float32)
        owner = np.arange(len(vectors))
        from ranking_snapshot import questions  # scripts/ is on the path when run as a script

        emb = Embedder(spec)
        queries = [emb.query(q) for d in ("fda_manufacturing", "insurance") for _, q in questions(d)]
        dim = spec.dim
    else:
        dim, per = 384, 3
        vectors = rng.standard_normal((n * per, dim), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        owner = np.repeat(np.arange(n), per)
        picks = rng.choice(len(vectors), 100, replace=False)
        queries = [(vectors[i] + 0.05 * rng.standard_normal(dim).astype(np.float32)) for i in picks]
        queries = [q / np.linalg.norm(q) for q in queries]
    key, config = f"bench-{mode}@{dim}", "bench"
    out: dict = {"mode": mode, "sections": int(owner.max()) + 1, "windows": len(vectors), "dim": dim,
                 "queries": len(queries), "k": K}
    with pg.connect("admin", autocommit=True) as admin:
        pg.ensure_tenant(admin, tenant, tenant, ["bench"])
        pg.register_model(admin, key, "benchmark", dim, {"benchmark": mode})
    try:
        out["load_s"] = load(tenant, key, config, vectors, owner)
        principal = Principal(tenant, frozenset({"bench"}))
        with pg.connect("reader") as conn:
            store_pg = pg.PgVectorStore(conn)
            exact, t_exact = [], []
            for q in queries:
                t = time.perf_counter()
                exact.append([h.passage_id for h in store_pg.search(principal, key, config, q, K)])
                t_exact.append(time.perf_counter() - t)
            out["exact_ms_p50"] = 1000 * float(np.median(t_exact))
            out["exact_ms_p95"] = 1000 * float(np.percentile(t_exact, 95))
        with pg.connect("admin", autocommit=True) as admin:
            admin.execute("SET maintenance_work_mem = '1GB'")
            t = time.perf_counter()
            name = pg.create_ann_index(admin, key, config, dim)
            out["index_build_s"] = time.perf_counter() - t
            out["index_mb"] = admin.execute("SELECT pg_relation_size(%s)", (f"rda.{name}",)).fetchone()[0] / 1e6
            out["table_mb"] = admin.execute("SELECT pg_total_relation_size('rda.embedding_windows')").fetchone()[0] / 1e6
        out["ann"] = []
        with pg.connect("reader") as conn:
            store_pg = pg.PgVectorStore(conn)
            plan = conn.execute("EXPLAIN " + "SELECT 1").fetchone()  # warm the connection
            del plan
            for ef in EF_VALUES:
                recalls, times = [], []
                for q, truth in zip(queries, exact, strict=True):
                    t = time.perf_counter()
                    got = [h.passage_id for h in store_pg.search(principal, key, config, q, K, exact=False,
                                                                 ef_search=ef, candidates=max(ef, 4 * K))]
                    times.append(time.perf_counter() - t)
                    recalls.append(len(set(got) & set(truth)) / max(1, len(truth)))
                row = {"ef_search": ef, "recall_at_10": float(np.mean(recalls)), "min_recall": float(np.min(recalls)),
                       "ms_p50": 1000 * float(np.median(times)), "ms_p95": 1000 * float(np.percentile(times, 95))}
                out["ann"].append(row)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
            # Confirm the planner actually used the HNSW index.
            conn.execute("SELECT set_config('rda.tenant', %s, false), set_config('rda.groups', 'bench', false)", (tenant,))
            from pgvector import Vector

            plan = "\n".join(r[0] for r in conn.execute(
                f"EXPLAIN SELECT window_pk FROM rda.embedding_windows w WHERE w.model_key = '{key}' AND w.config = '{config}' "
                f"ORDER BY (w.embedding::vector({dim})) <#> %s::vector({dim}) LIMIT 40", (Vector(queries[0]),)).fetchall())
            out["uses_hnsw_index"] = "ann_" in plan
    finally:
        if not keep:
            with pg.connect("admin", autocommit=True) as admin:
                admin.execute("DELETE FROM rda.tenants WHERE tenant_id = %s", (tenant,))
                admin.execute("DELETE FROM rda.embedding_models WHERE model_key = %s", (key,))
                for (idx,) in admin.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'rda' AND indexdef LIKE %s",
                                            (f"%{key}%",)).fetchall():
                    admin.execute(f'DROP INDEX IF EXISTS rda."{idx}"')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "synthetic"])
    ap.add_argument("n", nargs="?", type=int, default=10_000, help="sections (synthetic mode)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    res = run(args.mode, args.n, args.keep)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "ann"}))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
