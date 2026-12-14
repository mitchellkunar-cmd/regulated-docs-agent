"""Load a domain's corpus into PostgreSQL, incrementally.

    python -m rdagent.store.sync --domain insurance [--tenant public --groups public]
                                 [--embedder bge-small] [--window 160 --stride 120 --context heading]
                                 [--retire-missing | --purge-missing] [--ann]

For each document in the manifest: unchanged content is skipped; changed content becomes a new
version; windows for the chosen model and window config are added where missing, with vectors from
the content-addressed embedding cache (so only text never embedded before is embedded now). Documents
in the database but no longer in the manifest are left alone unless --retire-missing (mark not
current, kept for as-of queries and audit) or --purge-missing (delete) is given.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from rdagent.ingest import PassageRecord, load_passages
from rdagent.metadata import load_metadata
from rdagent.retrieval.embeddings import (
    EMBEDDERS,
    Embedder,
    EmbeddingStore,
    WindowConfig,
    context_line,
    text_key,
    windows,
)
from rdagent.store import pg


def window_rows(passages: list[PassageRecord], cfg: WindowConfig, meta: dict) -> list[tuple[str, int, str]]:
    rows = []
    for p in passages:
        ctx = context_line(cfg, meta[p.doc_id].title, meta[p.doc_id].to_dict()) if p.doc_id in meta else ""
        for ordinal, text in enumerate(windows(p, cfg, ctx)):
            rows.append((p.passage_id, ordinal, text))
    return rows


def sync(domain: str, tenant: str = "public", groups: tuple[str, ...] = ("public",), embedder: str = "bge-small",
         cfg: WindowConfig | None = None, missing: str = "keep", ann: bool = False) -> dict:
    cfg = cfg or WindowConfig()
    spec = EMBEDDERS[embedder]
    store = EmbeddingStore(spec)
    key = pg.model_key(spec.key, store.identity)
    passages = list(load_passages(domain).values())
    meta = load_metadata(domain)
    rows = window_rows(passages, cfg, meta)
    t = time.perf_counter()
    vectors = store.get([r[2] for r in rows], Embedder(spec))
    embed_s = time.perf_counter() - t
    by_passage: dict[str, list[tuple[str, int, str, object]]] = defaultdict(list)
    for (pid, ordinal, text), vec in zip(rows, vectors, strict=True):
        by_passage[pid].append((pid, ordinal, text_key(text), vec))
    by_doc: dict[str, list[PassageRecord]] = defaultdict(list)
    for p in passages:
        by_doc[p.doc_id].append(p)

    with pg.connect("admin", autocommit=True) as admin:
        pg.ensure_tenant(admin, tenant, tenant, groups)
        pg.register_model(admin, key, spec.model, spec.dim, store.identity)
    counts: dict[str, int] = defaultdict(int)
    t = time.perf_counter()
    with pg.connect("ingest") as conn:
        ing = pg.PgIngestor(conn, tenant)
        for doc_id, secs in by_doc.items():
            res = ing.sync_document(domain, meta[doc_id], secs, groups)
            counts[res.status] += 1
            wins = [w for p in secs for w in by_passage[p.passage_id]]
            counts["windows_added"] += ing.add_windows(res.version_id, key, cfg.label(), wins)
        if missing != "keep":
            conn.execute("SELECT set_config('rda.tenant', %s, false)", (tenant,))
            have = {r[0] for r in conn.execute("SELECT doc_id FROM rda.documents WHERE tenant_id = %s AND domain = %s",
                                               (tenant, domain)).fetchall()}
            for doc_id in sorted(have - set(by_doc)):
                done = ing.purge_document(doc_id) if missing == "purge" else ing.retire_document(doc_id)
                counts["purged" if missing == "purge" else "retired"] += int(done)
        conn.commit()
    load_s = time.perf_counter() - t
    if ann:
        with pg.connect("admin", autocommit=True) as admin:
            pg.create_ann_index(admin, key, cfg.label(), spec.dim)
    return {"domain": domain, "tenant": tenant, "model_key": key, "config": cfg.label(), **counts,
            "texts_embedded": store.embedded_last, "embed_s": round(embed_s, 2), "load_s": round(load_s, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--tenant", default="public")
    ap.add_argument("--groups", nargs="+", default=["public"])
    ap.add_argument("--embedder", default="bge-small", choices=sorted(EMBEDDERS))
    ap.add_argument("--window", type=int, default=160)
    ap.add_argument("--stride", type=int, default=120)
    ap.add_argument("--context", default="heading")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--retire-missing", action="store_true")
    group.add_argument("--purge-missing", action="store_true")
    ap.add_argument("--ann", action="store_true", help="also build the HNSW index for this model and config")
    args = ap.parse_args()
    missing = "retire" if args.retire_missing else "purge" if args.purge_missing else "keep"
    print(sync(args.domain, args.tenant, tuple(args.groups), args.embedder,
               WindowConfig(args.window, args.stride, args.context), missing, args.ann))


if __name__ == "__main__":
    main()
