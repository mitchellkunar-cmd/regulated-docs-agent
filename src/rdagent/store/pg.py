"""PostgreSQL + pgvector backend: persistence, versions, incremental ingestion, access control, audit.

Three connections, three roles (db/migrations/001_schema.sql):
    admin   the bootstrap user: migrations, tenants, model registration, vector indexes
    ingest  rda_ingest: writes documents, versions, sections and windows for its session tenant
    reader  rda_reader: searches; sees only its tenant's documents granted to its groups

Every reader and ingest transaction sets the principal with set_config(..., is_local => true), so a
pooled connection never carries one request's tenant into the next.

Search is exact by default: every window of the model is scored (inner product of normalized vectors),
sections take their best window, ties go to the lower passage id in byte order (COLLATE "C", the same
order Python uses). Approximate search uses an HNSW index on the same expression and pgvector's
iterative index scan, then aggregates the candidate windows the same way.

Connection settings come from the environment, falling back to the project's .env (gitignored):
RDA_PG_HOST (127.0.0.1), RDA_PG_PORT (54329), RDA_PG_DB (rda), RDA_ADMIN_USER, RDA_ADMIN_PASSWORD,
RDA_READER_PASSWORD, RDA_INGEST_PASSWORD. Passwords are never logged or written anywhere else.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rdagent.ingest import PassageRecord
from rdagent.metadata import DocumentMeta
from rdagent.store.base import Principal, SearchFilter, SectionHit, section_path

ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = ROOT / "db" / "migrations"
ROLES = {"reader": ("rda_reader", "RDA_READER_PASSWORD"), "ingest": ("rda_ingest", "RDA_INGEST_PASSWORD")}
CONNECT_TIMEOUT_S = 10
STATEMENT_TIMEOUT_MS = 120_000


def _settings() -> dict[str, str]:
    env: dict[str, str] = {}
    dotenv = ROOT / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                env[key.strip()] = value.strip()
    env.update({k: v for k, v in os.environ.items() if k.startswith("RDA_")})
    return env


def available() -> bool:
    """Whether a database is configured and reachable (tests skip without one)."""
    try:
        with connect("reader") as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 - any failure means "not available"
        return False


def connect(role: str = "reader", *, autocommit: bool = False):
    import psycopg
    from pgvector.psycopg import register_vector

    s = _settings()
    if role == "admin":
        user, password = s.get("RDA_ADMIN_USER", "rda_admin"), s.get("RDA_ADMIN_PASSWORD")
    else:
        user, key = ROLES[role]
        password = s.get(key)
    if not password:
        raise RuntimeError(f"no password configured for the {role} role (set it in .env)")
    conn = psycopg.connect(host=s.get("RDA_PG_HOST", "127.0.0.1"), port=int(s.get("RDA_PG_PORT", "54329")),
                           dbname=s.get("RDA_PG_DB", "rda"), user=user, password=password,
                           connect_timeout=CONNECT_TIMEOUT_S, autocommit=autocommit,
                           options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}")
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass  # the extension isn't installed yet (before the first migration)
    return conn


# -- migrations ----------------------------------------------------------------------------------

def migrate(conn=None) -> list[str]:
    """Apply db/migrations/*.sql in order, each once, recording a checksum. A migration that changed
    after it was applied is an error, not a silent re-run."""
    own = conn is None
    conn = conn or connect("admin", autocommit=True)
    applied: list[str] = []
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS public.rda_schema_migrations (
            name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())""")
        done = dict(conn.execute("SELECT name, checksum FROM public.rda_schema_migrations").fetchall())
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db = conn.execute("SELECT current_database()").fetchone()[0]
        conn.execute(f'GRANT CREATE ON DATABASE "{db}" TO rda_owner')
        for path in sorted(MIGRATIONS.glob("*.sql")):
            text = path.read_text(encoding="utf-8")
            checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if path.name in done:
                if done[path.name] != checksum:
                    raise RuntimeError(f"{path.name} changed after it was applied; add a new migration instead")
                continue
            with conn.transaction():
                conn.execute("SET LOCAL ROLE rda_owner")
                conn.execute(text)
                conn.execute("RESET ROLE")
                conn.execute("INSERT INTO public.rda_schema_migrations (name, checksum) VALUES (%s, %s)",
                             (path.name, checksum))
            applied.append(path.name)
    finally:
        if own:
            conn.close()
    return applied


# -- administration (bootstrap user) -------------------------------------------------------------

def ensure_tenant(conn, tenant: str, name: str, groups: Iterable[str]) -> None:
    Principal(tenant, frozenset(groups))  # validates the names
    with conn.transaction():
        conn.execute("INSERT INTO rda.tenants (tenant_id, name) VALUES (%s, %s) ON CONFLICT DO NOTHING", (tenant, name))
        for g in groups:
            conn.execute("INSERT INTO rda.access_groups (tenant_id, group_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                         (tenant, g))


def model_key(spec_key: str, identity: dict) -> str:
    """A model's key includes a digest of its identity: a new library or ONNX file is a new model."""
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"{spec_key}@{digest}"


def register_model(conn, key: str, model_name: str, dim: int, identity: dict) -> None:
    with conn.transaction():
        row = conn.execute("SELECT dim, identity FROM rda.embedding_models WHERE model_key = %s", (key,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO rda.embedding_models (model_key, model_name, dim, identity) VALUES (%s, %s, %s, %s)",
                         (key, model_name, dim, json.dumps(identity, sort_keys=True)))
        elif row[0] != dim:
            raise ValueError(f"model {key} is registered with dimension {row[0]}, not {dim}")


def _ident(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def create_ann_index(conn, key: str, config: str, dim: int, m: int = 32, ef_construction: int = 200) -> str:
    """An HNSW index (inner product) on one model and window config's vectors. Returns its name.

    m=32, ef_construction=200 rather than pgvector's 16 and 64: regulatory text has many near-
    duplicate windows (the same clause in several policy forms, editions and window contexts), and on
    the real bge-small vectors the defaults left 13 of 131 queries with none of the exact top 10
    (recall@10 0.83 at 40 candidates; 0.989, worst query 0.5, with these settings and 100 candidates).
    """
    from psycopg import sql

    name = _ident("ann_", key, config, str(m), str(ef_construction))
    # A build is maintenance, not a query: the connection's statement timeout doesn't apply to it
    # (300k windows at m=32 take minutes).
    previous = conn.execute("SHOW statement_timeout").fetchone()[0]
    conn.execute("SET statement_timeout = 0")
    try:
        conn.execute(sql.SQL(
            "CREATE INDEX IF NOT EXISTS {name} ON rda.embedding_windows USING hnsw "
            "((embedding::vector({dim})) vector_ip_ops) WITH (m = {m}, ef_construction = {ef}) "
            "WHERE model_key = {key} AND config = {config}").format(
                name=sql.Identifier(name), dim=sql.Literal(dim), m=sql.Literal(m), ef=sql.Literal(ef_construction),
                key=sql.Literal(key), config=sql.Literal(config)))
    finally:
        conn.execute(sql.SQL("SET statement_timeout = {}").format(sql.Literal(previous)))
    return name


def drop_ann_indexes(conn) -> None:
    from psycopg import sql

    for (name,) in conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'rda' AND indexname LIKE 'ann\\_%'").fetchall():
        conn.execute(sql.SQL("DROP INDEX IF EXISTS rda.{}").format(sql.Identifier(name)))


# -- ingestion (rda_ingest) ----------------------------------------------------------------------

def content_hash(sections: Sequence[PassageRecord]) -> str:
    h = hashlib.sha256()
    for p in sections:
        h.update(f"{p.passage_id}\t{p.sha256}\n".encode())
    return h.hexdigest()


@dataclass
class SyncResult:
    status: str  # unchanged | new | new-version
    version_id: int
    windows_added: int = 0


class PgIngestor:
    """Writes one tenant's documents. Unchanged content is a no-op; changed content becomes a new
    version (the old one is kept, marked not current, with its windows); windows are added per
    (model, window config) only where missing."""

    def __init__(self, conn, tenant: str) -> None:
        Principal(tenant)
        self.conn, self.tenant = conn, tenant

    def _scope(self) -> None:
        self.conn.execute("SELECT set_config('rda.tenant', %s, true)", (self.tenant,))

    def sync_document(self, domain: str, meta: DocumentMeta, sections: Sequence[PassageRecord],
                      groups: Iterable[str]) -> SyncResult:
        chash = content_hash(sections)
        with self.conn.transaction():
            self._scope()
            self.conn.execute(
                """INSERT INTO rda.documents (tenant_id, doc_id, domain, title, doc_type, jurisdiction, applies_to, source_url)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (tenant_id, doc_id) DO UPDATE SET title = EXCLUDED.title, doc_type = EXCLUDED.doc_type,
                     jurisdiction = EXCLUDED.jurisdiction, applies_to = EXCLUDED.applies_to, source_url = EXCLUDED.source_url
                   WHERE (rda.documents.title, rda.documents.doc_type, rda.documents.jurisdiction, rda.documents.applies_to,
                          rda.documents.source_url) IS DISTINCT FROM
                         (EXCLUDED.title, EXCLUDED.doc_type, EXCLUDED.jurisdiction, EXCLUDED.applies_to, EXCLUDED.source_url)""",
                (self.tenant, meta.doc_id, domain, meta.title, meta.doc_type, meta.jurisdiction, meta.applies_to, meta.source_url))
            for g in groups:
                self.conn.execute("""INSERT INTO rda.document_access (tenant_id, doc_id, group_id) VALUES (%s, %s, %s)
                                     ON CONFLICT DO NOTHING""", (self.tenant, meta.doc_id, g))
            row = self.conn.execute(
                "SELECT version_id, is_current FROM rda.document_versions WHERE tenant_id = %s AND doc_id = %s AND content_sha256 = %s",
                (self.tenant, meta.doc_id, chash)).fetchone()
            if row and row[1]:
                return SyncResult("unchanged", row[0])
            current = self.conn.execute(
                "SELECT version_id FROM rda.document_versions WHERE tenant_id = %s AND doc_id = %s AND is_current",
                (self.tenant, meta.doc_id)).fetchone()
            if current:
                self.conn.execute(
                    """UPDATE rda.document_versions SET is_current = false, superseded_at = now(),
                       effective_to = coalesce(effective_to, %s::date) WHERE version_id = %s""",
                    (meta.effective_from, current[0]))
            if row:  # content returned to an earlier version: make that one current again
                self.conn.execute("UPDATE rda.document_versions SET is_current = true, superseded_at = NULL, effective_to = NULL WHERE version_id = %s", (row[0],))
                return SyncResult("new-version", row[0])
            version_id = self.conn.execute(
                """INSERT INTO rda.document_versions (tenant_id, doc_id, version_label, effective_from, source_sha256, content_sha256)
                   VALUES (%s, %s, %s, %s, %s, %s) RETURNING version_id""",
                (self.tenant, meta.doc_id, meta.version, meta.effective_from, meta.source_sha256, chash)).fetchone()[0]
            # COPY can't write to a table with row-level security, so rows are copied into a temporary
            # table and inserted from there: the INSERT is still checked by the policies.
            cols = "version_id, tenant_id, doc_id, passage_id, section, parent_section, path, ordinal, title, body, sha256"
            self.conn.execute("""CREATE TEMP TABLE stage_sections (version_id bigint, tenant_id text, doc_id text,
                passage_id text, section text, parent_section text, path text[], ordinal int, title text, body text,
                sha256 text) ON COMMIT DROP""")
            with self.conn.cursor().copy(f"COPY stage_sections ({cols}) FROM STDIN") as cp:
                for ordinal, p in enumerate(sections):
                    path = section_path(meta.doc_type, p.section)
                    cp.write_row((version_id, self.tenant, meta.doc_id, p.passage_id, p.section,
                                  path[-2] if len(path) > 1 else None, path, ordinal, p.title, p.text, p.sha256))
            self.conn.execute(f"INSERT INTO rda.sections ({cols}) SELECT {cols} FROM stage_sections")
            return SyncResult("new" if current is None else "new-version", version_id)

    def add_windows(self, version_id: int, key: str, config: str,
                    windows: Sequence[tuple[str, int, str, np.ndarray]]) -> int:
        """windows: (passage_id, ordinal, text_sha256, vector). Skipped if the version already has
        windows for this model and config."""
        with self.conn.transaction():
            self._scope()
            have = self.conn.execute(
                """SELECT count(*) FROM rda.embedding_windows w JOIN rda.sections s ON s.section_pk = w.section_pk
                   WHERE s.version_id = %s AND w.model_key = %s AND w.config = %s""", (version_id, key, config)).fetchone()[0]
            if have:
                return 0
            ids = dict(self.conn.execute("SELECT passage_id, section_pk FROM rda.sections WHERE version_id = %s",
                                         (version_id,)).fetchall())
            doc = self.conn.execute("SELECT doc_id FROM rda.document_versions WHERE version_id = %s", (version_id,)).fetchone()[0]
            cols = "section_pk, tenant_id, doc_id, model_key, config, ordinal, text_sha256, embedding"
            self.conn.execute("""CREATE TEMP TABLE stage_windows (section_pk bigint, tenant_id text, doc_id text,
                model_key text, config text, ordinal int, text_sha256 text, embedding vector) ON COMMIT DROP""")
            with self.conn.cursor().copy(f"COPY stage_windows ({cols}) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["bigint", "text", "text", "text", "text", "integer", "text", "vector"])
                for pid, ordinal, sha, vec in windows:
                    cp.write_row((ids[pid], self.tenant, doc, key, config, ordinal, sha, np.asarray(vec, dtype=np.float32)))
            self.conn.execute(f"INSERT INTO rda.embedding_windows ({cols}) SELECT {cols} FROM stage_windows")
            return len(windows)

    def retire_document(self, doc_id: str) -> bool:
        """Mark a document's current version as no longer current (kept for audit and as-of queries)."""
        with self.conn.transaction():
            self._scope()
            cur = self.conn.execute("""UPDATE rda.document_versions SET is_current = false, superseded_at = now()
                                       WHERE tenant_id = %s AND doc_id = %s AND is_current""", (self.tenant, doc_id))
            return cur.rowcount > 0

    def purge_document(self, doc_id: str) -> bool:
        """Delete a document and everything under it (versions, sections, windows, grants). The audit
        log keeps the record of the deletion."""
        with self.conn.transaction():
            self._scope()
            cur = self.conn.execute("DELETE FROM rda.documents WHERE tenant_id = %s AND doc_id = %s", (self.tenant, doc_id))
            return cur.rowcount > 0


# -- search (rda_reader) -------------------------------------------------------------------------

class PgVectorStore:
    def __init__(self, conn) -> None:
        self.conn = conn

    def _conditions(self, flt: SearchFilter | None) -> tuple[str, dict]:
        conds, params = [], {}
        if flt is not None and flt.as_of is not None:
            conds.append("(v.effective_from IS NULL OR v.effective_from <= %(as_of)s) "
                         "AND (v.effective_to IS NULL OR v.effective_to > %(as_of)s)")
            params["as_of"] = flt.as_of
        else:
            conds.append("v.is_current")
        if flt is not None:
            for field, col in (("domains", "d.domain"), ("doc_ids", "d.doc_id"), ("doc_types", "d.doc_type"),
                               ("jurisdictions", "d.jurisdiction")):
                values = getattr(flt, field)
                if values is not None:
                    conds.append(f"{col} = ANY(%({field})s)")
                    params[field] = sorted(values)
        return " AND ".join(conds), params

    def search(self, principal: Principal, model_key: str, config: str, query: np.ndarray, k: int,
               flt: SearchFilter | None = None, *, exact: bool = True, ef_search: int | None = None,
               candidates: int | None = None, explain: bool | str = False) -> list[SectionHit] | str:
        """Top k sections. With explain=True, returns the query plan instead of the results (same
        transaction settings and SQL), to check that approximate search uses the HNSW index;
        explain="analyze" runs the query and returns the plan with timings."""
        from pgvector import Vector
        from psycopg import sql

        cond, params = self._conditions(flt)
        q = Vector(np.asarray(query, dtype=np.float32))
        params.update(q=q, k=k, model=model_key, config=config)
        with self.conn.transaction():
            # JIT compilation costs more than these short queries save (measured ~1 s against ~1 ms).
            self.conn.execute("SELECT set_config('rda.tenant', %s, true), set_config('rda.groups', %s, true), "
                              "set_config('jit', 'off', true)", (principal.tenant, ",".join(sorted(principal.groups))))
            prefix = ("EXPLAIN (ANALYZE, BUFFERS) " if explain == "analyze" else "EXPLAIN ") if explain else ""
            if exact:
                # Score windows down to one row per section before joining, so the vectors never
                # travel through the joins. Hash joins are forced for this statement: the tenant
                # predicates (current_setting) make the planner estimate one row everywhere and pick
                # nested loops that compare every window with every document (measured: 5.5 s at
                # 60k windows, past the 120 s timeout at 300k).
                self.conn.execute("SELECT set_config('enable_nestloop', 'off', true)")
                rows = self.conn.execute(prefix + f"""
                    WITH sims AS MATERIALIZED (
                        SELECT w.section_pk, -(w.embedding <#> %(q)s) AS sim
                        FROM rda.embedding_windows w
                        WHERE w.model_key = %(model)s AND w.config = %(config)s),
                    scored AS (SELECT section_pk, max(sim) AS score FROM sims GROUP BY section_pk)
                    SELECT s.passage_id, s.doc_id, max(sc.score) AS score
                    FROM scored sc
                    JOIN rda.sections s ON s.section_pk = sc.section_pk
                    JOIN rda.document_versions v ON v.version_id = s.version_id
                    JOIN rda.documents d ON d.tenant_id = s.tenant_id AND d.doc_id = s.doc_id
                    WHERE {cond}
                    GROUP BY s.passage_id, s.doc_id
                    ORDER BY score DESC, s.passage_id COLLATE "C"
                    LIMIT %(k)s""", params).fetchall()
            else:
                dim = len(query)
                # Two statements. (1) Candidate windows from the HNSW index. Row-level security adds
                # tenant and document predicates the planner can't estimate (they call
                # visible_docs()), so left alone it picks a btree scan plus a sort: exact search in
                # disguise (measured: scripts/pg_ann_benchmark.py). Making sorts look expensive for
                # this one statement steers it to the index's order; the security predicates still
                # filter every row the index returns, and iterative scan continues until enough pass.
                self.conn.execute("SELECT set_config('hnsw.ef_search', %s, true), "
                                  "set_config('hnsw.iterative_scan', 'relaxed_order', true), "
                                  "set_config('enable_sort', 'off', true)", (str(int(ef_search or 40)),))
                params["cand"] = int(candidates or max(4 * k, 100))
                doc_cond = "AND w.doc_id = ANY(%(doc_ids)s)" if "doc_ids" in params else ""
                # Literals (not parameters) for model and config, so the planner can match the
                # partial HNSW index's WHERE clause.
                cand_sql = sql.SQL(prefix + """
                    SELECT w.section_pk, -((w.embedding::vector({dim})) <#> %(q)s::vector({dim})) AS sim
                    FROM rda.embedding_windows w
                    WHERE w.model_key = {model} AND w.config = {config} {doc_cond}
                    ORDER BY (w.embedding::vector({dim})) <#> %(q)s::vector({dim})
                    LIMIT %(cand)s""").format(dim=sql.Literal(dim), model=sql.Literal(model_key),
                                              config=sql.Literal(config), doc_cond=sql.SQL(doc_cond))
                cand = self.conn.execute(cand_sql, params).fetchall()
                if explain:
                    return "\n".join(r[0] for r in cand)
                self.conn.execute("SELECT set_config('enable_sort', 'on', true)")
                # (2) Sections of those windows, under the same security predicates and filters,
                # scored by their best candidate window.
                params.update(pks=[r[0] for r in cand], sims=[float(r[1]) for r in cand])
                rows = self.conn.execute(f"""
                    SELECT s.passage_id, s.doc_id, max(c.sim) AS score
                    FROM unnest(%(pks)s::bigint[], %(sims)s::float8[]) AS c(section_pk, sim)
                    JOIN rda.sections s ON s.section_pk = c.section_pk
                    JOIN rda.document_versions v ON v.version_id = s.version_id
                    JOIN rda.documents d ON d.tenant_id = s.tenant_id AND d.doc_id = s.doc_id
                    WHERE {cond}
                    GROUP BY s.passage_id, s.doc_id
                    ORDER BY score DESC, s.passage_id COLLATE "C"
                    LIMIT %(k)s""", params).fetchall()
        if explain:
            return "\n".join(r[0] for r in rows)
        return [SectionHit(pid, doc, float(score)) for pid, doc, score in rows]
