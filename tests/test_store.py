"""Storage backends: the in-memory store everywhere; PostgreSQL integration when a database is running.

The PostgreSQL tests use their own tenants (random names), check that access control is enforced by
the database (a query with no filters sees only what the principal may read), versioning, as-of
queries, retire and purge, and the audit log, and remove their tenants afterwards.
"""

import uuid
from datetime import date

import numpy as np
import pytest

from rdagent.ingest import PassageRecord, text_hash
from rdagent.metadata import DocumentMeta
from rdagent.store.base import Principal, SearchFilter, SectionHit, order_hits, section_path
from rdagent.store.memory import InMemoryVectorStore


def rec(pid: str, text: str) -> PassageRecord:
    doc, _, section = pid.partition("#")
    return PassageRecord(pid, doc, "policy", section, "", text, text_hash(text))


def unit(*v: float) -> np.ndarray:
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


# ---------- base and in-memory ----------

def test_principal_names_are_validated():
    with pytest.raises(ValueError):
        Principal("tenant'; drop table x; --")
    Principal("acme-1", frozenset({"claims", "legal.read"}))


def test_section_paths():
    assert section_path("cfr", "211.192") == ["211", "211.192"]
    assert section_path("policy", "VII.G.1") == ["VII", "VII.G", "VII.G.1"]
    assert section_path("warning_letter", "Violation 1") == ["Violation 1"]


def test_order_hits_breaks_ties_by_passage_id():
    hits = [SectionHit("b#1", "b", 0.5), SectionHit("a#1", "a", 0.5), SectionHit("c#1", "c", 0.9)]
    assert [h.passage_id for h in order_hits(hits)] == ["c#1", "a#1", "b#1"]


def memory_store():
    passages = [rec("a#1", "x"), rec("a#2", "y"), rec("b#1", "z"), rec("c#1", "w")]
    meta = {
        "a": DocumentMeta("a", "A", "policy", "NY", access_groups=("claims",)),
        "b": DocumentMeta("b", "B", "statute", "CA", access_groups=("legal",)),
        "c": DocumentMeta("c", "C", "policy", "CA", tenant="other", access_groups=("claims",)),
    }
    vectors = np.stack([unit(1, 0), unit(1, 1), unit(0, 1), unit(1, 0.1), unit(1, 0)])
    owner = np.array([0, 0, 1, 2, 3])  # a#1 has two windows
    return InMemoryVectorStore(passages, meta, "m", "cfg", vectors, owner, "dom")


def test_memory_search_takes_each_sections_best_window_and_applies_the_principal():
    s = memory_store()
    hits = s.search(Principal("public", frozenset({"claims", "legal"})), "m", "cfg", unit(1, 0), 10)
    assert [h.passage_id for h in hits] == ["a#1", "b#1", "a#2"]  # c is another tenant's
    assert hits[0].score == pytest.approx(1.0)
    only_claims = s.search(Principal("public", frozenset({"claims"})), "m", "cfg", unit(1, 0), 10)
    assert {h.doc_id for h in only_claims} == {"a"}
    assert s.search(Principal("public"), "m", "cfg", unit(1, 0), 10) == []


def test_memory_filters():
    s = memory_store()
    p = Principal("public", frozenset({"claims", "legal"}))
    assert {h.doc_id for h in s.search(p, "m", "cfg", unit(1, 0), 10, SearchFilter(jurisdictions=frozenset({"CA"})))} == {"b"}
    assert {h.doc_id for h in s.search(p, "m", "cfg", unit(1, 0), 10, SearchFilter(doc_types=frozenset({"policy"})))} == {"a"}
    assert s.search(p, "m", "cfg", unit(1, 0), 10, SearchFilter(domains=frozenset({"elsewhere"}))) == []
    with pytest.raises(ValueError):
        s.search(p, "m", "cfg", unit(1, 0), 10, exact=False)
    with pytest.raises(KeyError):
        s.search(p, "other-model", "cfg", unit(1, 0), 10)


# ---------- PostgreSQL ----------

pg = pytest.importorskip("rdagent.store.pg")
needs_db = pytest.mark.skipif(not pg.available(), reason="no PostgreSQL configured (docker compose up -d)")
MODEL = "test-2d@00000000"


@pytest.fixture
def tenants():
    alpha, beta = f"t-test-{uuid.uuid4().hex[:8]}", f"t-test-{uuid.uuid4().hex[:8]}"
    with pg.connect("admin", autocommit=True) as admin:
        pg.ensure_tenant(admin, alpha, "Alpha", ["claims", "legal"])
        pg.ensure_tenant(admin, beta, "Beta", ["claims"])
        pg.register_model(admin, MODEL, "test", 2, {"test": True})
    yield alpha, beta
    with pg.connect("admin", autocommit=True) as admin:
        admin.execute("DELETE FROM rda.tenants WHERE tenant_id = ANY(%s)", ([alpha, beta],))


def load(tenant: str, doc: str, groups, sections, vectors, effective="2025-01-01"):
    meta = DocumentMeta(doc, doc.upper(), "policy", "NY", effective_from=effective, version=effective)
    with pg.connect("ingest") as conn:
        ing = pg.PgIngestor(conn, tenant)
        res = ing.sync_document("test", meta, sections, groups)
        ing.add_windows(res.version_id, MODEL, "cfg",
                        [(p.passage_id, 0, p.sha256, v) for p, v in zip(sections, vectors, strict=True)])
        conn.commit()
    return res


def search(tenant, groups, flt=None, k=10):
    with pg.connect("reader") as conn:
        return pg.PgVectorStore(conn).search(Principal(tenant, frozenset(groups)), MODEL, "cfg", unit(1, 0), k, flt)


@needs_db
def test_row_level_security_isolates_tenants_and_groups(tenants):
    alpha, beta = tenants
    load(alpha, "doc-a", ["claims"], [rec("doc-a#1", "a one")], [unit(1, 0)])
    load(alpha, "doc-b", ["legal"], [rec("doc-b#1", "b one")], [unit(1, 0.2)])
    load(beta, "doc-c", ["claims"], [rec("doc-c#1", "c one")], [unit(1, 0.1)])
    assert {h.doc_id for h in search(alpha, ["claims"])} == {"doc-a"}
    assert {h.doc_id for h in search(alpha, ["claims", "legal"])} == {"doc-a", "doc-b"}
    assert {h.doc_id for h in search(beta, ["claims"])} == {"doc-c"}
    assert search(alpha, []) == []
    # Enforced by the database, not by the search query: a bare SELECT sees the same rows.
    with pg.connect("reader") as conn:
        conn.execute("SELECT set_config('rda.tenant', %s, false), set_config('rda.groups', 'claims', false)", (alpha,))
        docs = {r[0] for r in conn.execute("SELECT DISTINCT doc_id FROM rda.sections").fetchall()}
        assert docs == {"doc-a"}
        conn.execute("SELECT set_config('rda.tenant', '', false)")
        assert conn.execute("SELECT count(*) FROM rda.embedding_windows").fetchone()[0] == 0


@needs_db
def test_roles_cannot_write_across_tenants_or_at_all(tenants):
    import psycopg

    alpha, beta = tenants
    with pg.connect("ingest") as conn:
        conn.execute("SELECT set_config('rda.tenant', %s, false)", (alpha,))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("INSERT INTO rda.documents (tenant_id, doc_id, domain, title, doc_type) VALUES (%s, 'x', 't', 'X', 'policy')", (beta,))
    with pg.connect("reader") as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("INSERT INTO rda.tenants (tenant_id, name) VALUES ('evil', 'Evil')")


@needs_db
def test_versions_as_of_retire_purge_and_audit(tenants):
    alpha, _ = tenants
    v1 = load(alpha, "doc-v", ["claims"], [rec("doc-v#1", "first text")], [unit(1, 0)], "2025-01-01")
    assert v1.status == "new"
    assert load(alpha, "doc-v", ["claims"], [rec("doc-v#1", "first text")], [unit(1, 0)], "2025-01-01").status == "unchanged"
    v2 = load(alpha, "doc-v", ["claims"], [rec("doc-v#1", "second text")], [unit(0.8, 0.6)], "2026-01-01")
    assert v2.status == "new-version" and v2.version_id != v1.version_id
    current = search(alpha, ["claims"])
    assert len(current) == 1 and current[0].score == pytest.approx(0.8, abs=1e-6)
    then = search(alpha, ["claims"], SearchFilter(as_of=date(2025, 6, 1)))
    assert len(then) == 1 and then[0].score == pytest.approx(1.0, abs=1e-6)
    with pg.connect("ingest") as conn:
        ing = pg.PgIngestor(conn, alpha)
        assert ing.retire_document("doc-v")
        conn.commit()
    assert search(alpha, ["claims"]) == []
    with pg.connect("ingest") as conn:
        ing = pg.PgIngestor(conn, alpha)
        assert ing.purge_document("doc-v")
        conn.commit()
    with pg.connect("admin") as admin:
        actions = [r[0] for r in admin.execute(
            "SELECT action FROM rda.audit_log WHERE tenant_id = %s AND details->>'doc_id' = 'doc-v' ORDER BY event_id", (alpha,)).fetchall()]
        assert "insert documents" in actions and "update document_versions" in actions and "delete documents" in actions
        assert admin.execute("SELECT count(*) FROM rda.sections WHERE tenant_id = %s AND doc_id = 'doc-v'", (alpha,)).fetchone()[0] == 0


@needs_db
def test_approximate_search_uses_hnsw_and_still_enforces_row_level_security(tenants):
    alpha, beta = tenants
    angles = np.linspace(0, 1.5, 12)
    load(alpha, "doc-a", ["claims"], [rec(f"doc-a#{i}", f"a {i}") for i in range(6)],
         [unit(np.cos(t), np.sin(t)) for t in angles[:6]])
    load(alpha, "doc-l", ["legal"], [rec(f"doc-l#{i}", f"l {i}") for i in range(3)],
         [unit(np.cos(t), np.sin(t)) for t in angles[6:9]])
    # The other tenant's vectors are the closest to the query: they must never come back.
    load(beta, "doc-b", ["claims"], [rec(f"doc-b#{i}", f"b {i}") for i in range(3)], [unit(1, 0.001 * i) for i in range(3)])
    with pg.connect("admin", autocommit=True) as admin:
        name = pg.create_ann_index(admin, MODEL, "cfg", 2)
    try:
        with pg.connect("reader") as conn:
            store = pg.PgVectorStore(conn)
            who = Principal(alpha, frozenset({"claims"}))
            plan = store.search(who, MODEL, "cfg", unit(1, 0), 5, exact=False, explain=True)
            assert f"Index Scan using {name}" in plan
            approx = store.search(who, MODEL, "cfg", unit(1, 0), 5, exact=False, ef_search=40, candidates=20)
            exact = store.search(who, MODEL, "cfg", unit(1, 0), 5)
        assert {h.doc_id for h in approx} == {"doc-a"}
        assert [h.passage_id for h in approx] == [h.passage_id for h in exact]
    finally:
        with pg.connect("admin", autocommit=True) as admin:
            admin.execute(f'DROP INDEX IF EXISTS rda."{name}"')
