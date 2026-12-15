# Storage: in-memory and PostgreSQL + pgvector

Retrieval runs against one of two interchangeable backends (`rdagent/store`):

| | In-memory (NumPy) | PostgreSQL + pgvector |
|---|---|---|
| Default for | evaluation, CI, single-user use | multi-user service, larger corpora |
| Search | exact | exact, or approximate (HNSW) |
| Persistence | content-addressed cache files under `.cache/` | database, with backups and point-in-time recovery |
| Updates | re-run; only changed text is re-embedded | incremental: per document, per version |
| Versions and effective dates | current corpus only | every version kept; search current or as of a date |
| Access control | a filter, not a security boundary | enforced by row-level security in the database |
| Audit | the eval audit ledger | append-only `audit_log`, written by triggers |
| Needs | nothing | Docker (or any PostgreSQL 15+ with pgvector 0.8+) |

The two return the same results for exact search: the same top 100 sections in the same order for all
524 question-and-filter combinations tested, with scores within 1.2e-7 ([measured](#exact-search-equivalence)).
Structured retrieval (section lookup, document routing, fielded keyword search) is unchanged and runs
in the application on either backend; the database stores and searches vectors and metadata, it
does not replace keyword search with PostgreSQL full-text search.

## Local setup

```bash
cp .env.example .env              # then set your own local passwords (.env is gitignored)
docker compose up -d              # PostgreSQL 17 + pgvector, bound to 127.0.0.1:54329
pip install -e ".[semantic,pg]"
python -m rdagent.store.migrate   # applies db/migrations/*.sql once each, checksummed
python -m rdagent.store.sync --domain fda_manufacturing
python -m rdagent.store.sync --domain insurance
pytest tests/test_store.py        # the PostgreSQL tests run when the database is reachable
```

Nothing needs a cloud account. Without a database, the PostgreSQL tests are skipped and everything
else runs on the in-memory backend.

Migrations: add a new numbered file under `db/migrations/`; never edit one that has been applied
(the runner refuses a changed checksum). `docker compose down -v` deletes the local database volume.

## Schema

`db/migrations/001_schema.sql`, schema `rda`:

| Table | Holds | Key points |
|---|---|---|
| `tenants`, `access_groups` | who documents belong to, and the groups within a tenant | registered by the bootstrap user only |
| `documents` | identity and provenance: title, type, jurisdiction, applicability, source URL | one row per (tenant, document) |
| `document_access` | which groups may read a document | the basis of read access |
| `document_versions` | one row per distinct content of a document | content hash, source hash, version label, effective from/to, `is_current` (at most one per document) |
| `sections` | citable units of a version | passage id, section, parent and outline path (`211` > `211.192`; `VII` > `VII.G`), order, text, SHA-256 |
| `embedding_models` | what produced a vector | key includes a digest of model, ONNX source and file, library version and document prefix |
| `embedding_windows` | child windows of sections, one row per model and window config | text SHA-256 of exactly what was embedded; `vector` column |
| `audit_log` | inserts, updates and deletes of documents, versions and access grants | written by triggers; application roles can't write or edit it |

## Ingestion

`python -m rdagent.store.sync --domain D` (or `rdagent.store.sync.sync`) is incremental:

- A document whose sections (ids and hashes) are unchanged is a no-op: the second run of both domains
  inserts nothing.
- Changed content becomes a new version; the previous one is kept, marked not current, with its
  effective end date set, so `SearchFilter(as_of=...)` can still find it.
- Windows are added per (model, window config) only where a version has none, with vectors from the
  content-addressed embedding cache, so only text never embedded before is embedded.
- Documents gone from the manifest stay unless `--retire-missing` (not current, kept for audit and
  as-of search) or `--purge-missing` (deleted; the audit log records the deletion).

PostgreSQL won't `COPY` into a table with row-level security, so rows are copied into a temporary
table and inserted from there; the insert is still checked by the policies.

## Access control

Three roles. None owns the tables or has `BYPASSRLS`, so row-level security applies to all of them:

- `rda_reader` (search) sees a row only if its `tenant_id` equals the session's `rda.tenant` **and**
  one of the session's `rda.groups` is granted the row's document in `document_access`. The grant
  lookup is a `SECURITY DEFINER` function returning the visible document ids, which the planner runs
  as a hashed semi-join: one lookup per row. (Migration 001 compared each row with an array of every
  visible document id; at 300k windows of 2,000 documents a query ran past the 120 s timeout.
  Migration 002 replaced it.)
- `rda_ingest` (loading) reads and writes only its session tenant's rows; inserting a row for another
  tenant fails the policy check.
- The bootstrap user runs migrations and registers tenants, groups and models.

The application sets the principal with `set_config(..., is_local => true)` inside each transaction,
so a pooled connection never carries one request's tenant into the next. Tested
(`tests/test_store.py`): a bare `SELECT` with no `WHERE` clause returns only the principal's rows;
a session with no tenant sees nothing; the ingest role can't write another tenant's rows; the reader
role can't write at all.

What this does not protect against: the tenant and groups are asserted by the application. Row-level
security stops a missing or wrong filter in a query from leaking another tenant's documents; it does
not stop a compromised application server, which can set any tenant. Where that matters, use a
database role (or a separate database) per tenant and have an identity-aware gateway assert the
principal. The in-memory backend filters by principal too, but whoever runs the process holds every
vector: it is single-tenant.

## Exact and approximate search

Similarity is the inner product of L2-normalized vectors (cosine), the same as the in-memory backend.
A section scores its best window. Ties go to the lower passage id in byte order (`COLLATE "C"`, the
order Python uses), so results are repeatable.

- **Exact** (default; used for evaluation and CI): every window of the model and config is scored.
- **Approximate**: an HNSW index per (model, config), built with
  `rdagent.store.pg.create_ann_index` (or `sync --ann`), on `embedding::vector(dim)` with
  `vector_ip_ops`, m=32 and ef_construction=200. A query takes candidate windows from the index
  (pgvector's iterative scan, so security predicates and filters don't starve the result), then a
  second statement aggregates them to sections under the same predicates. `ef_search` and the
  candidate count trade recall for speed.

Three things that had to be measured to get right:

- **Row-level security hid the index.** The planner can't estimate the tenant and document
  predicates, so it chose a btree scan plus a sort: exact search under an "approximate" label
  (recall 1.0 at every `ef_search`). The candidate statement now runs with `enable_sort` off for
  that statement only, which makes it follow the index's order; `search(..., explain=True)` returns
  the plan of the statement actually run, and a test checks it.
- **JIT.** That inflated cost estimate made PostgreSQL JIT-compile a 2 ms query for about a second.
  JIT is off for search transactions.
- **Near-duplicates need a denser graph.** 60% of the real bge-small vectors have a near-twin above
  0.98 similarity (the same clause in several forms, editions and window contexts). With pgvector's
  defaults (m=16, ef_construction=64), 4 to 13 of 131 queries got none of the exact top 10.

Metadata filters (`SearchFilter`: domains, documents, types, jurisdictions, as-of date) are applied
in the query before ranking for exact search. For approximate search, a document filter is pushed
into the index scan and the others are applied to the candidates, so very selective filters need a
larger candidate count.

## Exact search equivalence

`scripts/pg_equivalence.py`: both backends, the same bge-small vectors, the same filters. For each of
131 questions (eval and adversarial; rankings only) and 4 filters per domain:

| Domain | Filters | Question/filter pairs | Same top-100 order | Largest score difference |
|---|---|---|---|---|
| FDA | domain; half the documents; type = CFR; jurisdiction | 308 | 308 | 1.2e-7 |
| Insurance | domain; half the documents; type = policy; jurisdiction | 216 | 216 | 1.2e-7 |

The first run differed on 67 of 131 unfiltered questions: the database held both domains for the
same tenant, so an FDA question also searched the insurance documents. A tenant's store can hold
several domains, so the search filter now has a `domains` condition, and the comparison uses it.

## Approximate search results

`scripts/pg_ann_benchmark.py` (E13 in [EXPERIMENTS.md](EXPERIMENTS.md)); Docker Desktop on a laptop.

| Data | Index | ef_search, candidates | Recall@10 vs exact | Index scan p50 | End to end p50 |
|---|---|---|---|---|---|
| 14,031 real bge-small vectors, 131 real questions | m=16, ef_construction=64 | 40, 40 | 0.904 (4 queries at 0) | 0.7 ms | 6.8 ms |
| same | **m=32, ef_construction=200** | **40, 100** | **0.990** (none below 0.5) | 1.9 ms | 7.9 ms |
| same | m=32, ef_construction=200 | 400, 400 | 0.998 | 4.7 ms | 12.8 ms |
| 300k random vectors (100k sections) | m=32, ef_construction=200 | 40, 40 to 400, 400 | not meaningful (random data) | 6 to 52 ms | 22 to 60 ms |

Exact search: 11 to 17 ms per question on the real corpus; 0.64 s at 300k windows. The 300k-window
HNSW index took 12 minutes to build and is 637 MB. Recall on random vectors is not reported as quality:
with no neighborhood structure, a query's exact top 10 is a set of near-ties.

