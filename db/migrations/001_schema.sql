-- Regulated documents store: documents, versions, sections, embedding windows, access control, audit.
-- Applied by `python -m rdagent.store.migrate` as the bootstrap user, with objects owned by rda_owner.
--
-- Access control is enforced by PostgreSQL row-level security, not by query filters:
--   * rda_reader (the query role) sees a row only when its tenant matches the session's rda.tenant
--     setting AND one of the session's rda.groups is granted the row's document in document_access.
--   * rda_ingest (the loader) sees and writes only rows of its session tenant.
--   * Neither role owns the tables or has BYPASSRLS, so the policies apply to them.
-- What this does and doesn't protect against is described in docs/STORAGE.md.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rda AUTHORIZATION rda_owner;
GRANT USAGE ON SCHEMA rda TO rda_reader, rda_ingest;
SET search_path = rda, public;

CREATE TABLE tenants (
    tenant_id   text PRIMARY KEY,
    name        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE access_groups (
    tenant_id   text NOT NULL REFERENCES tenants ON DELETE CASCADE,
    group_id    text NOT NULL,
    PRIMARY KEY (tenant_id, group_id)
);

-- Identity and provenance of a document. Versions hold the content.
CREATE TABLE documents (
    tenant_id     text NOT NULL REFERENCES tenants ON DELETE CASCADE,
    doc_id        text NOT NULL,
    domain        text NOT NULL,
    title         text NOT NULL,
    doc_type      text NOT NULL,
    jurisdiction  text NOT NULL DEFAULT '',
    applies_to    text NOT NULL DEFAULT '',
    source_url    text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, doc_id)
);

CREATE TABLE document_access (
    tenant_id  text NOT NULL,
    doc_id     text NOT NULL,
    group_id   text NOT NULL,
    PRIMARY KEY (tenant_id, doc_id, group_id),
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, group_id) REFERENCES access_groups ON DELETE CASCADE
);

-- One row per distinct content of a document. content_sha256 hashes the version's section ids and
-- section hashes, so re-ingesting unchanged content is a no-op and any change makes a new version.
CREATE TABLE document_versions (
    version_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id       text NOT NULL,
    doc_id          text NOT NULL,
    version_label   text NOT NULL DEFAULT '',
    effective_from  date,
    effective_to    date,
    source_sha256   text,
    content_sha256  text NOT NULL,
    is_current      boolean NOT NULL DEFAULT true,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    superseded_at   timestamptz,
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents ON DELETE CASCADE,
    UNIQUE (tenant_id, doc_id, content_sha256),
    CHECK (effective_to IS NULL OR effective_from IS NULL OR effective_to >= effective_from)
);
CREATE UNIQUE INDEX document_versions_one_current ON document_versions (tenant_id, doc_id) WHERE is_current;

-- Citable sections (the unit a citation points to), with their place in the document's outline.
CREATE TABLE sections (
    section_pk      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version_id      bigint NOT NULL REFERENCES document_versions ON DELETE CASCADE,
    tenant_id       text NOT NULL,
    doc_id          text NOT NULL,
    passage_id      text NOT NULL,
    section         text NOT NULL,
    parent_section  text,
    path            text[] NOT NULL DEFAULT '{}',
    ordinal         int NOT NULL,
    title           text NOT NULL DEFAULT '',
    body            text NOT NULL,
    sha256          text NOT NULL,
    UNIQUE (version_id, passage_id)
);
CREATE INDEX sections_doc ON sections (tenant_id, doc_id);

-- Embedding model identity: what produced a vector, so vectors from different models, versions or
-- preprocessing are never compared.
CREATE TABLE embedding_models (
    model_key   text PRIMARY KEY,
    model_name  text NOT NULL,
    dim         int NOT NULL CHECK (dim > 0 AND dim <= 2000),
    identity    jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Embedding windows (children) of sections (parents). `config` names the windowing (size, stride,
-- context); text_sha256 is the hash of the exact text embedded.
CREATE TABLE embedding_windows (
    window_pk    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    section_pk   bigint NOT NULL REFERENCES sections ON DELETE CASCADE,
    tenant_id    text NOT NULL,
    doc_id       text NOT NULL,
    model_key    text NOT NULL REFERENCES embedding_models,
    config       text NOT NULL,
    ordinal      int NOT NULL,
    text_sha256  text NOT NULL,
    embedding    vector NOT NULL,
    UNIQUE (section_pk, model_key, config, ordinal)
);
CREATE INDEX embedding_windows_model ON embedding_windows (model_key, config);
CREATE INDEX embedding_windows_doc ON embedding_windows (tenant_id, doc_id);

-- Append-only audit trail of changes to documents, versions and access grants.
CREATE TABLE audit_log (
    event_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at         timestamptz NOT NULL DEFAULT now(),
    db_user    text NOT NULL DEFAULT session_user,
    tenant_id  text,
    action     text NOT NULL,
    details    jsonb NOT NULL DEFAULT '{}'
);

CREATE FUNCTION audit_change() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER
SET search_path = rda, pg_temp AS $$
DECLARE r jsonb;
BEGIN
    r := to_jsonb(CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END);
    INSERT INTO audit_log (tenant_id, action, details)
    VALUES (r->>'tenant_id', lower(TG_OP) || ' ' || TG_TABLE_NAME,
            jsonb_strip_nulls(jsonb_build_object(
                'doc_id', r->>'doc_id', 'version_id', r->>'version_id', 'group_id', r->>'group_id',
                'content_sha256', r->>'content_sha256', 'is_current', r->'is_current')));
    RETURN NULL;
END $$;

CREATE TRIGGER documents_audit AFTER INSERT OR UPDATE OR DELETE ON documents
    FOR EACH ROW EXECUTE FUNCTION audit_change();
CREATE TRIGGER versions_audit AFTER INSERT OR UPDATE OR DELETE ON document_versions
    FOR EACH ROW EXECUTE FUNCTION audit_change();
CREATE TRIGGER access_audit AFTER INSERT OR UPDATE OR DELETE ON document_access
    FOR EACH ROW EXECUTE FUNCTION audit_change();

-- The documents the session may read: its tenant's documents granted to one of its groups.
-- SECURITY DEFINER so the reader never needs to read document_access itself.
CREATE FUNCTION visible_docs() RETURNS text[] LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = rda, pg_temp AS $$
    SELECT coalesce(array_agg(DISTINCT da.doc_id), '{}')
    FROM document_access da
    WHERE da.tenant_id = current_setting('rda.tenant', true)
      AND da.group_id = ANY (string_to_array(coalesce(current_setting('rda.groups', true), ''), ','))
$$;

-- Row-level security. (SELECT visible_docs())::text[] is an InitPlan: evaluated once per query, not per row.
DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['documents', 'document_versions', 'sections', 'embedding_windows'] LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format($p$CREATE POLICY reader_visible ON %I FOR SELECT TO rda_reader
            USING (tenant_id = current_setting('rda.tenant', true) AND doc_id = ANY ((SELECT visible_docs())::text[]))$p$, t);
        EXECUTE format($p$CREATE POLICY ingest_tenant ON %I FOR ALL TO rda_ingest
            USING (tenant_id = current_setting('rda.tenant', true))
            WITH CHECK (tenant_id = current_setting('rda.tenant', true))$p$, t);
    END LOOP;
END $$;

ALTER TABLE document_access ENABLE ROW LEVEL SECURITY;
CREATE POLICY ingest_tenant ON document_access FOR ALL TO rda_ingest
    USING (tenant_id = current_setting('rda.tenant', true))
    WITH CHECK (tenant_id = current_setting('rda.tenant', true));
ALTER TABLE access_groups ENABLE ROW LEVEL SECURITY;
CREATE POLICY ingest_tenant ON access_groups FOR ALL TO rda_ingest
    USING (tenant_id = current_setting('rda.tenant', true))
    WITH CHECK (tenant_id = current_setting('rda.tenant', true));
ALTER TABLE audit_log ENABLE ROW LEVEL SECURITY;
CREATE POLICY ingest_tenant_read ON audit_log FOR SELECT TO rda_ingest
    USING (tenant_id = current_setting('rda.tenant', true));

-- Privileges. Tenants and models are registered by the bootstrap user, not by the application roles.
GRANT SELECT ON tenants, embedding_models TO rda_reader, rda_ingest;
GRANT SELECT ON documents, document_versions, sections, embedding_windows TO rda_reader;
GRANT SELECT, INSERT, UPDATE, DELETE ON documents, document_versions, sections, embedding_windows,
    document_access, access_groups TO rda_ingest;
GRANT SELECT ON audit_log TO rda_ingest;
GRANT EXECUTE ON FUNCTION visible_docs() TO rda_reader, rda_ingest;
REVOKE ALL ON FUNCTION audit_change() FROM PUBLIC;
