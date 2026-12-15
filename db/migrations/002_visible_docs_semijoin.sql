-- Row-level security that scales with the number of visible documents.
--
-- 001 checked each row with doc_id = ANY ((SELECT visible_docs())::text[]). The array is computed
-- once, but PostgreSQL hashes = ANY only for constant arrays, so every row was compared with every
-- visible document id: exact search over 300k windows of 2,000 documents ran past the 120 s
-- statement timeout (scripts/pg_ann_benchmark.py synthetic 100000). A set-returning function in
-- IN (SELECT ...) lets the planner use a hashed semi-join: one lookup per row.
--
-- Same rows visible as before: the same tenant, groups and grants, from the same SECURITY DEFINER
-- lookup, so the reader still never reads document_access itself.

SET search_path = rda, pg_temp;

CREATE FUNCTION visible_doc_ids() RETURNS SETOF text LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = rda, pg_temp AS $$
    SELECT DISTINCT da.doc_id
    FROM document_access da
    WHERE da.tenant_id = current_setting('rda.tenant', true)
      AND da.group_id = ANY (string_to_array(coalesce(current_setting('rda.groups', true), ''), ','))
$$;
REVOKE ALL ON FUNCTION visible_doc_ids() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION visible_doc_ids() TO rda_reader, rda_ingest;

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['documents', 'document_versions', 'sections', 'embedding_windows'] LOOP
        EXECUTE format($p$ALTER POLICY reader_visible ON %I
            USING (tenant_id = current_setting('rda.tenant', true) AND doc_id IN (SELECT visible_doc_ids()))$p$, t);
    END LOOP;
END $$;
