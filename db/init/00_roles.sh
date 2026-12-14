#!/bin/bash
# Runs once, when the database volume is first created (docker-entrypoint-initdb.d).
# Creates the three roles the schema expects. Passwords come from the environment (.env), never
# from this file. The bootstrap user (POSTGRES_USER) is only used to run migrations.
set -euo pipefail
: "${RDA_READER_PASSWORD:?set RDA_READER_PASSWORD in .env}"
: "${RDA_INGEST_PASSWORD:?set RDA_INGEST_PASSWORD in .env}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v reader_pw="$RDA_READER_PASSWORD" -v ingest_pw="$RDA_INGEST_PASSWORD" <<'SQL'
CREATE ROLE rda_owner NOLOGIN;
CREATE ROLE rda_reader LOGIN PASSWORD :'reader_pw' NOSUPERUSER NOBYPASSRLS;
CREATE ROLE rda_ingest LOGIN PASSWORD :'ingest_pw' NOSUPERUSER NOBYPASSRLS;
GRANT rda_owner TO CURRENT_USER;
GRANT CONNECT ON DATABASE :"DBNAME" TO rda_reader, rda_ingest;
SQL
