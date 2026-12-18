"""Idempotent schema migrations for Postgres databases created before a table
or column existed.

`db/schema.sql` is the full schema, but Docker only runs it on a fresh
volume; a developer's existing database never sees later additions. Every
statement here is `IF NOT EXISTS`, so `ensure_schema(dsn)` is safe to run on
every process start and is run once per process per DSN by everything that
needs the newer tables (`compile_with_postgres`, the webapp, the worker, the
governance store, the IAM store, the data catalog).

Keep this list in step with `db/schema.sql`; append, never edit in place.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

MIGRATIONS: list[tuple[str, str]] = [
    (
        "governance tables",
        """
        CREATE TABLE IF NOT EXISTS kill_switch (
            scope       TEXT PRIMARY KEY,
            reason      TEXT NOT NULL,
            engaged_by  TEXT NOT NULL,
            engaged_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS governance_audit (
            id          BIGSERIAL PRIMARY KEY,
            event       TEXT NOT NULL,
            scope       TEXT,
            run_id      UUID,
            agent       TEXT,
            actor       TEXT,
            detail      TEXT NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_governance_audit_run_id ON governance_audit (run_id);
        """,
    ),
    (
        "IAM principals",
        """
        CREATE TABLE IF NOT EXISTS principals (
            id          BIGSERIAL PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            roles       TEXT[] NOT NULL,
            token_hash  TEXT NOT NULL UNIQUE,
            active      BOOLEAN NOT NULL DEFAULT true,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_used_at TIMESTAMPTZ
        );
        """,
    ),
    (
        "pipeline_runs job-queue columns",
        """
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS params JSONB;
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS submitted_by TEXT;
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS attempts INT NOT NULL DEFAULT 0;
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS worker_id TEXT;
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS started_at TIMESTAMPTZ;
        ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ;
        CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status_created ON pipeline_runs (status, created_at);
        """,
    ),
    (
        "message_log step duration",
        "ALTER TABLE message_log ADD COLUMN IF NOT EXISTS duration_ms FLOAT;",
    ),
    (
        "data catalog",
        """
        CREATE TABLE IF NOT EXISTS data_catalog (
            id          BIGSERIAL PRIMARY KEY,
            kind        TEXT NOT NULL,
            name        TEXT NOT NULL,
            version     TEXT NOT NULL,
            sha256      TEXT NOT NULL,
            uri         TEXT NOT NULL,
            source      TEXT NOT NULL,
            n_records   INT,
            created_by  TEXT,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (kind, name, sha256)
        );
        CREATE INDEX IF NOT EXISTS idx_data_catalog_lookup ON data_catalog (kind, name, created_at DESC);
        CREATE TABLE IF NOT EXISTS run_data_usage (
            run_id      UUID NOT NULL,
            agent       TEXT,
            catalog_id  BIGINT NOT NULL REFERENCES data_catalog (id),
            used_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (run_id, catalog_id)
        );
        """,
    ),
    (
        "pipeline_runs image optional",
        "ALTER TABLE pipeline_runs ALTER COLUMN image_uri DROP NOT NULL;",
    ),
    (
        "API token expiry",
        "ALTER TABLE principals ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;",
    ),
    (
        "literature full-text index",
        "CREATE INDEX IF NOT EXISTS idx_literature_chunks_words ON literature_chunks "
        "USING gin (to_tsvector('simple', text));",
    ),
]

_done: set[str] = set()
_lock = threading.Lock()


def ensure_schema(dsn: str) -> None:
    """Apply every migration once per process per DSN. Raises if Postgres is
    unreachable -- callers that must not fail catch it themselves."""
    if dsn in _done:
        return
    with _lock:
        if dsn in _done:
            return
        import psycopg

        with psycopg.connect(dsn, autocommit=True) as conn:
            for name, sql in MIGRATIONS:
                try:
                    conn.execute(sql)
                except psycopg.errors.UndefinedTable:
                    # A table this migration alters doesn't exist yet in a DB
                    # that never ran db/schema.sql; nothing to migrate.
                    logger.warning("migration %r skipped: base table missing", name)
        _done.add(dsn)
