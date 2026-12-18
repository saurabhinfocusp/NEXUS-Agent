"""Least-privilege data access per agent (Constitution Art. X §5), from the
agent register (`governance/registry.py`).

Object storage: `data/object_store.py` calls `authorize_storage` on every
read and write. Inside a governed step an agent may read only the run
inputs its register entry names and keys under its read/write prefixes,
and write only under its write prefixes; anything else is denied
(`guard.deny`: audited, and the run stops). Outside a governed step -- the
webapp storing an upload, a worker, a script, a benchmark -- nothing is
checked: those are not agents.

Postgres: `db_role_for_current_step` names the database role an agent's
connections use (`shared/db.py`) when `AGENT_DB_ROLES=true`;
`provisioning_sql` creates those roles with exactly the register's grants,
so the database refuses anything else even if the code tried.
"""

from __future__ import annotations

from nexus_agent.governance.registry import REGISTRY, AgentIdentity

S3 = "s3://"


def _key(path_or_uri: str) -> tuple[str, str]:
    """`(uri, key)` for an `s3://bucket/key` URI or a `bucket/key` path."""
    path = path_or_uri[len(S3) :] if path_or_uri.startswith(S3) else path_or_uri
    _bucket, _, key = path.partition("/")
    return S3 + path, key


def _prefixes(prefixes: tuple[str, ...], run_id) -> list[str]:
    return [p.format(run_id=run_id) for p in prefixes]


def storage_allowed(identity: AgentIdentity, run_id, inputs: dict[str, str], path_or_uri: str, mode: str) -> bool:
    uri, key = _key(path_or_uri)
    if ".." in key.split("/"):
        return False
    writable = _prefixes(identity.storage_write_prefixes, run_id)
    if mode == "write":
        return any(key.startswith(p) for p in writable)
    if any(inputs.get(name) == uri for name in identity.storage_inputs):
        return True
    return any(key.startswith(p) for p in _prefixes(identity.storage_read_prefixes, run_id) + writable)


def authorize_storage(path_or_uri: str, mode: str) -> None:
    """Deny the running agent a read/write outside its scope. A no-op
    outside a governed step or with `ENFORCE_AGENT_STORAGE_SCOPES=false`."""
    from nexus_agent.governance.guard import current_context, deny
    from nexus_agent.shared.config import settings

    if not settings.enforce_agent_storage_scopes:
        return
    step = current_context()
    if step is None:
        return
    identity = REGISTRY[step.agent]
    if not storage_allowed(identity, step.run_id, step.inputs, path_or_uri, mode):
        deny(f"{step.agent.value} may not {mode} {_key(path_or_uri)[0]}")


def db_role_name(agent) -> str:
    from nexus_agent.shared.config import settings

    return f"{settings.agent_db_role_prefix}{agent.value}"


def db_role_for_current_step() -> str | None:
    from nexus_agent.governance.guard import current_step
    from nexus_agent.shared.config import settings

    if not settings.agent_db_roles:
        return None
    step = current_step()
    return db_role_name(step[1]) if step is not None else None


def provisioning_sql(login_role: str) -> list[str]:
    """Statements creating one NOLOGIN role per agent with exactly its
    register grants, granted to `login_role` so the application can switch
    into them. Idempotent: re-running revokes and re-grants, so a narrowed
    register narrows the database too."""
    from psycopg import sql

    statements = []
    for agent, identity in REGISTRY.items():
        role = sql.Identifier(db_role_name(agent))
        name = sql.Literal(db_role_name(agent))
        statements += [
            sql.SQL(
                "DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {name}) "
                "THEN CREATE ROLE {role} NOLOGIN; END IF; END $$"
            ).format(name=name, role=role),
            sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role}").format(role=role),
            sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {role}").format(role=role),
            sql.SQL("GRANT USAGE ON SCHEMA public TO {role}").format(role=role),
            sql.SQL("GRANT {role} TO {login}").format(role=role, login=sql.Identifier(login_role)),
        ]
        for table, privileges in identity.db_grants:
            privs = sql.SQL(", ").join(sql.SQL(p.strip().upper()) for p in privileges.split(","))
            statements.append(
                sql.SQL("GRANT {privs} ON TABLE {table} TO {role}").format(
                    privs=privs, table=sql.Identifier(table), role=role
                )
            )
            if "INSERT" in privileges.upper():
                # BIGSERIAL ids: an INSERT draws from the table's sequence.
                statements.append(
                    sql.SQL(
                        "DO $$ DECLARE s text; BEGIN "
                        "IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' "
                        "AND table_name = {t} AND column_name = 'id') THEN "
                        "s := pg_get_serial_sequence({t}, 'id'); "
                        "IF s IS NOT NULL THEN EXECUTE format('GRANT USAGE ON SEQUENCE %s TO %I', s, {r}); END IF; "
                        "END IF; END $$"
                    ).format(t=sql.Literal(table), r=name)
                )
    return statements
