"""`connect()`: psycopg.connect that runs as the current agent's own
database role (`governance/data_access.py`) when `AGENT_DB_ROLES=true`.

Used by every module an agent reaches during its step (provenance,
evidence, literature, escalations, the catalog, the kill switch). Outside
a governed step, or with the setting off, it is exactly `psycopg.connect`.
Schema migrations (`shared/migrations.py`) deliberately don't use it: they
need the owner's privileges whoever triggers them.
"""

from __future__ import annotations

import psycopg


def connect(dsn: str, **kwargs) -> psycopg.Connection:
    from nexus_agent.governance.data_access import db_role_for_current_step

    role = db_role_for_current_step()
    if role is not None:
        # Startup-parameter SET ROLE: the session is the agent's role from
        # its first statement; the login role must be a member of it.
        kwargs["options"] = f"{kwargs.get('options', '')} -c role={role}".strip()
    return psycopg.connect(dsn, **kwargs)
