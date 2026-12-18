"""Operator command for the kill switch, against the Postgres store every
`compile_with_postgres` run and the webapp read:

    python -m nexus_agent.governance status
    python -m nexus_agent.governance engage --scope global --reason "bad model promoted"
    python -m nexus_agent.governance engage --scope agent:biology --reason "enrichment bug"
    python -m nexus_agent.governance engage --scope run:<uuid> --reason "cancel"
    python -m nexus_agent.governance release --scope global
    python -m nexus_agent.governance provision-db-roles [--print]

Works without the webapp or an admin token: whoever can reach the database
can stop the system.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys

from nexus_agent.governance.kill_switch import PostgresGovernance
from nexus_agent.shared.config import settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nexus_agent.governance")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    provision = sub.add_parser("provision-db-roles", help="create one Postgres role per agent with its register grants")
    provision.add_argument("--login-role", default=settings.postgres_user)
    provision.add_argument("--print", action="store_true", help="print the SQL instead of running it")
    engage = sub.add_parser("engage")
    engage.add_argument("--scope", default="global")
    engage.add_argument("--reason", required=True)
    release = sub.add_parser("release")
    release.add_argument("--scope", default="global")
    for p in (engage, release):
        p.add_argument("--actor", default=f"cli:{getpass.getuser()}")
    args = parser.parse_args(argv)

    if args.command == "provision-db-roles":
        return _provision(args.login_role, dry_run=args.print)

    store = PostgresGovernance(settings.postgres_dsn)
    try:
        if args.command == "engage":
            print(json.dumps(store.engage(args.scope, args.reason, args.actor).as_dict()))
        elif args.command == "release":
            released = store.release(args.scope, args.actor)
            print(json.dumps({"scope": args.scope, "released": released}))
            return 0 if released else 1
        else:
            print(json.dumps([e.as_dict() for e in store.list_engaged()], indent=2))
    except ValueError as exc:
        parser.error(str(exc))
    return 0


def _provision(login_role: str, *, dry_run: bool) -> int:
    """Run (or print) `data_access.provisioning_sql`, as the database owner,
    after making sure every table it grants on exists."""
    import psycopg

    from nexus_agent.governance.data_access import provisioning_sql
    from nexus_agent.shared.migrations import ensure_schema

    statements = provisioning_sql(login_role)
    if dry_run:
        with psycopg.connect(settings.postgres_dsn) as conn:  # only to render identifiers
            for statement in statements:
                print(statement.as_string(conn) + ";")
        return 0
    ensure_schema(settings.postgres_dsn)
    with psycopg.connect(settings.postgres_dsn) as conn:  # one transaction: all or nothing
        for statement in statements:
            conn.execute(statement)
    from nexus_agent.governance.data_access import db_role_name
    from nexus_agent.governance.registry import REGISTRY

    roles = sorted(db_role_name(agent) for agent in REGISTRY)
    print(json.dumps({"provisioned_roles": roles, "granted_to": login_role, "statements": len(statements)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
