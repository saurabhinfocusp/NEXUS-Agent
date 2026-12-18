"""Manage principals (people) and their tokens:

    python -m nexus_agent.iam create --name alice --roles reviewer
    python -m nexus_agent.iam create --name ops --roles admin
    python -m nexus_agent.iam create --name ci-bot --roles submitter --expires-days 30
    python -m nexus_agent.iam rotate --name alice
    python -m nexus_agent.iam disable --name alice
    python -m nexus_agent.iam enable --name alice
    python -m nexus_agent.iam list

`create` and `rotate` print the token once; only its hash is stored.
"""

from __future__ import annotations

import argparse
import json
import sys

from nexus_agent.iam.principals import ROLES, PrincipalStore
from nexus_agent.shared.config import settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nexus_agent.iam")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--name", required=True)
    create.add_argument("--roles", required=True, help=f"comma-separated, from {','.join(ROLES)}")
    create.add_argument("--expires-days", type=int, default=None)
    rotate = sub.add_parser("rotate")
    rotate.add_argument("--name", required=True)
    rotate.add_argument("--expires-days", type=int, default=None)
    for command in ("disable", "enable"):
        sub.add_parser(command).add_argument("--name", required=True)
    sub.add_parser("list")
    args = parser.parse_args(argv)

    store = PrincipalStore(settings.postgres_dsn)
    try:
        if args.command == "create":
            token = store.create(args.name, [r.strip() for r in args.roles.split(",")], expires_days=args.expires_days)
            print(json.dumps({"name": args.name, "token": token, "note": "shown once; store it now"}))
        elif args.command == "rotate":
            print(json.dumps({"name": args.name, "token": store.rotate(args.name, expires_days=args.expires_days), "note": "shown once"}))
        elif args.command in ("disable", "enable"):
            if not store.set_active(args.name, args.command == "enable"):
                print(f"no principal named {args.name!r}", file=sys.stderr)
                return 1
            print(json.dumps({"name": args.name, "active": args.command == "enable"}))
        else:
            print(json.dumps(store.list(), indent=2))
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
