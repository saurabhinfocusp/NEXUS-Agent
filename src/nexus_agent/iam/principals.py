"""People who use the system: named principals with roles and API tokens.

A token is shown once, when it is issued, and only its SHA-256 hash is
stored (tokens are 256-bit random, so a plain hash suffices -- no salt or
slow KDF is needed against guessing). Roles:

- ``submitter`` -- submit runs and read their status/report;
- ``reviewer`` -- everything a submitter can, plus corrections and
  resolving escalations (the reviewer's identity is the principal's name);
- ``admin`` -- everything, plus the kill switch and principal management.

Tokens expire (`API_TOKEN_DEFAULT_DAYS`, at most `API_TOKEN_MAX_DAYS`);
rotating one issues a fresh token with a fresh expiry. Issue tokens with
`python -m nexus_agent.iam create --name alice --roles reviewer`.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Literal

Role = Literal["submitter", "reviewer", "admin"]
ROLES: tuple[str, ...] = ("submitter", "reviewer", "admin")
# What each role implies; checks ask "has role X", and admin has them all.
_IMPLIES = {"admin": {"admin", "reviewer", "submitter"}, "reviewer": {"reviewer", "submitter"}, "submitter": {"submitter"}}
TOKEN_PREFIX = "nxa_"


@dataclass(frozen=True)
class Principal:
    name: str
    roles: frozenset[str]

    def has(self, role: str) -> bool:
        return any(role in _IMPLIES.get(r, ()) for r in self.roles)


# Used when AUTH_MODE=off (local development): every request acts as this.
ANONYMOUS_DEV = Principal("anonymous (auth off)", frozenset({"admin"}))


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def _validate_roles(roles: list[str]) -> list[str]:
    roles = sorted(set(roles))
    unknown = set(roles) - set(ROLES)
    if not roles or unknown:
        raise ValueError(f"roles must be a non-empty subset of {list(ROLES)}; got {roles}")
    return roles


def _validate_days(days: int | None) -> int:
    from nexus_agent.shared.config import settings

    days = settings.api_token_default_days if days is None else days
    if not 1 <= days <= settings.api_token_max_days:
        raise ValueError(f"token lifetime must be 1-{settings.api_token_max_days} days, got {days}")
    return days


class PrincipalStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        import psycopg

        from nexus_agent.shared.migrations import ensure_schema

        ensure_schema(self.dsn)
        return psycopg.connect(self.dsn, autocommit=True)

    def create(self, name: str, roles: list[str], *, expires_days: int | None = None) -> str:
        """Create a principal and return its token (the only time it's shown)."""
        name = name.strip()
        if not name or len(name) > 100:
            raise ValueError("name must be 1-100 characters")
        roles = _validate_roles(roles)
        days = _validate_days(expires_days)
        token = new_token()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO principals (name, roles, token_hash, expires_at)
                VALUES (%s, %s, %s, now() + make_interval(days => %s))
                """,
                (name, roles, hash_token(token), days),
            )
        return token

    def rotate(self, name: str, *, expires_days: int | None = None) -> str:
        days = _validate_days(expires_days)
        token = new_token()
        with self._connect() as conn:
            if conn.execute(
                "UPDATE principals SET token_hash = %s, expires_at = now() + make_interval(days => %s) WHERE name = %s",
                (hash_token(token), days, name),
            ).rowcount == 0:
                raise KeyError(name)
        return token

    def set_active(self, name: str, active: bool) -> bool:
        with self._connect() as conn:
            return conn.execute("UPDATE principals SET active = %s WHERE name = %s", (active, name)).rowcount > 0

    def list(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, roles, active, created_at, last_used_at, expires_at FROM principals ORDER BY name"
            ).fetchall()
        return [
            {"name": n, "roles": list(r), "active": a, "created_at": c.isoformat(),
             "last_used_at": u.isoformat() if u else None, "expires_at": e.isoformat() if e else None}
            for n, r, a, c, u, e in rows
        ]

    def authenticate(self, token: str) -> Principal | None:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                UPDATE principals SET last_used_at = now()
                WHERE token_hash = %s AND active AND (expires_at IS NULL OR expires_at > now())
                RETURNING name, roles
                """,
                (hash_token(token),),
            ).fetchone()
        return Principal(row[0], frozenset(row[1])) if row else None
