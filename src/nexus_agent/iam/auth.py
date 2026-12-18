"""FastAPI dependencies: who is calling, and may they?

`AUTH_MODE=token`: every API request needs `Authorization: Bearer <token>`
of an active, unexpired issued token with the right role; 401 without one,
403 with the wrong role. `AUTH_MODE=oidc`: the same, with the bearer being
an identity-provider token (`iam/oidc.py`) -- issued `nxa_` tokens still
work for service accounts. `AUTH_MODE=off` (the default, for
local development): every request acts as `ANONYMOUS_DEV`, and a warning is
logged at startup so it can't go unnoticed.
"""

from __future__ import annotations

import logging

from fastapi import Header, HTTPException

from nexus_agent.iam.principals import ANONYMOUS_DEV, TOKEN_PREFIX, Principal, PrincipalStore

logger = logging.getLogger(__name__)


def warn_if_auth_off() -> None:
    from nexus_agent.shared.config import settings

    if settings.auth_mode == "off":
        logger.warning("AUTH_MODE=off: the API is unauthenticated; set AUTH_MODE=token or oidc outside local development")


def current_principal(authorization: str | None = Header(default=None)) -> Principal:
    from nexus_agent.shared.config import settings

    if settings.auth_mode == "off":
        return ANONYMOUS_DEV
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    token = token.strip()
    try:
        if settings.auth_mode == "oidc" and not token.startswith(TOKEN_PREFIX):
            from nexus_agent.iam.oidc import verify

            principal = verify(token)
        else:
            principal = PrincipalStore(settings.postgres_dsn).authenticate(token)
    except Exception:
        logger.warning("could not check a bearer token; refusing", exc_info=True)
        raise HTTPException(status_code=503, detail="authentication unavailable") from None
    if principal is None:
        raise HTTPException(status_code=401, detail="invalid, expired or inactive token", headers={"WWW-Authenticate": "Bearer"})
    return principal


def require(role: str):
    """Dependency factory: the caller must hold `role` (or one implying it)."""

    def dependency(authorization: str | None = Header(default=None)) -> Principal:
        principal = current_principal(authorization)
        if not principal.has(role):
            raise HTTPException(status_code=403, detail=f"requires the {role} role")
        return principal

    return dependency
