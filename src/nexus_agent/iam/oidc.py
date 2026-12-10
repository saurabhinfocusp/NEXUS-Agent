"""Single sign-on: accept identity-provider tokens (OIDC JWTs) as bearer
tokens, `AUTH_MODE=oidc`.

A token is accepted only if it is signed by a key the provider publishes
(its JWKS, discovered from `OIDC_ISSUER/.well-known/openid-configuration`
unless `OIDC_JWKS_URL` is given), was issued by `OIDC_ISSUER` for
`OIDC_AUDIENCE`, and has not expired (`exp` is required). The principal's
name comes from `OIDC_NAME_CLAIM` (falling back to `email`, then `sub`); its
roles from `OIDC_ROLES_CLAIM` (a dotted path such as `realm_access.roles`
works), translated through `OIDC_ROLE_MAP` (provider group -> submitter/
reviewer/admin) -- or taken as-is when they already are NEXUS role names.
A valid token whose groups map to no role yields a principal with no roles:
signed in, but refused (403) by every role check.

Issued API tokens (`nxa_...`, `iam/principals.py`) still work in this mode,
for service accounts and break-glass access.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request

from nexus_agent.iam.principals import ROLES, Principal

logger = logging.getLogger(__name__)

_jwks_clients: dict[str, object] = {}
_lock = threading.Lock()


class OidcConfigError(RuntimeError):
    pass


def _discover_jwks_url(issuer: str) -> str:
    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 -- configured https issuer
        config = json.load(response)
    if config.get("issuer", "").rstrip("/") != issuer.rstrip("/"):
        raise OidcConfigError(f"discovery document at {url} names another issuer: {config.get('issuer')!r}")
    return config["jwks_uri"]


def jwks_client():
    """The provider's key set, fetched once and cached (PyJWT refreshes it
    when a token names a key id it hasn't seen, i.e. after key rotation)."""
    import jwt

    from nexus_agent.shared.config import settings

    if not settings.oidc_issuer or not settings.oidc_audience:
        raise OidcConfigError("AUTH_MODE=oidc needs OIDC_ISSUER and OIDC_AUDIENCE")
    key = settings.oidc_jwks_url or settings.oidc_issuer
    with _lock:
        if key not in _jwks_clients:
            url = settings.oidc_jwks_url or _discover_jwks_url(settings.oidc_issuer)
            _jwks_clients[key] = jwt.PyJWKClient(url, cache_keys=True, lifespan=3600)
        return _jwks_clients[key]


def _claim(claims: dict, path: str):
    value = claims
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def roles_from_claims(claims: dict) -> frozenset[str]:
    from nexus_agent.shared.config import settings

    raw = _claim(claims, settings.oidc_roles_claim)
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    roles = set()
    for group in raw or []:
        mapped = settings.oidc_role_map.get(str(group), str(group))
        if mapped in ROLES:
            roles.add(mapped)
    return frozenset(roles)


def verify(token: str, *, signing_key=None) -> Principal | None:
    """The principal a valid provider token names, or None if the token is
    invalid (bad signature, wrong issuer/audience, expired, malformed).
    `signing_key` overrides the JWKS lookup (tests)."""
    import jwt

    from nexus_agent.shared.config import settings

    try:
        key = signing_key if signing_key is not None else jwks_client().get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            key,
            algorithms=settings.oidc_algorithms,
            audience=settings.oidc_audience,
            issuer=settings.oidc_issuer,
            options={"require": ["exp", "iat", "iss", "aud"]},
            leeway=30,
        )
    except jwt.PyJWTError as exc:
        logger.info("rejected an OIDC token: %s", exc)
        return None
    name = _claim(claims, settings.oidc_name_claim) or claims.get("email") or claims.get("sub")
    if not name:
        return None
    return Principal(f"oidc:{name}", roles_from_claims(claims))
