"""Security checks on what a run and an HTTP caller may touch.

- Data URIs: every agent only reads objects through `data/object_store.py`,
  which takes `s3://bucket/key`. A run's inputs are validated before each
  agent acts, so a tampered state (or checkpoint) can't point an agent at a
  local path, another scheme, or -- when `GOVERNANCE_ALLOWED_BUCKETS` is
  set -- a bucket outside the deployment's.
- Admin token: the webapp's kill-switch endpoints compare
  `X-Nexus-Admin-Token` in constant time against `GOVERNANCE_ADMIN_TOKEN`,
  and are disabled while that is unset (secure by default).
"""

from __future__ import annotations

import hmac
import re

from nexus_agent.governance.policy import GovernanceViolation

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9]$")


def validate_data_uri(uri: str, *, allowed_buckets: list[str] | None = None) -> tuple[str, str]:
    """`(bucket, key)` of a well-formed object-store URI, else ValueError."""
    if not isinstance(uri, str) or not uri.startswith("s3://"):
        raise ValueError(f"data URI must be s3://bucket/key, got {uri!r}")
    if any(ord(ch) < 32 for ch in uri):
        raise ValueError("data URI contains control characters")
    bucket, _, key = uri[len("s3://") :].partition("/")
    if not _BUCKET_RE.match(bucket):
        raise ValueError(f"invalid bucket name in {uri!r}")
    if not key or key.startswith("/") or ".." in key.split("/"):
        raise ValueError(f"invalid object key in {uri!r}")
    if allowed_buckets and bucket not in allowed_buckets:
        raise ValueError(f"bucket {bucket!r} is not an allowed data bucket")
    return bucket, key


def check_run_inputs(state: dict, agent=None) -> None:
    """Validate every data URI a run carries; raises `GovernanceViolation`."""
    from nexus_agent.shared.config import settings

    goal = state.get("goal")
    uris = {
        "image_uri": state.get("image_uri"),
        "expression_uri": state.get("expression_uri"),
        "reference_uri": getattr(goal, "reference_uri", None),
    }
    for name, uri in uris.items():
        if uri is None:
            continue
        try:
            validate_data_uri(uri, allowed_buckets=settings.governance_allowed_buckets or None)
        except ValueError as exc:
            raise GovernanceViolation(agent, f"{name} rejected: {exc}") from None


def admin_token_matches(presented: str | None) -> bool:
    """Constant-time comparison against `GOVERNANCE_ADMIN_TOKEN`; False when
    either side is missing."""
    from nexus_agent.shared.config import settings

    expected = settings.governance_admin_token
    if expected is None or not presented:
        return False
    return hmac.compare_digest(presented.encode(), expected.get_secret_value().encode())
