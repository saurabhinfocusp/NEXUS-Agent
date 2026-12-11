"""Identity and access for people (principals, roles, tokens). Agent
identities live in `governance/registry.py`."""

from nexus_agent.iam.auth import current_principal, require
from nexus_agent.iam.principals import ANONYMOUS_DEV, ROLES, Principal, PrincipalStore

__all__ = ["ANONYMOUS_DEV", "ROLES", "Principal", "PrincipalStore", "current_principal", "require"]
