"""Governance and security built into every agent (Constitution Art. X §4-5):
a kill switch, per-agent permissions, input checks and an audit trail,
enforced by `guard.governed` around every graph node."""

from nexus_agent.governance.guard import governed, raise_if_halted
from nexus_agent.governance.kill_switch import (
    GLOBAL_SCOPE,
    IN_MEMORY,
    Engagement,
    InMemoryGovernance,
    PostgresGovernance,
    RunHalted,
    parse_scope,
)
from nexus_agent.governance.policy import POLICIES, AgentPolicy, GovernanceViolation

__all__ = [
    "GLOBAL_SCOPE",
    "IN_MEMORY",
    "POLICIES",
    "AgentPolicy",
    "Engagement",
    "GovernanceViolation",
    "InMemoryGovernance",
    "PostgresGovernance",
    "RunHalted",
    "governed",
    "parse_scope",
    "raise_if_halted",
]
