"""Per-agent permissions (Constitution Art. X §5): what each agent may do.

Every agent is an identity with an explicit, least-privilege policy:
which agents it may address, which `RunState` fields it may write, and
whether it may make biological claims. `governance/guard.py` checks every
node's output against its policy *before* LangGraph merges it into state,
so a violating output never lands -- the run stops with a
`GovernanceViolation` instead.

The policies come from the agent register (`governance/registry.py`) and
encode the routing `graph/build.py` already performs, as a second,
independent statement of it. A change to routing that
isn't mirrored here fails loudly in `tests/test_governance.py` rather than
silently widening what an agent can do.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from nexus_agent.governance.registry import REGISTRY
from nexus_agent.shared.schemas import AgentName, MessageEnvelope


class GovernanceViolation(RuntimeError):
    """An agent tried something its policy does not allow, or a run's inputs
    failed a security check. Stops the run; never caught inside the graph."""

    def __init__(self, agent: AgentName | None, detail: str):
        self.agent = agent
        self.detail = detail
        who = agent.value if agent is not None else "run input"
        super().__init__(f"governance violation by {who}: {detail}")


@dataclass(frozen=True)
class AgentPolicy:
    agent: AgentName
    may_send_to: frozenset[AgentName]
    may_write: frozenset[str]
    may_claim: bool = False


# Derived from the agent register (`governance/registry.py`), the single
# place an agent's permissions are stated.
POLICIES: dict[AgentName, AgentPolicy] = {
    agent: AgentPolicy(agent, identity.may_send_to, identity.may_write, identity.may_claim)
    for agent, identity in REGISTRY.items()
}


def _same_id(a, b) -> bool:
    return a is None or b is None or uuid.UUID(str(a)) == uuid.UUID(str(b))


def enforce_output(policy: AgentPolicy, state: dict, result) -> None:
    """Raise `GovernanceViolation` if `result` (a node's partial state update)
    exceeds `policy`."""
    agent = policy.agent
    if result is None:
        return
    if not isinstance(result, dict):
        raise GovernanceViolation(agent, f"returned {type(result).__name__}, not a state update")

    extra = set(result) - policy.may_write
    if extra:
        raise GovernanceViolation(agent, f"wrote state field(s) it may not: {sorted(extra)}")

    for message in result.get("history") or []:
        if not isinstance(message, MessageEnvelope):
            raise GovernanceViolation(agent, f"emitted a {type(message).__name__}, not a MessageEnvelope")
        if message.from_agent != agent:
            raise GovernanceViolation(agent, f"emitted a message signed as {message.from_agent.value}")
        if message.to_agent not in policy.may_send_to:
            raise GovernanceViolation(agent, f"addressed {message.to_agent.value}, which it may not")
        for key in ("run_id", "task_id", "trace_id"):
            if not _same_id(getattr(message, key), state.get(key)):
                raise GovernanceViolation(agent, f"emitted a message for another {key}")
        if "claims" in message.payload and not policy.may_claim:
            raise GovernanceViolation(agent, "made claims, but is not a claim producer")
