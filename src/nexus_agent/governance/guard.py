"""`governed()`: the wrapper that makes governance part of every agent.

`graph/build.py::build_graph` wraps every node -- all seven agents plus the
report and human-review nodes -- so no agent can run outside it:

1. kill switch, before: a halted run/agent never starts the step;
2. input security: the run's data URIs are re-validated;
3. the node runs, with `raise_if_halted()` available to it for
   cooperative checks inside long work (Vision does so between
   segmentation and embedding);
4. kill switch, after: output produced while the switch was engaged is
   discarded, never merged into state;
5. policy: the output must stay within the agent's permissions
   (`governance/policy.py`).

A halt raises `RunHalted`, a breach `GovernanceViolation`; both are audited
and both stop the run. LangGraph's checkpointer keeps the state as of the
last completed step, so a halted run is inspectable (and resumable) later.
"""

from __future__ import annotations

import contextvars
import functools
from dataclasses import dataclass, field

from nexus_agent.governance.kill_switch import IN_MEMORY, RunHalted
from nexus_agent.governance.policy import POLICIES, GovernanceViolation, enforce_output
from nexus_agent.governance.security import check_run_inputs
from nexus_agent.shared.schemas import AgentName




@dataclass
class _Step:
    """What the governed step running now is allowed to touch."""

    governance: object
    run_id: object
    agent: AgentName
    inputs: dict[str, str]  # run input name -> URI (image, expression, reference, fusion_base)
    denials: list[str] = field(default_factory=list)


_current: contextvars.ContextVar[_Step | None] = contextvars.ContextVar("nexus_governed_node", default=None)


def _run_inputs(state) -> dict[str, str]:
    from nexus_agent.shared.config import settings

    goal = state.get("goal")
    inputs = {
        "image": state.get("image_uri"),
        "expression": state.get("expression_uri"),
        "reference": getattr(goal, "reference_uri", None),
        "fusion_base": settings.fusion_checkpoint_uri,
    }
    return {name: uri for name, uri in inputs.items() if uri}


def _halt_if_engaged(governance, run_id, agent: AgentName, stage: str) -> None:
    engagement = governance.check(run_id, agent)
    if engagement is None:
        return
    governance.audit(
        "halted", scope=engagement.scope, run_id=run_id, agent=agent, actor=engagement.engaged_by,
        detail=f"{stage}: {engagement.reason}",
    )
    raise RunHalted(engagement, agent=agent, stage=stage)


def raise_if_halted() -> None:
    """Cooperative kill-switch check for long work inside an agent node.
    A no-op outside a governed node (e.g. when a benchmark calls an agent's
    helpers directly)."""
    current = _current.get()
    if current is not None:
        _halt_if_engaged(current.governance, current.run_id, current.agent, "during")


def current_step() -> tuple | None:
    """`(run_id, agent)` of the governed step running now, or None."""
    current = _current.get()
    return (current.run_id, current.agent) if current is not None else None


def current_context() -> _Step | None:
    return _current.get()


def deny(detail: str) -> None:
    """Refuse an action of the running agent: audited now, raised here, and
    raised again when the step ends -- so an agent's own broad `except`
    around, say, an object-store read cannot quietly swallow it."""
    current = _current.get()
    agent = current.agent if current is not None else None
    if current is not None:
        current.denials.append(detail)
        current.governance.audit("violation", run_id=current.run_id, agent=agent, detail=detail)
    raise GovernanceViolation(agent, detail)


def governed(agent: AgentName, node_fn, governance=None):
    governance = governance or IN_MEMORY
    policy = POLICIES[agent]

    @functools.wraps(node_fn)
    def wrapped(state):
        run_id = state.get("run_id")
        _halt_if_engaged(governance, run_id, agent, "before")
        try:
            check_run_inputs(state, agent)
        except GovernanceViolation as violation:
            governance.audit("violation", run_id=run_id, agent=agent, detail=violation.detail)
            raise

        step = _Step(governance, run_id, agent, _run_inputs(state))
        token = _current.set(step)
        try:
            result = node_fn(state)
        finally:
            _current.reset(token)
        if step.denials:  # already audited by deny()
            raise GovernanceViolation(agent, f"denied during the step: {step.denials[0]}")

        _halt_if_engaged(governance, run_id, agent, "after")
        try:
            enforce_output(policy, state, result)
        except GovernanceViolation as violation:
            governance.audit("violation", run_id=run_id, agent=agent, detail=violation.detail)
            raise
        return result

    return wrapped
