"""Shared helpers for agent node implementations."""

from __future__ import annotations

from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName, MessageEnvelope, Verdict


# The least confidence a claim may be reported with (agents/critic.py's veto
# threshold). An agent whose claims average below it is vetoed; a single
# cell-type call below it is withheld on its own (agents/analyst.py).
# Measured on labelled data (3,000 cells), calls below it were right far less
# often than the rest: 0.20 against 0.58 on Slide-seqV2, 0.44 against 0.89 on
# Moffitt MERFISH.
CLAIM_CONFIDENCE_FLOOR = 0.4


def makes_claims(message: MessageEnvelope) -> bool:
    """Whether a claim producer asserted anything. Cells it left unnamed and
    negative results (no significant pathway) are not claims."""
    return any(
        c.get("cell_type") or c.get("withheld_call") or c.get("spatial_domain") or c.get("niche_label") or c.get("pathway")
        for c in message.payload.get("claims", [])
    )


def build_envelope(
    state: RunState,
    *,
    from_agent: AgentName,
    to_agent: AgentName,
    payload: dict,
    confidence: float,
) -> MessageEnvelope:
    return MessageEnvelope(
        run_id=state["run_id"],
        task_id=state["task_id"],
        from_agent=from_agent,
        to_agent=to_agent,
        payload=payload,
        confidence=confidence,
        trace_id=state["trace_id"],
    )


def is_retry_after_veto(state: RunState, agent: AgentName) -> bool:
    """True if the immediately preceding message is Critic vetoing `agent`'s
    prior output (Art. IV §3) -- i.e. this invocation is a re-route retry,
    not a first attempt.
    """
    history = state.get("history") or []
    if not history:
        return False
    last = history[-1]
    return (
        last.from_agent == AgentName.CRITIC
        and last.to_agent == agent
        and last.payload.get("verdict") == Verdict.VETO.value
    )


def resolve_stub_confidence(
    state: RunState,
    agent: AgentName,
    *,
    default: float,
    retry_confidence: float,
) -> tuple[float, list[str]]:
    """Confidence + reasoning for a stub specialist node's output.

    Retrying after a Critic veto takes priority over the test-only override
    (Art. IV §3: the agent acts on the objection rather than repeating the
    same low-confidence output) -- the override only affects the *first*
    attempt.
    """
    if is_retry_after_veto(state, agent):
        return retry_confidence, [
            "retrying after Critic's veto objection; treating it as a cue to report higher confidence"
        ]

    override = (state.get("stub_confidence_override") or {}).get(agent)
    if override is not None:
        return override, [f"confidence overridden to {override} for testing (stub_confidence_override)"]

    return default, ["stub: no real model logic yet"]


def latest_message_from(state: RunState, agent: AgentName) -> MessageEnvelope | None:
    """The most recent message `agent` emitted this run, or None. "Latest"
    matters after a Critic veto: the agent's first (vetoed) output is still
    in `history`, and anything reading its claims must not pick that one up.
    """
    return next((m for m in reversed(state.get("history") or []) if m.from_agent == agent), None)


def evidence_claim_id(agent: AgentName, raw_claim_id: str) -> str:
    """The id a claim's evidence bundle is stored and fetched under
    (`xai_evidence.claim_id`). Analyst's ids are used as-is -- the reviewer
    correction API and `provenance_log` already key on them. Spatial's and
    Biology's are namespaced by agent: Spatial's per-cell ids can equal
    Analyst's, and `fetch_evidence_bundle` looks up by `(run_id, claim_id)`
    alone, so without the prefix one agent's bundle would shadow the other's.
    """
    return raw_claim_id if agent == AgentName.ANALYST else f"{agent.value}:{raw_claim_id}"


def niches_unsupported(analysis: dict) -> str | None:
    """Why Spatial's niches may not be reported, or None. Shared by Critic,
    the report and Biology (which then tests expression clusters instead)."""
    if analysis.get("spatially_structured") is False:
        return (
            "no spatial structure: niches are no more coherent than on shuffled coordinates "
            "or than sequencing depth alone explains"
        )
    if analysis.get("n_niches") == 1:
        return "no niches: the whole sample is one expression community"
    return None


def structure_withheld(state: RunState) -> dict[str, str]:
    """`{agent value: reason}` for claim producers whose claims a failed null
    test withholds from the report. Computed from the producers' own
    payloads, so Critic (which gates on it) and the report (which omits on
    it) always agree.

    - No expression structure (`analysis/structure.py`: the leading
      principal component is no larger than under per-gene permutation):
      every expression-derived claim -- Analyst's, Spatial's and Biology's.
    - No spatial structure (niches no more coherent than on shuffled
      coordinates, or than depth alone explains, `analysis/spatial_domains.py`):
      Spatial's claims, and Biology's if its groups were Spatial's niches.
    - A single niche covering the sample: there is no regional claim to make.
    A test that could not run (None) withholds nothing.
    """
    withheld: dict[str, str] = {}
    analyst = latest_message_from(state, AgentName.ANALYST)
    structure = ((analyst.payload.get("annotation") or {}).get("expression_structure") or {}) if analyst else {}
    if structure.get("structured") is False:
        reason = (
            "no expression structure: the leading principal component is no larger than after permuting each "
            f"gene across cells of similar depth (parallel analysis, p = {structure.get('p_value', float('nan')):.2f})"
        )
        for agent in (AgentName.ANALYST, AgentName.SPATIAL, AgentName.BIOLOGY):
            if latest_message_from(state, agent) is not None:
                withheld[agent.value] = reason
        return withheld
    spatial = latest_message_from(state, AgentName.SPATIAL)
    reason = niches_unsupported((spatial.payload.get("analysis") or {}) if spatial is not None else {})
    if reason is not None:
        withheld[AgentName.SPATIAL.value] = reason
        biology = latest_message_from(state, AgentName.BIOLOGY)
        if biology is not None and (biology.payload.get("analysis") or {}).get("source") == "spatial niches":
            withheld[AgentName.BIOLOGY.value] = "pathways of niches that failed the spatial-structure test"
    return withheld
