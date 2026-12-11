"""Assembles the Coordinator -> QC -> Vision -> Analyst -> Spatial ->
Biology -> Critic StateGraph (Constitution Art. III, Art. IV, Art. XII §4).

Coordinator's conditional edge sends the task to whichever specialist its
subtask plan starts with (Art. III §1) -- QC when any real data URI is
present, else straight to Vision/Analyst. QC is a raw-data quality gate,
not a biological-claim producer (Art. III §4 specialist-agent addition), so
its own conditional edge either escalates a `fail` verdict directly to
human_review or continues to Vision/Analyst -- it never routes through
Critic. Vision's conditional edge sends it on to Analyst only if Analyst is
also in the plan, else straight to Critic. Analyst's conditional edge
continues to Spatial and/or Biology (both opt-in Art. III §4 specialist
additions, `AnalyticalGoal.run_spatial_analysis`/`run_enrichment_analysis`)
when requested, else straight to Critic; Spatial's own conditional edge
likewise continues to Biology when requested, else Critic. Unlike QC,
Spatial and Biology *are* biological-claim producers, so -- like
Vision/Analyst -- their output always routes through Critic (Art. III §2).
Critic's verdict is a conditional edge: `pass` -> report node, `veto` ->
back to the originating agent's node with the objection appended to
payload, `escalate` -> human-review node. No edge exists from any
claim-producing specialist directly to a terminal node.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from nexus_agent.agents.analyst import analyst_node
from nexus_agent.agents.biology import biology_node
from nexus_agent.agents.common import evidence_claim_id, latest_message_from, structure_withheld
from nexus_agent.agents.coordinator import coordinator_node
from nexus_agent.agents.critic import CLAIM_PRODUCERS, critic_node
from nexus_agent.agents.qc import qc_node
from nexus_agent.agents.spatial import spatial_node
from nexus_agent.agents.vision import vision_node
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName, MessageEnvelope, Verdict

logger = logging.getLogger(__name__)


def collect_report_claims(state: RunState) -> list[dict]:
    """Every claim the report must render (Art. VI §2): the *latest* claims
    of each claim-producing agent that ran (Analyst, Spatial, Biology), as
    `ReportClaimInput` kwargs. "Latest" so a vetoed first attempt's claims
    never reach the report in place of the retry's; all three agents so
    Spatial/Biology findings aren't silently dropped. `claim_id` is the same
    `evidence_claim_id` Critic stored each claim's evidence bundle under.
    """
    claims: list[dict] = []
    withheld = structure_withheld(state)
    for agent in CLAIM_PRODUCERS:
        if agent.value in withheld:
            continue  # a failed null test withholds these claims (agents/common.py)
        message = latest_message_from(state, agent)
        if message is None:
            continue
        for c in message.payload.get("claims", []):
            claims.append(
                {
                    "claim_id": evidence_claim_id(agent, c["cell_id"]),
                    "cell_type": c.get("cell_type"),
                    "spatial_domain": c.get("spatial_domain"),
                    "niche_label": c.get("niche_label"),
                    "pathway": c.get("pathway"),
                    "confidence": c["confidence"],
                    "modality_agreement": c.get("modality_agreement"),
                }
            )
    return claims


def escalated_message(state: RunState) -> MessageEnvelope:
    """The message whose escalation sent the run to `human_review`. Two
    routes lead there: Critic's `escalate` verdict (Critic's own envelope is
    last, the output it escalated is the one before it), and QC's `fail`
    gate, which bypasses Critic entirely -- there QC's report is itself the
    last message, and `history[-2]` would be Coordinator's plan.
    """
    history = state["history"]
    if history[-1].from_agent == AgentName.CRITIC and len(history) >= 2:
        reviewed = history[-1].payload.get("reviewed_agent")
        if reviewed:
            message = latest_message_from(state, AgentName(reviewed))
            if message is not None:
                return message
        return history[-2]
    return history[-1]


def assemble_report(state: RunState):
    """The confidence-weighted `Report` (every claim with its stored
    evidence), or None when there are no claims. Shared by `_report_node`
    and `report/export.py::save_report`, so the HTML and the Markdown
    report describe the same claims."""
    claims_raw = collect_report_claims(state)
    if not claims_raw:
        return None

    from nexus_agent.report.build import ReportClaimInput, render_report
    from nexus_agent.shared.config import settings
    from nexus_agent.xai.claims_evidence import fetch_evidence_bundles

    report_claims = [ReportClaimInput(**c) for c in claims_raw]

    try:
        bundles = fetch_evidence_bundles(settings.postgres_dsn, state["run_id"], [c.claim_id for c in report_claims])
    except Exception:
        logger.warning("could not fetch evidence bundles for run %s", state["run_id"], exc_info=True)
        bundles = {}
    evidence_by_claim_id: dict[str, dict] = {
        claim_id: {
            "heatmap_uri": bundle.heatmap_uri,
            "shap_top_genes": bundle.shap_top_genes,
            "citations": bundle.citations,
            "no_literature_retrieved": bundle.no_literature_retrieved,
        }
        for claim_id, bundle in bundles.items()
    }
    return render_report(state["run_id"], state["task_id"], report_claims, evidence_by_claim_id)


def _report_node(state: RunState) -> dict:
    """Real report assembly (Phase 4, Art. VI §2-3) once Analyst produced real
    claims; on the Phase 0/1 stub path (no claims, or no evidence bundles
    stored by Critic) this stays a no-op, unchanged from before Phase 4.
    """
    if not (state.get("image_uri") or state.get("expression_uri")):
        return {}  # Phase 0/1 stub path: unchanged, no-op (no real infra touched)

    report = assemble_report(state)
    if report is None:
        return {}

    from nexus_agent.report.build import render_report_html

    return {
        "report_html": render_report_html(
            report,
            narrative_html=_narrative_html(report),
            findings_html=_findings_html(state) + _data_sources_html(state["run_id"]),
        )
    }


def _data_sources_html(run_id) -> str:
    """The catalogued reference-data versions this run's agents used
    (`data/catalog.py`), so a reader can see what the claims rest on. Empty
    when the catalog is off or nothing catalogued was used; best effort."""
    from nexus_agent.shared.config import settings

    if settings.data_catalog_mode == "off":
        return ""
    try:
        import html

        from nexus_agent.data.catalog import usage_for_run

        usage = usage_for_run(settings.postgres_dsn, run_id)
    except Exception:
        logger.warning("could not list data sources for run %s", run_id, exc_info=True)
        return ""
    if not usage:
        return ""
    rows = "".join(
        f"<tr><td>{html.escape(u['agent'] or '')}</td><td>{html.escape(u['kind'])}</td>"
        f"<td>{html.escape(u['name'])}</td><td>{html.escape(u['version'])}</td>"
        f"<td><code>{u['sha256'][:12]}</code></td></tr>"
        for u in usage
    )
    return (
        '<section class="data-sources"><h2>Data sources</h2>'
        "<p>Pinned reference data used by this run (data catalog snapshots, checksum-verified).</p>"
        "<table><tr><th>Agent</th><th>Kind</th><th>Name</th><th>Version</th><th>SHA-256</th></tr>"
        f"{rows}</table></section>"
    )


def findings_context_for(state: RunState) -> dict:
    """`report/findings.py::findings_context` over the latest payload of each
    claim producer and Critic's plausibility review."""
    from nexus_agent.report.findings import findings_context

    withheld = structure_withheld(state)

    def _payload(agent):
        if agent.value in withheld:
            return None
        message = latest_message_from(state, agent)
        return message.payload if message is not None else None

    return findings_context(
        analyst_payload=_payload(AgentName.ANALYST),
        spatial_payload=_payload(AgentName.SPATIAL),
        biology_payload=_payload(AgentName.BIOLOGY),
        critic_payload=_payload(AgentName.CRITIC),
        withheld=withheld,
    )


def spatial_map_png(ctx: dict) -> bytes | None:
    """Spatial's map from object storage, or None (logged) if unavailable."""
    map_uri = ctx["spatial"].get("map_uri")
    if not map_uri:
        return None
    try:
        from nexus_agent.data.object_store import get_bytes

        return get_bytes(map_uri)
    except Exception:
        logger.warning("could not fetch the spatial map %s", map_uri, exc_info=True)
        return None


def _findings_html(state: RunState) -> str:
    """The finding-based report body (`report/findings.py`) with Spatial's
    map inlined. Best effort: on failure the report keeps its per-claim
    entries and the failure is logged."""
    try:
        from nexus_agent.report.findings import render_findings_html

        ctx = findings_context_for(state)
        return render_findings_html(ctx, map_png=spatial_map_png(ctx))
    except Exception:
        logger.warning("could not build report findings for run %s", state.get("run_id"), exc_info=True)
        return ""


def _narrative_html(report) -> str:
    """The optional LLM-written summary (`llm/narrative.py`), or "" when it
    is switched off or can't be produced. Runs only here, after Critic's
    `pass`, over the claims the report already contains -- it can describe
    reviewed claims but not add one (Art. III §2). Never fails the report.
    """
    from nexus_agent.shared.config import settings

    if not settings.llm_narrative_enabled:
        return ""
    try:
        from nexus_agent.llm.narrative import render_narrative_html, write_narrative

        narrative = write_narrative(report)
        return render_narrative_html(narrative) if narrative is not None else ""
    except Exception:
        logger.warning("could not write the report narrative for run %s", report.run_id, exc_info=True)
        return ""


def _human_review_node(state: RunState) -> dict:
    """Terminal node for the `escalate` path. Phase 5 (Art. VII §3) gives it
    an actual persisted queue via `review/escalation.py`, gated to the real
    pipeline (image_uri/expression_uri set) so the fast stub-path tests
    (force_verdict=ESCALATE in tests/test_critic.py, tests/test_graph_smoke.py,
    tests/test_error_recovery.py) never attempt a Postgres connection --
    unchanged from before Phase 5.
    """
    if not (state.get("image_uri") or state.get("expression_uri")):
        return {}

    escalated = escalated_message(state)  # Critic's escalation (Art. IV §3) or QC's fail gate
    try:
        from nexus_agent.review.escalation import record_escalation
        from nexus_agent.shared.config import settings

        record_escalation(
            settings.postgres_dsn,
            run_id=state["run_id"],
            task_id=state["task_id"],
            claim_id=None,
            payload=escalated.payload,
            confidence=escalated.confidence,
        )
    except Exception:
        # best-effort persistence; never block graph completion on it
        logger.warning("could not record escalation for run %s", state["run_id"], exc_info=True)
    return {}


def _coordinator_router(state: RunState) -> str:
    return state["subtask_plan"][0].value


def _qc_router(state: RunState) -> str:
    """QC is a raw-data quality gate, not a biological-claim producer, so a
    `fail` verdict escalates directly to human_review instead of going
    through Critic (Art. III §2 only binds claims Critic reviews).
    """
    if state.get("qc_verdict") == "fail":
        return "human_review"
    return "vision" if AgentName.VISION in state["subtask_plan"] else "analyst"


def _vision_router(state: RunState) -> str:
    return "analyst" if AgentName.ANALYST in state["subtask_plan"] else "critic"


def _analyst_router(state: RunState) -> str:
    """Analyst's claims feed Spatial/Biology (both opt-in, Art. III §4
    specialist additions) when requested, else go straight to Critic --
    replaces the old static `analyst -> critic` edge.
    """
    if AgentName.SPATIAL in state["subtask_plan"]:
        return "spatial"
    if AgentName.BIOLOGY in state["subtask_plan"]:
        return "biology"
    return "critic"


def _spatial_router(state: RunState) -> str:
    return "biology" if AgentName.BIOLOGY in state["subtask_plan"] else "critic"


def _critic_router(state: RunState) -> str:
    verdict = state.get("verdict")
    if verdict == Verdict.PASS:
        return "report"
    if verdict == Verdict.ESCALATE:
        return "human_review"
    if verdict == Verdict.VETO:
        # Critic addresses its veto to the producer it vetoed, which need not
        # be the agent that handed it the run (it gates every producer).
        return state["history"][-1].to_agent.value
    raise ValueError(f"critic produced no routable verdict: {verdict!r}")


_bus = None


def _publish_to_bus(messages, run_id) -> None:
    """Mirror every message onto the Redis bus (`bus/client.py`, signed per
    agent when `BUS_SIGNING_SECRET` is set) when `BUS_PUBLISH_ENABLED`, so
    other services can follow runs as they happen. Control flow still comes
    from graph state: the stream is an outbound event feed, never read back
    by the graph. Best-effort: a Redis failure is logged, the run continues.
    """
    from nexus_agent.shared.config import settings

    if not settings.bus_publish_enabled:
        return
    global _bus
    try:
        from nexus_agent.bus.client import MessageBus

        if _bus is None:
            _bus = MessageBus()
        for message in messages:
            _bus.publish(settings.bus_stream, message)
    except Exception:
        logger.warning("could not publish run %s messages to the bus", run_id, exc_info=True)


def _with_message_logging(node_fn):
    """Wrap a node so every `MessageEnvelope` it emits is also persisted into
    `message_log` (Art. XII §8: veto rate/latency/confidence-distribution
    dashboards must be measured from a real queryable store, not mined from
    checkpointer blobs). Gated to the real pipeline (image_uri/expression_uri
    set) so the fast stub-path tests never attempt a Postgres connection --
    unchanged from before Phase 5.
    """

    def wrapped(state: RunState) -> dict:
        started = time.perf_counter()
        result = node_fn(state)
        duration_ms = (time.perf_counter() - started) * 1000.0
        messages = result.get("history") if isinstance(result, dict) else None
        if messages and (state.get("image_uri") or state.get("expression_uri")):
            try:
                import psycopg

                from nexus_agent.shared.config import settings
                from nexus_agent.shared.migrations import ensure_schema

                ensure_schema(settings.postgres_dsn)
                with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
                    for message in messages:
                        conn.execute(
                            """
                            INSERT INTO message_log
                                (run_id, task_id, from_agent, to_agent, verdict, confidence, duration_ms)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                message.run_id,
                                message.task_id,
                                message.from_agent.value,
                                message.to_agent.value,
                                message.payload.get("verdict"),
                                message.confidence,
                                duration_ms,
                            ),
                        )
            except Exception:
                # best-effort dashboard substrate; never block the graph on it
                logger.warning("could not write message_log for run %s", state["run_id"], exc_info=True)
            _publish_to_bus(messages, state["run_id"])
        return result

    return wrapped


def build_graph(governance=None) -> StateGraph:
    """`governance` is where the kill switch is read and audit events go:
    the process-wide in-memory store by default (no I/O, so the stub path
    and fast tests stay infra-free), `PostgresGovernance` from
    `compile_with_postgres`. Every node -- agents and terminals alike -- is
    wrapped by `governance/guard.py::governed` (Art. X §4-5), inside the
    message logging so a rejected output is never logged as sent.
    """
    from nexus_agent.governance.guard import governed

    def agent_node(agent: AgentName, fn):
        return _with_message_logging(governed(agent, fn, governance))

    graph = StateGraph(RunState)
    graph.add_node("coordinator", agent_node(AgentName.COORDINATOR, coordinator_node))
    graph.add_node("qc", agent_node(AgentName.QC, qc_node))
    graph.add_node("vision", agent_node(AgentName.VISION, vision_node))
    graph.add_node("analyst", agent_node(AgentName.ANALYST, analyst_node))
    graph.add_node("spatial", agent_node(AgentName.SPATIAL, spatial_node))
    graph.add_node("biology", agent_node(AgentName.BIOLOGY, biology_node))
    graph.add_node("critic", agent_node(AgentName.CRITIC, critic_node))
    graph.add_node("report", governed(AgentName.REPORT, _report_node, governance))
    graph.add_node("human_review", governed(AgentName.HUMAN_REVIEW, _human_review_node, governance))

    graph.set_entry_point("coordinator")
    graph.add_conditional_edges(
        "coordinator", _coordinator_router, {"qc": "qc", "vision": "vision", "analyst": "analyst"}
    )
    graph.add_conditional_edges(
        "qc", _qc_router, {"human_review": "human_review", "vision": "vision", "analyst": "analyst"}
    )
    graph.add_conditional_edges("vision", _vision_router, {"analyst": "analyst", "critic": "critic"})
    graph.add_conditional_edges(
        "analyst", _analyst_router, {"spatial": "spatial", "biology": "biology", "critic": "critic"}
    )
    graph.add_conditional_edges("spatial", _spatial_router, {"biology": "biology", "critic": "critic"})
    graph.add_edge("biology", "critic")
    graph.add_conditional_edges(
        "critic",
        _critic_router,
        {
            "report": "report",
            "human_review": "human_review",
            "qc": "qc",
            "vision": "vision",
            "analyst": "analyst",
            "spatial": "spatial",
            "biology": "biology",
        },
    )
    graph.add_edge("report", END)
    graph.add_edge("human_review", END)
    return graph


def compile_with_memory() -> CompiledStateGraph:
    """Fast in-process compile for unit tests -- no Postgres required."""
    return build_graph().compile(checkpointer=MemorySaver())


@contextmanager
def compile_with_postgres(conn_string: str) -> Iterator[CompiledStateGraph]:
    """Compile against a real PostgresSaver. Runs `setup()` once per call;
    cheap/idempotent, fine for dev and test use.
    The kill switch is read from Postgres too (`PostgresGovernance`), failing
    closed: if it can't be read, the run halts.
    """
    from nexus_agent.governance.kill_switch import PostgresGovernance

    with PostgresSaver.from_conn_string(conn_string) as checkpointer:
        checkpointer.setup()
        yield build_graph(PostgresGovernance(conn_string)).compile(checkpointer=checkpointer)
