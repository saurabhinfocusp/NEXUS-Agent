"""Critic gates every claim producer, and failed null tests withhold claims.

Whole-run null experiments (`benchmark/comparison.py::make_null`) showed
the old Critic thresholding only the last producer's confidence: a Spatial
confidence of 0.22 passed because Biology ran after it, and niches that
failed the shuffled-coordinate test were still reported.
"""

import uuid

import anndata as ad
import numpy as np

from nexus_agent.agents.common import structure_withheld
from nexus_agent.agents.critic import VETO_CONFIDENCE_THRESHOLD, critic_node
from nexus_agent.analysis.structure import expression_structure
from nexus_agent.graph.build import collect_report_claims, compile_with_memory, escalated_message
from nexus_agent.shared.schemas import AgentName, AnalyticalGoal, MessageEnvelope, Verdict


def _ids():
    return uuid.uuid4(), uuid.uuid4(), uuid.uuid4()


def _message(ids, agent, confidence, payload=None, to=AgentName.CRITIC):
    run_id, task_id, trace_id = ids
    return MessageEnvelope(run_id=run_id, task_id=task_id, from_agent=agent, to_agent=to,
                           payload=payload or {"claims": [{"cell_id": f"{agent.value}-1", "confidence": confidence}]},
                           confidence=confidence, trace_id=trace_id)


def _state(messages, ids):
    run_id, task_id, trace_id = ids
    return dict(run_id=run_id, task_id=task_id, trace_id=trace_id, history=messages, verdict=None, force_verdict=None)


def test_low_spatial_confidence_is_vetoed_even_when_biology_passes():
    ids = _ids()
    state = _state([
        _message(ids, AgentName.ANALYST, 0.7, to=AgentName.SPATIAL),
        _message(ids, AgentName.SPATIAL, 0.22, to=AgentName.BIOLOGY),
        _message(ids, AgentName.BIOLOGY, 0.95),
    ], ids)
    out = critic_node(state)
    assert out["verdict"] == Verdict.VETO
    envelope = out["history"][0]
    assert envelope.to_agent == AgentName.SPATIAL
    assert envelope.payload["reviewed_agent"] == "spatial"
    assert envelope.payload["gated_confidences"] == {"analyst": 0.7, "spatial": 0.22, "biology": 0.95}


def test_earliest_producer_in_veto_band_is_the_one_vetoed():
    ids = _ids()
    state = _state([
        _message(ids, AgentName.ANALYST, 0.3, to=AgentName.SPATIAL),
        _message(ids, AgentName.SPATIAL, 0.3, to=AgentName.CRITIC),
    ], ids)
    out = critic_node(state)
    assert out["history"][0].to_agent == AgentName.ANALYST


def test_failed_spatial_structure_withholds_spatial_claims_but_not_cell_types():
    ids = _ids()
    analyst = _message(ids, AgentName.ANALYST, 0.7, to=AgentName.SPATIAL)
    spatial = _message(ids, AgentName.SPATIAL, 0.3, to=AgentName.CRITIC,
                       payload={"claims": [{"cell_id": "c1", "confidence": 0.3}],
                                "analysis": {"spatially_structured": False}})
    state = _state([analyst, spatial], ids)
    assert set(structure_withheld(state)) == {"spatial"}
    out = critic_node(state)
    # Spatial's 0.3 would be a veto, but its claims are withheld, not gated.
    assert out["verdict"] == Verdict.PASS
    assert "spatial" in out["history"][0].payload["withheld"]
    state["history"].append(out["history"][0])
    reported = {c["claim_id"] for c in collect_report_claims(state)}
    assert reported == {"analyst-1"}


def test_no_expression_structure_withholds_everything_and_escalates():
    ids = _ids()
    analyst = _message(ids, AgentName.ANALYST, 0.6, to=AgentName.BIOLOGY, payload={
        "claims": [{"cell_id": "c1", "confidence": 0.6}],
        "annotation": {"expression_structure": {"structured": False, "p_value": 0.4}},
    })
    biology = _message(ids, AgentName.BIOLOGY, 0.9)
    state = _state([analyst, biology], ids)
    out = critic_node(state)
    assert out["verdict"] == Verdict.ESCALATE
    assert set(out["history"][0].payload["withheld"]) == {"analyst", "biology"}
    state["history"].append(out["history"][0])
    assert escalated_message(state).from_agent == AgentName.ANALYST


def test_stub_graph_reroutes_a_low_spatial_confidence_through_biology():
    run_id = uuid.uuid4()
    state = dict(
        run_id=run_id, task_id=uuid.uuid4(), trace_id=uuid.uuid4(),
        goal=AnalyticalGoal(sample_id="s", modalities=["expression"], run_spatial_analysis=True,
                            run_enrichment_analysis=True),
        history=[], verdict=None, force_verdict=None,
        stub_confidence_override={AgentName.SPATIAL: VETO_CONFIDENCE_THRESHOLD - 0.1},
    )
    result = compile_with_memory().invoke(state, config={"configurable": {"thread_id": str(run_id)}})
    critic = [m for m in result["history"] if m.from_agent == AgentName.CRITIC]
    assert [m.payload["verdict"] for m in critic] == ["veto", "pass"]
    assert critic[0].to_agent == AgentName.SPATIAL
    assert result["verdict"] == Verdict.PASS


def test_expression_structure_separates_populations_from_permuted_noise():
    rng = np.random.default_rng(0)
    n, g = 600, 60
    base = rng.gamma(2.0, 1.0, size=g)
    profiles = np.stack([base, base.copy(), base.copy()])
    for k in range(3):
        profiles[k, k * 15:(k + 1) * 15] *= 8
    counts = rng.poisson(profiles[rng.integers(0, 3, n)] * 5).astype(float) + 0.0
    counts[counts.sum(axis=1) == 0, 0] = 1
    real = ad.AnnData(counts)
    assert expression_structure(real)["structured"] is True

    permuted = counts.copy()
    for j in range(g):
        permuted[:, j] = permuted[rng.permutation(n), j]
    result = expression_structure(ad.AnnData(permuted))
    assert result["structured"] is False
    assert result["eigenvalue_ratio"] < 1.5


def test_expression_structure_does_not_judge_tiny_samples():
    assert expression_structure(ad.AnnData(np.ones((10, 3))))["structured"] is None
