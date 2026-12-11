"""Governance built into every agent: the kill switch, per-agent policies,
input checks, the webapp's admin surface. All in-memory; the Postgres store
is covered by tests/test_governance_postgres.py (integration)."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from nexus_agent.agents.common import build_envelope
from nexus_agent.governance import (
    IN_MEMORY,
    POLICIES,
    GovernanceViolation,
    PostgresGovernance,
    RunHalted,
    governed,
    parse_scope,
    raise_if_halted,
)
from nexus_agent.governance.security import validate_data_uri
from nexus_agent.graph.build import compile_with_memory
from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName, AnalyticalGoal

A = AgentName


@pytest.fixture(autouse=True)
def _clean_switch():
    IN_MEMORY.clear()
    yield
    IN_MEMORY.clear()


def _initial_state(**overrides) -> dict:
    state = {
        "run_id": uuid.uuid4(),
        "task_id": uuid.uuid4(),
        "trace_id": uuid.uuid4(),
        "goal": AnalyticalGoal(sample_id="s1", modalities=["image", "expression"]),
        "history": [],
        "verdict": None,
        "force_verdict": None,
        "stub_confidence_override": None,
    }
    state.update(overrides)
    return state


def _invoke(state):
    return compile_with_memory().invoke(state, config={"configurable": {"thread_id": str(state["run_id"])}})


# -- kill switch -------------------------------------------------------------


def test_stub_run_completes_with_no_switch_engaged():
    result = _invoke(_initial_state())
    assert result["verdict"] is not None


@pytest.mark.parametrize("scope", ["global", "agent:coordinator", "run"])
def test_engaged_switch_halts_before_the_first_agent_acts(scope):
    state = _initial_state()
    IN_MEMORY.engage(f"run:{state['run_id']}" if scope == "run" else scope, "test halt", "pytest")

    with pytest.raises(RunHalted) as info:
        _invoke(state)

    assert info.value.agent == A.COORDINATOR
    assert "test halt" in str(info.value)
    events = [r["event"] for r in IN_MEMORY.audit_log]
    assert events == ["engaged", "halted"]


def test_agent_scope_halts_only_when_the_run_reaches_that_agent():
    IN_MEMORY.engage("agent:critic", "critic under maintenance", "pytest")
    with pytest.raises(RunHalted) as info:
        _invoke(_initial_state())
    assert info.value.agent == A.CRITIC


def test_run_scope_does_not_stop_other_runs():
    IN_MEMORY.engage(f"run:{uuid.uuid4()}", "cancel someone else", "pytest")
    assert _invoke(_initial_state())["verdict"] is not None


def test_released_switch_lets_runs_proceed():
    IN_MEMORY.engage("global", "incident", "pytest")
    assert IN_MEMORY.release("global", "pytest") is True
    assert _invoke(_initial_state())["verdict"] is not None
    assert [r["event"] for r in IN_MEMORY.audit_log] == ["engaged", "released"]


def test_environment_switch_halts_without_any_store(monkeypatch):
    monkeypatch.setattr(settings, "nexus_kill_switch", True)
    with pytest.raises(RunHalted, match="NEXUS_KILL_SWITCH"):
        _invoke(_initial_state())


def test_output_produced_after_the_switch_is_engaged_is_discarded():
    def node(state):
        IN_MEMORY.engage("global", "engaged mid-step", "pytest")
        return {"history": []}

    with pytest.raises(RunHalted) as info:
        governed(A.VISION, node)(_initial_state())
    assert "after" in str(info.value)


def test_cooperative_check_inside_a_node():
    def node(state):
        IN_MEMORY.engage("global", "stop mid-work", "pytest")
        raise_if_halted()
        raise AssertionError("work continued past the kill switch")

    with pytest.raises(RunHalted, match="during"):
        governed(A.VISION, node)(_initial_state())


def test_raise_if_halted_is_a_noop_outside_a_governed_node():
    IN_MEMORY.engage("global", "x", "pytest")
    raise_if_halted()


@pytest.mark.parametrize("scope", ["", "everything", "agent:nobody", "run:not-a-uuid"])
def test_invalid_scopes_are_rejected(scope):
    with pytest.raises(ValueError):
        parse_scope(scope)


def test_postgres_store_fails_closed_when_unreachable():
    store = PostgresGovernance("postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1")
    engagement = store.check(uuid.uuid4(), A.ANALYST)
    assert engagement is not None and engagement.scope == "global"
    assert "failing closed" in engagement.reason


# -- per-agent policy ----------------------------------------------------------


def test_every_agent_and_terminal_node_has_a_policy():
    assert set(POLICIES) == set(AgentName)


def test_only_claim_producers_may_claim():
    from nexus_agent.agents.critic import CLAIM_PRODUCERS

    assert {a for a, p in POLICIES.items() if p.may_claim} == set(CLAIM_PRODUCERS)


def test_only_critic_may_set_the_verdict():
    assert [a for a, p in POLICIES.items() if "verdict" in p.may_write] == [A.CRITIC]


def _violating(agent, **envelope_kwargs):
    def node(state):
        kwargs = {"from_agent": agent, "to_agent": A.CRITIC, "payload": {}, "confidence": 0.9}
        kwargs.update(envelope_kwargs)
        return {"history": [build_envelope(state, **kwargs)]}

    return governed(agent, node)


@pytest.mark.parametrize(
    ("node", "match"),
    [
        (_violating(A.VISION, from_agent=A.CRITIC), "signed as critic"),
        (_violating(A.VISION, to_agent=A.REPORT), "addressed report"),
        (_violating(A.VISION, payload={"claims": [{"cell_id": "c1"}]}), "not a claim producer"),
        (governed(A.ANALYST, lambda s: {"verdict": "pass"}), "verdict"),
        (governed(A.SPATIAL, lambda s: "not a dict"), "not a state update"),
    ],
)
def test_policy_violations_stop_the_run_and_are_audited(node, match):
    with pytest.raises(GovernanceViolation, match=match):
        node(_initial_state())
    assert IN_MEMORY.audit_log[-1]["event"] == "violation"


def test_message_for_another_run_is_rejected():
    def node(state):
        foreign = dict(state, run_id=uuid.uuid4())
        return {
            "history": [
                build_envelope(foreign, from_agent=A.VISION, to_agent=A.CRITIC, payload={}, confidence=0.5)
            ]
        }

    with pytest.raises(GovernanceViolation, match="another run_id"):
        governed(A.VISION, node)(_initial_state())


# -- input security --------------------------------------------------------------


@pytest.mark.parametrize(
    "uri",
    ["/etc/passwd", "file:///etc/passwd", "http://evil/x", "s3://", "s3://bucket", "s3://b/../x", "s3://Bad_Bucket/x"],
)
def test_malformed_data_uris_are_rejected(uri):
    with pytest.raises(ValueError):
        validate_data_uri(uri)


def test_allowed_bucket_list_is_enforced():
    assert validate_data_uri("s3://nexus-agent/a/b.npy", allowed_buckets=["nexus-agent"]) == ("nexus-agent", "a/b.npy")
    with pytest.raises(ValueError, match="not an allowed"):
        validate_data_uri("s3://other/a.npy", allowed_buckets=["nexus-agent"])


def test_run_with_a_bad_data_uri_never_reaches_an_agent():
    with pytest.raises(GovernanceViolation, match="image_uri"):
        _invoke(_initial_state(image_uri="file:///etc/passwd"))


# -- webapp admin surface -------------------------------------------------------


@pytest.fixture
def client():
    from nexus_agent.webapp.api import app

    return TestClient(app)


def test_kill_switch_api_is_disabled_without_a_configured_token(client, monkeypatch):
    monkeypatch.setattr(settings, "governance_admin_token", None)
    response = client.post("/api/governance/kill-switch", json={"reason": "x"}, headers={"X-Nexus-Admin-Token": "x"})
    assert response.status_code == 503


def test_kill_switch_api_rejects_a_wrong_token(client, monkeypatch):
    monkeypatch.setattr(settings, "governance_admin_token", SecretStr("right"))
    for headers in ({}, {"X-Nexus-Admin-Token": "wrong"}):
        assert client.post("/api/governance/kill-switch", json={"reason": "x"}, headers=headers).status_code == 401


def test_kill_switch_api_engages_with_the_right_token(client, monkeypatch):
    calls = []

    class FakeStore:
        def engage(self, scope, reason, actor):
            calls.append((scope, reason, actor))
            return IN_MEMORY.engage(scope, reason, actor)

    monkeypatch.setattr(settings, "governance_admin_token", SecretStr("right"))
    monkeypatch.setattr("nexus_agent.webapp.api._governance", lambda: FakeStore())
    response = client.post(
        "/api/governance/kill-switch",
        json={"scope": "agent:biology", "reason": "bad library"},
        headers={"X-Nexus-Admin-Token": "right", "X-Nexus-Actor": "oncall"},
    )
    assert response.status_code == 201
    assert calls == [("agent:biology", "bad library", "api:admin-token:oncall")]


def test_submissions_are_refused_while_halted(client, monkeypatch):
    IN_MEMORY.engage("global", "incident", "pytest")
    monkeypatch.setattr("nexus_agent.webapp.api._governance", lambda: IN_MEMORY)
    response = client.post(
        "/api/runs",
        data={"sample_id": "s1"},
        files={"image": ("i.png", b"x"), "expression": ("e.h5ad", b"x")},
    )
    assert response.status_code == 503
    assert "incident" in response.json()["detail"]


@pytest.mark.parametrize("uri", ["s3://other-bucket/r/heatmap.npy", "s3://nexus-agent/webapp/r/image.npy", "/etc/passwd"])
def test_heatmap_proxy_only_serves_heatmaps_from_this_deployment(client, uri):
    assert client.get("/api/artifacts/heatmap", params={"uri": uri}).status_code == 400
