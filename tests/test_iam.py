"""IAM: people (principals, roles, bearer tokens) and agents (the register,
signed bus messages). Fast tests use a fake principal store; the Postgres
store round trip is an integration test."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from nexus_agent.bus.client import MessageBus, sign
from nexus_agent.governance.policy import POLICIES
from nexus_agent.governance.registry import REGISTRY
from nexus_agent.iam.principals import ANONYMOUS_DEV, Principal, PrincipalStore, hash_token
from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName, MessageEnvelope

TOKENS = {
    "sub-token": Principal("sam", frozenset({"submitter"})),
    "rev-token": Principal("rita", frozenset({"reviewer"})),
    "adm-token": Principal("ada", frozenset({"admin"})),
}


@pytest.fixture
def token_mode(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "token")
    monkeypatch.setattr(PrincipalStore, "authenticate", lambda self, token: TOKENS.get(token))


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


# -- principals and roles ----------------------------------------------------------


def test_roles_are_hierarchical():
    assert TOKENS["adm-token"].has("reviewer") and TOKENS["adm-token"].has("submitter")
    assert TOKENS["rev-token"].has("submitter") and not TOKENS["rev-token"].has("admin")
    assert not TOKENS["sub-token"].has("reviewer")


def test_tokens_are_stored_hashed():
    assert hash_token("x") != "x" and len(hash_token("x")) == 64


@pytest.mark.parametrize("roles", [[], ["root"], ["reviewer", "god"]])
def test_unknown_roles_are_refused(roles):
    with pytest.raises(ValueError):
        PrincipalStore("postgresql://unused").create("bob", roles)


# -- webapp and review API ----------------------------------------------------------------


@pytest.fixture
def client():
    from nexus_agent.webapp.api import app

    return TestClient(app)


def test_auth_off_acts_as_the_dev_principal(client):
    assert client.get("/api/iam/me").json()["name"] == ANONYMOUS_DEV.name


def test_token_mode_requires_a_valid_token(client, token_mode):
    assert client.get("/api/iam/me").status_code == 401
    assert client.get("/api/iam/me", headers=_bearer("nope")).status_code == 401
    me = client.get("/api/iam/me", headers=_bearer("rev-token")).json()
    assert me == {"name": "rita", "roles": ["reviewer"], "auth_mode": "token"}


@pytest.mark.parametrize(
    ("method", "path", "allowed"),
    [
        ("get", "/review/escalations", "rev-token"),
        ("post", "/review/escalations/1/resolve", "rev-token"),
        ("get", "/review/corrections", "rev-token"),
        ("get", "/api/governance/kill-switch", "adm-token"),
    ],
)
def test_role_gates(client, token_mode, monkeypatch, method, path, allowed):
    monkeypatch.setattr("nexus_agent.review.api.list_pending_escalations", lambda dsn: [])
    monkeypatch.setattr("nexus_agent.review.api.resolve_escalation", lambda dsn, i: None)
    monkeypatch.setattr("nexus_agent.review.api.fetch_corrections", lambda dsn, **kw: [])
    monkeypatch.setattr("nexus_agent.webapp.api._governance", lambda: type("G", (), {"list_engaged": lambda s: []})())

    assert getattr(client, method)(path, headers=_bearer("sub-token")).status_code == 403
    assert getattr(client, method)(path, headers=_bearer(allowed)).status_code == 200


def test_correction_is_attributed_to_the_logged_in_reviewer(client, token_mode, monkeypatch):
    seen = []
    monkeypatch.setattr("nexus_agent.review.api.submit_correction", lambda dsn, req: seen.append(req) or 7)
    body = {
        "run_id": str(uuid.uuid4()), "task_id": str(uuid.uuid4()), "claim_id": "c1", "field": "cell_type",
        "reviewer": "someone else", "original_value": "T cell", "corrected_value": "B cell",
    }
    assert client.post("/review/corrections", json=body, headers=_bearer("rev-token")).status_code == 201
    assert seen[0].reviewer == "rita"


def test_submitting_a_run_needs_the_submitter_role(client, token_mode):
    files = {"image": ("i.png", b"x"), "expression": ("e.h5ad", b"x")}
    assert client.post("/api/runs", data={"sample_id": "s"}, files=files).status_code == 401


def test_agent_register_is_listed(client):
    agents = {a["agent"]: a for a in client.get("/api/governance/agents").json()}
    assert set(agents) == {a.value for a in AgentName}
    assert agents["critic"]["may_write"] == ["force_verdict", "history", "verdict"]
    assert all(a["owner"] and a["role"] for a in agents.values())


# -- agents as identities ----------------------------------------------------------------


def test_policies_come_from_the_register():
    for agent, identity in REGISTRY.items():
        assert POLICIES[agent].may_send_to == identity.may_send_to
        assert POLICIES[agent].may_write == identity.may_write
        assert POLICIES[agent].may_claim == identity.may_claim


class _StubStreams:
    def __init__(self):
        self.entries, self.acked = [], []

    def xadd(self, stream, fields, **kwargs):
        self.entries.append((f"{len(self.entries)}-0", dict(fields)))
        return self.entries[-1][0]

    def xgroup_create(self, *a, **k):
        pass

    def xreadgroup(self, group, consumer, streams, count, block):
        (stream,) = streams
        return [(stream, self.entries)]

    def xack(self, stream, group, message_id):
        self.acked.append(message_id)


def _envelope(agent=AgentName.CRITIC) -> MessageEnvelope:
    return MessageEnvelope(
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), from_agent=agent, to_agent=AgentName.REPORT,
        payload={}, confidence=0.9, trace_id=uuid.uuid4(),
    )


def test_signed_bus_messages_verify():
    stub = _StubStreams()
    bus = MessageBus(client=stub, signing_secret="s3cret")
    bus.publish("s", _envelope())
    assert len(bus.consume("s", "g", "c")) == 1


def test_forged_and_unsigned_bus_messages_are_dropped():
    stub = _StubStreams()
    bus = MessageBus(client=stub, signing_secret="s3cret")
    body = _envelope(AgentName.CRITIC).model_dump_json()
    stub.xadd("s", {"envelope": body})  # unsigned
    stub.xadd("s", {"envelope": body, "sig": sign("s3cret", AgentName.VISION, body)})  # Vision's key, Critic's name
    stub.xadd("s", {"envelope": body, "sig": sign("wrong", AgentName.CRITIC, body)})  # wrong secret

    assert bus.consume("s", "g", "c") == []
    assert len(stub.acked) == 3


# -- Postgres principal store ------------------------------------------------------------


@pytest.mark.integration
def test_principal_lifecycle_round_trip():
    store = PrincipalStore(settings.postgres_dsn)
    name = f"pytest-{uuid.uuid4().hex[:8]}"
    try:
        token = store.create(name, ["reviewer"])
        assert store.authenticate(token) == Principal(name, frozenset({"reviewer"}))
        assert store.authenticate("nxa_not-a-token") is None

        store.set_active(name, False)
        assert store.authenticate(token) is None
        store.set_active(name, True)

        new_token = store.rotate(name)
        assert store.authenticate(token) is None
        assert store.authenticate(new_token).name == name
    finally:
        with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
            conn.execute("DELETE FROM principals WHERE name = %s", (name,))


# -- single sign-on (OIDC) ----------------------------------------------------------------

from datetime import datetime, timedelta, timezone  # noqa: E402

import jwt  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402

ISSUER, AUDIENCE = "https://idp.example.test/realms/nexus", "nexus-agent"
_IDP_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _idp_token(key=_IDP_KEY, **overrides) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "iss": ISSUER, "aud": AUDIENCE, "iat": now, "exp": now + timedelta(minutes=5),
        "sub": "u-123", "preferred_username": "priya", "realm_access": {"roles": ["lab-reviewers", "offline_access"]},
    }
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm="RS256")


@pytest.fixture
def oidc_mode(monkeypatch):
    from nexus_agent.iam import oidc

    monkeypatch.setattr(settings, "auth_mode", "oidc")
    monkeypatch.setattr(settings, "oidc_issuer", ISSUER)
    monkeypatch.setattr(settings, "oidc_audience", AUDIENCE)
    monkeypatch.setattr(settings, "oidc_roles_claim", "realm_access.roles")
    monkeypatch.setattr(settings, "oidc_role_map", {"lab-reviewers": "reviewer", "lab-admins": "admin"})
    real_verify = oidc.verify
    monkeypatch.setattr(oidc, "verify", lambda token: real_verify(token, signing_key=_IDP_KEY.public_key()))
    monkeypatch.setattr(PrincipalStore, "authenticate", lambda self, token: TOKENS.get(token))


def test_oidc_token_signs_in_with_mapped_roles(client, oidc_mode):
    me = client.get("/api/iam/me", headers=_bearer(_idp_token())).json()
    assert me["name"] == "oidc:priya" and me["roles"] == ["reviewer"]


@pytest.mark.parametrize(
    "token",
    [
        _idp_token(key=_OTHER_KEY),  # not signed by the provider
        _idp_token(iss="https://evil.example.test"),
        _idp_token(aud="another-app"),
        _idp_token(exp=datetime.now(timezone.utc) - timedelta(minutes=5)),
        _idp_token(exp=None),  # exp is required
        "not-a-jwt",
    ],
)
def test_invalid_oidc_tokens_are_refused(client, oidc_mode, token):
    assert client.get("/api/iam/me", headers=_bearer(token)).status_code == 401


def test_oidc_user_without_a_mapped_role_is_signed_in_but_refused(client, oidc_mode):
    token = _idp_token(realm_access={"roles": ["offline_access"]})
    assert client.get("/api/iam/me", headers=_bearer(token)).status_code == 200
    assert client.get("/review/escalations", headers=_bearer(token)).status_code == 403


def test_issued_tokens_still_work_in_oidc_mode(client, oidc_mode, monkeypatch):
    monkeypatch.setitem(TOKENS, "nxa_service", Principal("ci-bot", frozenset({"submitter"})))
    assert client.get("/api/iam/me", headers=_bearer("nxa_service")).json()["name"] == "ci-bot"


@pytest.mark.parametrize("days", [0, -1, 366])
def test_token_lifetime_is_bounded(days):
    with pytest.raises(ValueError, match="lifetime"):
        PrincipalStore("postgresql://unused").create("bob", ["reviewer"], expires_days=days)


@pytest.mark.integration
def test_expired_tokens_are_refused():
    store = PrincipalStore(settings.postgres_dsn)
    name = f"pytest-{uuid.uuid4().hex[:8]}"
    try:
        token = store.create(name, ["submitter"], expires_days=1)
        assert store.authenticate(token) is not None
        with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
            conn.execute("UPDATE principals SET expires_at = now() - interval '1 minute' WHERE name = %s", (name,))
        assert store.authenticate(token) is None
    finally:
        with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
            conn.execute("DELETE FROM principals WHERE name = %s", (name,))
