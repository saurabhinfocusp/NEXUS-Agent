"""Least-privilege data access per agent (`governance/data_access.py`):
object-store scopes in every governed step, and per-agent Postgres roles."""

from __future__ import annotations

import uuid

import psycopg
import pytest

from nexus_agent.governance import IN_MEMORY, GovernanceViolation, governed
from nexus_agent.governance.data_access import db_role_name, provisioning_sql, storage_allowed
from nexus_agent.governance.registry import REGISTRY
from nexus_agent.shared import db
from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName

A = AgentName
RUN = uuid.UUID("11111111-1111-1111-1111-111111111111")
INPUTS = {"image": "s3://bkt/webapp/r/image.npy", "expression": "s3://bkt/uploads/abc/blob"}


@pytest.fixture(autouse=True)
def _clean():
    IN_MEMORY.clear()
    yield
    IN_MEMORY.clear()


@pytest.mark.parametrize(
    ("agent", "uri", "mode", "allowed"),
    [
        (A.VISION, INPUTS["image"], "read", True),
        # Spot-level Vision reads the expression file's spot positions (vision/spots.py).
        (A.VISION, INPUTS["expression"], "read", True),
        (A.VISION, "s3://bkt/checkpoints/c/checkpoint.pt", "read", False),
        (A.BIOLOGY, INPUTS["image"], "read", False),
        (A.ANALYST, "s3://bkt/catalog/marker_set/x/abc.json", "read", True),
        (A.ANALYST, "s3://bkt/checkpoints/c/checkpoint.pt", "read", True),
        (A.SPATIAL, f"bkt/spatial/{RUN}/t/domains.png", "write", True),
        (A.SPATIAL, f"bkt/spatial/{uuid.uuid4()}/t/domains.png", "write", False),  # another run
        (A.SPATIAL, f"bkt/xai/{RUN}/c/heatmap.npy", "write", False),
        (A.CRITIC, f"bkt/xai/{RUN}/c/heatmap.npy", "write", True),
        (A.CRITIC, "bkt/catalog/x.json", "write", False),  # no agent writes the catalog
        (A.REPORT, f"s3://bkt/spatial/{RUN}/t/domains.png", "read", True),
        (A.REPORT, INPUTS["expression"], "read", False),
        (A.QC, f"bkt/qc/{RUN}/t/qc_plot.png", "write", True),
        (A.SPATIAL, f"bkt/spatial/{RUN}/../x", "write", False),
    ],
)
def test_storage_scopes(agent, uri, mode, allowed):
    assert storage_allowed(REGISTRY[agent], RUN, INPUTS, uri, mode) is allowed


def _state(**overrides):
    state = {"run_id": RUN, "image_uri": INPUTS["image"], "expression_uri": INPUTS["expression"]}
    state.update(overrides)
    return state


def test_an_out_of_scope_read_stops_the_run_even_if_the_agent_swallows_it(monkeypatch):
    from nexus_agent.data import object_store

    monkeypatch.setattr(object_store, "_fs", lambda: pytest.fail("the store was touched"))

    def nosy_vision(state):
        try:
            object_store.get_bytes("s3://bkt/checkpoints/c/checkpoint.pt")
        except Exception:
            pass  # a typical best-effort handler
        return {}

    with pytest.raises(GovernanceViolation, match="vision may not read"):
        governed(A.VISION, nosy_vision)(_state())
    assert IN_MEMORY.audit_log[-1]["event"] == "violation"


def test_writes_are_checked_before_the_bucket_is_touched(monkeypatch):
    from nexus_agent.data import object_store

    monkeypatch.setattr(object_store, "_fs", lambda: pytest.fail("the store was touched"))
    with pytest.raises(GovernanceViolation):
        governed(A.BIOLOGY, lambda s: object_store.put_bytes(f"spatial/{RUN}/x.png", b"x"))(_state())


def test_scopes_are_not_applied_outside_agent_steps(monkeypatch):
    from nexus_agent.data import object_store

    touched = []
    monkeypatch.setattr(object_store, "_fs", lambda: touched.append(1) or pytest.skip("reached the store"))
    object_store.get_bytes("s3://bkt/anything")  # e.g. the webapp, a worker, a script


def test_enforcement_can_be_switched_off(monkeypatch):
    from nexus_agent.data import object_store

    monkeypatch.setattr(settings, "enforce_agent_storage_scopes", False)
    reached = []

    class _FS:
        def open(self, path, mode):
            reached.append(path)
            raise OSError("stop here")

    monkeypatch.setattr(object_store, "_fs", lambda: _FS())

    def node(state):
        with pytest.raises(OSError):
            object_store.get_bytes(INPUTS["expression"])
        return {}

    governed(A.VISION, node)(_state())
    assert reached == ["bkt/uploads/abc/blob"]


def test_agent_connections_use_the_agent_role_only_when_enabled(monkeypatch):
    seen = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **kw: seen.append(kw.get("options")))

    db.connect("dsn")  # outside a step
    governed(A.CRITIC, lambda s: db.connect("dsn") or {})(_state())
    monkeypatch.setattr(settings, "agent_db_roles", True)
    db.connect("dsn")
    governed(A.CRITIC, lambda s: db.connect("dsn") or {})(_state())

    assert seen == [None, None, None, "-c role=nexus_agent_critic"]


def test_every_agent_can_be_halted_and_audited():
    for identity in REGISTRY.values():
        assert ("kill_switch", "SELECT") in identity.db_grants
        assert ("governance_audit", "INSERT") in identity.db_grants


@pytest.mark.integration
def test_provisioned_roles_hold_exactly_their_grants():
    from nexus_agent.governance.__main__ import _provision

    assert _provision(settings.postgres_user, dry_run=False) == 0
    critic = db_role_name(A.CRITIC)
    vision = db_role_name(A.VISION)
    with psycopg.connect(settings.postgres_dsn) as conn:
        def can(role, table, privilege):
            return conn.execute("SELECT has_table_privilege(%s, %s, %s)", (role, table, privilege)).fetchone()[0]

        assert can(critic, "xai_evidence", "INSERT") and can(critic, "literature_chunks", "SELECT")
        assert not can(critic, "correction_log", "SELECT")
        assert not can(critic, "principals", "SELECT")
        assert can(vision, "kill_switch", "SELECT") and not can(vision, "xai_evidence", "SELECT")

    # A connection opened as Vision is refused by the database itself.
    with psycopg.connect(settings.postgres_dsn, options=f"-c role={vision}") as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT count(*) FROM principals")
