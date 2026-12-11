"""The Postgres kill switch: shared across processes, audited, and read by
`compile_with_postgres` graphs. Uses a run-scoped engagement only (never
`global`, which would halt anything else using the dev database) and
deletes its own rows afterwards."""

from __future__ import annotations

import uuid

import psycopg
import pytest

from nexus_agent.governance import PostgresGovernance, RunHalted
from nexus_agent.graph.build import compile_with_postgres
from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName, AnalyticalGoal

pytestmark = pytest.mark.integration


@pytest.fixture
def run_id():
    rid = uuid.uuid4()
    yield rid
    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        conn.execute("DELETE FROM kill_switch WHERE scope = %s", (f"run:{rid}",))
        conn.execute("DELETE FROM governance_audit WHERE run_id = %s OR scope = %s", (rid, f"run:{rid}"))


def test_engage_check_release_round_trip(run_id):
    store = PostgresGovernance(settings.postgres_dsn)
    assert store.check(run_id, AgentName.ANALYST) is None

    store.engage(f"run:{run_id}", "integration test", "pytest")
    engagement = store.check(run_id, AgentName.ANALYST)
    assert engagement is not None and engagement.reason == "integration test"
    assert store.check(uuid.uuid4(), AgentName.ANALYST) is None  # other runs unaffected

    assert store.release(f"run:{run_id}", "pytest") is True
    assert store.check(run_id, AgentName.ANALYST) is None

    with psycopg.connect(settings.postgres_dsn) as conn:
        events = [r[0] for r in conn.execute(
            "SELECT event FROM governance_audit WHERE scope = %s ORDER BY id", (f"run:{run_id}",)
        )]
    assert events == ["engaged", "released"]


def test_postgres_compiled_graph_halts_an_engaged_run(run_id):
    PostgresGovernance(settings.postgres_dsn).engage(f"run:{run_id}", "cancel", "pytest")
    state = {
        "run_id": run_id,
        "task_id": uuid.uuid4(),
        "trace_id": uuid.uuid4(),
        "goal": AnalyticalGoal(sample_id="s1", modalities=["expression"]),
        "history": [],
        "verdict": None,
        "force_verdict": None,
        "stub_confidence_override": None,
    }
    with compile_with_postgres(settings.postgres_dsn) as graph, pytest.raises(RunHalted):
        graph.invoke(state, config={"configurable": {"thread_id": str(run_id)}})
