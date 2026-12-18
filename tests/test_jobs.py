"""The run queue and workers (`nexus_agent/jobs/`). Worker control flow is
tested with fakes; claiming and stale-run recovery against Postgres are
integration tests that only touch their own rows."""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from nexus_agent.jobs import queue
from nexus_agent.jobs.queue import Job
from nexus_agent.jobs.worker import Worker
from nexus_agent.shared.config import settings


def _job() -> Job:
    return Job(uuid.uuid4(), uuid.uuid4(), "s", "s3://b/i.npy", "s3://b/e.h5ad", {"tissue": "brain", "evil": 1})


def test_worker_respects_its_concurrency_limit(monkeypatch):
    release = threading.Event()
    started = []
    monkeypatch.setattr("nexus_agent.jobs.worker.claim_next", lambda dsn, wid: _job())
    monkeypatch.setattr("nexus_agent.jobs.worker.execute_run", lambda dsn, job: (started.append(job), release.wait(5)))
    worker = Worker("dsn", concurrency=2, poll_seconds=0.01)
    monkeypatch.setattr(worker, "_halted", lambda: False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert worker.run_once(pool) and worker.run_once(pool)
        assert not worker.run_once(pool)  # both slots busy
        release.set()
    time.sleep(0.05)
    assert len(started) == 2
    assert worker.run_once(ThreadPoolExecutor(max_workers=1))  # slots freed


def test_worker_claims_nothing_while_the_kill_switch_is_engaged(monkeypatch):
    claimed = []
    monkeypatch.setattr("nexus_agent.jobs.worker.claim_next", lambda dsn, wid: claimed.append(1))
    worker = Worker("dsn", concurrency=1, poll_seconds=0.01)
    monkeypatch.setattr(worker, "_halted", lambda: True)
    assert not worker.run_once(ThreadPoolExecutor(max_workers=1))
    assert claimed == []
    assert worker._slots.acquire(blocking=False)  # the slot was given back


def test_execute_run_passes_only_known_params(monkeypatch):
    calls = []
    monkeypatch.setattr("nexus_agent.webapp.pipeline_runner.run_pipeline_job", lambda dsn, **kw: calls.append(kw))
    monkeypatch.setattr(queue, "Heartbeat", lambda dsn, run_id: _NullContext())
    queue.execute_run("dsn", _job())
    assert calls[0]["tissue"] == "brain" and "evil" not in calls[0]


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# -- Postgres --------------------------------------------------------------------------


@pytest.fixture
def own_runs():
    ids: list[uuid.UUID] = []
    yield ids
    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        conn.execute("DELETE FROM pipeline_runs WHERE run_id = ANY(%s)", (ids,))


def _insert(ids, *, status="pending", params=True, heartbeat_age_s=None, attempts=0) -> uuid.UUID:
    from nexus_agent.shared.migrations import ensure_schema

    ensure_schema(settings.postgres_dsn)
    run_id = uuid.uuid4()
    ids.append(run_id)
    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO pipeline_runs (run_id, task_id, sample_id, image_uri, expression_uri, status,
                                       params, attempts, heartbeat_at, created_at)
            VALUES (%s, %s, 'pytest', 's3://b/i', 's3://b/e', %s, %s, %s,
                    CASE WHEN %s::float IS NULL THEN NULL ELSE now() - make_interval(secs => %s::float) END,
                    now() - interval '100 years')
            """,
            (run_id, uuid.uuid4(), status, json.dumps({"tissue": "x"}) if params else None, attempts,
             heartbeat_age_s, heartbeat_age_s),
        )
    return run_id


def _status(run_id):
    with psycopg.connect(settings.postgres_dsn) as conn:
        return conn.execute("SELECT status, attempts FROM pipeline_runs WHERE run_id = %s", (run_id,)).fetchone()


@pytest.mark.integration
def test_each_pending_run_is_claimed_once(own_runs):
    # created 100 years ago, so these are the oldest pending rows in the table
    a, b = _insert(own_runs), _insert(own_runs)
    results: list = []

    def claim():
        results.append(queue.claim_next(settings.postgres_dsn, f"w-{threading.get_ident()}"))

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert {j.run_id for j in results} == {a, b}
    assert _status(a) == ("running", 1) and _status(b) == ("running", 1)


@pytest.mark.integration
def test_stale_runs_are_requeued_then_failed(own_runs):
    fresh = _insert(own_runs, status="running", heartbeat_age_s=1, attempts=1)
    retry = _insert(own_runs, status="running", heartbeat_age_s=3600, attempts=1)
    exhausted = _insert(own_runs, status="running", heartbeat_age_s=3600, attempts=2)
    legacy = _insert(own_runs, status="running", heartbeat_age_s=3600, params=False)

    queue.recover_stale(settings.postgres_dsn, timeout_seconds=300, max_attempts=2)

    assert _status(fresh)[0] == "running"
    assert _status(retry)[0] == "pending"
    assert _status(exhausted)[0] == "failed"
    assert _status(legacy)[0] == "failed"
