"""A durable run queue on `pipeline_runs`, so execution scales out of the
webapp process.

The webapp records each submission as a `pending` row with its parameters
(`params`); workers (`python -m nexus_agent.jobs.worker`, any number, on any
machine that reaches Postgres and the object store) claim rows with
`FOR UPDATE SKIP LOCKED` -- each run is taken by exactly one worker, with no
extra broker to operate. While a run executes, a heartbeat thread stamps
`heartbeat_at`; a run whose heartbeat goes stale (its process was killed or
restarted) is requeued up to `max_run_attempts`, then failed with a reason,
so no row is left `running` forever.

`execute_run` is shared with the webapp's in-process executor, which bounds
concurrency with a semaphore instead.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 15


@dataclass(frozen=True)
class Job:
    run_id: uuid.UUID
    task_id: uuid.UUID
    sample_id: str
    image_uri: str | None
    expression_uri: str
    params: dict


def _connect(dsn: str):
    import psycopg

    from nexus_agent.shared.migrations import ensure_schema

    ensure_schema(dsn)
    return psycopg.connect(dsn, autocommit=True)


def claim_next(dsn: str, worker_id: str) -> Job | None:
    """Take the oldest pending run, or None. Rows without `params` (written
    before the queue existed) are never claimed."""
    with _connect(dsn) as conn:
        row = conn.execute(
            """
            UPDATE pipeline_runs
            SET status = 'running', worker_id = %s, attempts = attempts + 1,
                started_at = now(), heartbeat_at = now()
            WHERE run_id = (
                SELECT run_id FROM pipeline_runs
                WHERE status = 'pending' AND params IS NOT NULL
                ORDER BY created_at
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING run_id, task_id, sample_id, image_uri, expression_uri, params
            """,
            (worker_id,),
        ).fetchone()
    return Job(*row[:5], row[5] or {}) if row else None


def fetch_job(dsn: str, run_id: uuid.UUID) -> Job | None:
    with _connect(dsn) as conn:
        row = conn.execute(
            "SELECT run_id, task_id, sample_id, image_uri, expression_uri, params FROM pipeline_runs WHERE run_id = %s",
            (run_id,),
        ).fetchone()
    return Job(*row[:5], row[5] or {}) if row else None


def beat(dsn: str, run_id: uuid.UUID) -> None:
    with _connect(dsn) as conn:
        conn.execute("UPDATE pipeline_runs SET heartbeat_at = now() WHERE run_id = %s", (run_id,))


class Heartbeat:
    """Context manager: stamp `heartbeat_at` every `interval` seconds while a
    run executes. A failed beat is logged, not raised -- the run continues;
    at worst it is presumed dead and requeued."""

    def __init__(self, dsn: str, run_id: uuid.UUID, interval: float = HEARTBEAT_SECONDS):
        self.dsn, self.run_id, self.interval = dsn, run_id, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"heartbeat-{run_id}", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                beat(self.dsn, self.run_id)
            except Exception:
                logger.warning("heartbeat failed for run %s", self.run_id, exc_info=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)
        return False


def recover_stale(dsn: str, *, timeout_seconds: int, max_attempts: int) -> dict[str, int]:
    """Requeue or fail `running` runs whose heartbeat is older than
    `timeout_seconds` (or that never beat and started that long ago)."""
    stale = "status = 'running' AND coalesce(heartbeat_at, started_at, created_at) < now() - make_interval(secs => %s)"
    with _connect(dsn) as conn:
        requeued = conn.execute(
            f"""
            UPDATE pipeline_runs SET status = 'pending', worker_id = NULL
            WHERE {stale} AND params IS NOT NULL AND attempts < %s
            """,
            (timeout_seconds, max_attempts),
        ).rowcount
        failed = conn.execute(
            f"""
            UPDATE pipeline_runs
            SET status = 'failed', completed_at = now(),
                error = 'interrupted: the process running it stopped responding (attempts exhausted)'
            WHERE {stale}
            """,
            (timeout_seconds,),
        ).rowcount
    if requeued or failed:
        logger.warning("stale runs: %d requeued, %d failed", requeued, failed)
    return {"requeued": requeued, "failed": failed}


def execute_run(dsn: str, job: Job) -> None:
    """Run one job end to end, heartbeating meanwhile. Never raises:
    `run_pipeline_job` records every outcome in the row."""
    from nexus_agent.webapp.pipeline_runner import run_pipeline_job

    params = {k: v for k, v in job.params.items() if k in _PARAM_KEYS}
    with Heartbeat(dsn, job.run_id):
        run_pipeline_job(
            dsn,
            run_id=job.run_id,
            task_id=job.task_id,
            sample_id=job.sample_id,
            image_uri=job.image_uri,
            expression_uri=job.expression_uri,
            **params,
        )


_PARAM_KEYS = {
    "run_spatial_analysis", "run_enrichment_analysis", "question", "tissue",
    "reference_uri", "reference_label_key", "resolution",
}

# The webapp's in-process executor: at most `max_concurrent_runs` at once.
_inprocess_slots: threading.BoundedSemaphore | None = None
_slots_lock = threading.Lock()


def _slots() -> threading.BoundedSemaphore:
    global _inprocess_slots
    with _slots_lock:
        if _inprocess_slots is None:
            from nexus_agent.shared.config import settings

            _inprocess_slots = threading.BoundedSemaphore(max(1, settings.max_concurrent_runs))
        return _inprocess_slots


def execute_inprocess(dsn: str, run_id: uuid.UUID) -> None:
    """BackgroundTasks entry point. Waits for a free slot (the run stays
    `pending` meanwhile), then executes."""
    with _slots():
        job = fetch_job(dsn, run_id)
        if job is None:
            logger.error("run %s vanished before it could execute", run_id)
            return
        execute_run(dsn, job)
