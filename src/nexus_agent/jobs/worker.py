"""Run worker: executes queued pipeline runs (`RUN_EXECUTOR=queue`).

    python -m nexus_agent.jobs.worker --concurrency 2

Start as many as the hardware allows, on as many machines as reach Postgres
and the object store; they share the queue without double-claiming. Each
worker also recovers stale runs, pauses claiming while the global kill
switch is engaged, and on SIGTERM/SIGINT stops claiming and finishes what it
has before exiting.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from nexus_agent.jobs.queue import claim_next, execute_run, recover_stale

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, dsn: str, *, concurrency: int, poll_seconds: float, recover_every: float = 60.0):
        self.dsn = dsn
        self.concurrency = max(1, concurrency)
        self.poll_seconds = poll_seconds
        self.recover_every = recover_every
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self.stopping = threading.Event()
        self._slots = threading.BoundedSemaphore(self.concurrency)

    def _halted(self) -> bool:
        from nexus_agent.governance.kill_switch import PostgresGovernance

        return PostgresGovernance(self.dsn).check() is not None

    def _run(self, job) -> None:
        try:
            execute_run(self.dsn, job)
        finally:
            self._slots.release()

    def run_once(self, pool: ThreadPoolExecutor) -> bool:
        """Claim and start one job if a slot is free; True if one started."""
        if not self._slots.acquire(blocking=False):
            return False
        try:
            if self._halted():
                self._slots.release()
                return False
            job = claim_next(self.dsn, self.worker_id)
        except Exception:
            self._slots.release()
            raise
        if job is None:
            self._slots.release()
            return False
        logger.info("worker %s took run %s", self.worker_id, job.run_id)
        pool.submit(self._run, job)
        return True

    def serve(self) -> None:
        from nexus_agent.shared.config import settings

        last_recovery = 0.0
        with ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="run") as pool:
            while not self.stopping.is_set():
                try:
                    if time.monotonic() - last_recovery > self.recover_every:
                        recover_stale(
                            self.dsn,
                            timeout_seconds=settings.run_heartbeat_timeout_seconds,
                            max_attempts=settings.max_run_attempts,
                        )
                        last_recovery = time.monotonic()
                    if self.run_once(pool):
                        continue  # try for another job straight away
                except Exception:
                    logger.warning("worker loop error; retrying", exc_info=True)
                self.stopping.wait(self.poll_seconds)
            logger.info("worker %s stopping; waiting for running jobs", self.worker_id)


def main(argv: list[str] | None = None) -> int:
    from nexus_agent.shared.config import settings

    parser = argparse.ArgumentParser(prog="python -m nexus_agent.jobs.worker")
    parser.add_argument("--concurrency", type=int, default=settings.max_concurrent_runs)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    worker = Worker(settings.postgres_dsn, concurrency=args.concurrency, poll_seconds=args.poll_seconds)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: worker.stopping.set())
    logger.info("worker %s serving with concurrency %d", worker.worker_id, worker.concurrency)
    worker.serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
