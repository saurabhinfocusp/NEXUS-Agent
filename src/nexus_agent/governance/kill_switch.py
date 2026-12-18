"""The kill switch (Constitution Art. X §4): stop agents from acting, now.

An engagement has a *scope*:

- ``global`` -- every run halts at its next agent step, and the webapp
  refuses new submissions;
- ``agent:<name>`` -- any run halts when it reaches that agent (e.g. take
  Biology out of service without stopping QC-only work... which still halts
  if Biology is in its plan, rather than silently skipping it);
- ``run:<uuid>`` -- that one run halts (cancellation).

Where engagements live decides who can pull the switch:

- the ``NEXUS_KILL_SWITCH`` environment variable (`settings.nexus_kill_switch`)
  is a process-level global halt that needs no database;
- the process-wide in-memory store (`IN_MEMORY`) is what a graph compiled
  with `compile_with_memory` reads -- tests and in-process callers;
- the ``kill_switch`` Postgres table (`PostgresGovernance`) is what a graph
  compiled with `compile_with_postgres` and the webapp read, so an operator
  can halt runs in another process (`python -m nexus_agent.governance`, or
  the webapp's admin endpoints).

The Postgres store fails *closed*: if it cannot read the table it reports a
global engagement, so an unreadable switch halts the run instead of letting
it continue unsupervised. Every store checks the environment variable and
the in-memory store as well as its own.

Granularity: the switch is checked before and after every agent node
(`governance/guard.py`) and wherever an agent calls `raise_if_halted()`
inside long work. A node already running is not pre-empted mid-computation,
but its output is discarded if the switch was engaged while it ran.
"""

from __future__ import annotations

import collections
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from nexus_agent.shared.schemas import AgentName

logger = logging.getLogger(__name__)

GLOBAL_SCOPE = "global"
_MAX_TEXT = 500


class RunHalted(RuntimeError):
    """Raised when the kill switch stops a run. Carries the engagement so the
    caller (e.g. `webapp/pipeline_runner.py`) can record why."""

    def __init__(self, engagement: "Engagement", *, agent: AgentName | None = None, stage: str = ""):
        self.engagement = engagement
        self.agent = agent
        where = f" at {agent.value} ({stage})" if agent is not None else ""
        super().__init__(f"halted by kill switch [{engagement.scope}]{where}: {engagement.reason}")


@dataclass(frozen=True)
class Engagement:
    scope: str
    reason: str
    engaged_by: str
    engaged_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def as_dict(self) -> dict:
        return {
            "scope": self.scope,
            "reason": self.reason,
            "engaged_by": self.engaged_by,
            "engaged_at": self.engaged_at.isoformat(),
        }


def parse_scope(scope: str) -> str:
    """Normalize and validate a scope string; raises ValueError if it names
    no real agent or run, so a typo can't engage a switch that matches
    nothing and gives a false sense of having stopped something."""
    scope = (scope or "").strip()
    if scope == GLOBAL_SCOPE:
        return scope
    kind, _, value = scope.partition(":")
    if kind == "agent":
        try:
            return f"agent:{AgentName(value).value}"
        except ValueError:
            raise ValueError(f"unknown agent in scope {scope!r}; one of {[a.value for a in AgentName]}") from None
    if kind == "run":
        try:
            return f"run:{uuid.UUID(value)}"
        except ValueError:
            raise ValueError(f"scope {scope!r} does not name a run UUID") from None
    raise ValueError(f"invalid kill-switch scope {scope!r}: use 'global', 'agent:<name>' or 'run:<uuid>'")


def scopes_for(run_id: uuid.UUID | str | None, agent: AgentName | None) -> list[str]:
    """The scopes that stop `agent` acting in `run_id`, most general first."""
    scopes = [GLOBAL_SCOPE]
    if agent is not None:
        scopes.append(f"agent:{agent.value}")
    if run_id is not None:
        scopes.append(f"run:{uuid.UUID(str(run_id))}")
    return scopes


def _clip(text: str) -> str:
    text = " ".join(str(text).split())  # no control characters / newlines in stored text
    return text[:_MAX_TEXT]


def environment_engagement() -> Engagement | None:
    from nexus_agent.shared.config import settings

    if settings.nexus_kill_switch:
        return Engagement(GLOBAL_SCOPE, "NEXUS_KILL_SWITCH is set in the environment", "environment")
    return None


class InMemoryGovernance:
    """Process-local kill-switch store and audit trail. No I/O, so the fast
    test suite and the synthetic-stub path never need Postgres."""

    def __init__(self, audit_capacity: int = 1000):
        self._lock = threading.Lock()
        self._engaged: dict[str, Engagement] = {}
        self.audit_log: collections.deque[dict] = collections.deque(maxlen=audit_capacity)

    # -- kill switch -------------------------------------------------------
    def engage(self, scope: str, reason: str, actor: str) -> Engagement:
        scope = parse_scope(scope)
        engagement = Engagement(scope, _clip(reason) or "no reason given", _clip(actor) or "unknown")
        with self._lock:
            self._engaged[scope] = engagement
        self.audit("engaged", scope=scope, actor=engagement.engaged_by, detail=engagement.reason)
        return engagement

    def release(self, scope: str, actor: str) -> bool:
        scope = parse_scope(scope)
        with self._lock:
            removed = self._engaged.pop(scope, None) is not None
        if removed:
            self.audit("released", scope=scope, actor=_clip(actor), detail="released")
        return removed

    def list_engaged(self) -> list[Engagement]:
        env = environment_engagement()
        with self._lock:
            local = list(self._engaged.values())
        return ([env] if env else []) + local

    def check(self, run_id=None, agent: AgentName | None = None) -> Engagement | None:
        env = environment_engagement()
        if env is not None:
            return env
        with self._lock:
            for scope in scopes_for(run_id, agent):
                if scope in self._engaged:
                    return self._engaged[scope]
        return None

    def clear(self) -> None:
        """Release everything without auditing -- for test teardown only."""
        with self._lock:
            self._engaged.clear()
        self.audit_log.clear()

    # -- audit -------------------------------------------------------------
    def audit(self, event: str, *, scope=None, run_id=None, agent=None, actor=None, detail: str = "") -> None:
        record = {
            "event": event,
            "scope": scope,
            "run_id": str(run_id) if run_id is not None else None,
            "agent": agent.value if isinstance(agent, AgentName) else agent,
            "actor": actor,
            "detail": _clip(detail),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.audit_log.append(record)
        log = logger.warning if event in ("halted", "violation", "engaged") else logger.info
        log("governance %s: %s", event, record)


# The process-wide store: what `compile_with_memory` graphs read, and what
# every other store also consults.
IN_MEMORY = InMemoryGovernance()


class PostgresGovernance:
    """Kill switch and audit trail in Postgres, shared by every process
    pointed at the same database. Engaging and releasing write their audit
    row in the same transaction -- an unaudited engagement is not possible.
    Audit rows for halts/violations are best-effort (logged on failure):
    the halt itself has already happened by the time they're written."""

    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self, **kwargs):
        from nexus_agent.shared import db
        from nexus_agent.shared.migrations import ensure_schema

        ensure_schema(self.dsn)

        return db.connect(self.dsn, **kwargs)

    def engage(self, scope: str, reason: str, actor: str) -> Engagement:
        scope = parse_scope(scope)
        reason, actor = _clip(reason) or "no reason given", _clip(actor) or "unknown"
        with self._connect() as conn:  # one transaction: switch + its audit row
            row = conn.execute(
                """
                INSERT INTO kill_switch (scope, reason, engaged_by) VALUES (%s, %s, %s)
                ON CONFLICT (scope) DO UPDATE
                    SET reason = EXCLUDED.reason, engaged_by = EXCLUDED.engaged_by, engaged_at = now()
                RETURNING engaged_at
                """,
                (scope, reason, actor),
            ).fetchone()
            conn.execute(
                "INSERT INTO governance_audit (event, scope, actor, detail) VALUES ('engaged', %s, %s, %s)",
                (scope, actor, reason),
            )
        logger.warning("kill switch engaged [%s] by %s: %s", scope, actor, reason)
        return Engagement(scope, reason, actor, row[0])

    def release(self, scope: str, actor: str) -> bool:
        scope = parse_scope(scope)
        actor = _clip(actor) or "unknown"
        with self._connect() as conn:
            removed = conn.execute("DELETE FROM kill_switch WHERE scope = %s", (scope,)).rowcount > 0
            if removed:
                conn.execute(
                    "INSERT INTO governance_audit (event, scope, actor, detail) VALUES ('released', %s, %s, 'released')",
                    (scope, actor),
                )
        if removed:
            logger.warning("kill switch released [%s] by %s", scope, actor)
        return removed

    def list_engaged(self) -> list[Engagement]:
        with self._connect(autocommit=True) as conn:
            rows = conn.execute("SELECT scope, reason, engaged_by, engaged_at FROM kill_switch ORDER BY scope").fetchall()
        return IN_MEMORY.list_engaged() + [Engagement(*row) for row in rows]

    def check(self, run_id=None, agent: AgentName | None = None) -> Engagement | None:
        local = IN_MEMORY.check(run_id, agent)
        if local is not None:
            return local
        scopes = scopes_for(run_id, agent)
        try:
            with self._connect(autocommit=True) as conn:
                rows = conn.execute(
                    "SELECT scope, reason, engaged_by, engaged_at FROM kill_switch WHERE scope = ANY(%s)",
                    (scopes,),
                ).fetchall()
        except Exception as exc:
            logger.warning("could not read the kill switch; failing closed", exc_info=True)
            return Engagement(
                GLOBAL_SCOPE, f"kill-switch state unreadable, failing closed ({type(exc).__name__})", "system"
            )
        by_scope = {row[0]: Engagement(*row) for row in rows}
        return next((by_scope[s] for s in scopes if s in by_scope), None)

    def audit(self, event: str, *, scope=None, run_id=None, agent=None, actor=None, detail: str = "") -> None:
        IN_MEMORY.audit(event, scope=scope, run_id=run_id, agent=agent, actor=actor, detail=detail)
        try:
            with self._connect(autocommit=True) as conn:
                conn.execute(
                    """
                    INSERT INTO governance_audit (event, scope, run_id, agent, actor, detail)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event,
                        scope,
                        run_id,
                        agent.value if isinstance(agent, AgentName) else agent,
                        actor,
                        _clip(detail),
                    ),
                )
        except Exception:
            logger.warning("could not write governance_audit (%s, run %s)", event, run_id, exc_info=True)
