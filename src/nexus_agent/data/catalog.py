"""The data catalog: one versioned, checksummed source for the reference data
agents ground their claims in.

Without it, Biology's gene-set libraries (Enrichr) and Spatial's
ligand-receptor pairs (OmniPath) are fetched live from the internet on each
process's first use: the same sample can give different results on different
days, and nothing records which version a run used. With the catalog:

- `snapshot()` stores a canonical-JSON copy in the object store
  (`catalog/<kind>/<name>/<sha256>.json`) and a row in `data_catalog`
  (kind, name, version, sha256, source, size, who);
- `pinned()` returns the latest snapshot's content, after checking its
  SHA-256 -- a tampered or corrupted object is refused, not used;
- every use inside a governed agent step is recorded in `run_data_usage`,
  so a report can list exactly which data versions its claims rest on.

`settings.data_catalog_mode` decides how strict this is ("off" keeps the
old live-fetch behaviour; "prefer" uses snapshots when present; "required"
uses nothing else). Populate it with `scripts/snapshot_reference_data.py`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

GENE_SET_LIBRARY = "gene_set_library"
LIGAND_RECEPTOR = "ligand_receptor"
MARKER_SET = "marker_set"
LITERATURE_CORPUS = "literature_corpus"
KINDS = (GENE_SET_LIBRARY, LIGAND_RECEPTOR, MARKER_SET, LITERATURE_CORPUS, "reference")


class CatalogMissing(LookupError):
    """`data_catalog_mode=required` and there is no snapshot to use."""


class CatalogIntegrityError(RuntimeError):
    """A snapshot's bytes don't match the checksum recorded for it."""


@dataclass(frozen=True)
class CatalogEntry:
    id: int
    kind: str
    name: str
    version: str
    sha256: str
    uri: str
    source: str
    n_records: int | None
    created_at: datetime

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["created_at"] = self.created_at.isoformat()
        return d


def canonical_bytes(content: Any) -> bytes:
    return json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def canonical_sha256(content: Any) -> str:
    return hashlib.sha256(canonical_bytes(content)).hexdigest()


def _connect(dsn: str):
    from nexus_agent.shared import db
    from nexus_agent.shared.migrations import ensure_schema

    ensure_schema(dsn)

    return db.connect(dsn, autocommit=True)


_COLUMNS = "id, kind, name, version, sha256, uri, source, n_records, created_at"


def snapshot(
    dsn: str, kind: str, name: str, content: Any, *, version: str, source: str, created_by: str = "unknown"
) -> CatalogEntry:
    """Store `content` as a new snapshot (or return the existing entry if
    identical content is already catalogued under this kind/name)."""
    if kind not in KINDS:
        raise ValueError(f"unknown catalog kind {kind!r}; one of {KINDS}")
    data = canonical_bytes(content)
    sha = hashlib.sha256(data).hexdigest()
    from nexus_agent.data.object_store import put_bytes

    uri = put_bytes(f"catalog/{kind}/{name}/{sha}.json", data)
    n_records = len(content) if hasattr(content, "__len__") else None
    with _connect(dsn) as conn:
        row = conn.execute(
            f"""
            INSERT INTO data_catalog (kind, name, version, sha256, uri, source, n_records, created_by)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (kind, name, sha256) DO UPDATE SET kind = EXCLUDED.kind
            RETURNING {_COLUMNS}
            """,
            (kind, name, version, sha, uri, source, n_records, created_by),
        ).fetchone()
    return CatalogEntry(*row)


def latest(dsn: str, kind: str, name: str) -> CatalogEntry | None:
    with _connect(dsn) as conn:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM data_catalog WHERE kind = %s AND name = %s ORDER BY created_at DESC, id DESC LIMIT 1",
            (kind, name),
        ).fetchone()
    return CatalogEntry(*row) if row else None


def list_entries(dsn: str) -> list[CatalogEntry]:
    with _connect(dsn) as conn:
        rows = conn.execute(f"SELECT {_COLUMNS} FROM data_catalog ORDER BY kind, name, created_at DESC").fetchall()
    return [CatalogEntry(*r) for r in rows]


def load(entry: CatalogEntry) -> Any:
    from nexus_agent.data.object_store import get_bytes

    data = get_bytes(entry.uri)
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise CatalogIntegrityError(f"{entry.kind}/{entry.name} at {entry.uri} does not match its recorded checksum")
    return json.loads(data)


def record_usage(dsn: str, entry: CatalogEntry) -> None:
    """Record that the current governed agent step used `entry`. Outside a
    governed step (a benchmark calling analysis code directly) there is no
    run to record against. Best-effort: logged on failure."""
    from nexus_agent.governance.guard import current_step

    step = current_step()
    if step is None or step[0] is None:
        return
    run_id, agent = step
    key = (str(run_id), entry.id)
    with _cache_lock:
        if key in _recorded:
            return
        _recorded.add(key)
    try:
        with _connect(dsn) as conn:
            conn.execute(
                "INSERT INTO run_data_usage (run_id, agent, catalog_id) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (run_id, agent.value, entry.id),
            )
    except Exception:
        logger.warning("could not record data usage for run %s", run_id, exc_info=True)


def usage_for_run(dsn: str, run_id) -> list[dict]:
    with _connect(dsn) as conn:
        rows = conn.execute(
            f"""
            SELECT u.agent, {", ".join("c." + c.strip() for c in _COLUMNS.split(","))}
            FROM run_data_usage u JOIN data_catalog c ON c.id = u.catalog_id
            WHERE u.run_id = %s ORDER BY c.kind, c.name
            """,
            (run_id,),
        ).fetchall()
    return [{"agent": r[0], **CatalogEntry(*r[1:]).as_dict()} for r in rows]


_loaded: dict[str, Any] = {}  # sha256 -> content; snapshots are immutable
_cache_lock = threading.Lock()
_recorded: set[tuple[str, int]] = set()  # (run_id, catalog id) already in run_data_usage
_warned_unpinned: set[tuple[str, str]] = set()
_latest_cache: dict[tuple[str, str, str], tuple[float, "CatalogEntry | None"]] = {}
LATEST_TTL_SECONDS = 60.0


def _latest_cached(dsn: str, kind: str, name: str) -> "CatalogEntry | None":
    """`latest()`, remembered for `LATEST_TTL_SECONDS`: hot paths (marker
    lookups) ask many times per run; a new snapshot is picked up within a
    minute."""
    key = (dsn, kind, name)
    now = time.monotonic()
    with _cache_lock:
        hit = _latest_cache.get(key)
        if hit is not None and now - hit[0] < LATEST_TTL_SECONDS:
            return hit[1]
    entry = latest(dsn, kind, name)
    with _cache_lock:
        _latest_cache[key] = (now, entry)
    return entry


def clear_caches() -> None:
    with _cache_lock:
        _loaded.clear()
        _recorded.clear()
        _latest_cache.clear()
        _warned_unpinned.clear()


def pinned(kind: str, name: str) -> Any | None:
    """The content of the latest snapshot of `kind`/`name` under the current
    `data_catalog_mode`: None means "fetch it live" (mode off, or mode prefer
    with no snapshot); raises `CatalogMissing` in mode required when there is
    none. Records the use against the current run."""
    from nexus_agent.shared.config import settings

    mode = settings.data_catalog_mode
    if mode == "off":
        return None
    try:
        entry = _latest_cached(settings.postgres_dsn, kind, name)
    except Exception as exc:
        if mode == "required":
            raise CatalogMissing(f"catalog unreachable for {kind}/{name}: {type(exc).__name__}") from exc
        logger.warning("catalog unreachable for %s/%s; fetching live", kind, name, exc_info=True)
        return None
    if entry is None:
        if mode == "required":
            raise CatalogMissing(f"no catalog snapshot of {kind}/{name}; run scripts/snapshot_reference_data.py")
        if (kind, name) not in _warned_unpinned:  # once per process, not per lookup
            _warned_unpinned.add((kind, name))
            logger.warning("no catalog snapshot of %s/%s; using unpinned data", kind, name)
        return None
    if entry.sha256 not in _loaded:
        _loaded[entry.sha256] = load(entry)
    record_usage(settings.postgres_dsn, entry)
    return _loaded[entry.sha256]
