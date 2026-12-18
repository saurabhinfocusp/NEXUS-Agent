"""The data catalog (`data/catalog.py`): pinned, checksummed reference data
and per-run usage. Mode logic is tested with fakes; the snapshot round trip
through Postgres and the object store is an integration test."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

import psycopg
import pytest

from nexus_agent.analysis import enrichment
from nexus_agent.data import catalog
from nexus_agent.data.catalog import CatalogEntry, CatalogIntegrityError, CatalogMissing
from nexus_agent.governance import governed
from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName

LIBRARY = {"Apoptosis": ["CASP3", "BAX"], "Glycolysis": ["HK2", "PKM"]}


def _entry(content=LIBRARY) -> CatalogEntry:
    sha = hashlib.sha256(catalog.canonical_bytes(content)).hexdigest()
    return CatalogEntry(1, catalog.GENE_SET_LIBRARY, "enrichr/Human/X", "v1", sha, "s3://b/k.json", "test", 2,
                        datetime.now(timezone.utc))


@pytest.fixture(autouse=True)
def _no_loaded_cache():
    catalog.clear_caches()
    yield
    catalog.clear_caches()


def test_mode_off_never_touches_the_catalog(monkeypatch):
    monkeypatch.setattr(settings, "data_catalog_mode", "off")
    monkeypatch.setattr(catalog, "latest", lambda *a: pytest.fail("catalog read in mode off"))
    assert catalog.pinned(catalog.GENE_SET_LIBRARY, "x") is None


def test_mode_prefer_falls_back_to_live_when_nothing_is_pinned(monkeypatch):
    monkeypatch.setattr(settings, "data_catalog_mode", "prefer")
    monkeypatch.setattr(catalog, "latest", lambda *a: None)
    assert catalog.pinned(catalog.GENE_SET_LIBRARY, "x") is None


def test_mode_required_refuses_to_fetch_live(monkeypatch):
    monkeypatch.setattr(settings, "data_catalog_mode", "required")
    monkeypatch.setattr(catalog, "latest", lambda *a: None)
    with pytest.raises(CatalogMissing):
        catalog.pinned(catalog.GENE_SET_LIBRARY, "x")


def test_a_tampered_snapshot_is_refused(monkeypatch):
    monkeypatch.setattr("nexus_agent.data.object_store.get_bytes", lambda uri: b'{"Apoptosis":["EVIL"]}')
    with pytest.raises(CatalogIntegrityError):
        catalog.load(_entry())


def test_pinned_library_is_used_and_its_use_recorded_against_the_run(monkeypatch):
    monkeypatch.setattr(settings, "data_catalog_mode", "required")
    monkeypatch.setattr(catalog, "latest", lambda dsn, kind, name: _entry())
    monkeypatch.setattr("nexus_agent.data.object_store.get_bytes", lambda uri: catalog.canonical_bytes(LIBRARY))
    monkeypatch.setattr(enrichment, "fetch_live_library", lambda *a: pytest.fail("fetched live"))
    recorded = []
    monkeypatch.setattr(catalog, "_connect", lambda dsn: _Recorder(recorded))

    run_id = uuid.uuid4()
    seen = {}

    def node(state):
        seen.update(enrichment.fetch_library("X", "Human"))
        return {}

    governed(AgentName.BIOLOGY, node)({"run_id": run_id})

    assert seen == {"Apoptosis": ("CASP3", "BAX"), "Glycolysis": ("HK2", "PKM")}
    assert recorded == [(run_id, "biology", 1)]


def test_use_outside_a_governed_step_is_not_recorded(monkeypatch):
    monkeypatch.setattr(catalog, "_connect", lambda dsn: pytest.fail("recorded outside a run"))
    catalog.record_usage("dsn", _entry())


class _Recorder:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.sink.append(params)


@pytest.mark.integration
def test_snapshot_round_trip_and_usage():
    name = f"pytest/{uuid.uuid4().hex[:8]}"
    entry = catalog.snapshot(settings.postgres_dsn, catalog.GENE_SET_LIBRARY, name, LIBRARY, version="v1", source="pytest")
    run_id = uuid.uuid4()
    try:
        again = catalog.snapshot(settings.postgres_dsn, catalog.GENE_SET_LIBRARY, name, LIBRARY, version="v1", source="pytest")
        assert again.id == entry.id  # identical content is not duplicated
        assert catalog.latest(settings.postgres_dsn, catalog.GENE_SET_LIBRARY, name).id == entry.id
        assert catalog.load(entry) == LIBRARY

        governed(AgentName.BIOLOGY, lambda s: catalog.record_usage(settings.postgres_dsn, entry) or {})({"run_id": run_id})
        (usage,) = catalog.usage_for_run(settings.postgres_dsn, run_id)
        assert usage["agent"] == "biology" and usage["sha256"] == entry.sha256
    finally:
        with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
            conn.execute("DELETE FROM run_data_usage WHERE catalog_id = %s", (entry.id,))
            conn.execute("DELETE FROM data_catalog WHERE id = %s", (entry.id,))


def test_markers_come_from_the_pinned_snapshot_when_present(monkeypatch):
    from nexus_agent.analysis import annotation

    pinned_db = {"pinned": True}
    monkeypatch.setattr(catalog, "pinned", lambda kind, name: pinned_db if kind == catalog.MARKER_SET else None)
    assert annotation._database() is pinned_db
    monkeypatch.setattr(catalog, "pinned", lambda kind, name: None)
    assert annotation._database() == annotation.builtin_marker_database()


def test_critic_admits_only_catalogued_passages(monkeypatch):
    from nexus_agent.agents.critic import _CatalogedCorpus
    from nexus_agent.xai.literature_rag import passage_hash

    manifest = [{"sha256": passage_hash("known passage"), "citation": "Doe 2020", "embedding_model_version": "v"}]
    monkeypatch.setattr(catalog, "pinned", lambda kind, name: manifest)
    corpus = _CatalogedCorpus.load()
    assert corpus.admits("known passage") and not corpus.admits("injected passage")
    assert corpus.summary()["literature_corpus_snapshot"] == catalog.canonical_sha256(manifest)


def test_critic_checks_nothing_with_the_catalog_off(monkeypatch):
    from nexus_agent.agents.critic import _CatalogedCorpus

    monkeypatch.setattr(settings, "data_catalog_mode", "off")
    corpus = _CatalogedCorpus.load()
    assert corpus.admits("anything") and corpus.summary() is None


def test_required_mode_without_a_corpus_snapshot_cites_nothing(monkeypatch):
    from nexus_agent.agents.critic import _CatalogedCorpus

    monkeypatch.setattr(settings, "data_catalog_mode", "required")
    monkeypatch.setattr(catalog, "latest", lambda *a: None)
    corpus = _CatalogedCorpus.load()
    assert not corpus.admits("anything")
    assert "no catalog snapshot" in corpus.summary()["note"]


def test_lookups_are_cached_and_usage_recorded_once_per_run(monkeypatch):
    calls, recorded = [], []
    monkeypatch.setattr(settings, "data_catalog_mode", "required")
    monkeypatch.setattr(catalog, "latest", lambda *a: calls.append(a) or _entry())
    monkeypatch.setattr("nexus_agent.data.object_store.get_bytes", lambda uri: catalog.canonical_bytes(LIBRARY))
    monkeypatch.setattr(catalog, "_connect", lambda dsn: _Recorder(recorded))

    def node(state):
        for _ in range(5):
            catalog.pinned(catalog.GENE_SET_LIBRARY, "enrichr/Human/X")
        return {}

    governed(AgentName.BIOLOGY, node)({"run_id": uuid.uuid4()})
    assert len(calls) == 1 and len(recorded) == 1


# ---------------------------------------------------------------------------
# live fetches: concurrent processes must not make a run skip a library
# ---------------------------------------------------------------------------


def _gseapy_like_download(cache_dir):
    """Mimics gseapy 1.3's `download_libraries`: stream into one shared
    `<cache>/Enrichr.<name>.gmt.tmp` and rename it into place."""
    import os
    import time

    def get_library(name, organism):
        final = os.path.join(cache_dir, f"Enrichr.{name}.gmt")
        with open(final + ".tmp", "w") as out:
            out.write("Apoptosis\t\tCASP3\tBAX\n")
            time.sleep(0.3)
        os.replace(final + ".tmp", final)
        return {"Apoptosis": ["CASP3", "BAX"]}

    return get_library


def _fetch_in_child(fetch, queue):
    try:
        fetch("Reactome_2022", "Human")
        queue.put("ok")
    except Exception as exc:  # noqa: BLE001 -- reported to the parent
        queue.put(type(exc).__name__)


def _fetch_concurrently(fetch, n=4) -> list[str]:
    import multiprocessing

    ctx = multiprocessing.get_context("fork")  # children inherit the monkeypatches
    queue = ctx.Queue()
    procs = [ctx.Process(target=_fetch_in_child, args=(fetch, queue)) for _ in range(n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    return sorted(queue.get(timeout=5) for _ in procs)


def test_concurrent_live_fetches_of_one_library_all_succeed(monkeypatch, tmp_path):
    import gseapy
    import gseapy.utils

    monkeypatch.setattr(gseapy.utils, "DEFAULT_CACHE_PATH", str(tmp_path))
    fake = _gseapy_like_download(str(tmp_path))
    monkeypatch.setattr(gseapy, "get_library", fake)
    monkeypatch.setattr(enrichment, "LIBRARY_FETCH_ATTEMPTS", 1)  # the lock alone must prevent it

    # Without the lock the shared temporary file collides...
    assert "FileNotFoundError" in _fetch_concurrently(lambda n, o: fake(n, o))
    # ...with it, every process gets the library.
    assert _fetch_concurrently(enrichment.fetch_live_library.__wrapped__) == ["ok"] * 4


def test_a_failed_live_fetch_is_retried_then_raised(monkeypatch, tmp_path):
    import gseapy
    import gseapy.utils

    monkeypatch.setattr(gseapy.utils, "DEFAULT_CACHE_PATH", str(tmp_path))
    monkeypatch.setattr(enrichment, "LIBRARY_FETCH_BACKOFF_SECONDS", 0.0)
    calls = []

    def flaky(name, organism):
        calls.append(name)
        if len(calls) == 1:
            raise ConnectionError("reset")
        return {"Apoptosis": ["CASP3"]}

    monkeypatch.setattr(gseapy, "get_library", flaky)
    assert enrichment.fetch_live_library.__wrapped__("X", "Human") == {"Apoptosis": ["CASP3"]}
    assert len(calls) == 2

    monkeypatch.setattr(gseapy, "get_library", lambda name, organism: (_ for _ in ()).throw(ConnectionError("down")))
    with pytest.raises(ConnectionError):
        enrichment.fetch_live_library.__wrapped__("X", "Human")
