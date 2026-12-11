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
