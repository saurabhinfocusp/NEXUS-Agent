"""Tests for the RAG literature layer (Constitution Art. VI §1(3), Art. XII §5).

The first test is a fast, no-Postgres unit test of the default embedder's
semantic usefulness. The second is an integration test requiring
`docker compose up -d` (Postgres reachable) -- mirrors the skip-if-unreachable
fixture pattern in `tests/test_provenance.py`.
"""

import json
from pathlib import Path

import numpy as np
import psycopg
import pytest

import nexus_agent.xai.literature_rag as literature_rag
from nexus_agent.shared.config import settings
from nexus_agent.xai.literature_rag import (
    HashingLiteratureEmbedder,
    ingest_corpus,
    retrieve_citations,
)
from tests._isolated_schema import isolated_tables

_STARTER_CORPUS_PATH = Path(literature_rag.__file__).parent / "data" / "starter_corpus.json"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_hashing_embedder_ranks_on_topic_sentence_highest():
    fixture = {
        "cd3": "CD3 is a T-cell marker expressed on all mature T lymphocytes.",
        "cd68": "CD68 is a macrophage marker found on monocyte-lineage cells.",
        "necrosis": "The necrotic core forms at the center of a tumor that has outgrown its blood supply.",
        "unrelated": "Batch effects across spatial-omics platforms arise from differences in staining chemistry.",
    }
    embedder = HashingLiteratureEmbedder()
    query_embedding = embedder.embed_text("which marker identifies T lymphocytes")

    similarities = {
        name: _cosine_similarity(query_embedding, embedder.embed_text(sentence))
        for name, sentence in fixture.items()
    }

    best = max(similarities, key=similarities.get)
    assert best == "cd3", f"expected 'cd3' to rank highest, got similarities={similarities}"


# Not module-scoped autouse (unlike test_provenance.py): this file mixes the
# fast unit test above with an integration test below, and an autouse
# module-scoped skip would wrongly skip the fast test too when Postgres is
# unreachable. Instead it's requested explicitly by the integration test only.
@pytest.fixture(scope="module")
def _require_postgres():
    try:
        with psycopg.connect(settings.postgres_dsn, connect_timeout=2):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(
            f"Postgres not reachable at {settings.postgres_host}:{settings.postgres_port} "
            f"({exc}); run `docker compose up -d`."
        )


@pytest.fixture()
def literature_dsn(_require_postgres):
    with isolated_tables(settings.postgres_dsn, "literature_chunks") as dsn:
        yield dsn


@pytest.mark.integration
def test_retrieve_citations_thresholds_correctly(_require_postgres, literature_dsn):
    """Runs against a private, empty `literature_chunks`: the hashing
    embedder is the one Critic and Biology retrieve with, so its chunks in
    the shared table are the dev database's real corpus, not test data to
    clear."""
    entries = json.loads(_STARTER_CORPUS_PATH.read_text())[:5]
    embedder = HashingLiteratureEmbedder()

    n_inserted = ingest_corpus(literature_dsn, embedder, entries=entries)
    assert n_inserted == 5

    # On-topic query (the first ingested entry is about CD3 as a T-cell marker).
    on_topic = retrieve_citations(
        literature_dsn,
        entries[0]["text"],
        embedder,
    )
    assert on_topic.no_supporting_literature_retrieved is False
    assert len(on_topic.citations) >= 1
    assert all(c.similarity >= 0.75 for c in on_topic.citations)

    # Deliberately nonsense/off-topic query: no ingested chunk should clear threshold.
    off_topic = retrieve_citations(
        literature_dsn,
        "purple bicycle quantum kazoo festival weather forecast",
        embedder,
    )
    assert off_topic.no_supporting_literature_retrieved is True
    assert off_topic.citations == []


def _subject(kind="cell_type", name="Astrocyte", genes=("GFAP", "AQP4")):
    return literature_rag.ClaimSubject(kind=kind, name=name, genes=genes)


def test_support_needs_the_subject_and_one_of_the_claims_genes_in_one_sentence():
    find = literature_rag.supporting_sentence
    text = "We studied cortex. Gfap marks reactive astrocytes after injury. CD3E marks T cells."
    assert find(text, _subject()) == "Gfap marks reactive astrocytes after injury."
    assert find(text, _subject(genes=("CD3E",))) is None  # both named, but not together
    assert find("AQP4-AS1 is expressed in astrocytes.", _subject()) is None  # another gene's symbol
    assert find("C3 is raised in astrocytes.", _subject(genes=("C3",))) is None  # symbol too short to trust
    assert find("CD68 was found in macrophages.", _subject(name="Macrophage/monocyte", genes=("CD68",)))


def test_pathway_support_ignores_database_ids_and_filler_words():
    find = literature_rag.supporting_sentence
    subject = _subject("pathway", "Cell Migration (GO:0016477)", ("CXCR4",))
    assert find("CXCR4 drives migration of the cell.", subject)
    assert find("CXCR4 drives cell division.", subject) is None
    assert literature_rag.clean_term("Interferon Signaling R-HSA-913531") == "Interferon Signaling"


def _pass_state(genes=("GFAP",)):
    from types import SimpleNamespace

    payload = {
        "claims": [{"cell_id": "c1", "cell_type": "Astrocyte", "confidence": 0.8}, {"cell_id": "c2", "confidence": 0.5}],
        "annotation": {"clusters": [{"cell_type": "Astrocyte", "evidence_genes": list(genes)}]},
    }
    from nexus_agent.shared.schemas import AgentName

    return {"history": [SimpleNamespace(from_agent=AgentName.ANALYST, payload=payload)]}, payload["claims"]


def test_an_empty_corpus_is_missing_evidence_not_a_negative_search(monkeypatch):
    from nexus_agent.agents.critic import _Literature
    from nexus_agent.shared.schemas import AgentName

    monkeypatch.setattr(literature_rag, "corpus_embedder", lambda dsn: (None, 0))
    state, claims = _pass_state()
    literature = _Literature(state)
    assert literature.for_claim(AgentName.ANALYST, claims[0]) == (None, False)
    assert "corpus is empty" in literature.summary()["literature"]["note"]


def test_critic_asks_about_the_call_and_its_own_genes_and_stores_the_quote(monkeypatch):
    from types import SimpleNamespace

    from nexus_agent.agents.critic import _Literature
    from nexus_agent.shared.schemas import AgentName

    asked = []

    def retrieve(dsn, subject, embedder):
        asked.append(subject)
        hit = literature_rag.Citation(text="long abstract", citation="PMID:1", similarity=0.9, quote="GFAP ... astrocytes.")
        return SimpleNamespace(citations=[hit])

    monkeypatch.setattr(literature_rag, "corpus_embedder", lambda dsn: (SimpleNamespace(model_version="m"), 5))
    monkeypatch.setattr(literature_rag, "retrieve_support", retrieve)
    state, claims = _pass_state()
    literature = _Literature(state)
    for _ in range(2):
        citations, searched = literature.for_claim(AgentName.ANALYST, claims[0])
    assert searched and citations == [{"citation": "PMID:1", "similarity": 0.9, "quote": "GFAP ... astrocytes."}]
    assert asked == [_subject(genes=("GFAP",))]
    assert literature.for_claim(AgentName.ANALYST, claims[1]) == (None, True)  # an unnamed cell asks nothing


@pytest.mark.integration
def test_retrieve_support_ignores_passages_from_another_embedder(_require_postgres, literature_dsn):
    entries = [{"text": "GFAP expression marks astrocytes.", "citation": "PMID:1"}]
    embedder = HashingLiteratureEmbedder()
    assert ingest_corpus(literature_dsn, embedder, entries) == 1
    assert ingest_corpus(literature_dsn, embedder, entries) == 0  # already loaded
    found = literature_rag.retrieve_support(literature_dsn, _subject(), embedder, similarity_threshold=0.1)
    assert [c.citation for c in found.citations] == ["PMID:1"]

    other = HashingLiteratureEmbedder()
    other.model_version = "another-model"
    assert literature_rag.retrieve_support(literature_dsn, _subject(), other, similarity_threshold=0.0).citations == []
