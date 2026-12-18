"""RAG literature-grounding layer (Constitution Art. VI §1(3), Art. XII §5).

Since Constitution v1.8 a passage is a citation only if one of its sentences
names both the claim's subject and one of its evidence genes, and its cosine
similarity reaches a threshold calibrated for the embedding model; otherwise
the claim is flagged "no supporting literature retrieved".

Similarity alone does not show that a passage supports a claim: biomedical
sentence embeddings put almost any two biology texts close together. So
`retrieve_support`, which Critic uses, also needs one sentence of the passage
to name the claim's subject (cell type or pathway) *and* one of the claim's own
evidence genes, and returns that sentence as the quote. It is still
co-mention, not entailment: a sentence saying a gene is absent from a cell
type would qualify.

Corpus: `scripts/build_literature_corpus.py` samples NLM's PubMed
baseline, keeps abstracts naming a marker gene or pathway (with PMIDs) and
loads them.
Abstracts are the publishers' copyright, so the corpus is built locally, not
shipped. `data/starter_corpus.json` (35 hand-written textbook statements, no
PMIDs) is only for exercising the mechanics in tests.
"""

from __future__ import annotations

import functools
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import psycopg

from pgvector.psycopg import register_vector
from pydantic import BaseModel

from nexus_agent.shared import db as _db

LITERATURE_EMBEDDING_DIM = 768  # native output of pritamdeka/S-PubMedBert-MS-MARCO; matches literature_chunks.embedding (db/schema.sql)

_STARTER_CORPUS_PATH = Path(__file__).parent / "data" / "starter_corpus.json"


class LiteratureEmbeddingBackend(ABC):
    model_version: str

    @abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        """`text` -> LITERATURE_EMBEDDING_DIM-length float64 vector."""


class HashingLiteratureEmbedder(LiteratureEmbeddingBackend):
    """Lighter-weight, no-network default: a deterministic hashing-TF-IDF
    bag-of-words vectorizer (`sklearn.HashingVectorizer`), L2-normalized to
    768 dims so cosine similarity behaves sensibly.

    This is honestly a keyword-overlap stand-in, NOT a real biomedical
    semantic embedding -- it has no notion of synonymy (e.g. "T lymphocyte"
    vs. "T cell" only overlap on shared tokens) and no pretraining on
    biomedical text. It is the default here purely because it requires no
    model download and runs instantly on a CPU-only dev box, which is enough
    to exercise the retrieve -> threshold -> cite-or-flag mechanics in tests.
    `BioSentenceTransformerEmbedder` below is the named-spec real backend.
    """

    model_version = "hashing-tfidf-768-v1"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(n_features=LITERATURE_EMBEDDING_DIM, norm="l2", alternate_sign=False)

    def embed_text(self, text: str) -> np.ndarray:
        return self._vectorizer.transform([text]).toarray()[0].astype(np.float64)


class BioSentenceTransformerEmbedder(LiteratureEmbeddingBackend):
    """Real backend named by Art. XII §5: pritamdeka/S-PubMedBert-MS-MARCO,
    a PubMedBERT-based sentence embedding model fine-tuned for biomedical
    semantic search (native 768-dim output).

    Not the default here (CPU-only dev box, no GPU): weight download
    (~440MB) only happens on first instantiation, not at import time, so it
    doesn't get forced onto default test runs.
    """

    model_version = "pritamdeka-s-pubmedbert-msmarco-v1"

    def __init__(self, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        from nexus_agent.shared.config import settings

        self._model = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO", device=device or settings.nexus_device)

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, batch_size=64).astype(np.float64)

    def embed_text(self, text: str) -> np.ndarray:
        embedding = self._model.encode(text, normalize_embeddings=True).astype(np.float64)
        if embedding.shape[0] != LITERATURE_EMBEDDING_DIM:
            raise ValueError(
                f"{self.model_version} produced a {embedding.shape[0]}-dim embedding, "
                f"expected {LITERATURE_EMBEDDING_DIM}; this model's assumed native "
                "dimension no longer holds -- fix the assumption, don't pad/truncate."
            )
        return embedding


def ingest_corpus(dsn: str, embedder: LiteratureEmbeddingBackend, entries: list[dict] | None = None) -> int:
    """Embed and insert literature chunks into `literature_chunks`.

    `entries` defaults to the bundled starter corpus (see module docstring).
    A passage already embedded by the same model is skipped. Returns the
    number of rows added.
    """
    if entries is None:
        entries = json.loads(_STARTER_CORPUS_PATH.read_text())

    count = 0
    with _db.connect(dsn, autocommit=True) as conn:
        register_vector(conn)
        held = {t for (t,) in conn.execute(
            "SELECT text FROM literature_chunks WHERE embedding_model_version = %s", (embedder.model_version,)
        )}
        new = list({e["text"]: e for e in entries if e["text"] not in held}.values())
        if hasattr(embedder, "embed_many") and new:
            embeddings = embedder.embed_many([e["text"] for e in new])
        else:
            embeddings = [embedder.embed_text(e["text"]) for e in new]
        for entry, embedding in zip(new, embeddings):
            conn.execute(
                """
                INSERT INTO literature_chunks (text, citation, embedding, embedding_model_version)
                VALUES (%s, %s, %s, %s)
                """,
                (entry["text"], entry["citation"], embedding, embedder.model_version),
            )
            count += 1
    return count


class Citation(BaseModel):
    text: str
    citation: str
    similarity: float
    # The sentence naming the claim's subject and one of its evidence genes
    # (`retrieve_support`); None from plain similarity search.
    quote: str | None = None


class RetrievalResult(BaseModel):
    citations: list[Citation]
    no_supporting_literature_retrieved: bool


LITERATURE_CATALOG_NAME = "nexus/literature_chunks"


def passage_hash(text: str) -> str:
    """A passage's identity in the catalogued corpus manifest."""
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def corpus_manifest(dsn: str) -> list[dict]:
    """What `scripts/snapshot_reference_data.py` catalogues for the RAG
    corpus: each passage's text hash, citation and embedding model, sorted
    so identical corpora give identical snapshots."""
    with _db.connect(dsn, autocommit=True) as conn:
        rows = conn.execute("SELECT text, citation, embedding_model_version FROM literature_chunks").fetchall()
    return sorted(
        ({"sha256": passage_hash(t), "citation": c, "embedding_model_version": m} for t, c, m in rows),
        key=lambda r: (r["sha256"], r["citation"]),
    )


def retrieve_citations(
    dsn: str,
    query_text: str,
    embedder: LiteratureEmbeddingBackend,
    *,
    top_k: int = 5,
    similarity_threshold: float = 0.75,
) -> RetrievalResult:
    """Retrieve top-k literature passages for `query_text` above a
    cosine similarity. Not a citation rule on its own (Art. XII §5): Critic
    uses `retrieve_support`. Kept as the benchmark's comparison.

    Below-threshold results are dropped, not returned as weak citations;
    `no_supporting_literature_retrieved` is True exactly when nothing
    survives the filter, so a claim is never silently left uncited.
    """
    query_embedding = embedder.embed_text(query_text)

    with _db.connect(dsn, autocommit=True) as conn:
        register_vector(conn)
        rows = conn.execute(
            """
            SELECT text, citation, 1 - (embedding <=> %s) AS similarity
            FROM literature_chunks
            WHERE embedding_model_version = %s
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_embedding, embedder.model_version, query_embedding, top_k),
        ).fetchall()

    citations = [
        Citation(text=row[0], citation=row[1], similarity=row[2])
        for row in rows
        if row[2] >= similarity_threshold
    ]
    return RetrievalResult(citations=citations, no_supporting_literature_retrieved=len(citations) == 0)


# ---------------------------------------------------------------------------
# Support for one claim
# ---------------------------------------------------------------------------

# Names the literature uses for a cell type beyond the annotation's own.
CELL_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "Excitatory neuron": ("glutamatergic neuron", "pyramidal neuron", "pyramidal cell", "granule cell"),
    "Inhibitory neuron": ("GABAergic neuron", "interneuron", "GABAergic cell"),
    "Oligodendrocyte precursor": ("oligodendrocyte progenitor", "OPC", "NG2 cell", "NG2 glia"),
    "Ependymal": ("ependymal cell", "ependyma"),
    "Choroid plexus": (),
    "Endothelial": ("endothelial cell", "endothelium"),
    "Smooth muscle": ("smooth muscle cell", "SMC"),
    "Macrophage/monocyte": ("macrophage", "monocyte"),
    "Dendritic cell": ("DC",),
    "NK cell": ("natural killer cell", "natural killer"),
    "T cell": ("T lymphocyte", "T-cell", "Treg"),
    "B cell": ("B lymphocyte", "B-cell"),
    "Plasma cell": ("plasmablast",),
    "Basal keratinocyte": ("keratinocyte",),
    "Epithelial": ("epithelial cell", "epithelium", "epithelia"),
    "Proximal tubule": ("proximal tubular",),
    "Loop of Henle": ("thick ascending limb", "Henle's loop"),
    "Distal tubule": ("distal convoluted tubule", "distal tubular"),
    "Collecting duct principal": ("principal cell", "collecting duct"),
    "Glial cell": ("glia", "glial"),
    "Vascular cell": ("vascular",),
    "Stromal cell": ("stroma", "stromal"),
    "Lymphoid cell": ("lymphocyte", "lymphoid"),
    "Myeloid cell": ("myeloid",),
    "Kidney tubule cell": ("renal tubule", "renal tubular", "kidney tubule"),
}
# Database ids and prefixes that are part of a library's term, not its name.
_TERM_ID = re.compile(r"\s*\((?:GO|HP):\d+\)|\s+R-(?:HSA|MMU)-\d+|\s+WP\d+|^HALLMARK_", re.IGNORECASE)
_FILLER = frozenset("a an and by for from in of on or the to via with pathway pathways process signaling signalling".split())
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
MIN_SYMBOL_LENGTH = 3  # shorter symbols (C3, F5) are mostly something else in prose
MAX_CANDIDATES = 200

# Cosine similarity a passage needs, per embedding model; Art. XII §5's 0.75
# where none was calibrated. At 0.75 similarity alone cited every mismatched
# claim. Chosen by `scripts/eval_literature_support.py` (<= 5% of mismatched
# claims on its tuning half); on the other half, with the supporting sentence
# also required, it cites 86% of real and 10% of mismatched cell-type claims,
# and 17% and 0.5% of pathway claims. It is for this corpus and model: rerun
# after changing either.
SIMILARITY_THRESHOLDS: dict[str, float] = {BioSentenceTransformerEmbedder.model_version: 0.91}
DEFAULT_SIMILARITY_THRESHOLD = 0.75


class ClaimSubject(BaseModel, frozen=True):
    """What a claim asks the literature about."""

    kind: str  # "cell_type" or "pathway"
    name: str
    genes: tuple[str, ...]

    @property
    def query(self) -> str:
        name = clean_term(self.name) if self.kind == "pathway" else self.name
        return f"{', '.join(self.genes[:5])} {'in' if self.kind == 'pathway' else 'expression marks'} {name}"


def clean_term(term: str) -> str:
    return re.sub(r"\s+", " ", _TERM_ID.sub("", term).replace("_", " ")).strip()


def _names_subject(sentence: str, subject: ClaimSubject) -> bool:
    if subject.kind == "cell_type":
        names = (subject.name, *CELL_TYPE_ALIASES.get(subject.name, ()))
        return any(re.search(rf"(?<!\w){re.escape(n)}s?(?!\w)", sentence, re.IGNORECASE) for n in names)
    words = [w for w in re.findall(r"[\w'-]+", clean_term(subject.name).lower()) if w not in _FILLER]
    text = sentence.lower()
    return bool(words) and all(re.search(rf"(?<!\w){re.escape(w)}", text) for w in words)


def _gene_pattern(genes) -> str | None:
    usable = [re.escape(g) for g in genes if len(g) >= MIN_SYMBOL_LENGTH]
    return rf"(?<![\w-])(?:{'|'.join(usable)})(?![\w-])" if usable else None


def supporting_sentence(text: str, subject: ClaimSubject) -> str | None:
    """The first sentence of `text` naming both the subject and one of its
    evidence genes (any symbol case, so mouse and human both match)."""
    pattern = _gene_pattern(subject.genes)
    if pattern is None:
        return None
    for sentence in _SENTENCE_END.split(text):
        if re.search(pattern, sentence, re.IGNORECASE) and _names_subject(sentence, subject):
            return sentence.strip()
    return None


@functools.lru_cache(maxsize=2)
def _embedder_for(model_version: str) -> LiteratureEmbeddingBackend:
    for backend in (BioSentenceTransformerEmbedder, HashingLiteratureEmbedder):
        if backend.model_version == model_version:
            return backend()
    raise ValueError(f"no embedder for literature embedded with {model_version!r}")


def corpus_embedder(dsn: str) -> tuple[LiteratureEmbeddingBackend | None, int]:
    """`(the embedder most of the loaded corpus was built with, its number of
    passages)`; `(None, 0)` when nothing is loaded. Queries must be embedded
    by the model that embedded the passages, so the corpus decides."""
    with _db.connect(dsn, autocommit=True) as conn:
        row = conn.execute(
            "SELECT embedding_model_version, count(*) FROM literature_chunks GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 1"
        ).fetchone()
    return (_embedder_for(row[0]), int(row[1])) if row else (None, 0)


def retrieve_support(
    dsn: str,
    subject: ClaimSubject,
    embedder: LiteratureEmbeddingBackend,
    *,
    top_k: int = 5,
    similarity_threshold: float | None = None,
) -> RetrievalResult:
    """Up to `top_k` passages, most similar first, that pass the similarity
    threshold and have a `supporting_sentence` for the claim."""
    pattern = _gene_pattern(subject.genes)
    rows = []
    if pattern is not None:
        threshold = similarity_threshold
        if threshold is None:
            threshold = SIMILARITY_THRESHOLDS.get(embedder.model_version, DEFAULT_SIMILARITY_THRESHOLD)
        vector = embedder.embed_text(subject.query)
        # Indexed prefilter; `supporting_sentence` applies the exact rule.
        words = " | ".join("'" + g.replace("'", "''") + "'" for g in subject.genes if len(g) >= MIN_SYMBOL_LENGTH)
        with _db.connect(dsn, autocommit=True) as conn:
            register_vector(conn)
            rows = conn.execute(
                """
                SELECT text, citation, 1 - (embedding <=> %s) AS similarity
                FROM literature_chunks
                WHERE embedding_model_version = %s AND to_tsvector('simple', text) @@ to_tsquery('simple', %s)
                  AND 1 - (embedding <=> %s) >= %s
                ORDER BY similarity DESC
                LIMIT %s
                """,
                (vector, embedder.model_version, words, vector, threshold, MAX_CANDIDATES),
            ).fetchall()
    citations = []
    for text, citation, similarity in rows:
        quote = supporting_sentence(text, subject)
        if quote is not None:
            citations.append(Citation(text=text, citation=citation, similarity=similarity, quote=quote))
        if len(citations) == top_k:
            break
    return RetrievalResult(citations=citations, no_supporting_literature_retrieved=not citations)
