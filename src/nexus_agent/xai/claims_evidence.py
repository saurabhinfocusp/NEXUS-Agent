"""Per-claim evidence bundles (Constitution Art. VI §3, Art. XII §8).

"The explainability artifacts (heatmaps, importance scores, citations,
confidence) are stored alongside the report as first-class outputs,
retrievable independently of the narrative text, so a domain expert or
auditor can verify a claim without re-running the pipeline."

Writes into the `xai_evidence` table `db/schema.sql` already creates,
mirroring `data/provenance.py`'s exact psycopg connect/execute/autocommit +
JSONB pattern. Heatmap arrays are pushed to object storage
(`data/object_store.py::put_array`) and only the resulting `s3://` URI is
persisted in Postgres, per Art. XII §8's split between object storage
(large binaries) and Postgres (structured records).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

import numpy as np
import psycopg

from nexus_agent.shared import db as _db
from pydantic import BaseModel, Field


class ClaimEvidenceBundle(BaseModel):
    """One claim's full Art. VI §1 evidence set: a visual attribution map
    (heatmap), a gene-importance score (SHAP), and a literature citation --
    or an explicit `no_literature_retrieved` flag when Art. XII §5's cosine
    similarity ≥ 0.75 citation threshold isn't met, per Art. VI §1(3).
    """

    claim_id: str
    claim_type: Literal[
        "cell_type_call",
        "spatial_domain_definition",
        "biomarker_association",
        "niche_enrichment",
        "pathway_enrichment",
    ]
    heatmap_uri: str | None = None
    shap_top_genes: list[dict] | None = None
    citations: list[dict] | None = None
    no_literature_retrieved: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    artifacts_expected: list[str]
    artifacts_present: list[str]
    component_version: str


FETCH_BATCH_SIZE = 50_000

_INSERT = """
    INSERT INTO xai_evidence
        (run_id, task_id, claim_id, claim_type, heatmap_uri, shap_top_genes,
         citations, no_literature_retrieved, confidence, artifacts_expected,
         artifacts_present, component_version)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def _row(run_id: uuid.UUID, task_id: uuid.UUID, bundle: ClaimEvidenceBundle) -> tuple:
    return (
        run_id,
        task_id,
        bundle.claim_id,
        bundle.claim_type,
        bundle.heatmap_uri,
        json.dumps(bundle.shap_top_genes) if bundle.shap_top_genes is not None else None,
        json.dumps(bundle.citations) if bundle.citations is not None else None,
        bundle.no_literature_retrieved,
        bundle.confidence,
        json.dumps(bundle.artifacts_expected),
        json.dumps(bundle.artifacts_present),
        bundle.component_version,
    )


def with_heatmap(run_id: uuid.UUID, bundle: ClaimEvidenceBundle, heatmap_array: np.ndarray | None):
    """Push the heatmap to object storage first (`xai/{run_id}/{claim_id}/
    heatmap.npy`) so the stored row and the returned bundle point at it."""
    if heatmap_array is None:
        return bundle
    from nexus_agent.data.object_store import put_array

    uri = put_array(f"xai/{run_id}/{bundle.claim_id}/heatmap.npy", heatmap_array)
    return bundle.model_copy(update={"heatmap_uri": uri})


def store_evidence_bundle(
    dsn: str,
    run_id: uuid.UUID,
    task_id: uuid.UUID,
    bundle: ClaimEvidenceBundle,
    heatmap_array: np.ndarray | None = None,
) -> ClaimEvidenceBundle:
    """Persist `bundle` into `xai_evidence`. If `heatmap_array` is given, it's
    pushed to object storage first and `bundle.heatmap_uri` is updated to
    point at it before the row is written, so the returned bundle always
    reflects what was actually stored.
    """
    bundle = with_heatmap(run_id, bundle, heatmap_array)
    return store_evidence_bundles(dsn, run_id, task_id, [bundle])[0]


def store_evidence_bundles(
    dsn: str,
    run_id: uuid.UUID,
    task_id: uuid.UUID,
    bundles: list[ClaimEvidenceBundle],
) -> list[ClaimEvidenceBundle]:
    """Persist many bundles over one connection in one pipelined batch.

    A run has one claim per cell from Analyst and from Spatial, so a 30k-cell
    sample stores ~60k bundles; a connection per bundle (~10 ms each) made
    this most of a 56-minute run. Heatmaps are already in object storage
    (`with_heatmap`) by the time a bundle gets here.
    """
    if not bundles:
        return []
    with _db.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.executemany(_INSERT, [_row(run_id, task_id, b) for b in bundles])
    return bundles


def _bundle_from_row(row: dict[str, Any]) -> ClaimEvidenceBundle:
    return ClaimEvidenceBundle(
        claim_id=row["claim_id"],
        claim_type=row["claim_type"],
        heatmap_uri=row["heatmap_uri"],
        shap_top_genes=row["shap_top_genes"],
        citations=row["citations"],
        no_literature_retrieved=row["no_literature_retrieved"],
        confidence=row["confidence"],
        artifacts_expected=row["artifacts_expected"],
        artifacts_present=row["artifacts_present"],
        component_version=row["component_version"],
    )


def fetch_evidence_bundles(dsn: str, run_id: uuid.UUID, claim_ids: list[str]) -> dict[str, ClaimEvidenceBundle]:
    """The most recent bundle per claim id for the run, in one query (the
    report needs every claim's; one query each took ~12 min at 60k claims).
    Claims with no stored bundle are absent from the result."""
    if not claim_ids:
        return {}
    ids = list(claim_ids)
    out: dict[str, ClaimEvidenceBundle] = {}
    # Chunked: one query over ~750k ids (a 372k-cell run) outgrew Postgres's
    # shared memory in the default 64 MB Docker /dev/shm.
    with _db.connect(dsn, autocommit=True, row_factory=psycopg.rows.dict_row) as conn:
        for start in range(0, len(ids), FETCH_BATCH_SIZE):
            rows = conn.execute(
                """
                SELECT DISTINCT ON (claim_id) * FROM xai_evidence
                WHERE run_id = %s AND claim_id = ANY(%s)
                ORDER BY claim_id, id DESC
                """,
                (run_id, ids[start : start + FETCH_BATCH_SIZE]),
            ).fetchall()
            out.update((row["claim_id"], _bundle_from_row(row)) for row in rows)
    return out


def fetch_evidence_bundle(dsn: str, run_id: uuid.UUID, claim_id: str) -> ClaimEvidenceBundle | None:
    """Fetch the most recent `xai_evidence` row for `(run_id, claim_id)`,
    given only `dsn, run_id, claim_id` -- no report-generation code involved
    -- so a claim's evidence can be verified independently, per Art. VI §3.
    Returns `None` if no matching row exists.
    """
    with _db.connect(dsn, autocommit=True, row_factory=psycopg.rows.dict_row) as conn:
        row: dict[str, Any] | None = conn.execute(
            """
            SELECT * FROM xai_evidence
            WHERE run_id = %s AND claim_id = %s
            ORDER BY id DESC LIMIT 1
            """,
            (run_id, claim_id),
        ).fetchone()

    if row is None:
        return None
    return _bundle_from_row(row)
