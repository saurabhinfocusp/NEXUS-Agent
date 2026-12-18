"""Unit-level tests for the Spatial Transcriptomics agent (Art. III §4,
Art. V §1) -- calls `spatial_node` directly with a hand-built state,
mirroring `test_critic.py`'s style; the real path is exercised by
monkeypatching `data.object_store.get_anndata` with synthetic AnnData so
these stay Docker-free (same convention as `tests/test_qc.py`).
"""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nexus_agent.agents.spatial import SpatialClaim, spatial_node
from nexus_agent.shared.schemas import AgentName


@pytest.fixture(autouse=True)
def _no_object_store(monkeypatch):
    """The real path uploads its spatial map best-effort; keep fast tests
    off any running MinIO and record what would have been uploaded."""
    uploads: dict[str, bytes] = {}

    def fake_put_bytes(key, data):
        uploads[key] = data
        return f"s3://fake/{key}"

    monkeypatch.setattr("nexus_agent.data.object_store.put_bytes", fake_put_bytes)
    return uploads


def _base_state(**overrides):
    run_id, task_id, trace_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    state = dict(
        run_id=run_id,
        task_id=task_id,
        trace_id=trace_id,
        history=[],
        subtask_plan=[AgentName.ANALYST, AgentName.SPATIAL],
        verdict=None,
        force_verdict=None,
        stub_confidence_override=None,
        image_uri=None,
        expression_uri=None,
    )
    state.update(overrides)
    return state


def test_stub_path_produces_one_synthetic_claim_and_targets_critic():
    state = _base_state()
    result = spatial_node(state)

    envelope = result["history"][0]
    assert envelope.from_agent == AgentName.SPATIAL
    assert envelope.to_agent == AgentName.CRITIC
    claims = [SpatialClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert len(claims) == 1
    assert 0.0 <= envelope.confidence <= 1.0


def test_stub_confidence_override_is_honored():
    state = _base_state(stub_confidence_override={AgentName.SPATIAL: 0.05})
    result = spatial_node(state)
    assert result["history"][0].confidence == 0.05


def test_retry_after_veto_reports_higher_confidence():
    from nexus_agent.shared.schemas import MessageEnvelope, Verdict

    run_id, task_id, trace_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    veto_message = MessageEnvelope(
        run_id=run_id,
        task_id=task_id,
        from_agent=AgentName.CRITIC,
        to_agent=AgentName.SPATIAL,
        payload={"verdict": Verdict.VETO.value, "objection": "low confidence"},
        confidence=0.9,
        trace_id=trace_id,
    )
    state = _base_state(run_id=run_id, task_id=task_id, trace_id=trace_id, history=[veto_message])

    result = spatial_node(state)
    assert result["history"][0].confidence > 0.5  # acted on the objection, not just received it


def _synthetic_adata(n_cells: int = 12, n_genes: int = 10) -> AnnData:
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(5, size=(n_cells, n_genes)).astype(np.float32),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)]),
    )
    adata.obsm["spatial"] = rng.random((n_cells, 2)) * 100
    return adata


def test_real_path_computes_niche_claims_per_cell(monkeypatch):
    adata = _synthetic_adata()
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    state = _base_state(expression_uri="s3://fake-bucket/expr.h5ad")
    result = spatial_node(state)

    envelope = result["history"][0]
    claims = [SpatialClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert len(claims) == adata.n_obs
    assert {c.cell_id for c in claims} == set(adata.obs_names)
    assert all(c.niche_label.startswith("niche_") for c in claims)
    assert all("nhood_enrichment_zscore" in c.supporting_stat for c in claims)
    assert any("squidpy.gr.spatial_autocorr" in line for line in envelope.payload["reasoning"])


def test_real_path_routes_to_biology_when_in_plan(monkeypatch):
    adata = _synthetic_adata()
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    state = _base_state(
        expression_uri="s3://fake-bucket/expr.h5ad",
        subtask_plan=[AgentName.ANALYST, AgentName.SPATIAL, AgentName.BIOLOGY],
    )
    result = spatial_node(state)
    assert result["history"][0].to_agent == AgentName.BIOLOGY


def test_real_path_derives_spatial_coords_from_vision_when_missing(monkeypatch):
    n_cells = 5
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(5, size=(n_cells, 6)).astype(np.float32),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)]),
    )
    assert "spatial" not in adata.obsm
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    from nexus_agent.shared.schemas import MessageEnvelope

    run_id, task_id, trace_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    vision_message = MessageEnvelope(
        run_id=run_id,
        task_id=task_id,
        from_agent=AgentName.VISION,
        to_agent=AgentName.ANALYST,
        payload={"cells": [{"centroid_xy": (float(i), float(i)), "cell_id": f"vc{i}"} for i in range(n_cells)]},
        confidence=0.8,
        trace_id=trace_id,
    )
    state = _base_state(
        run_id=run_id,
        task_id=task_id,
        trace_id=trace_id,
        history=[vision_message],
        expression_uri="s3://fake-bucket/expr.h5ad",
        subtask_plan=[AgentName.VISION, AgentName.ANALYST, AgentName.SPATIAL],
    )

    result = spatial_node(state)
    claims = result["history"][0].payload["claims"]
    assert len(claims) == n_cells


def test_real_path_without_any_coordinates_fails_with_an_actionable_error(monkeypatch):
    """Expression-only, no obsm['spatial'], no Vision cells: there is no
    tissue geometry to analyse, and the failure should say so rather than
    surface Squidpy's internal KeyError.
    """
    adata = _synthetic_adata()
    del adata.obsm["spatial"]
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    with pytest.raises(ValueError, match="no obsm\\['spatial'\\] coordinates and no image"):
        spatial_node(_base_state(expression_uri="s3://fake-bucket/expr.h5ad"))


def test_morans_i_finds_a_spatial_gene_wherever_it_sits_in_the_gene_list(monkeypatch):
    """Moran's I used to be computed for only the first 20 genes in file
    order, so a real spatially variable gene later in the list was never
    tested. Put one at column 35 of 40 and require it to be reported first.
    """
    rng = np.random.default_rng(0)
    n_cells, n_genes, patterned = 60, 40, 35
    coords = rng.random((n_cells, 2)) * 100
    counts = rng.poisson(5, size=(n_cells, n_genes)).astype(np.float32)
    counts[:, patterned] = rng.poisson(1 + coords[:, 0])  # a smooth left-to-right gradient
    adata = AnnData(
        X=counts,
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    envelope = spatial_node(_base_state(expression_uri="s3://fake-bucket/expr.h5ad"))["history"][0]

    stat = envelope.payload["claims"][0]["supporting_stat"]
    assert stat["moran_i_top_gene"]["gene"] == f"GENE{patterned}"
    assert len(stat["moran_i_top_genes"]) == 10
    assert any(f"GENE{patterned}" in line and "Moran's I" in line for line in envelope.payload["reasoning"])


def _structured_adata(n_regions: int = 3, n_per_region: int = 30) -> AnnData:
    rng = np.random.default_rng(3)
    n_genes = 10 * n_regions
    blocks, coords = [], []
    for r in range(n_regions):
        x = rng.poisson(3, size=(n_per_region, n_genes)).astype(np.float32)
        x[:, 10 * r : 10 * r + 10] += 25
        blocks.append(x)
        coords.append(rng.random((n_per_region, 2)) * 10 + np.array([r * 100.0, 0.0]))
    adata = AnnData(
        X=np.vstack(blocks),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_regions * n_per_region)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(n_genes)]),
    )
    adata.obsm["spatial"] = np.vstack(coords)
    return adata


def test_niche_analysis_reports_domains_markers_stability_and_controls(monkeypatch, _no_object_store):
    adata = _structured_adata()
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    envelope = spatial_node(_base_state(expression_uri="s3://fake-bucket/expr.h5ad"))["history"][0]
    analysis = envelope.payload["analysis"]

    assert analysis["n_niches"] == 3  # chosen from the data, not fixed at 4
    assert analysis["spatially_structured"] is True
    assert analysis["stability_ari"] > 0.9
    assert len(analysis["niches"]) == 3
    for niche in analysis["niches"]:
        assert niche["markers"], "every program-defined niche has markers"
        assert all(m["padj"] < 0.05 and 0.0 <= m["stability"] <= 1.0 for m in niche["markers"])
        assert 0.0 <= niche["confidence"] <= 1.0
    assert analysis["map_uri"].startswith("s3://fake/spatial/")
    assert any(data.startswith(b"\x89PNG") for data in _no_object_store.values())
    assert any("ligand-receptor analysis unavailable" in line for line in envelope.payload["reasoning"])
    # Clean, contiguous niches sit at the top of the calibrated range, which
    # ends near 0.73: on real data even such niches match published labels
    # about that often (analysis/spatial_domains.py::NICHE_CALIBRATION).
    assert envelope.confidence > 0.68


def test_sections_are_analysed_separately(monkeypatch):
    adata = _structured_adata()
    adata.obs["batch"] = ["s1", "s2"] * (adata.n_obs // 2)
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata)

    envelope = spatial_node(_base_state(expression_uri="s3://fake-bucket/expr.h5ad"))["history"][0]

    assert envelope.payload["analysis"]["n_sections"] == 2
    assert any("graph built per section" in line for line in envelope.payload["reasoning"])
    assert any("co_occurrence skipped" in line for line in envelope.payload["reasoning"])


def test_spatial_retries_a_veto_with_coarser_niches_and_is_gated_on_their_stability(monkeypatch):
    from nexus_agent.agents import spatial as module
    from nexus_agent.analysis import spatial_domains

    rng = np.random.default_rng(0)
    x = rng.poisson(5, size=(120, 20)).astype(np.float32)
    x[:60, :10] += 60
    x[60:, 10:] += 60
    adata = AnnData(X=x, obs=pd.DataFrame(index=[f"cell_{i}" for i in range(120)]))
    adata.obsm["spatial"] = rng.random((120, 2)) * 10 + np.repeat([[0], [1000]], 60, axis=0)
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata.copy())
    used = []
    real = spatial_domains.detect_domains

    def detect(adata, *, resolution, **kwargs):
        used.append(resolution)
        result = real(adata, resolution=resolution, **kwargs)
        result.domain_stability = {d: 0.2 for d in result.domain_stability}
        return result

    monkeypatch.setattr(spatial_domains, "detect_domains", detect)
    state = _base_state(expression_uri="s3://fake-bucket/expr.h5ad")
    assert spatial_node(state)["history"][0].confidence == pytest.approx(0.2)
    monkeypatch.setattr(module, "is_retry_after_veto", lambda state, agent: True)
    spatial_node(state)
    assert used == [spatial_domains.DOMAIN_RESOLUTION, spatial_domains.COARSE_DOMAIN_RESOLUTION]
