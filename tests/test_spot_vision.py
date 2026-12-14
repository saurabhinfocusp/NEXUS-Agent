"""Spot-level Vision (vision/spots.py, agents/vision.py): Visium spots are
registered to the image through Space Ranger's scale factors, and Vision
embeds one patch per spot keyed by the spot's obs name."""

from __future__ import annotations

import uuid

import anndata as ad
import numpy as np
import pytest

from nexus_agent.vision.embedding import EMBEDDING_DIM
from nexus_agent.vision.spots import spot_geometry, spot_patches, spot_tissue_fraction, tissue_mask

HIRES = 0.1


def _visium(n=30, seed=0):
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(rng.poisson(2, size=(n, 20)).astype(np.float32))
    adata.obs_names = [f"spot-{i}" for i in range(n)]
    # full-resolution pixels, tissue in the image's left half
    adata.obsm["spatial"] = np.c_[rng.uniform(200, 4500, n), rng.uniform(200, 9500, n)]
    adata.uns["spatial"] = {"lib": {"scalefactors": {
        "tissue_hires_scalef": HIRES, "tissue_lowres_scalef": 0.03, "spot_diameter_fullres": 150.0,
    }}}
    return adata


def _image():
    image = np.full((1000, 1000, 3), 240, dtype=np.uint8)  # bright slide
    image[:, :500] = 120  # dark tissue on the left
    return image


def test_geometry_picks_the_scale_that_fits_the_image():
    adata = _visium()
    g = spot_geometry(adata, (1000, 1000, 3))
    assert g.image_level == "hires" and g.diameter_px == pytest.approx(15.0)
    assert np.allclose(g.centres_xy, adata.obsm["spatial"] * HIRES)
    assert spot_geometry(adata, (10000, 10000, 3)).image_level == "fullres"


def test_geometry_needs_scale_factors():
    adata = _visium()
    del adata.uns["spatial"]
    assert spot_geometry(adata, (1000, 1000, 3)) is None


def test_patches_are_spot_sized_even_at_the_border_and_tissue_fraction_follows_the_tissue():
    adata = _visium()
    adata.obsm["spatial"][0] = [0.0, 0.0]  # a spot on the corner
    g = spot_geometry(adata, (1000, 1000, 3))
    patches = spot_patches(_image(), g)
    assert len(patches) == adata.n_obs and {p.shape for p in patches} == {(16, 16, 3)}
    tissue = spot_tissue_fraction(tissue_mask(_image()), g)
    assert (tissue[1:] > 0.9).all()  # every spot sits over the dark half
    fluorescence = np.full((100, 100), 10, dtype=np.uint8)  # dark slide, bright tissue
    fluorescence[20:80, 20:80] = 200
    bright = tissue_mask(fluorescence)
    assert bright[20:80, 20:80].all() and bright.sum() == 60 * 60


class _FakeEmbedder:
    model_version = "fake-embedder-1"

    def embed_patches(self, patches):
        return np.stack([np.r_[p.mean(), np.zeros(EMBEDDING_DIM - 1)] for p in patches])


def test_vision_node_embeds_one_patch_per_spot_keyed_by_obs_name(monkeypatch):
    from nexus_agent.agents import vision
    from nexus_agent.data import object_store
    from nexus_agent.shared.schemas import AgentName
    from nexus_agent.vision import embedding

    adata = _visium()
    monkeypatch.setattr(object_store, "get_array", lambda uri: _image())
    monkeypatch.setattr(object_store, "get_anndata", lambda uri: adata.copy())
    monkeypatch.setattr(embedding, "get_embedder", lambda: _FakeEmbedder())
    state = {
        "run_id": uuid.uuid4(), "task_id": uuid.uuid4(), "trace_id": uuid.uuid4(), "history": [],
        "subtask_plan": [AgentName.VISION, AgentName.ANALYST],
        "image_uri": "s3://fake/image.npy", "expression_uri": "s3://fake/expression.h5ad",
    }
    payload = vision.vision_node(state)["history"][0].payload
    assert payload["resolution"]["mode"] == "spots"
    assert [c["cell_id"] for c in payload["cells"]] == list(adata.obs_names)
    assert payload["cells"][3]["centroid_xy"] == pytest.approx(tuple(adata.obsm["spatial"][3] * HIRES))
    assert set(payload["cell_confidence"]) == set(adata.obs_names)


def test_vision_node_segments_cells_when_the_data_are_not_spot_based(monkeypatch):
    from nexus_agent.agents import vision
    from nexus_agent.data import object_store
    from nexus_agent.shared.schemas import AgentName

    adata = _visium()
    del adata.uns["spatial"]
    monkeypatch.setattr(object_store, "get_array", lambda uri: _image())
    monkeypatch.setattr(object_store, "get_anndata", lambda uri: adata)
    called = {}
    monkeypatch.setattr(vision, "_segment_and_embed", lambda uri, image: called.setdefault("cellpose", ([], {}, 0.05, [])))
    state = {
        "run_id": uuid.uuid4(), "task_id": uuid.uuid4(), "trace_id": uuid.uuid4(), "history": [],
        "subtask_plan": [AgentName.VISION, AgentName.ANALYST],
        "image_uri": "s3://fake/image.npy", "expression_uri": "s3://fake/expression.h5ad",
    }
    payload = vision.vision_node(state)["history"][0].payload
    assert "cellpose" in called and "resolution" not in payload
