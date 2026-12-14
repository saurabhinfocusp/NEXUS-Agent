"""Vision Specialist Agent (Constitution Art. III §1, Art. XII §2).

Owns all image-derived evidence: segmentation, morphological feature
extraction, and image encoding. For Visium-family data whose spots are
registered to the image (Space Ranger scale factors), it embeds the patch
under each spot instead of segmenting cells (`vision/spots.py`), so fusion
gets one morphology vector per expression row. When `state["image_uri"]` is set, this runs
the real model stack (CellPose segmentation + the configured embedder --
OmiCLIP by default, VGG16 or DINOv2 -- `vision/segmentation.py`,
`vision/embedding.py::get_embedder`); otherwise it
falls back to the Phase 0/1 single-synthetic-cell stub, so fast/unit tests
stay Docker- and model-free.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from nexus_agent.agents.common import build_envelope, resolve_stub_confidence
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName
from nexus_agent.shared.versioning import stamp
from nexus_agent.vision.embedding import EMBEDDING_DIM


# Reported only when the segmenter exposes no probability map to measure
# from (see vision/segmentation.py::segment_cells_with_probability). New
# engineering value, not an Article XII number.
UNMEASURED_SEGMENTATION_CONFIDENCE = 0.5


class VisionCellRecord(BaseModel):
    """Per-cell Vision output contract (Art. XII §2)."""

    cell_id: str
    centroid_xy: tuple[float, float]
    mask_polygon: list[tuple[float, float]]
    embedding_vector: list[float] = Field(min_length=EMBEDDING_DIM, max_length=EMBEDDING_DIM)
    embedding_model_version: str


def _stub_cell_record() -> VisionCellRecord:
    """One synthetic cell -- used when no real image is provided, so
    downstream nodes and fast tests have something contract-valid to
    consume without paying for segmentation/embedding.
    """
    return VisionCellRecord(
        cell_id="stub-cell-0",
        centroid_xy=(0.0, 0.0),
        mask_polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        embedding_vector=[0.0] * EMBEDDING_DIM,
        embedding_model_version="stub-0.1.0",
    )


def _segment_and_embed(image_uri: str, image: np.ndarray | None = None) -> tuple[list[VisionCellRecord], dict[str, float], float, list[str]]:
    """Real Phase 3 path: fetch the image from object storage, segment with
    CellPose, embed every cell crop in one batch with the configured
    embedder (Art. XII §2 as amended in v1.3), and build real
    VisionCellRecords.
    """
    from nexus_agent.data.object_store import get_array
    from nexus_agent.vision.embedding import get_embedder
    from nexus_agent.vision.segmentation import (
        cell_confidences,
        cells_from_mask,
        crop_patch,
        segment_cells_with_probability,
    )

    if image is None:
        image = get_array(image_uri)
    label_mask, cell_probability = segment_cells_with_probability(image)
    cell_infos = cells_from_mask(label_mask)

    if not cell_infos:
        return [], {}, 0.05, [f"CellPose found no cells in {image_uri}"]

    # Segmentation and embedding are each minutes on CPU: honour a kill
    # switch engaged in between instead of embedding anyway.
    from nexus_agent.governance.guard import raise_if_halted

    raise_if_halted()
    embedder = get_embedder()
    embeddings = embedder.embed_patches([crop_patch(image, info["bbox"]) for info in cell_infos])
    records = [
        VisionCellRecord(
            cell_id=info["cell_id"],
            centroid_xy=info["centroid_xy"],
            mask_polygon=info["mask_polygon"],
            embedding_vector=embedding.tolist(),
            embedding_model_version=embedder.model_version,
        )
        for info, embedding in zip(cell_infos, embeddings)
    ]

    reasoning = [f"CellPose segmented {len(records)} cell(s) from {image_uri}", f"embedded via {embedder.model_version}"]
    if cell_probability is None:
        per_cell: dict[str, float] = {}
        confidence = UNMEASURED_SEGMENTATION_CONFIDENCE
        reasoning.append(
            "CellPose returned no cell-probability map, so segmentation confidence was not measured; "
            f"reporting the fixed fallback {UNMEASURED_SEGMENTATION_CONFIDENCE}"
        )
    else:
        per_cell = cell_confidences(label_mask, cell_probability)
        values = np.array([per_cell[r.cell_id] for r in records])
        confidence = float(values.mean())
        reasoning.append(
            f"segmentation confidence = mean CellPose cell probability inside each mask: "
            f"mean {confidence:.2f}, min {values.min():.2f} across {len(values)} cell(s)"
        )
    return records, per_cell, confidence, reasoning


def _spot_geometry(state: RunState, image: np.ndarray):
    """Spot registration for Visium-family data (`vision/spots.py`), or None
    when there is no expression file, it isn't spot-based, or the spots
    would be too coarse in this image to carry morphology."""
    expression_uri = state.get("expression_uri")
    if not expression_uri:
        return None, None
    from nexus_agent.data.object_store import get_anndata
    from nexus_agent.vision.spots import MIN_SPOT_DIAMETER_PX, spot_geometry

    adata = get_anndata(expression_uri)
    geometry = spot_geometry(adata, image.shape)
    if geometry is None or geometry.diameter_px < MIN_SPOT_DIAMETER_PX:
        return None, geometry
    return adata, geometry


def _embed_spots(image: np.ndarray, image_uri: str, adata, geometry):
    """Spot-level path: the patch under each registered spot, embedded and
    keyed by the spot's obs name so Analyst fuses 1:1 with expression.
    Per-spot confidence is the share of the patch that is tissue."""
    from nexus_agent.governance.guard import raise_if_halted
    from nexus_agent.vision.embedding import get_embedder
    from nexus_agent.vision.spots import spot_patches, spot_tissue_fraction, square_polygon, tissue_mask

    tissue = spot_tissue_fraction(tissue_mask(image), geometry)
    raise_if_halted()
    embedder = get_embedder()
    embeddings = embedder.embed_patches(spot_patches(image, geometry))
    records = [
        VisionCellRecord(
            cell_id=str(obs_name),
            centroid_xy=(float(x), float(y)),
            mask_polygon=square_polygon(float(x), float(y), geometry.diameter_px),
            embedding_vector=embedding.tolist(),
            embedding_model_version=embedder.model_version,
        )
        for obs_name, (x, y), embedding in zip(adata.obs_names, geometry.centres_xy, embeddings)
    ]
    per_spot = {r.cell_id: float(t) for r, t in zip(records, tissue)}
    confidence = float(tissue.mean())
    reasoning = [
        f"spot-level Vision: {len(records)} spot patch(es) of {geometry.diameter_px:.0f} px from {image_uri} "
        f"({geometry.image_level} image, scale {geometry.scale:.4g} from Space Ranger's scale factors); "
        "spots are registered to the image by the platform's fiducial alignment, which is not re-measured here",
        f"embedded via {embedder.model_version}",
        f"confidence = share of each spot's patch that is tissue (Otsu): mean {confidence:.2f}, "
        f"{(tissue < 0.5).mean():.0%} of spots under half tissue",
    ]
    return records, per_spot, confidence, reasoning, {
        "mode": "spots", "image_level": geometry.image_level, "scale": geometry.scale,
        "spot_diameter_px": geometry.diameter_px, "registration": "space_ranger_scalefactors",
    }


def vision_node(state: RunState) -> dict:
    to_agent = AgentName.ANALYST if AgentName.ANALYST in state["subtask_plan"] else AgentName.CRITIC
    image_uri = state.get("image_uri")
    resolution = None

    if image_uri:
        from nexus_agent.data.object_store import get_array

        image = get_array(image_uri)
        adata, geometry = _spot_geometry(state, image)
        if adata is not None:
            cells, cell_confidence, confidence, reasoning, resolution = _embed_spots(image, image_uri, adata, geometry)
        else:
            cells, cell_confidence, confidence, reasoning = _segment_and_embed(image_uri, image)
            if geometry is not None:
                reasoning.insert(0, f"spots are {geometry.diameter_px:.1f} px across in this image, too coarse to embed; "
                                    "segmented cells instead")
    else:
        cells = [_stub_cell_record()]
        cell_confidence = {}
        confidence, reasoning = resolve_stub_confidence(state, AgentName.VISION, default=0.5, retry_confidence=0.6)

    envelope = build_envelope(
        state,
        from_agent=AgentName.VISION,
        to_agent=to_agent,
        payload={
            "component_version": stamp(AgentName.VISION).model_dump(mode="json"),
            "cells": [cell.model_dump(mode="json") for cell in cells],
            # Per-cell segmentation confidence, keyed by cell_id. Kept beside
            # `cells` rather than inside each record: the per-cell record is
            # Art. XII §2's fixed output contract.
            "cell_confidence": cell_confidence,
            # {"mode": "spots", ...} when `cells` are registered Visium spots
            # keyed by obs name; absent for segmented cells.
            **({"resolution": resolution} if resolution else {}),
            "reasoning": reasoning,
        },
        confidence=confidence,
    )
    return {"history": [envelope]}
