"""Multimodal fusion (Constitution Art. V, Art. XII §3).

"Morphological image features and spatial gene-expression profiles must be
fused into a unified per-cell representation ... before any cell-type or
spatial-domain assignment is finalized." Node features are
`concat(morphology_embedding, expression_pca[50])`, edges are the spatial
k-NN graph (`analyst/ingestion.py::spatial_knn_graph`), and the network is
2 transformer layers with 4 attention heads emitting a 128-dim fused
per-cell representation.

`GraphFusionTransformer` is hand-rolled PyTorch (`nn.TransformerEncoder`
with attention masked to the k-NN adjacency), not `torch_geometric` -- see
ROADMAP.md's Phase 3 scope notes for why. Its weights are randomly
initialized (no training data/checkpoint exists yet): this proves the
Art. XII §3 architecture is implemented correctly, not that fusion quality
has been validated -- that's future work once there's a training signal.
"""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import torch
from pydantic import BaseModel, Field
from torch import nn

from nexus_agent.analyst.ingestion import expression_pca

FUSED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2


class FusedCellRecord(BaseModel):
    """Per-cell fused representation, with provenance pointers back to both
    source modalities (Art. V §2) so downstream explanations are traceable.
    """

    cell_id: str
    fused_embedding: list[float] = Field(min_length=FUSED_DIM, max_length=FUSED_DIM)
    source_image_region: dict[str, Any]
    source_expression_profile: dict[str, Any]


class GraphFusionTransformer(nn.Module):
    """`centre_per_section`: subtract the section's mean node features
    before the input projection, so the network sees each spot relative to
    its own tissue section rather than to every section it was trained on
    (stain, species and batch offsets drop out). A pretrained base records
    whether it was trained this way (`analyst/pretrain.py`).

    `input_mean`/`input_scale` (buffers, identity by default) standardize
    each input feature after centring: OmiCLIP's unit-length latent varies
    ~0.01 per dimension within a section, expression PCs ~0.5-2, so unscaled
    the image barely reaches the network. `hidden_morphology`/
    `hidden_expression` (learned) stand in for a modality hidden in
    masked-reconstruction training, so a hidden value is not mistaken for
    one at the section mean; nothing is hidden at inference."""

    def __init__(self, morphology_dim: int = 1024, expression_pca_dim: int = 50, centre_per_section: bool = False) -> None:
        super().__init__()
        self.centre_per_section = centre_per_section
        self.morphology_dim = morphology_dim
        width = morphology_dim + expression_pca_dim
        # Zeros/ones: no RNG is drawn, so seeded initialization is unchanged.
        self.register_buffer("input_mean", torch.zeros(width))
        self.register_buffer("input_scale", torch.ones(width))
        self.hidden_morphology = nn.Parameter(torch.zeros(morphology_dim))
        self.hidden_expression = nn.Parameter(torch.zeros(expression_pca_dim))
        self.input_proj = nn.Linear(morphology_dim + expression_pca_dim, FUSED_DIM)
        layer = nn.TransformerEncoderLayer(d_model=FUSED_DIM, nhead=NUM_HEADS, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=NUM_LAYERS)

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        section_mean: torch.Tensor | None = None,
        hide_morphology: torch.Tensor | None = None,
        hide_expression: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`node_features`: (N, morphology_dim+expression_pca_dim).
        `adjacency`: (N, N) bool, True where an edge (or self-loop) exists.
        Returns (N, FUSED_DIM).

        With `centre_per_section`, `section_mean` (the section's mean node
        features) is subtracted first; it defaults to the mean over the N
        nodes given, right when they are the whole section. A caller that
        runs the network on part of a section -- SHAP, one cell at a time --
        must pass it.

        `hide_morphology`/`hide_expression`: (N,) bool, training only --
        those nodes' modality is replaced by the learned hidden marker.
        """
        if self.centre_per_section:
            if section_mean is None:
                if node_features.shape[0] < 2:
                    raise ValueError("a section-centred fusion base needs the section's mean features for one node")
                section_mean = node_features.mean(dim=0)
            node_features = node_features - section_mean.to(node_features)
        node_features = (node_features - self.input_mean) / self.input_scale
        if hide_morphology is not None or hide_expression is not None:
            morphology, expression = node_features[:, : self.morphology_dim], node_features[:, self.morphology_dim :]
            if hide_morphology is not None:
                morphology = torch.where(hide_morphology[:, None], self.hidden_morphology, morphology)
            if hide_expression is not None:
                expression = torch.where(hide_expression[:, None], self.hidden_expression, expression)
            node_features = torch.cat([morphology, expression], dim=1)
        projected = self.input_proj(node_features).unsqueeze(0)  # (1, N, FUSED_DIM)
        mask = torch.zeros(adjacency.shape, dtype=projected.dtype, device=projected.device)
        mask = mask.masked_fill(~adjacency, float("-inf"))
        fused = self.encoder(projected, mask=mask)
        return fused.squeeze(0)


def fuse(
    vision_cells: list,
    adata: ad.AnnData,
    *,
    expression_pca_dim: int = 50,
    model: GraphFusionTransformer | None = None,
    expression_features: np.ndarray | None = None,
) -> list[FusedCellRecord]:
    """`vision_cells` (VisionCellRecord-like, with `.cell_id`/`.embedding_vector`
    or the equivalent dict keys) must be 1:1 row-aligned with `adata.obs`.
    `adata` must already have `spatial_knn_graph()` applied (Art. XII §3's
    k-NN edges live in `adata.obsp["spatial_connectivities"]`).

    `expression_features` ((n_cells, expression_pca_dim)) replaces the
    default per-sample PCA. A pretrained `model` must be given the features
    of the projector it was trained with (`analyst/pretrain.py`) -- a PCA
    refitted on this sample would be a different coordinate system.
    """
    if adata.n_obs != len(vision_cells):
        raise ValueError(f"vision_cells ({len(vision_cells)}) and adata.obs ({adata.n_obs}) must be 1:1 aligned")

    def _get(cell, key):
        return getattr(cell, key) if hasattr(cell, key) else cell[key]

    morphology = np.stack([np.asarray(_get(c, "embedding_vector"), dtype=np.float64) for c in vision_cells])
    if expression_features is None:
        pca = expression_pca(adata, n_comps=expression_pca_dim)
    else:
        pca = np.asarray(expression_features, dtype=np.float64)
        if pca.shape != (adata.n_obs, expression_pca_dim):
            raise ValueError(
                f"expression_features has shape {pca.shape}, expected ({adata.n_obs}, {expression_pca_dim})"
            )
    node_features = torch.tensor(np.concatenate([morphology, pca], axis=1), dtype=torch.float32)

    adjacency_sparse = adata.obsp["spatial_connectivities"]
    adjacency = torch.tensor(np.asarray(adjacency_sparse.todense()) > 0)
    adjacency.fill_diagonal_(True)  # every cell attends to itself

    model = model or GraphFusionTransformer(morphology_dim=morphology.shape[1], expression_pca_dim=expression_pca_dim)
    model.eval()
    with torch.inference_mode():
        fused = model(node_features, adjacency)

    records = []
    for i, cell in enumerate(vision_cells):
        cell_id = _get(cell, "cell_id")
        records.append(
            FusedCellRecord(
                cell_id=cell_id,
                fused_embedding=fused[i].tolist(),
                source_image_region={"cell_id": cell_id, "centroid_xy": list(_get(cell, "centroid_xy"))},
                source_expression_profile={"obs_name": str(adata.obs_names[i])},
            )
        )
    return records
