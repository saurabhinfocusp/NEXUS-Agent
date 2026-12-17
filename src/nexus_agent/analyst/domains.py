"""Spatial-domain assignment on the fused representation (Constitution
Art. III §1, Art. XII §3: "cell typing and domain assignment consume only
this fused representation").

Unsupervised. With the spatial graph (what Analyst passes), domains are the
Spatial agent's clustering applied to the fused embeddings: BANKSY-style
features (each cell's embedding beside its neighbours' mean) and Louvain
communities (`analysis/spatial_domains.py::cluster_domains`), so Analyst's
fused domains and Spatial's expression niches are found the same way. The
KMeans-with-silhouette-chosen-k it replaces picked 2 domains on 17 of the 25
image-benchmark sections, and on one scored ARI 0.00 where Louvain on the
same features scored 0.98 (examples_out/fusion_domains_eval.json). Without
the graph, or with fewer than 3 x `N_NEIGHBORS` cells (a 15-neighbour
graph over a few dozen cells is nearly complete, so Louvain finds one
community), the KMeans path remains and the reasoning says why.

Each cell's confidence is its own silhouette coefficient, on the features
the clustering used, rescaled from [-1, 1] to [0, 1] -- how much closer
the cell sits to its own domain than to the nearest other one. That makes
the confidence a measured property of the assignment (Art. II Principle 4:
"the system must know what it doesn't know"), not a constant: a cell on a
domain boundary scores near 0.5, a misfit below it.

What this is not: a validated domain caller. Art. XII §7's ARI >= 0.70
against expert annotation has not been measured, and the labels
(`domain_0`, ...) are cluster ids, not anatomical names. The clustering
choices are engineering choices, not Article XII numbers.
"""

from __future__ import annotations

import numpy as np

MIN_CELLS_FOR_DOMAINS = 6
MAX_DOMAINS = 6
# Used for a cell whose domain could not be assessed at all (too few cells
# to cluster). Mid-scale on purpose: "unknown", not "confident".
UNASSESSED_CONFIDENCE = 0.5


def assign_domains(fused: np.ndarray, adjacency=None) -> tuple[list[str | None], np.ndarray, list[str]]:
    """`fused`: (n_cells, fused_dim); `adjacency`: the cells' spatial k-NN
    graph (`adata.obsp["spatial_connectivities"]`), row-aligned. Returns
    `(labels, confidences, reasoning)`; `labels[i]` is None when no domain
    could be assigned. Deterministic for a given input.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples

    n_cells = fused.shape[0]
    unassessed = ([None] * n_cells, np.full(n_cells, UNASSESSED_CONFIDENCE))
    if n_cells < MIN_CELLS_FOR_DOMAINS:
        return (
            *unassessed,
            [f"{n_cells} cell(s) is too few to cluster into spatial domains (need >= {MIN_CELLS_FOR_DOMAINS}); none assigned"],
        )
    if np.allclose(fused, fused[0]):
        return (*unassessed, ["fused embeddings are identical across cells; no spatial domains assigned"])

    from nexus_agent.analysis.spatial_domains import N_NEIGHBORS

    small = n_cells < 3 * N_NEIGHBORS
    if adjacency is not None and not small:
        return _louvain_domains(fused, adjacency)

    best: tuple[float, int, np.ndarray, np.ndarray] | None = None
    for k in range(2, min(MAX_DOMAINS, n_cells - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(fused)
        if len(set(labels)) < 2:
            continue
        per_cell = silhouette_samples(fused, labels)
        score = float(per_cell.mean())
        if best is None or score > best[0]:
            best = (score, k, labels, per_cell)

    if best is None:
        return (*unassessed, ["KMeans found no multi-cluster structure in the fused embeddings; no spatial domains assigned"])

    score, k, labels, per_cell = best
    confidences = np.clip((per_cell + 1.0) / 2.0, 0.0, 1.0)
    reasoning = [
        f"assigned {k} spatial domain(s) by KMeans over the fused representation "
        f"(k chosen by mean silhouette = {score:.2f}); per-cell confidence is the cell's own "
        "silhouette rescaled to [0, 1]"
        + (
            f" -- KMeans because {n_cells} cells are too few for Louvain's {N_NEIGHBORS}-neighbour graph"
            if adjacency is not None
            else ""
        )
    ]
    return [f"domain_{int(label)}" for label in labels], confidences, reasoning


def _louvain_domains(fused: np.ndarray, adjacency) -> tuple[list[str | None], np.ndarray, list[str]]:
    from sklearn.metrics import silhouette_samples

    from nexus_agent.analysis.spatial_domains import FUSED_SPATIAL_WEIGHT, augmented_features, cluster_domains

    n_cells = fused.shape[0]
    features = augmented_features(fused, adjacency, spatial_weight=FUSED_SPATIAL_WEIGHT)
    labels = np.asarray(cluster_domains(features))
    k = len(set(labels.tolist()))
    if k < 2:
        return (
            [None] * n_cells,
            np.full(n_cells, UNASSESSED_CONFIDENCE),
            ["Louvain found a single community in the fused embeddings; no spatial domains assigned"],
        )
    per_cell = silhouette_samples(features, labels)
    confidences = np.clip((per_cell + 1.0) / 2.0, 0.0, 1.0)
    reasoning = [
        f"assigned {k} spatial domain(s) by Louvain over the fused representation with each cell's "
        f"spatial neighbours' mean beside it (spatial weight {FUSED_SPATIAL_WEIGHT}; the Spatial agent's "
        f"community detection), mean silhouette {per_cell.mean():.2f}; per-cell confidence is the cell's own "
        "silhouette rescaled to [0, 1]"
    ]
    return [f"domain_{int(label)}" for label in labels], confidences, reasoning
