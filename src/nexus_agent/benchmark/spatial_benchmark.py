"""Benchmark of the expression-side analysis against published annotations
(Art. VIII §1: claims about a platform need measurements on it).

Runs exactly the code the agents run (`analysis/`), on the five Squidpy
datasets, each subsampled the same way `scripts/run_example.py` does, and
scores it against the label each dataset ships with:

- **Spatial domains** (`analysis/spatial_domains.py`) vs the published
  label: adjusted Rand index (ARI) and normalized mutual information (NMI),
  plus bootstrap stability and neighbour coherence against the
  shuffled-coordinate control.
- **The previous method** (KMeans, k = 4, on expression PCs only) scored the
  same way, so every number has a before/after.
- **Cell-type annotation** (`analysis/annotation.py::annotate_cells`):
  ARI of its clusters vs the label, share of cells named, and -- where the
  published labels map onto the marker list's names (MERFISH) -- accuracy
  of the names themselves.

The labels differ in kind: MERFISH/Slide-seqV2/seqFISH label cell types,
the two Visium sets label regions (`Cortex_1`, `Hippocampus`, ...). Domain
ARI is the meaningful score against region labels, cluster ARI against
cell-type labels; both are reported for every dataset.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

DATASETS: dict[str, dict] = {
    "merfish": {"label": "Cell_class", "tissue": "brain", "label_kind": "cell type"},
    "seqfish": {"label": "celltype_mapped_refined", "tissue": None, "label_kind": "cell type"},
    "slideseqv2": {"label": "cluster", "tissue": "brain", "label_kind": "cell type"},
    "visium_hne_adata": {"label": "cluster", "tissue": "brain", "label_kind": "region"},
    "visium_fluo_adata": {"label": "cluster", "tissue": "brain", "label_kind": "region"},
}

# Published MERFISH classes (Moffitt et al., Science 2018) -> the marker
# list's names. Oligodendrocyte maturation stages are scored as one lineage;
# "Ambiguous" cells are excluded.
MERFISH_LABEL_MAP = {
    "Inhibitory": {"Inhibitory neuron"},
    "Excitatory": {"Excitatory neuron"},
    "Astrocyte": {"Astrocyte"},
    "Microglia": {"Microglia"},
    "Ependymal": {"Ependymal"},
    "Pericytes": {"Pericyte"},
    "Endothelial 1": {"Endothelial"},
    "Endothelial 2": {"Endothelial"},
    "Endothelial 3": {"Endothelial"},
}
OLIGODENDROCYTE_LINEAGE = {"Oligodendrocyte", "Oligodendrocyte precursor"}


def _label_matches(published: str, called: str | None) -> bool | None:
    """True/False for a scoreable MERFISH cell, None when not scoreable."""
    if published == "Ambiguous" or called is None:
        return None
    if published.startswith("OD "):
        return called in OLIGODENDROCYTE_LINEAGE
    expected = MERFISH_LABEL_MAP.get(published)
    return None if expected is None else called in expected


def _load(name: str, data_dir: Path, max_cells: int, seed: int):
    import anndata as ad

    adata = ad.read_h5ad(data_dir / f"{name}.h5ad")
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    elif adata.raw is not None and adata.raw.n_vars == adata.n_vars:
        adata.X = adata.raw.X.copy()
    elif adata.raw is not None and set(adata.var_names) <= set(adata.raw.var_names):
        adata.X = adata.raw[:, adata.var_names].X.copy()
    if max_cells and adata.n_obs > max_cells:
        rng = np.random.default_rng(seed)
        adata = adata[np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))].copy()
    return adata


def _old_method_labels(adata) -> np.ndarray:
    """The Spatial agent's previous niche call: KMeans k=4 on expression PCs."""
    from sklearn.cluster import KMeans

    from nexus_agent.analysis.spatial_domains import _pcs

    return KMeans(n_clusters=min(4, adata.n_obs), n_init=10, random_state=0).fit_predict(_pcs(adata))


def _shuffled_coherence_of(labels_fn, adata, seed: int = 0) -> float:
    """Coherence of `labels_fn`'s labels on a coordinate-shuffled copy."""
    from nexus_agent.analysis.spatial_domains import coherence
    from nexus_agent.analyst.ingestion import spatial_knn_graph

    rng = np.random.default_rng(seed)
    shuffled = adata.copy()
    shuffled.obsm["spatial"] = np.asarray(adata.obsm["spatial"])[rng.permutation(adata.n_obs)]
    spatial_knn_graph(shuffled)
    return coherence(labels_fn(shuffled), shuffled.obsp["spatial_connectivities"])


def benchmark_dataset(name: str, data_dir: Path, *, max_cells: int = 2000, seed: int = 0) -> dict:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from nexus_agent.analysis.annotation import annotate_cells
    from nexus_agent.analysis.sections import section_key
    from nexus_agent.analysis.spatial_domains import coherence, detect_domains
    from nexus_agent.analysis.species import detect_species
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

    spec = DATASETS[name]
    started = time.time()
    adata = _load(name, data_dir, max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    normalize(adata)
    spatial_knn_graph(adata)
    adjacency = adata.obsp["spatial_connectivities"]

    domains = detect_domains(adata)
    old = _old_method_labels(adata)
    cell_types, _conf, clusters, _reasoning = annotate_cells(adata, spec["tissue"])

    # annotate_cells' clustering is deterministic: recompute its per-cell
    # cluster ids to score them.
    from nexus_agent.analysis.annotation import annotation_cluster_count
    from nexus_agent.analysis.spatial_domains import _kmeans, _pcs

    cluster_of_cell = _kmeans(_pcs(adata), annotation_cluster_count(adata.n_obs))

    result = {
        "dataset": name,
        "label": spec["label"],
        "label_kind": spec["label_kind"],
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "species": detect_species(adata.var_names),
        "sections": int(adata.obs[section_key(adata)].nunique()) if section_key(adata) else 1,
        "n_labels": int(len(set(truth))),
        "new_domains": {
            "n": int(domains.n_domains),
            "ari": float(adjusted_rand_score(truth, domains.labels)),
            "nmi": float(normalized_mutual_info_score(truth, domains.labels)),
            "stability_ari": domains.stability_ari,
            "coherence": domains.coherence,
            "shuffled_coherence": domains.shuffled_coherence,
            "spatially_structured": domains.spatially_structured,
        },
        "old_niches": {
            "n": int(len(set(old.tolist()))),
            "ari": float(adjusted_rand_score(truth, old)),
            "nmi": float(normalized_mutual_info_score(truth, old)),
            "coherence": coherence(old, adjacency),
            "shuffled_coherence": _shuffled_coherence_of(_old_method_labels, adata),
        },
        "annotation": {
            "n_clusters": int(len(clusters)),
            "cluster_ari": float(adjusted_rand_score(truth, cluster_of_cell)),
            "named_fraction": float(np.mean([t is not None for t in cell_types])),
            "types": sorted({t for t in cell_types if t}),
        },
    }
    if name == "merfish":
        scored = [m for m in (_label_matches(t, c) for t, c in zip(truth, cell_types)) if m is not None]
        result["annotation"]["accuracy_on_named_mappable"] = float(np.mean(scored)) if scored else None
        result["annotation"]["n_scored"] = len(scored)
    result["seconds"] = round(time.time() - started, 1)
    return result


def format_table(results: list[dict]) -> str:
    header = (
        f"{'dataset':<18}{'label':<10}{'cells':>6}{'genes':>7}  "
        f"{'old ARI':>8}{'new ARI':>8}{'old coh/shuf':>14}{'new coh/shuf':>14}{'stab':>6}  "
        f"{'clust ARI':>9}{'named':>7}{'acc':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        new, old, ann = r["new_domains"], r["old_niches"], r["annotation"]
        acc = ann.get("accuracy_on_named_mappable")
        lines.append(
            f"{r['dataset']:<18}{r['label_kind']:<10}{r['n_cells']:>6}{r['n_genes']:>7}  "
            f"{old['ari']:>8.2f}{new['ari']:>8.2f}"
            f"{old['coherence']:>8.2f}/{old['shuffled_coherence']:.2f}"
            f"{new['coherence'] or 0:>8.2f}/{new['shuffled_coherence'] or 0:.2f}"
            f"{new['stability_ari'] or 0:>6.2f}  "
            f"{ann['cluster_ari']:>9.2f}{ann['named_fraction']:>7.0%}{'' if acc is None else f'{acc:>6.0%}'}"
        )
    return "\n".join(lines)
