"""Comparison suite: how good are the agentic system's results, against
published labels and against simpler methods, and how stable are they.

Four experiments, all on the five Squidpy datasets (`spatial_benchmark.py`
holds the loaders and label maps):

A. **Niches vs baselines, over several random subsamples.** Methods:
   `expr_k4` (the old Spatial agent: KMeans k=4 on expression PCs),
   `expr_auto` (expression only, k by silhouette), `nexus` (the current
   Spatial agent), and both feature sets at the *oracle* k (the number of
   published labels), which separates "better features" from "better k".
   Scored by ARI/NMI against the published labels -- and, for the Visium
   region labels, against coarse regions (Cortex_1..5 -> Cortex) -- and by
   the spatial-coherence gain over the same method on shuffled coordinates.
B. **Cell typing** where the published labels name cell types the marker
   list knows (MERFISH, Slide-seqV2): the agent's cluster-level marker
   annotation vs a naive per-cell baseline (each cell takes its highest
   marker score). Coverage, accuracy of the names given, and the share of
   all scorable cells named correctly; plus per-class recall.
C. **Enrichment false positives.** Random gene lists drawn from the panel
   carry no biology, so a sound test should find a significant pathway in
   about 5% of them. Run against the measured genes (the agent's
   background) and against a genome-wide background (what the agent used
   to do, Enrichr's default).
D. **End-to-end agent runs** (optional; needs Postgres + MinIO + network):
   the full graph on each dataset, recording verdict, per-agent
   confidence, niches, pathways, plausibility flags and wall time.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from nexus_agent.benchmark.spatial_benchmark import DATASETS, MERFISH_LABEL_MAP, OLIGODENDROCYTE_LINEAGE, _load

SLIDESEQ_LABEL_MAP: dict[str, set[str]] = {
    "CA1_CA2_CA3_Subiculum": {"Excitatory neuron"},
    "DentatePyramids": {"Excitatory neuron"},
    "Subiculum_Entorhinal_cl2": {"Excitatory neuron"},
    "Subiculum_Entorhinal_cl3": {"Excitatory neuron"},
    "Interneurons": {"Inhibitory neuron"},
    "Astrocytes": {"Astrocyte"},
    "Oligodendrocytes": OLIGODENDROCYTE_LINEAGE,
    "Polydendrocytes": OLIGODENDROCYTE_LINEAGE,
    "Endothelial_Stalk": {"Endothelial"},
    "Endothelial_Tip": {"Endothelial"},
    "Microglia": {"Microglia"},
    "Mural": {"Pericyte", "Smooth muscle"},
    "Ependymal": {"Ependymal", "Choroid plexus"},
}


def _merfish_map() -> dict[str, set[str]]:
    out = dict(MERFISH_LABEL_MAP)
    for label in ("OD Mature 1", "OD Mature 2", "OD Mature 3", "OD Mature 4", "OD Immature 1", "OD Immature 2"):
        out[label] = OLIGODENDROCYTE_LINEAGE
    return out


# Bruker's curated CosMx 6K lymph node labels. APC, interferon-stimulated,
# epithelial and "nonspecific" cells have no counterpart in the marker
# list and are not scored.
COSMX_LYMPH_NODE_LABEL_MAP = {
    "B cell 1": {"B cell"},
    "B cell 2": {"B cell"},
    "B cell 3": {"B cell"},
    "GC B cell": {"B cell"},
    "CD4 T cell": {"T cell"},
    "CD8 T cell": {"T cell"},
    "NK cell": {"NK cell"},
    "macrophage": {"Macrophage/monocyte"},
    "fibroblast reticular cell 1": {"Fibroblast"},
    "fibroblast reticular cell 2": {"Fibroblast"},
    "pericyte": {"Pericyte", "Smooth muscle"},
    "plasma cell": {"Plasma cell"},
    "dendritic cells": {"Dendritic cell"},
}

TYPE_LABEL_MAPS = {
    "merfish": _merfish_map(),
    "slideseqv2": SLIDESEQ_LABEL_MAP,
    "cosmx_human_lymph_node": COSMX_LYMPH_NODE_LABEL_MAP,
}

# Datasets from other platforms (`scripts/fetch_platform_datasets.py`).
# `label`: a published per-cell label to score against, if any.
PLATFORM_DATASETS: dict[str, dict] = {
    "allen_merfish_brain": {"platform": "MERFISH", "tissue": "brain", "label": "subclass"},
    "xenium_mouse_brain": {"platform": "Xenium", "tissue": "brain", "label": None},
    "xenium_human_breast": {"platform": "Xenium", "tissue": "breast", "label": None},
    "xenium_human_lymph_node": {"platform": "Xenium", "tissue": "lymph node", "label": None},
    "visium_human_lymph_node": {"platform": "Visium", "tissue": "lymph node", "label": None},
    "visium_human_breast": {"platform": "Visium", "tissue": "breast", "label": None},
    "targeted_visium_breast": {"platform": "Targeted Visium", "tissue": "breast", "label": None},
    "parent_visium_breast": {"platform": "Visium", "tissue": "breast", "label": None},
    # Every 10x chemistry openly downloadable (scripts/fetch_platform_datasets.py).
    "xenium_prime_human_skin": {"platform": "Xenium Prime 5K", "tissue": "skin", "label": None},
    "xenium_prime_human_lymph_node": {"platform": "Xenium Prime 5K", "tissue": "lymph node", "label": None},
    "xenium_prime_mouse_brain": {"platform": "Xenium Prime 5K", "tissue": "brain", "label": None},
    "visium_mouse_kidney": {"platform": "Visium", "tissue": "kidney", "label": None},
    "visium_ffpe_human_breast": {"platform": "Visium FFPE", "tissue": "breast", "label": None},
    "visium_ffpe_mouse_kidney": {"platform": "Visium FFPE", "tissue": "kidney", "label": None},
    "cytassist_ffpe_human_lung": {"platform": "Visium CytAssist FFPE", "tissue": "lung", "label": None},
    "cytassist_ffpe_human_colorectal": {"platform": "Visium CytAssist FFPE", "tissue": "intestine", "label": None},
    "cytassist_ffpe_mouse_brain": {"platform": "Visium CytAssist FFPE", "tissue": "brain", "label": None},
    "cytassist_ff_mouse_brain": {"platform": "Visium CytAssist FF", "tissue": "brain", "label": None},
    "visium_hd_mouse_brain": {"platform": "Visium HD (16 um)", "tissue": "brain", "label": None},
    "visium_hd_human_lung": {"platform": "Visium HD (16 um)", "tissue": "lung", "label": None},
    # Bruker CosMx SMI, from its public bucket (AtoMx flat files).
    "cosmx_human_lymph_node": {"platform": "CosMx 6K", "tissue": "lymph node", "label": "cell_type"},
    "cosmx_human_frontal_cortex": {"platform": "CosMx 6K", "tissue": "brain", "label": None},
    "cosmx_human_breast": {"platform": "CosMx WTx + protein", "tissue": "breast", "label": None},
}
# CZ CELLxGENE Discover's curated spatial collections (one dataset per
# collection; `scripts/fetch_platform_datasets.py::CELLXGENE`). Slide-seqV2
# and MERFISH carry the authors' per-cell types in Cell Ontology terms
# (`label_scheme`), scored by experiment B through `ontology_types`. A
# Visium spot's `cell_type` there is its dominant deconvolved type -- a
# model output, not ground truth -- so Visium sets are scored only against
# an expert region annotation (pathologist, histology or anatomy), kept as
# obs["region"]; the rest have none and run end to end only.
_ONTOLOGY = {"label": "cell_type", "label_scheme": "cell_ontology"}
PLATFORM_DATASETS.update({
    "slideseq_human_lymph_node_melanoma": {"platform": "Slide-seqV2", "tissue": "lymph node", **_ONTOLOGY},
    "slideseq_human_liver_metastasis": {"platform": "Slide-seqV2", "tissue": "liver", **_ONTOLOGY},
    "slideseq_human_kidney": {"platform": "Slide-seqV2", "tissue": "kidney", **_ONTOLOGY},
    "slideseq_human_aorta": {"platform": "Slide-seqV2", "tissue": "aorta", **_ONTOLOGY},
    "slideseq_mouse_ovary": {"platform": "Slide-seqV2", "tissue": "ovary", **_ONTOLOGY},
    # 17 embryonic lineages, ~1% of beads in a type the marker list names.
    "slideseq_mouse_embryo": {"platform": "Slide-seqV2", "tissue": "embryo", "label": None},
    "merfish_mouse_brain_aging": {"platform": "MERFISH (aging atlas)", "tissue": "brain", **_ONTOLOGY},
    "merfish_mouse_motor_cortex": {"platform": "MERFISH (MOp)", "tissue": "brain", **_ONTOLOGY},
    "visium_human_breast_tnbc": {"platform": "Visium", "tissue": "breast", "label": "region"},
    "visium_human_breast_idc": {"platform": "Visium", "tissue": "breast", "label": "region"},
    "visium_human_colorectal": {"platform": "Visium", "tissue": "intestine", "label": "region"},
    "visium_human_thymus": {"platform": "Visium", "tissue": "thymus", "label": "region"},
    "visium_human_fetal_lung": {"platform": "Visium", "tissue": "lung", "label": "region"},
    "visium_human_muscle": {"platform": "Visium", "tissue": "muscle", "label": "region"},
    "visium_mouse_liver": {"platform": "Visium", "tissue": "liver", "label": "region"},
    "visium_human_spleen": {"platform": "Visium", "tissue": "spleen", "label": None},
    "visium_human_heart_infarct": {"platform": "Visium", "tissue": "heart", "label": None},
    "visium_human_skin": {"platform": "Visium", "tissue": "skin", "label": None},
    "visium_human_decidua": {"platform": "Visium", "tissue": "decidua", "label": None},
    "visium_human_bronchus": {"platform": "Visium", "tissue": "lung", "label": None},
    "visium_mouse_colon": {"platform": "Visium", "tissue": "intestine", "label": None},
    "visium_mouse_thymus": {"platform": "Visium", "tissue": "thymus", "label": None},
})
# The sections STORM (arXiv:2604.03630) reports domain ARIs on
# (`scripts/fetch_platform_datasets.py`): Zurich kidney/lung cancer with
# expert tumour/normal/TLS/inflamed labels, and the 8 pathologist-annotated
# HER2+ breast sections (legacy ST, 100 um spots).
PLATFORM_DATASETS.update({
    **{f"tls_kidney_kc{i}": {"platform": "Visium FFPE", "tissue": "kidney", "label": "region"} for i in (1, 2, 3)},
    **{f"tls_lung_lc{i}": {"platform": "Visium FFPE", "tissue": "lung", "label": "region"} for i in (1, 2, 3, 4, 5)},
    **{f"her2st_{s}": {"platform": "Spatial Transcriptomics (ST)", "tissue": "breast", "label": "region"}
       for s in ("a1", "b1", "c1", "d1", "e1", "f1", "g2", "h1")},
})
# Region annotations' "not annotated" values, left out of the scoring.
MISSING_LABELS = frozenset({
    "", "nan", "none", "unknown", "unassigned", "not_assigned", "exclude", "artifact", "artifacts", "artefact",
    "undetermined",
})
SQUIDPY_PLATFORMS = {
    "merfish": "MERFISH",
    "seqfish": "seqFISH",
    "slideseqv2": "Slide-seqV2",
    "visium_hne_adata": "Visium",
    "visium_fluo_adata": "Visium",
}


def spec_for(name: str) -> dict:
    if name in DATASETS:
        return {"platform": SQUIDPY_PLATFORMS[name], **DATASETS[name]}
    return PLATFORM_DATASETS[name]


def allen_types(subclass: str) -> set[str] | None:
    """Allen Brain Cell Atlas subclass (e.g. "007 L2/3 IT CTX Glut",
    "319 Astro-TE NN") -> the marker list's names; None if not scorable
    (e.g. VLMC, whose stromal types the brain list doesn't carry, or
    dopaminergic/serotonergic neurons)."""
    s = subclass.lower()
    rules = [
        ("astro", {"Astrocyte"}),
        ("ependymal", {"Ependymal"}),
        ("tanycyte", {"Ependymal"}),
        ("chor", {"Choroid plexus"}),
        ("opc", OLIGODENDROCYTE_LINEAGE),
        ("oligo", OLIGODENDROCYTE_LINEAGE),
        ("endo", {"Endothelial"}),
        ("peri", {"Pericyte"}),
        ("smc", {"Smooth muscle", "Pericyte"}),
        ("microglia", {"Microglia"}),
        ("bam", {"Microglia", "Macrophage/monocyte"}),
        ("glut", {"Excitatory neuron"}),
        ("gaba", {"Inhibitory neuron"}),
    ]
    for key, types in rules:
        if key in s:
            return types
    return None


# Cell Ontology label (CELLxGENE `cell_type`) -> the marker list's names.
# Ordered: the first matching substring wins, so specific terms come before
# the general ones they contain ("oligodendrocyte precursor" before
# "oligodendrocyte", kidney tubules before "epithelial", "nk t cell" before
# "t cell"); keys match at a word start. Left out on purpose: "malignant cell" (a tumour's lineage is
# not a marker type), "leukocyte"/"lymphocyte" (too broad to be wrong),
# mesangial, leptomeningeal and the ovary's and embryo's own lineages.
_ONTOLOGY_RULES: list[tuple[str, set[str]]] = [
    ("oligodendrocyte precursor", OLIGODENDROCYTE_LINEAGE),
    ("oligodendrocyte", OLIGODENDROCYTE_LINEAGE),
    ("astrocyte", {"Astrocyte"}),
    ("microglial", {"Microglia"}),
    ("ependymal", {"Ependymal"}),
    ("choroid plexus", {"Choroid plexus"}),
    ("glutamatergic", {"Excitatory neuron"}),
    ("gabaergic", {"Inhibitory neuron"}),
    ("medium spiny", {"Inhibitory neuron"}),
    ("inhibitory interneuron", {"Inhibitory neuron"}),
    ("podocyte", {"Podocyte"}),
    ("proximal", {"Proximal tubule"}),
    ("loop of henle", {"Loop of Henle"}),
    ("distal convoluted", {"Distal tubule"}),
    ("connecting tubule", {"Distal tubule", "Collecting duct principal"}),
    ("intercalated", {"Intercalated cell"}),
    ("collecting duct principal", {"Collecting duct principal"}),
    ("hepatocyte", {"Hepatocyte"}),
    ("endothelial", {"Endothelial"}),
    ("pericyte", {"Pericyte"}),
    ("smooth muscle", {"Smooth muscle", "Pericyte"}),
    ("hepatic stellate", {"Fibroblast", "Pericyte"}),
    ("fibroblast", {"Fibroblast"}),
    ("adipocyte", {"Adipocyte"}),
    ("plasma cell", {"Plasma cell"}),
    ("b cell", {"B cell"}),
    ("nk t cell", {"T cell", "NK cell"}),
    ("natural killer", {"NK cell"}),
    ("t cell", {"T cell"}),
    ("t follicular helper", {"T cell"}),
    ("macrophage", {"Macrophage/monocyte"}),
    ("monocyte", {"Macrophage/monocyte"}),
    ("dendritic", {"Dendritic cell"}),
    ("mast cell", {"Mast cell"}),
    ("neutrophil", {"Neutrophil"}),
    ("myeloid cell", {"Macrophage/monocyte", "Dendritic cell", "Neutrophil", "Mast cell"}),
    ("keratinocyte", {"Basal keratinocyte"}),
    ("epithelial", {"Epithelial"}),
]


def ontology_types(label: str) -> set[str] | None:
    """A Cell Ontology cell-type name -> the marker list's names, or None if
    it isn't scorable. "neuron" alone accepts either neuron type."""
    import re

    s = label.lower()
    if s == "neuron":
        return {"Excitatory neuron", "Inhibitory neuron"}
    for key, types in _ONTOLOGY_RULES:
        # Whole words: "malignant cell" must not match "t cell".
        if re.search(rf"\b{re.escape(key)}", s):
            return types
    return None


def label_map_for(name: str, truth, tissue: str | None = None) -> dict[str, set[str]]:
    """Published label -> acceptable marker-list types, for the labels that
    can be scored. Ontology labels are kept only where the tissue's marker
    list can name one of their types: a label the system cannot call would
    count every cell as an error no method could avoid."""
    if name in TYPE_LABEL_MAPS:
        return TYPE_LABEL_MAPS[name]
    if spec_for(name).get("label_scheme") == "cell_ontology":
        from nexus_agent.analysis.annotation import candidate_types, parent_type

        known = {parent_type(t) for t in candidate_types(tissue)}
        return {t: m for t in set(truth) if (m := ontology_types(t)) and m & known}
    return {t: m for t in set(truth) if (m := allen_types(t))}


def scores_cell_types(name: str) -> bool:
    """Whether experiment B applies: the labels name cell types."""
    return name in TYPE_LABEL_MAPS or name == "allen_merfish_brain" or spec_for(name).get("label_scheme") == "cell_ontology"


def coarse_label(label: str) -> str:
    """Visium region labels without their numbered subdivisions."""
    head = label.rsplit("_", 1)
    return head[0] if len(head) == 2 and head[1].isdigit() else label


# ---------------------------------------------------------------------------
# A. niches
# ---------------------------------------------------------------------------


def _prepared(name: str, data_dir: Path, max_cells: int, seed: int):
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

    adata = _load(name, data_dir, max_cells, seed)
    normalize(adata)
    spatial_knn_graph(adata)
    return adata


def _shuffled_graph(adata, seed: int = 0):
    from nexus_agent.analysis.sections import section_key
    from nexus_agent.analyst.ingestion import spatial_knn_graph

    rng = np.random.default_rng(seed)
    shuffled = adata.copy()
    coords = np.asarray(adata.obsm["spatial"]).copy()
    key = section_key(adata)
    groups = adata.obs[key].astype(str).to_numpy() if key else np.zeros(adata.n_obs, dtype=int).astype(str)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        coords[idx] = coords[idx[rng.permutation(idx.size)]]
    shuffled.obsm["spatial"] = coords
    spatial_knn_graph(shuffled)
    return shuffled.obsp["spatial_connectivities"]


def louvain_labels(pcs: np.ndarray, *, n_neighbors: int = 15, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """The standard single-cell recipe a code-writing agent reaches for
    (Scanpy tutorial: kNN graph on expression PCs, Louvain/Leiden at
    resolution 1). networkx's Louvain, since leidenalg isn't a dependency."""
    import networkx as nx
    from sklearn.neighbors import kneighbors_graph

    graph = kneighbors_graph(pcs, n_neighbors=min(n_neighbors, len(pcs) - 1), include_self=False)
    graph = graph.maximum(graph.T)
    communities = nx.community.louvain_communities(nx.from_scipy_sparse_array(graph), resolution=resolution, seed=seed)
    labels = np.empty(len(pcs), dtype=int)
    for i, members in enumerate(communities):
        labels[list(members)] = i
    return labels


def niche_methods(adata, oracle_k: int) -> dict[str, callable]:
    """Each method maps (PCs, adjacency) -> labels, so it can be re-run on a
    shuffled graph for the coherence control."""
    from nexus_agent.analysis.spatial_domains import _choose_k, _kmeans, augmented_features, cluster_domains

    k_oracle = max(2, min(oracle_k, adata.n_obs // 3))
    return {
        "scanpy_louvain": lambda pcs, adj: louvain_labels(pcs),
        "expr_k4": lambda pcs, adj: _kmeans(pcs, 4),
        "expr_auto": lambda pcs, adj: _choose_k(pcs)[2],
        "nexus_kmeans_silhouette": lambda pcs, adj: _choose_k(augmented_features(pcs, adj))[2],
        "nexus": lambda pcs, adj: cluster_domains(augmented_features(pcs, adj)),
        "expr_oracle_k": lambda pcs, adj: _kmeans(pcs, k_oracle),
        "nexus_oracle_k": lambda pcs, adj: _kmeans(augmented_features(pcs, adj), k_oracle),
    }


def compare_niches(name: str, data_dir: Path, *, max_cells: int, seed: int) -> dict:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from nexus_agent.analysis.spatial_domains import _pcs, coherence

    spec = spec_for(name)
    adata = _prepared(name, data_dir, max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    # Every cell is clustered; only annotated ones are scored.
    scored = np.array([t.strip().lower() not in MISSING_LABELS for t in truth])
    truth = truth[scored]
    coarse = np.array([coarse_label(t) for t in truth])
    adjacency = adata.obsp["spatial_connectivities"]
    shuffled = _shuffled_graph(adata, seed)
    pcs = _pcs(adata)
    out = {
        "dataset": name, "seed": seed, "n_labels": int(len(set(truth))), "n_coarse": int(len(set(coarse))),
        "n_scored": int(scored.sum()), "n_cells": int(adata.n_obs), "methods": {},
    }
    for method, fn in niche_methods(adata, len(set(truth))).items():
        started = time.time()
        labels = fn(pcs, adjacency)
        shuffled_labels = fn(pcs, shuffled)
        out["methods"][method] = {
            "k": int(len(set(labels.tolist()))),
            "ari": float(adjusted_rand_score(truth, labels[scored])),
            "nmi": float(normalized_mutual_info_score(truth, labels[scored])),
            "ari_coarse": float(adjusted_rand_score(coarse, labels[scored])),
            "coherence": coherence(labels, adjacency),
            "coherence_gain": coherence(labels, adjacency) - coherence(shuffled_labels, shuffled),
            "seconds": round(time.time() - started, 2),
        }
    return out


# ---------------------------------------------------------------------------
# B. cell typing
# ---------------------------------------------------------------------------


def _score(truth: np.ndarray, called: list[str | None], label_map: dict[str, set[str]]) -> dict:
    scorable = np.array([t in label_map for t in truth])
    named = np.array([c is not None for c in called])
    correct = np.array([bool(c) and t in label_map and c in label_map[t] for t, c in zip(truth, called)])
    per_class = {}
    for label in sorted(set(truth[scorable])):
        idx = truth == label
        per_class[label] = {"n": int(idx.sum()), "recall": float(correct[idx].mean())}
    n_scorable = int(scorable.sum())
    return {
        "n_scorable": n_scorable,
        "coverage": float(named[scorable].mean()) if n_scorable else None,
        "accuracy_named": float(correct[scorable & named].mean()) if (scorable & named).any() else None,
        "correct_of_all": float(correct[scorable].mean()) if n_scorable else None,
        "per_class_recall": per_class,
    }


def per_cell_argmax(adata, tissue: str | None) -> list[str | None]:
    """Naive baseline: each cell takes the type whose marker score is
    highest, if positive; no clustering, no significance, no margin."""
    from nexus_agent.analysis.annotation import type_scores

    scores, _measured = type_scores(adata, tissue)
    if not scores:
        return [None] * adata.n_obs
    types = list(scores)
    matrix = np.vstack([scores[t] for t in types])
    best = matrix.argmax(axis=0)
    return [types[b] if matrix[b, i] > 0 else None for i, b in enumerate(best)]


def top_marker_overlap(adata, tissue: str | None, *, n_top: int = 10) -> list[str | None]:
    """What an agent typically writes for annotation: Louvain clusters,
    each named after the canonical type sharing most genes with the
    cluster's top-ranked markers. No significance test, margin or
    abstention beyond "no overlap at all"."""
    import scanpy as sc

    from nexus_agent.analysis.annotation import candidate_types, parent_type
    from nexus_agent.analysis.spatial_domains import _pcs
    from nexus_agent.analysis.species import symbol_key

    work = adata.copy()
    work.obs["_louvain"] = [str(c) for c in louvain_labels(_pcs(adata))]
    work.obs["_louvain"] = work.obs["_louvain"].astype("category")
    sizes = work.obs["_louvain"].value_counts()
    work = work[work.obs["_louvain"].isin(sizes[sizes >= 3].index)].copy()
    work.obs["_louvain"] = work.obs["_louvain"].cat.remove_unused_categories()
    sc.tl.rank_genes_groups(work, "_louvain", method="wilcoxon")
    types = {t: {symbol_key(g) for g in genes} for t, genes in candidate_types(tissue).items()}
    call: dict[str, str | None] = {}
    for group in work.obs["_louvain"].cat.categories:
        top = {symbol_key(g) for g in work.uns["rank_genes_groups"]["names"][group][:n_top]}
        best = max(types, key=lambda t: len(types[t] & top))
        call[group] = parent_type(best) if types[best] & top else None
    labels = dict(zip(work.obs_names, work.obs["_louvain"].astype(str)))
    return [call.get(labels.get(cell)) for cell in adata.obs_names]


def compare_cell_typing(name: str, data_dir: Path, *, max_cells: int, seed: int, c2s: bool = False) -> dict:
    """B: cell typing against published labels. `c2s` adds C2S-Scale
    (`benchmark/c2s.py`, zero-shot, needs a GPU and its weights)."""
    from nexus_agent.analysis.annotation import annotate_cells

    spec = spec_for(name)
    adata = _prepared(name, data_dir, max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    label_map = label_map_for(name, truth, spec["tissue"])
    nexus, _conf, _clusters, _r = annotate_cells(adata, spec["tissue"])
    result = {
        "dataset": name,
        "seed": seed,
        "methods": {
            "nexus_cluster_markers": _score(truth, nexus, label_map),
            "per_cell_argmax": _score(truth, per_cell_argmax(adata, spec["tissue"]), label_map),
            "agent_style_top_markers": _score(truth, top_marker_overlap(adata, spec["tissue"]), label_map),
        },
    }
    if c2s:
        import time
        from collections import Counter

        from nexus_agent.analysis.species import resolve_species
        from nexus_agent.benchmark.c2s import c2s_cell_types

        started = time.perf_counter()
        called, answers = c2s_cell_types(adata, resolve_species(adata.var_names))
        result["methods"]["c2s_scale_2b"] = {
            **_score(truth, called, label_map),
            "seconds": time.perf_counter() - started,
            "top_answers": Counter(answers).most_common(15),
        }
    return result


def annotation_calibration(name: str, data_dir: Path, *, max_cells: int, seed: int) -> dict:
    """Per named, scorable cell: the confidence the Analyst attaches to its
    cell-type claim (`annotate_cells`) and whether the call matches the
    published label. Unnamed cells carry no type claim and are left out."""
    from nexus_agent.analysis.annotation import annotate_cells

    spec = spec_for(name)
    adata = _prepared(name, data_dir, max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    label_map = label_map_for(name, truth, spec["tissue"])
    types, confidences, _clusters, _r = annotate_cells(adata, spec["tissue"])
    keep = [i for i, (t, c) in enumerate(zip(truth, types)) if c is not None and t in label_map]
    return {
        "dataset": name,
        "seed": seed,
        "confidence": [float(confidences[i]) for i in keep],
        "correct": [bool(types[i] in label_map[truth[i]]) for i in keep],
    }


def reliability(confidence: list[float], correct: list[bool], bins: int = 10) -> dict:
    """Binned reliability table, expected calibration error (bin-size
    weighted |accuracy - mean confidence|) and the selective-accuracy curve
    (accuracy of the calls kept at each confidence threshold)."""
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    table = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        table.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                      "mean_confidence": float(conf[m].mean()), "accuracy": float(ok[m].mean())})
        ece += m.sum() / len(conf) * abs(ok[m].mean() - conf[m].mean())
    selective = []
    for t in np.unique(conf):
        m = conf >= t
        selective.append({"threshold": float(t), "kept": float(m.mean()), "accuracy": float(ok[m].mean())})
    return {"n": int(len(conf)), "mean_confidence": float(conf.mean()) if len(conf) else None,
            "accuracy": float(ok.mean()) if len(conf) else None, "ece": float(ece), "bins": table,
            "selective": selective}


# ---------------------------------------------------------------------------
# C. enrichment false positives
# ---------------------------------------------------------------------------


def matched_lists(lists: list[list[str]], genes: list[str], detection: np.ndarray, rng) -> list[list[str]]:
    """Each list with every gene swapped for a random one detected about as
    often (within 1% of the genes by detection rank, at least 15 either
    side): what marker selection would return if function played no part."""
    n = len(genes)
    by_rank = np.lexsort((rng.random(n), detection))
    rank = np.empty(n, dtype=int)
    rank[by_rank] = np.arange(n)
    index = {g: i for i, g in enumerate(genes)}
    half = max(15, int(0.01 * n))
    out = []
    for names in lists:
        taken: set[int] = set()
        for g in names:
            r = rank[index[g]]
            near = [i for i in by_rank[max(0, r - half) : r + half + 1] if i not in taken]
            if near:
                taken.add(int(rng.choice(near)))
        out.append([genes[i] for i in taken])
    return out


def enrichment_false_positives(
    name: str, data_dir: Path, *, n_trials: int = 50, list_size: int = 30, max_cells: int = 2000, seed: int = 0
) -> dict:
    """Share of gene lists with no shared function that come back enriched
    (>= 1 term at FDR < 0.05, species' KEGG library), per test and per way
    of drawing the lists. Which way matters more than which test:

    - `annotated`: evenly from the measured genes the library annotates. This
      is the null of the plain test on that background, so it cannot fail,
      and the all-measured-genes background must.
    - `measured`: evenly from all measured genes; the reverse.
    - `matched`: random genes detected as often as this sample's real niche
      markers (`matched_lists`). Neither test's null, and the only design
      that asks what happens to lists that look like the pipeline's.

    Tests: `nexus` (annotated background, detection-weighted), `panel` (same
    background, unweighted: the method before), `measured` and `genome`.
    `run_level` is what a user sees: the share of whole runs (every niche,
    every library, `enrich_groups`) with any term on matched lists."""
    from nexus_agent.analysis import enrichment
    from nexus_agent.analysis.enrichment import ENRICHMENT_MAX_FDR, enrich_groups, over_representation, selection_weights
    from nexus_agent.analysis.markers import rank_markers
    from nexus_agent.analysis.spatial_domains import _pcs, cluster_domains
    from nexus_agent.analysis.species import detect_species, symbol_key

    adata = _prepared(name, data_dir, max_cells, seed)
    genes = [str(g) for g in adata.var_names]
    detection = np.asarray((adata.X > 0).mean(axis=0)).ravel()
    species = detect_species(genes)
    organism = "Mouse" if species == "mouse" else "Human"
    library = "KEGG_2019_Mouse" if species == "mouse" else "KEGG_2021_Human"
    gene_sets = enrichment.fetch_library(library, organism)
    annotated = {g for members in gene_sets.values() for g in members}
    genome = sorted(annotated | {symbol_key(g) for g in genes})
    adata.obs["niche"] = [f"niche_{d}" for d in cluster_domains(_pcs(adata))]
    markers = [[m["gene"] for m in ms] for ms in rank_markers(adata, "niche").values() if len(ms) >= 3]

    rng = np.random.default_rng(seed)
    pools = {"annotated": [g for g in genes if symbol_key(g) in annotated], "measured": genes}
    designs: dict[str, list[list[list[str]]]] = {}  # design -> runs -> lists
    for design, pool in pools.items():
        size = min(list_size, max(2, len(pool) // 3))
        designs[design] = [[list(rng.choice(pool, size=size, replace=False))] for _ in range(n_trials)]
    if markers:
        designs["matched"] = [matched_lists(markers, genes, detection, rng) for _ in range(-(-n_trials // len(markers)))]

    def any_term(query, background, **kwargs) -> bool:
        return any(r["fdr"] < ENRICHMENT_MAX_FDR for r in over_representation(query, background, gene_sets, **kwargs))

    rates: dict[str, dict[str, float]] = {}
    for design, runs in designs.items():
        hits = {"nexus": 0, "panel": 0, "measured": 0, "genome": 0}
        total = 0
        for lists in runs:
            weights = selection_weights(lists, genes, detection)
            for query in lists:
                total += 1
                hits["nexus"] += any_term(query, genes, weights=weights)
                hits["panel"] += any_term(query, genes)
                hits["measured"] += any_term(query, genes, annotated_universe=False)
                hits["genome"] += any_term(query, genome)
        rates[design] = {k: v / total for k, v in hits.items()}

    libraries = {}
    for other in enrichment.libraries_for(species):
        libraries[other] = enrichment.fetch_library(other, organism)

    def n_terms(lists) -> int:
        rows = enrich_groups({f"niche_{i}": q for i, q in enumerate(lists)}, genes, libraries, detection)
        return sum(r["fdr"] < ENRICHMENT_MAX_FDR for r in rows)

    null_runs = [n_terms(lists) for lists in designs.get("matched", [])]
    return {
        "dataset": name,
        "panel_genes": len(genes),
        "annotated_panel_genes": len(pools["annotated"]),
        "library": library,
        "n_trials": n_trials,
        "false_positive_rate": rates["annotated"],
        "by_design": rates,
        "run_level": {
            "n_runs": len(null_runs),
            "false_positive_rate": float(np.mean([t > 0 for t in null_runs])) if null_runs else None,
            "mean_terms_null": float(np.mean(null_runs)) if null_runs else None,
            "terms_real": n_terms(markers) if markers else None,
        },
    }


def targeted_vs_parent(
    data_dir: Path,
    *,
    targeted: str = "targeted_visium_breast",
    parent: str = "parent_visium_breast",
    max_cells: int = 3000,
    seed: int = 0,
) -> dict:
    """10x built the Targeted Visium library from the parent's whole-
    transcriptome library, so both measure the same spots. Analysing each
    separately and comparing on the shared spots shows how much a ~1,000-gene
    panel changes the niches and cell types the system reports."""
    import anndata as ad
    from sklearn.metrics import adjusted_rand_score

    from nexus_agent.analysis.annotation import annotate_cells
    from nexus_agent.analysis.spatial_domains import detect_domains
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

    a = ad.read_h5ad(data_dir / f"{targeted}.h5ad")
    b = ad.read_h5ad(data_dir / f"{parent}.h5ad")
    shared = a.obs_names.intersection(b.obs_names)
    rng = np.random.default_rng(seed)
    if len(shared) > max_cells:
        shared = shared[np.sort(rng.choice(len(shared), size=max_cells, replace=False))]
    tissue = PLATFORM_DATASETS[targeted]["tissue"]
    out: dict = {"targeted": targeted, "parent": parent, "shared_spots": int(len(shared)), "runs": {}}
    labels: dict[str, dict] = {}
    for name, full in ((targeted, a), (parent, b)):
        adata = full[shared].copy()
        normalize(adata)
        spatial_knn_graph(adata)
        started = time.time()
        domains = detect_domains(adata)
        types, _conf, clusters, _r = annotate_cells(adata, tissue)
        labels[name] = {"domains": np.asarray(domains.labels), "types": types}
        out["runs"][name] = {
            "n_genes": int(full.n_vars),
            "n_niches": int(domains.n_domains),
            "stability_ari": float(domains.stability_ari),
            "coherence": float(domains.coherence),
            "shuffled_coherence": float(domains.shuffled_coherence),
            "named_fraction": float(np.mean([t is not None for t in types])),
            "cell_types": sorted({c["cell_type"] for c in clusters if c["cell_type"] != "Unassigned"}),
            "seconds": round(time.time() - started, 1),
        }
    ta, pa = labels[targeted], labels[parent]
    both = [i for i, (x, y) in enumerate(zip(ta["types"], pa["types"])) if x and y]
    out["niche_ari_targeted_vs_parent"] = float(adjusted_rand_score(ta["domains"], pa["domains"]))
    out["spots_named_in_both"] = len(both) / len(shared)
    out["type_agreement_where_both_named"] = (
        float(np.mean([ta["types"][i] == pa["types"][i] for i in both])) if both else None
    )
    return out


# ---------------------------------------------------------------------------
# F. image QC on the dataset's own tissue image
# ---------------------------------------------------------------------------

IMAGE_QC_MAX_SIDE = 2000


def load_image_preview(path: Path, max_side: int = IMAGE_QC_MAX_SIDE) -> np.ndarray:
    """A <= `max_side` px view of a PNG or a (pyramidal) OME-TIFF: the
    smallest pyramid level at least that big, else a strided read."""
    if path.suffix.lower() == ".png":
        from skimage.io import imread

        image = imread(path)
    else:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            levels = list(getattr(series, "levels", [series]))
            shapes = [lvl.shape for lvl in levels]
            pick = len(levels) - 1
            for i, shape in enumerate(shapes):
                if max(shape[:2] if shape[-1] in (3, 4) else shape[-2:]) <= max_side * 2:
                    pick = i
                    break
            image = levels[pick].asarray()
        if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
            image = np.moveaxis(image, 0, -1)
    step = max(1, int(np.ceil(max(image.shape[:2]) / max_side)))
    return image[::step, ::step]


def image_qc(name: str, data_dir: Path, repo_root: Path) -> dict:
    """The QC agent's image metrics (Laplacian-variance focus, Otsu tissue
    coverage) on the image `scripts/fetch_platform_datasets.py` recorded."""
    import anndata as ad

    from nexus_agent.agents.qc import _verdict_for, image_qc_metrics

    record = dict(ad.read_h5ad(data_dir / f"{name}.h5ad", backed="r").uns.get("image") or {})
    if not record.get("path"):
        return {"dataset": name, "image": None}
    path = repo_root / record["path"]
    started = time.time()
    image = load_image_preview(path)
    metrics, score = image_qc_metrics(image)
    return {
        "dataset": name,
        "image": record["path"],
        "kind": record.get("kind"),
        "preview_shape": list(image.shape),
        **metrics,
        "score": score,
        "verdict": _verdict_for(score),
        "seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------------------
# D. end-to-end
# ---------------------------------------------------------------------------


NULL_KINDS = ("shuffle_coords", "permute_genes", "depth_only")

# Tables a real-path run writes per-run rows to (dashboards, evidence,
# review queue, provenance, data-catalog usage). A benchmark run is not real
# work: left in the shared database its rows would show up in reviewers'
# queue and skew the dashboards, so `end_to_end` deletes its own rows once
# its report is saved (CLAUDE.md: tests must not leave rows behind either).
# `governance_audit` is deliberately absent -- the audit trail is never cleaned.
BENCHMARK_RUN_TABLES = ("message_log", "xai_evidence", "escalation_queue", "provenance_log", "run_data_usage")


def delete_run_rows(run_id) -> dict[str, int]:
    """Delete one benchmark run's rows from `BENCHMARK_RUN_TABLES`;
    `{table: rows deleted}`. Best-effort: a failure is logged, not raised."""
    import logging

    import psycopg

    from nexus_agent.shared.config import settings

    deleted: dict[str, int] = {}
    try:
        with psycopg.connect(settings.postgres_dsn) as conn:
            for table in BENCHMARK_RUN_TABLES:
                deleted[table] = conn.execute(f"DELETE FROM {table} WHERE run_id = %s", (str(run_id),)).rowcount
    except Exception:
        logging.getLogger(__name__).warning("could not delete benchmark rows for run %s", run_id, exc_info=True)
    return deleted


def make_null(adata, kind: str, seed: int = 0, *, dispersion: float = 0.0):
    """A copy of `adata` with the signal the agents report on destroyed.

    `shuffle_coords` permutes cell positions (expression intact, so cell types
    survive but spatial structure does not); `permute_genes` permutes each
    gene's values across cells independently (marginals intact, co-expression
    and hence cell types and niches gone). `depth_only` keeps what those two
    destroy: every cell is a Poisson draw from one pooled expression profile
    at its own depth and position, so there is a single population and only
    sequencing depth varies, as it does on real tissue. On input that is not
    counts the depths are the row totals of what is stored. `dispersion` > 0
    makes those draws negative binomial (variance mu + dispersion * mu^2)."""
    import numpy as np
    import scipy.sparse as sp

    if kind not in NULL_KINDS:
        raise ValueError(f"unknown null {kind!r}; expected one of {NULL_KINDS}")
    rng = np.random.default_rng(seed)
    out = adata.copy()
    if kind == "shuffle_coords":
        out.obsm["spatial"] = np.asarray(out.obsm["spatial"])[rng.permutation(out.n_obs)]
    elif kind == "depth_only":
        counts = out.X.toarray() if sp.issparse(out.X) else np.asarray(out.X)
        counts = np.clip(np.asarray(counts, dtype=np.float64), 0, None)
        profile = counts.sum(axis=0) / counts.sum()
        mean = counts.sum(axis=1)[:, None] * profile[None, :]
        if dispersion > 0:
            mean *= rng.gamma(1.0 / dispersion, dispersion, size=mean.shape)
        out.X = sp.csr_matrix(rng.poisson(mean).astype(np.float32))
    else:
        dense = out.X.toarray() if sp.issparse(out.X) else np.array(out.X, copy=True)
        for j in range(dense.shape[1]):
            dense[:, j] = dense[rng.permutation(dense.shape[0]), j]
        out.X = sp.csr_matrix(dense) if sp.issparse(adata.X) else dense
    if kind != "shuffle_coords":
        out.layers = {}
        # Labels describe the real cells; under a null they would leak
        # structure. Section keys stay: they say which slide a cell is on.
        from nexus_agent.analysis.sections import SECTION_KEY_CANDIDATES

        out.obs = out.obs[[c for c in out.obs.columns if c in SECTION_KEY_CANDIDATES]].copy()
    out.uns["nexus_null"] = {"kind": kind, "seed": seed}
    return out


def end_to_end(
    name: str,
    data_dir: Path,
    *,
    max_cells: int,
    seed: int = 0,
    report_dir: Path | None = None,
    null: str | None = None,
    keep_db_rows: bool = False,
    image: bool = False,
) -> dict:
    """The full agent graph on one dataset (needs Postgres, MinIO, network).
    With `report_dir`, the run's report (Markdown, map, tables, HTML) is
    saved to `report_dir/<dataset>/` (`report/export.py::save_report`).
    With `null` (one of `NULL_KINDS`), the data are first destroyed by
    `make_null`, to measure whether Critic stops a run with nothing in it.
    The run's rows in the shared database are deleted after the report is
    saved (`delete_run_rows`) unless `keep_db_rows`. With `image`, the
    tissue image the spots are registered to goes in too, so Vision embeds a
    patch per spot (`vision/spots.py`) and Analyst fuses it with expression;
    reports go to `<dataset>__image`."""
    import uuid

    from nexus_agent.agents.common import latest_message_from
    from nexus_agent.data.object_store import put_anndata
    from nexus_agent.graph.build import compile_with_memory
    from nexus_agent.shared.schemas import AgentName, AnalyticalGoal

    spec = spec_for(name)
    adata = _load(name, data_dir, max_cells, seed)
    full_n = int(ad_n_obs(data_dir / f"{name}.h5ad"))
    if adata.n_obs < full_n:
        adata.uns["nexus_subsample"] = {"from": full_n, "to": int(adata.n_obs), "seed": seed}
    if null is not None:
        adata = make_null(adata, null, seed)
    run_id = uuid.uuid4()
    expression_uri = put_anndata(f"benchmark/{run_id}/expression.h5ad", adata)
    image_uri = None
    if image:
        from nexus_agent.data.object_store import put_array

        pixels = spot_image(adata, Path(data_dir).resolve().parents[1])
        if pixels is None:
            raise ValueError(f"{name} has no tissue image registered to its spots")
        image_uri = put_array(f"benchmark/{run_id}/image.npy", pixels)
    started = time.time()
    result = compile_with_memory().invoke(
        {
            "run_id": run_id,
            "task_id": uuid.uuid4(),
            "trace_id": uuid.uuid4(),
            "goal": AnalyticalGoal(
                sample_id=f"benchmark-{name}",
                modalities=["image", "expression"] if image else ["expression"],
                run_spatial_analysis=True,
                run_enrichment_analysis=True,
                tissue=spec["tissue"],
            ),
            "history": [],
            "verdict": None,
            "force_verdict": None,
            "stub_confidence_override": None,
            "image_uri": image_uri,
            "expression_uri": expression_uri,
        },
        config={"configurable": {"thread_id": str(run_id)}, "recursion_limit": 50},
    )
    seconds = time.time() - started
    report_path = None
    if report_dir is not None:
        from nexus_agent.report.export import save_report

        folder = name + ("__image" if image else "") + (f"__{null}" if null else "") + (f"__seed{seed}" if seed else "")
        report_path = str(save_report(result, Path(report_dir) / folder))
    db_rows_deleted = None if keep_db_rows else delete_run_rows(run_id)
    critic_verdicts = [
        (m.payload.get("verdict"), m.to_agent.value) for m in result["history"] if m.from_agent == AgentName.CRITIC
    ]
    spatial = latest_message_from(result, AgentName.SPATIAL)
    biology = latest_message_from(result, AgentName.BIOLOGY)
    analyst = latest_message_from(result, AgentName.ANALYST)
    critic = latest_message_from(result, AgentName.CRITIC)
    qc = latest_message_from(result, AgentName.QC)
    analysis = spatial.payload.get("analysis", {}) if spatial else {}
    pathways = [c for c in (biology.payload.get("claims", []) if biology else []) if c.get("source_db") != "stub"]
    named = [c for c in analyst.payload.get("claims", []) if c.get("cell_type")] if analyst else []
    verdict = result.get("verdict")
    annotation = (analyst.payload.get("annotation") or {}) if analyst else {}
    niches = analysis.get("niches", [])
    vision = latest_message_from(result, AgentName.VISION)
    analyst_claims = analyst.payload.get("claims", []) if analyst else []
    agreement = [c["modality_agreement"] for c in analyst_claims if c.get("modality_agreement") is not None]
    return {
        "dataset": name,
        "seed": seed,
        "null": null,
        "image": image,
        "vision": {
            "confidence": round(vision.confidence, 3),
            "n_records": len(vision.payload.get("cells", [])),
            "resolution": vision.payload.get("resolution"),
        } if vision else None,
        "fusion": analyst.payload.get("fusion") if analyst else None,
        "modality_agreement": round(float(np.mean(agreement)), 3) if agreement else None,
        "label_ari": _label_ari(adata, spec, analyst_claims, spatial.payload.get("claims", []) if spatial else []),
        "platform": spec.get("platform"),
        "tissue": spec.get("tissue"),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "species": analysis.get("species") or annotation.get("species"),
        "cell_types": sorted(
            {c["cell_type"] for c in annotation.get("clusters", []) if c.get("cell_type") not in (None, "Unassigned")}
        ),
        "niche_identities": [
            f"{n['niche']} ({n['fraction']:.0%}): {(n.get('annotation') or {}).get('cell_type', '?')}"
            for n in niches
        ],
        "top_interactions": [
            f"{c.get('ligand')}->{c.get('receptor')} ({c.get('source')}->{c.get('target')})"
            for c in analysis.get("communication", [])[:5]
        ],
        "verdict": verdict.value if verdict is not None else None,
        "qc_verdict": result.get("qc_verdict"),
        "qc_reasons": qc.payload.get("reasoning") if qc else None,
        "agent_path": [m.from_agent.value for m in result["history"]],
        "critic_verdicts": [v for v, _ in critic_verdicts],
        "vetoed_agents": [to for v, to in critic_verdicts if v == "veto"],
        "withheld": sorted((critic.payload.get("withheld") or {}) if critic else {}),
        "expression_structure": (annotation.get("expression_structure") or {}).get("structured"),
        "seconds": round(seconds, 1),
        "confidence": {
            m.from_agent.value: round(m.confidence, 3)
            for m in result["history"]
            if m.from_agent in (AgentName.ANALYST, AgentName.SPATIAL, AgentName.BIOLOGY)
        },
        "named_cells": len(named) / max(1, len(analyst.payload.get("claims", [])) if analyst else 1),
        "n_niches": analysis.get("n_niches"),
        "spatially_structured": analysis.get("spatially_structured"),
        "n_interactions": len(analysis.get("communication", [])),
        "n_pathways": len(pathways),
        # A library that failed to load changes which terms a run can report.
        "libraries_skipped": sorted(((biology.payload.get("analysis") or {}).get("libraries_skipped") or {}))
        if biology
        else [],
        "top_pathways": [f"{c['group']}: {c['pathway']}" for c in pathways[:5]],
        "flags": [f"{f['subject']}: {f['message']}" for f in (critic.payload.get("plausibility") or {}).get("flags", [])]
        if critic
        else [],
        "report_chars": len(result.get("report_html") or ""),
        "report_path": report_path,
        "run_id": str(run_id),
        "db_rows_deleted": db_rows_deleted,
    }


def _label_ari(adata, spec: dict, analyst_claims: list[dict], spatial_claims: list[dict]) -> dict | None:
    """ARI of the run's own per-cell groupings against the published labels
    (annotated cells only): Analyst's spatial domains (the fused path's
    output) and Spatial's niches."""
    from sklearn.metrics import adjusted_rand_score

    if not spec.get("label") or spec["label"] not in adata.obs:
        return None
    truth = dict(zip(adata.obs_names.astype(str), adata.obs[spec["label"]].astype(str)))
    out = {}
    for key, claims, field in (("analyst_domains", analyst_claims, "spatial_domain"), ("spatial_niches", spatial_claims, "niche_label")):
        pairs = [(truth[c["cell_id"]], c[field]) for c in claims
                 if c.get(field) is not None and str(c["cell_id"]) in truth
                 and truth[c["cell_id"]].strip().lower() not in MISSING_LABELS]
        out[key] = round(float(adjusted_rand_score(*zip(*pairs))), 3) if len(pairs) > 1 else None
    return out


def ad_n_obs(path: Path) -> int:
    import anndata as ad

    return ad.read_h5ad(path, backed="r").n_obs


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


def summarize_niches(runs: list[dict]) -> dict:
    """`{dataset: {method: {metric: (mean, sd)}}}` over seeds."""
    out: dict[str, dict] = {}
    for dataset in sorted({r["dataset"] for r in runs}):
        rows = [r for r in runs if r["dataset"] == dataset]
        out[dataset] = {}
        for method in rows[0]["methods"]:
            out[dataset][method] = {
                metric: (
                    float(np.mean([r["methods"][method][metric] for r in rows])),
                    float(np.std([r["methods"][method][metric] for r in rows])),
                )
                for metric in ("k", "ari", "nmi", "ari_coarse", "coherence_gain", "seconds")
            }
    return out


# ---------------------------------------------------------------------------
# G. image + expression (spot-level Vision)
# ---------------------------------------------------------------------------


def spot_image(adata, repo_root: Path) -> np.ndarray | None:
    """The tissue image a Visium-family dataset's spots are registered to:
    the hires file recorded by the fetcher (`uns["image"]`), or the one
    Squidpy keeps inside the .h5ad."""
    record = adata.uns.get("image") or {}
    if record.get("path") and (repo_root / record["path"]).suffix == ".png":
        from skimage.io import imread

        image = imread(repo_root / record["path"])
    else:
        image = next(
            (lib["images"]["hires"] for lib in (adata.uns.get("spatial") or {}).values()
             if isinstance(lib, dict) and "hires" in (lib.get("images") or {})),
            None,
        )
        if image is None:
            return None
    image = np.asarray(image)
    if image.dtype.kind == "f":
        image = (image * 255).clip(0, 255).astype(np.uint8)
    return image[..., :3] if image.ndim == 3 else image


def registration_check(adata, image: np.ndarray, seed: int = 0) -> dict:
    """Do the spots land on tissue? Mean tissue share of the spot patches,
    beside the whole image's tissue coverage and the same spots shifted by a
    random offset (a misregistration control). Registered spots sit on
    tissue far more than either."""
    from nexus_agent.vision.spots import spot_geometry, spot_tissue_fraction, tissue_mask

    geometry = spot_geometry(adata, image.shape)
    if geometry is None:
        return {"registered": None}
    mask = tissue_mask(image)
    on_tissue = float(spot_tissue_fraction(mask, geometry).mean())
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    shifted = []
    for _ in range(5):
        offset = rng.uniform(0.2, 0.8, size=2) * [width, height]
        geometry_shifted = type(geometry)((geometry.centres_xy + offset) % [width, height], geometry.diameter_px,
                                          geometry.scale, geometry.image_level)
        shifted.append(float(spot_tissue_fraction(mask, geometry_shifted).mean()))
    return {
        "image_level": geometry.image_level,
        "spot_diameter_px": round(geometry.diameter_px, 1),
        "spot_tissue_fraction": round(on_tissue, 3),
        "image_tissue_fraction": round(float(mask.mean()), 3),
        "shifted_tissue_fraction": round(float(np.mean(shifted)), 3),
        "registered": bool(on_tissue > max(float(np.mean(shifted)), float(mask.mean())) + 0.1),
    }


def spot_embeddings(name: str, adata, image: np.ndarray, cache_dir: Path) -> np.ndarray:
    """OmiCLIP embedding of every spot's patch (the same function Vision
    runs), cached per dataset and encoder version."""
    from nexus_agent.vision.embedding import configured_embedder_version, get_embedder
    from nexus_agent.vision.spots import spot_geometry, spot_patches

    cache = cache_dir / name / f"spot_embeddings_{configured_embedder_version()}.npz"
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        if list(stored["obs_names"]) == list(adata.obs_names.astype(str)):
            return stored["embeddings"]
    embeddings = get_embedder().embed_patches(spot_patches(image, spot_geometry(adata, image.shape)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, embeddings=embeddings, obs_names=np.asarray(adata.obs_names, dtype=str))
    return embeddings


def image_niches(name: str, data_dir: Path, repo_root: Path, *, max_cells: int, seed: int) -> dict:
    """M: do image features help recover published regions? The Spatial
    agent's clustering (BANKSY-style features, Louvain) and k-means at the
    oracle k, on expression PCs, on OmiCLIP spot-patch embeddings (PCA to
    the same dimension), and on both (each block z-scored, equal weight).
    Feature-level, so the untrained fusion network plays no part."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score

    from nexus_agent.analysis.spatial_domains import _kmeans, _pcs, augmented_features, cluster_domains
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

    spec = spec_for(name)
    full = _load(name, data_dir, 0, seed)
    image = spot_image(full, repo_root)
    morphology_all = spot_embeddings(name, full, image, repo_root / "data" / "external")
    keep = np.arange(full.n_obs)
    if max_cells and full.n_obs > max_cells:
        keep = np.sort(np.random.default_rng(seed).choice(full.n_obs, size=max_cells, replace=False))
    adata = full[keep].copy()
    morphology = morphology_all[keep][:, np.abs(morphology_all).sum(axis=0) > 0]  # drop the zero padding
    normalize(adata)
    spatial_knn_graph(adata)
    adjacency = adata.obsp["spatial_connectivities"]
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    scored = np.array([t.strip().lower() not in MISSING_LABELS for t in truth])
    truth = truth[scored]
    expression = _pcs(adata)

    def _z(x):
        return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9) / np.sqrt(x.shape[1])

    morph = PCA(n_components=min(expression.shape[1], morphology.shape[1], len(morphology) - 1),
                random_state=seed).fit_transform(morphology)
    features = {"expression": expression, "morphology": morph, "expression+morphology": np.hstack([_z(expression), _z(morph)])}
    k = len(set(truth))
    out = {"dataset": name, "seed": seed, "n_labels": k, "n_scored": int(scored.sum()),
           "registration": registration_check(full, image), "methods": {}}
    for feature, x in features.items():
        augmented = augmented_features(x, adjacency)
        for method, labels in (("nexus", cluster_domains(augmented)), ("oracle_k", _kmeans(augmented, max(2, k)))):
            out["methods"][f"{feature}|{method}"] = {
                "k": int(len(set(labels.tolist()))),
                "ari": float(adjusted_rand_score(truth, np.asarray(labels)[scored])),
            }
    return out
