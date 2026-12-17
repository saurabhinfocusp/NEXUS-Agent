"""Marker-based cell-type annotation of groups (clusters or niches).

Each candidate cell type (`cell_markers.json`, narrowed by tissue) is scored
in every cell as the mean of its *measured* canonical markers, each z-scored
across cells. A group is named after the type with the highest mean score
when all of these hold:

- the type has at least `MIN_MEASURED_MARKERS` markers in the panel;
- the group's score is at least `MIN_GROUP_SCORE` standard deviations above
  the sample mean, and beats the runner-up by `MIN_MARGIN`;
- the group's cells score higher than all other cells (one-sided Wilcoxon
  rank-sum, BH-adjusted across groups, < `ANNOTATION_MAX_FDR`);
- at least one of the type's markers is itself a significant marker of the
  group (`analysis/markers.py`) -- the evidence genes shown in the report.

Otherwise the group stays unassigned: a panel may not measure a type's
markers, or the group is a mixture.

Score-based rather than marker-overlap based: a targeted panel measures two
or three canonical markers per type, too few for an over-representation
test to reach significance even when the cluster obviously is that type.

A group's `confidence` is bootstrap agreement: the group's cells are
resampled (`N_BOOTSTRAP` times, with replacement) and the call recomputed;
the share of resamples giving the same type. It measures how reproducible
the group-level call is, not how likely a given cell is to be that type:
with hundreds of cells it is ~1.0 even for a mixed cluster.

So the *per-cell* confidence `annotate_cells` returns (what each Analyst
claim carries) is neighbourhood agreement instead: the share of the cell's
`CONFIDENCE_NEIGHBORS` nearest cells in expression space whose own
highest-scoring type is the type called. Measured against published labels
(`benchmark/comparison.py::annotation_calibration`, 3 x 2,000 cells), its
expected calibration error is 0.11 / 0.19 / 0.06 on MERFISH / Allen MERFISH
/ Slide-seqV2, against 0.12 / 0.02 / 0.39 for the bootstrap share -- which
claimed 0.99 on Slide-seqV2 calls that were right 46% of the time. Where
it misses, it errs low.

Mouse samples match the human-style marker symbols by case
(`analysis/species.py`). Thresholds are new engineering values, set on the
labelled benchmark sets (`benchmark/comparison.py`, experiment B): the
original 0.5 SD score floor rejected most correct calls on sparse data
(Slide-seqV2 beads, ~50 counts) where the right type scores 0.2-0.45 and
still wins clearly.

A type can have subprograms (`"Excitatory neuron|cerebellar granule"` in
`cell_markers.json`): scored on their own markers so a heterogeneous type
isn't averaged into a weak score, reported under the parent's name, and
never counted as the parent's runner-up.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from nexus_agent.analysis.enrichment import benjamini_hochberg
from nexus_agent.analysis.species import symbol_key

_MARKERS_PATH = Path(__file__).parent / "cell_markers.json"
ANNOTATION_MAX_FDR = 0.05
MIN_MEASURED_MARKERS = 2
# 0.2 until the development/held-out tuning (`scripts/tune_annotation.py`):
# 0.1 named more cells at the same precision on the development half and
# changed nothing measurable on the held-out half.
MIN_GROUP_SCORE = 0.1
MIN_MARGIN = 0.1
MIN_EVIDENCE_GENES = 1
N_BOOTSTRAP = 50
UNASSIGNED = "Unassigned"


# What a type is called when only its broad class can be supported
# (`annotate_cells(broad=True)`, Analyst's retry after a veto). A type not
# listed is already as broad as it gets.
BROAD_CLASSES: dict[str, str] = {
    cell_type: broad
    for broad, types in {
        "Neuron": ("Excitatory neuron", "Inhibitory neuron"),
        "Glial cell": ("Astrocyte", "Oligodendrocyte", "Oligodendrocyte precursor", "Microglia"),
        "Ventricular lining": ("Ependymal", "Choroid plexus"),
        "Vascular cell": ("Endothelial", "Pericyte", "Smooth muscle"),
        "Stromal cell": ("Fibroblast", "Adipocyte"),
        "Lymphoid cell": ("T cell", "B cell", "NK cell", "Plasma cell"),
        "Myeloid cell": ("Macrophage/monocyte", "Dendritic cell", "Mast cell", "Neutrophil"),
        "Epithelial cell": ("Epithelial", "Basal keratinocyte", "Hepatocyte"),
        "Kidney tubule cell": (
            "Proximal tubule", "Loop of Henle", "Distal tubule", "Collecting duct principal", "Intercalated cell",
        ),
    }.items()
    for cell_type in types
}


def broad_class(cell_type: str) -> str:
    return BROAD_CLASSES.get(cell_type, cell_type)


MARKER_CATALOG_NAME = "nexus/cell_markers"


@lru_cache(maxsize=1)
def builtin_marker_database() -> dict:
    """The marker database shipped with the code (`cell_markers.json`)."""
    return json.loads(_MARKERS_PATH.read_text())


def _database() -> dict:
    """The marker database: the pinned catalog snapshot when
    `data_catalog_mode` provides one (`data/catalog.py`, recorded against
    the run), else the built-in file."""
    from nexus_agent.data import catalog

    pinned = catalog.pinned(catalog.MARKER_SET, MARKER_CATALOG_NAME)
    return pinned if pinned is not None else builtin_marker_database()


def normalize_tissue(tissue: str | None) -> str | None:
    if not tissue:
        return None
    key = tissue.strip().lower()
    aliases = {
        "hypothalamus": "brain", "cortex": "brain", "hippocampus": "brain", "cerebellum": "brain",
        "spinal cord": "brain", "brainstem": "brain", "midbrain": "brain", "thalamus": "brain", "striatum": "brain",
        "olfactory bulb": "brain", "pbmc": "blood",
    }
    return aliases.get(key, key)


def parent_type(entry: str) -> str:
    """`"Excitatory neuron|cerebellar granule"` -> `"Excitatory neuron"`."""
    return entry.split("|", 1)[0]


def known_tissues() -> list[str]:
    return sorted(_database()["tissues"])


# Compartments found in essentially every organ. A tissue the database does
# not list (aorta, ovary, thymus, ...) is scored against these only:
# offering every compartment let brain neurons, hepatocytes and kidney
# tubule cells compete in an aorta, and most clusters then failed the
# margin test (Slide-seqV2 aorta: 9% of beads named).
GENERIC_COMPARTMENTS = ("epithelial", "vascular", "stromal", "immune")


def candidate_compartments(tissue: str | None) -> list[str]:
    """The compartments scored for `tissue`: its own list when the database
    knows it, `GENERIC_COMPARTMENTS` when it is named but unknown, every
    compartment when no tissue is given (nothing can be ruled out)."""
    db = _database()
    key = normalize_tissue(tissue)
    if key in db["tissues"]:
        return list(db["tissues"][key])
    if key is None:
        return list(db["compartments"])
    return [c for c in GENERIC_COMPARTMENTS if c in db["compartments"]]


def _tissue_note(tissue: str | None) -> str:
    if not tissue:
        return "tissue unspecified, all types"
    if normalize_tissue(tissue) in _database()["tissues"]:
        return f"tissue: {tissue}"
    return (f"tissue '{tissue}' is not in the marker database, so only types common to all tissues "
            f"({', '.join(candidate_compartments(tissue))}) were considered")


def candidate_types(tissue: str | None) -> dict[str, list[str]]:
    """`{cell_type or "type|subprogram": markers}` for the tissue
    (`candidate_compartments`). Use `parent_type` for the reported name."""
    db = _database()
    compartments = candidate_compartments(tissue)
    out: dict[str, list[str]] = {}
    for compartment in compartments:
        out.update(db["compartments"][compartment])
    return out


def expected_types(tissue: str | None) -> set[str] | None:
    """Types plausible for the tissue, or None when the tissue is unknown
    (nothing can be ruled out)."""
    if normalize_tissue(tissue) not in _database()["tissues"]:
        return None
    return {parent_type(t) for t in candidate_types(tissue)}


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64)


def type_scores(adata, tissue: str | None) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Per-cell score of each type with enough measured markers, and the
    measured markers (sample spelling) behind each."""
    index = {symbol_key(g): i for i, g in enumerate(adata.var_names)}
    scores: dict[str, np.ndarray] = {}
    measured: dict[str, list[str]] = {}
    for cell_type, genes in candidate_types(tissue).items():
        cols = sorted({index[symbol_key(g)] for g in genes if symbol_key(g) in index})
        if len(cols) < MIN_MEASURED_MARKERS:
            continue
        x = _dense(adata.X[:, cols])
        sd = x.std(axis=0)
        keep = sd > 0
        if keep.sum() < MIN_MEASURED_MARKERS:
            continue
        z = (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]
        scores[cell_type] = z.mean(axis=1)
        measured[cell_type] = [str(adata.var_names[c]) for c, k in zip(cols, keep) if k]
    return scores, measured


def _call(means: dict[str, float]) -> tuple[str | None, str | None]:
    """Best entry and the runner-up of another type, if the best clears the
    score thresholds. Entries are types or `type|subprogram`s."""
    ranked = sorted(means.items(), key=lambda kv: -kv[1])
    if not ranked:
        return None, None
    best, best_score = ranked[0]
    others = [kv for kv in ranked[1:] if parent_type(kv[0]) != parent_type(best)]
    runner = others[0] if others else (None, -np.inf)
    if best_score < MIN_GROUP_SCORE or best_score - runner[1] < MIN_MARGIN:
        return None, runner[0]
    return best, runner[0]


def annotate_groups(
    adata, groupby: str, markers: dict[str, list[dict]], tissue: str | None, *, seed: int = 0
) -> dict[str, dict]:
    """`{group: {"cell_type", "fdr", "score", "evidence_genes", "confidence",
    "runner_up", "measured_markers"}}`. `markers`: each group's significant
    markers (`analysis/markers.py`)."""
    from scipy.stats import mannwhitneyu

    labels = adata.obs[groupby].astype(str).to_numpy()
    groups = sorted(set(labels))
    scores, measured = type_scores(adata, tissue)
    rng = np.random.default_rng(seed)

    def unassigned(**extra) -> dict:
        return {
            "cell_type": UNASSIGNED,
            "fdr": None,
            "score": None,
            "evidence_genes": [],
            "confidence": None,
            "runner_up": None,
            "measured_markers": measured,
            **extra,
        }

    if not scores:
        return {g: unassigned() for g in groups}

    calls: dict[str, dict] = {}
    pending: list[tuple[str, str, float]] = []  # (group, type, p)
    for group in groups:
        in_group = labels == group
        if in_group.sum() < 2 or (~in_group).sum() < 2:
            calls[group] = unassigned()
            continue
        means = {t: float(s[in_group].mean()) for t, s in scores.items()}
        best, runner = _call(means)
        if best is None:
            calls[group] = unassigned(runner_up=runner and parent_type(runner))
            continue
        group_markers = {symbol_key(m["gene"]) for m in markers.get(group, [])}
        evidence = sorted(g for g in measured[best] if symbol_key(g) in group_markers)
        if len(evidence) < min(MIN_EVIDENCE_GENES, len(measured[best])):
            calls[group] = unassigned(runner_up=parent_type(best))
            continue
        p = float(mannwhitneyu(scores[best][in_group], scores[best][~in_group], alternative="greater").pvalue)

        idx = np.flatnonzero(in_group)
        agree = 0
        for _ in range(N_BOOTSTRAP):
            sample = rng.choice(idx, size=idx.size, replace=True)
            again, _r = _call({t: float(s[sample].mean()) for t, s in scores.items()})
            agree += again is not None and parent_type(again) == parent_type(best)
        calls[group] = {
            "cell_type": parent_type(best),
            "program": best,
            "fdr": None,
            "score": means[best],
            "evidence_genes": evidence,
            "confidence": agree / N_BOOTSTRAP,
            "runner_up": runner and parent_type(runner),
            "measured_markers": measured,
        }
        pending.append((group, best, p))

    if pending:
        fdr = benjamini_hochberg([p for _, _, p in pending])
        for (group, _type, _p), q in zip(pending, fdr):
            if q >= ANNOTATION_MAX_FDR:
                calls[group] = unassigned(runner_up=calls[group]["cell_type"])
            else:
                calls[group]["fdr"] = float(q)
    return calls


# Over-clustering for annotation: clusters only need to be pure, since
# clusters given the same type are reported together. k grows with the
# square root of the cell count, clamped. New engineering values.
MIN_ANNOTATION_CLUSTERS = 2
MAX_ANNOTATION_CLUSTERS = 20
CELLS_PER_CLUSTER_SCALE = 5
MIN_CELLS_FOR_ANNOTATION = 6
MIN_CELLS_PER_CLUSTER = 5
CONFIDENCE_NEIGHBORS = 15
STABLE_MARKER_FRACTION = 0.6
# A cell whose cluster could not be named: "unknown", not "confident".
UNASSESSED_CONFIDENCE = 0.5
ANNOTATION_CLUSTERING = "kmeans"
ANNOTATION_RESOLUTION = 1.0


def neighbourhood_agreement(
    adata, cell_types: list[str | None], tissue: str | None, *, broad: bool = False
) -> np.ndarray:
    """Per named cell: share of its `CONFIDENCE_NEIGHBORS` nearest cells (in
    expression PC space, itself excluded) whose own highest-scoring type is
    the type it was called (with `broad`, in the class it was called).
    Unnamed cells get `UNASSESSED_CONFIDENCE`."""
    from sklearn.neighbors import NearestNeighbors

    from nexus_agent.analysis.spatial_domains import _pcs

    n = adata.n_obs
    confidences = np.full(n, UNASSESSED_CONFIDENCE)
    named = [i for i, t in enumerate(cell_types) if t]
    scores, _measured = type_scores(adata, tissue)
    if not named or not scores or n < 2:
        return confidences
    entries = list(scores)
    own = np.array([parent_type(entries[j]) for j in np.vstack([scores[e] for e in entries]).argmax(axis=0)])
    if broad:
        own = np.array([broad_class(t) for t in own])
    k = min(CONFIDENCE_NEIGHBORS, n - 1)
    pcs = _pcs(adata)
    _dist, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(pcs).kneighbors(pcs[named])
    for row, i in enumerate(named):
        others = [j for j in neighbours[row] if j != i][:k]
        confidences[i] = float(np.mean(own[others] == cell_types[i]))
    return confidences


def annotation_cluster_count(n_cells: int) -> int:
    k = int(round((n_cells / CELLS_PER_CLUSTER_SCALE) ** 0.5))
    return max(MIN_ANNOTATION_CLUSTERS, min(MAX_ANNOTATION_CLUSTERS, k, n_cells // 3))


def annotate_cells(
    adata, tissue: str | None, *, broad: bool = False
) -> tuple[list[str | None], np.ndarray, list[dict], list[str]]:
    """Expression-only cell typing: over-cluster on expression PCs, find
    each cluster's markers (with bootstrap stability), name it from
    canonical marker scores (`annotate_groups`).

    Returns `(cell_types, confidences, clusters, reasoning)`; a cell's type
    is None when its cluster stayed unassigned. With `broad`, each call is
    reported as its broad class (`BROAD_CLASSES`): the same evidence asked to
    support less. On labelled data it raised the accuracy of calls at or above
    the claim floor from 0.91 to 0.94 on the CosMx lymph node and from 0.52 to
    0.74 on the Slide-seqV2 mouse ovary, the two labelled sets whose calls
    average below it. Adds `obs["nexus_annotation_cluster"]`. Expects log-normalized
    `adata.X`. Single-modality, so callers must mark the claims provisional
    (Art. V §1)."""
    from nexus_agent.analysis.markers import marker_stability, rank_markers
    from nexus_agent.analysis.spatial_domains import _kmeans, _pcs

    n = adata.n_obs
    if n < MIN_CELLS_FOR_ANNOTATION:
        return [None] * n, np.full(n, UNASSESSED_CONFIDENCE), [], [
            f"only {n} cell(s); too few to cluster and annotate"
        ]

    if ANNOTATION_CLUSTERING == "louvain":
        from nexus_agent.analysis.spatial_domains import _fold_small, louvain

        pcs = _pcs(adata)
        labels = _fold_small(pcs, louvain(pcs, resolution=ANNOTATION_RESOLUTION), min_size=MIN_CELLS_PER_CLUSTER)
        k = int(len(set(labels.tolist())))
    else:
        k = annotation_cluster_count(n)
        labels = _kmeans(_pcs(adata), k)
    work = adata.copy()
    work.obs["_cluster"] = [f"cluster_{c}" for c in labels]
    raw = rank_markers(work, "_cluster")
    stability = marker_stability(work, "_cluster", raw)
    markers = {
        g: [{**m, "stability": stability.get(g, {}).get(m["gene"], 0.0)} for m in ms] for g, ms in raw.items()
    }
    calls = annotate_groups(work, "_cluster", markers, tissue)

    adata.obs["nexus_annotation_cluster"] = work.obs["_cluster"].to_numpy()
    cell_types: list[str | None] = []
    for c in work.obs["_cluster"]:
        call = calls.get(c)
        cell_types.append(call["cell_type"] if call and call["cell_type"] != UNASSIGNED else None)
    if broad:
        cell_types = [t and broad_class(t) for t in cell_types]
        for call in calls.values():
            call["cell_type"] = broad_class(call["cell_type"])
    confidences = neighbourhood_agreement(adata, cell_types, tissue, broad=broad)

    clusters = []
    for name in sorted(set(work.obs["_cluster"]), key=lambda s: int(s.split("_")[1])):
        call = calls.get(name) or {"cell_type": UNASSIGNED, "fdr": None, "evidence_genes": [], "confidence": None}
        clusters.append(
            {
                "cluster": name,
                "n_cells": int((work.obs["_cluster"] == name).sum()),
                "cell_type": call["cell_type"],
                "fdr": call["fdr"],
                "score": call.get("score"),
                "evidence_genes": call["evidence_genes"],
                "confidence": call["confidence"],
                "runner_up": call.get("runner_up"),
                "markers": markers.get(name, []),
            }
        )
    named = sum(1 for t in cell_types if t)
    reasoning = [
        f"expression-only annotation: KMeans into {k} clusters on expression PCs; each cluster named after the "
        f"canonical-marker score ({_tissue_note(tissue)}) that is >= {MIN_GROUP_SCORE} SD "
        f"above the sample, beats the runner-up by {MIN_MARGIN}, is significant vs other cells (BH FDR < "
        f"{ANNOTATION_MAX_FDR}) and is backed by >= 1 significant marker; {named}/{n} cells named; a cell's "
        f"confidence = share of its {CONFIDENCE_NEIGHBORS} nearest cells (expression space) whose own top-scoring "
        f"type is the one called",
        *(["reported as broad cell classes, not types"] if broad else []),
        "types: " + ", ".join(f"{c['cluster']}={c['cell_type']} ({c['n_cells']})" for c in clusters),
    ]
    return cell_types, confidences, clusters, reasoning
