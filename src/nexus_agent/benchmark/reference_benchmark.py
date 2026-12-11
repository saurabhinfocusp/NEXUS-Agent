"""Benchmark of reference-based cell typing (`analysis/reference.py`).

Four experiments, each scoring what the Analyst runs against published
labels and against other methods:

- **G. Label transfer within a dataset.** The labelled cells are split into
  a reference and a query by tissue section (Moffitt MERFISH: alternate
  Bregma slices) or, for a single section, by ten alternating bands along x.
  No platform shift, so this is the easy case.
- **X. Label transfer across datasets.** Allen Brain Cell Atlas MERFISH
  (reference, subclass labels) onto Moffitt's hypothalamus MERFISH (query):
  a different lab, panel (94 shared genes) and taxonomy. Scored at the
  marker list's cell classes, the only vocabulary the two share.
- **H. Deconvolution of pseudo-spots.** Visium-like spots (55 um across,
  every 100 um) are laid over the query bands of a single-cell MERFISH
  dataset and the counts of the cells inside summed, so each spot's true
  composition is known. Run as is, and with a simulated platform shift
  (every gene's capture rescaled by a log-normal factor, SD 0.7).
- **I. Deconvolution of real Visium.** The 10x adult mouse brain Visium
  section (squidpy `visium_hne`) against the Allen MERFISH section, checked
  against expectations written down before the run: each listed reference
  class should be most abundant in the anatomical region named for it.

Baselines: what the Analyst did before (marker-based annotation, which on
spots calls one type per spot), the agent-style top-marker overlap, a kNN
vote in a shared PCA space, NNLS against the reference's mean profiles, and
-- with `scvi=True` -- the published scvi-tools models scANVI (transfer)
and Stereoscope (deconvolution).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from nexus_agent.benchmark.comparison import (
    TYPE_LABEL_MAPS,
    allen_types,
    reliability,
    top_marker_overlap,
)
from nexus_agent.benchmark.spatial_benchmark import _load

logger = logging.getLogger(__name__)

SPOT_DIAMETER_UM = 55.0
SPOT_SPACING_UM = 100.0
MIN_CELLS_PER_SPOT = 1
PLATFORM_SHIFT_SD = 0.7
KNN_NEIGHBOURS = 15
KNN_PCS = 50
SCVI_MAX_REFERENCE_CELLS = 20_000

# How each labelled dataset is split into reference and query, and where
# its cell coordinates are in micrometres (None: not used for pseudo-spots).
SPLITS = {
    "merfish": {"label": "Cell_class", "drop": {"Ambiguous"}, "section": "Bregma", "tissue": "brain",
                "um": lambda a: a.obs[["Centroid_X", "Centroid_Y"]].to_numpy(float)},
    "allen_merfish_brain": {"label": "class", "drop": set(), "section": None, "tissue": "brain",
                            "um": lambda a: np.asarray(a.obsm["spatial"], float) * 1000.0},
    "seqfish": {"label": "celltype_mapped_refined", "drop": set(), "section": None, "tissue": None, "um": None},
    "slideseqv2": {"label": "cluster", "drop": set(), "section": None, "tissue": "brain", "um": None},
}

# Experiment I's expectations, fixed before the run: the reference class
# whose mean proportion should peak in this region of `visium_hne`.
VISIUM_EXPECTED_PEAKS = {
    "31 OPC-Oligo": "Fiber_tract",
    "30 Astro-Epen": "Lateral_ventricle",
    "04 DG-IMN Glut": "Pyramidal_layer_dentate_gyrus",
    "09 CNU-LGE GABA": "Striatum",
    "01 IT-ET Glut": "Cortex",
}
# Reference classes the Visium section can't contain (it has no cerebellum).
VISIUM_ABSENT_CLASSES = ("28 CB GABA", "29 CB Glut")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def _labelled(name: str, data_dir: Path):
    spec = SPLITS[name]
    adata = _load(name, data_dir, 0, 0)
    labels = adata.obs[spec["label"]]
    keep = (~labels.isna()).to_numpy() & ~labels.astype(str).isin(spec["drop"]).to_numpy()
    adata = adata[keep].copy()
    adata.obs["_label"] = adata.obs[spec["label"]].astype(str)
    return adata


SPLIT_BANDS = 10


def split_reference_query(name: str, data_dir: Path):
    """`(reference, query)`: alternate tissue sections when the dataset has
    several, else alternate bands of the section along x.

    Not left/right halves: in a sagittal brain section the posterior half
    holds the whole cerebellum (60% of the Allen query, absent from the
    anterior reference), which caps any method at 0.34; seqFISH's embryo
    halves cap it at 0.76. Bands keep the two sets spatially disjoint with
    a comparable cell-type mix."""
    spec = SPLITS[name]
    adata = _labelled(name, data_dir)
    if spec["section"]:
        sections = np.sort(adata.obs[spec["section"]].astype(float).unique())
        in_reference = adata.obs[spec["section"]].astype(float).isin(sections[::2]).to_numpy()
    else:
        x = np.asarray(adata.obsm["spatial"], float)[:, 0]
        edges = np.quantile(x, np.linspace(0, 1, SPLIT_BANDS + 1)[1:-1])
        in_reference = np.searchsorted(edges, x, side="right") % 2 == 0
    return adata[in_reference].copy(), adata[~in_reference].copy()


def _subsample(adata, n: int, seed: int):
    if n and adata.n_obs > n:
        idx = np.sort(np.random.default_rng(seed).choice(adata.n_obs, size=n, replace=False))
        return adata[idx].copy()
    return adata


def _normalized(adata):
    from nexus_agent.analyst.ingestion import normalize

    out = adata.copy()
    normalize(out)
    return out


def coarse_map(name: str, labels) -> dict[str, frozenset[str]]:
    """Native label -> the marker list's cell classes it belongs to (empty
    when it can't be scored)."""
    fixed = TYPE_LABEL_MAPS.get(name)
    out = {}
    for label in set(labels):
        types = fixed.get(label) if fixed is not None else allen_types(label)
        out[label] = frozenset(types or ())
    return out


# ---------------------------------------------------------------------------
# label-transfer methods
# ---------------------------------------------------------------------------


def _shared_scaled(query, reference):
    """Both datasets over their shared genes, log1p(CP10k), z-scored with the
    reference's gene statistics -- the feature space `transfer_labels` uses."""
    from nexus_agent.analysis.reference import _linear, _log_scaled_stats, _scaled, shared_genes

    q_idx, r_idx, _names = shared_genes(query.var_names, reference.var_names)
    r_logged, mean, std = _log_scaled_stats(_linear(reference[:, r_idx]))
    q_logged, _m, _s = _log_scaled_stats(_linear(query[:, q_idx]))
    return _scaled(q_logged, mean, std), _scaled(r_logged, mean, std)


def knn_transfer(query, reference) -> list[str]:
    """Majority vote of the `KNN_NEIGHBOURS` nearest reference cells in the
    reference's PCA space."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier

    q, r = _shared_scaled(query, reference)
    pca = PCA(n_components=min(KNN_PCS, r.shape[1] - 1, r.shape[0] - 1), random_state=0).fit(r)
    clf = KNeighborsClassifier(n_neighbors=KNN_NEIGHBOURS).fit(pca.transform(r), reference.obs["_label"].to_numpy())
    return list(clf.predict(pca.transform(q)))


def _integer_counts(adata):
    x = adata.X.tocsr(copy=True) if sp.issparse(adata.X) else sp.csr_matrix(np.asarray(adata.X))
    from nexus_agent.analysis.reference import _is_log_transformed

    if _is_log_transformed(adata):
        x.data = np.expm1(x.data)
    x.data = np.round(x.data)
    x.eliminate_zeros()
    out = adata.copy()
    out.X = x.astype(np.float32)
    return out


# Lightning accelerator for the scvi-tools baselines: "auto" trains on a GPU
# when one is visible, "cpu" forces CPU. Only these baselines use it; the
# methods under test run on CPU either way.
SCVI_ACCELERATOR = "auto"


def _quiet_scvi():
    import scvi  # noqa: F401  -- imported for its side effect on logging config

    for name in ("scvi", "lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)


def scanvi_transfer(query, reference, *, seed: int = 0) -> list[str]:
    """scANVI (Xu et al., Mol Syst Biol 2021): an scVI model of reference and
    query together, with dataset as batch, then semi-supervised on the
    reference labels."""
    import anndata as ad
    import scvi

    from nexus_agent.analysis.reference import shared_genes

    _quiet_scvi()
    scvi.settings.seed = seed
    q_idx, r_idx, names = shared_genes(query.var_names, reference.var_names)
    ref = _subsample(_integer_counts(reference[:, r_idx]), SCVI_MAX_REFERENCE_CELLS, seed)
    qry = _integer_counts(query[:, q_idx])
    ref.var_names = qry.var_names = names
    both = ad.concat([ref, qry], label="_dataset", keys=["reference", "query"], index_unique="-")
    both.obs["_scanvi_label"] = list(ref.obs["_label"]) + ["Unknown"] * qry.n_obs
    scvi.model.SCVI.setup_anndata(both, labels_key="_scanvi_label", batch_key="_dataset")
    vae = scvi.model.SCVI(both)
    vae.train(max_epochs=50, accelerator=SCVI_ACCELERATOR, enable_progress_bar=False)
    model = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
    model.train(max_epochs=20, accelerator=SCVI_ACCELERATOR, enable_progress_bar=False)
    return list(model.predict(both[both.obs["_dataset"] == "query"]))


def _score_transfer(truth, called, coarse_truth, coarse_called) -> dict:
    truth = np.asarray(truth)
    called_arr = np.array([c if c is not None else "" for c in called])
    named = called_arr != ""
    out = {
        "coverage": float(named.mean()),
        "accuracy_named": float((called_arr[named] == truth[named]).mean()) if named.any() else None,
        "correct_of_all": float((called_arr == truth).mean()),
    }
    if coarse_truth is not None:
        scorable = np.array([bool(coarse_truth.get(t)) for t in truth])
        hit = np.array([bool(coarse_truth.get(t, frozenset()) & coarse_called(c)) for t, c in zip(truth, called)])
        out["coarse_correct_of_all"] = float(hit[scorable].mean()) if scorable.any() else None
        out["coarse_n_scorable"] = int(scorable.sum())
    return out


def _score_markers(truth, called, coarse_truth) -> dict:
    """Marker calls are marker-list names, so they're scored at the coarse
    level only."""
    scorable = np.array([bool(coarse_truth.get(t)) for t in truth])
    hit = np.array([c is not None and c in coarse_truth.get(t, frozenset()) for t, c in zip(truth, called)])
    named = np.array([c is not None for c in called])
    return {
        "coverage": float(named.mean()),
        "coarse_correct_of_all": float(hit[scorable].mean()) if scorable.any() else None,
        "coarse_n_scorable": int(scorable.sum()),
    }


def _calibration(confidence: np.ndarray, correct: np.ndarray) -> dict:
    rel = reliability(confidence.tolist(), correct.tolist())
    order = np.argsort(-confidence)
    top = order[: max(1, int(round(0.15 * len(order))))]
    return {
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "ece": rel.get("ece"),
        "accuracy_top15pct": float(correct[top].mean()),
    }


def _transfer_methods(query, reference, name_query: str, tissue: str | None, *, coarse_called, scvi: bool, seed: int):
    from nexus_agent.analysis.annotation import annotate_cells
    from nexus_agent.analysis.reference import transfer_labels

    truth = query.obs["_label"].to_numpy()
    coarse_truth = coarse_map(name_query, truth) if (name_query in TYPE_LABEL_MAPS or name_query.startswith("allen")) else None
    methods, timings = {}, {}

    start = time.perf_counter()
    result = transfer_labels(query, reference, "_label", seed=seed)
    timings["nexus_transfer"] = time.perf_counter() - start
    methods["nexus_transfer"] = _score_transfer(truth, result.cell_types, coarse_truth, coarse_called)
    top = np.array(result.types)[result.probabilities.argmax(axis=1)]
    methods["nexus_transfer"]["calibration"] = _calibration(result.probabilities.max(axis=1), top == truth)
    methods["nexus_transfer"]["argmax_accuracy"] = float((top == truth).mean())

    start = time.perf_counter()
    methods["knn"] = _score_transfer(truth, knn_transfer(query, reference), coarse_truth, coarse_called)
    timings["knn"] = time.perf_counter() - start

    if scvi:
        start = time.perf_counter()
        try:
            methods["scanvi"] = _score_transfer(truth, scanvi_transfer(query, reference, seed=seed), coarse_truth, coarse_called)
        except Exception as exc:  # noqa: BLE001 -- a baseline failing is reported, not fatal
            logger.warning("scANVI failed", exc_info=True)
            methods["scanvi"] = {"error": str(exc)}
        timings["scanvi"] = time.perf_counter() - start

    if coarse_truth is not None:
        normalized = _normalized(query)
        start = time.perf_counter()
        calls, _conf, _clusters, _r = annotate_cells(normalized, tissue)
        timings["nexus_markers"] = time.perf_counter() - start
        methods["nexus_markers"] = _score_markers(truth, calls, coarse_truth)
        methods["agent_style_top_markers"] = _score_markers(truth, top_marker_overlap(normalized, tissue), coarse_truth)
    return methods, timings


def transfer_within(name: str, data_dir: Path, *, max_cells: int, seed: int, scvi: bool) -> dict:
    """Experiment G on one dataset and seed."""
    reference, query = split_reference_query(name, data_dir)
    query = _subsample(query, max_cells, seed)
    coarse_ref = coarse_map(name, reference.obs["_label"].unique())
    methods, timings = _transfer_methods(
        query, reference, name, SPLITS[name]["tissue"],
        coarse_called=lambda c: coarse_ref.get(c, frozenset()) if c else frozenset(), scvi=scvi, seed=seed,
    )
    return {"dataset": name, "seed": seed, "n_reference": int(reference.n_obs), "n_query": int(query.n_obs),
            "n_types": int(reference.obs["_label"].nunique()), "methods": methods, "seconds": timings}


def transfer_across(data_dir: Path, *, max_cells: int, seed: int, scvi: bool) -> dict:
    """Experiment X: Allen MERFISH subclasses onto Moffitt MERFISH."""
    reference = _load("allen_merfish_brain", data_dir, 0, 0)
    reference.obs["_label"] = reference.obs["subclass"].astype(str)
    query = _subsample(_labelled("merfish", data_dir), max_cells, seed)
    methods, timings = _transfer_methods(
        query, reference, "merfish", "brain",
        coarse_called=lambda c: frozenset(allen_types(c) or ()) if c else frozenset(), scvi=scvi, seed=seed,
    )
    # Native labels differ between the two taxonomies; only coarse scores apply.
    for m in methods.values():
        for key in ("accuracy_named", "correct_of_all", "argmax_accuracy", "calibration"):
            m.pop(key, None)
    return {"dataset": "allen_merfish_brain -> merfish", "seed": seed, "n_reference": int(reference.n_obs),
            "n_query": int(query.n_obs), "methods": methods, "seconds": timings}


# ---------------------------------------------------------------------------
# deconvolution
# ---------------------------------------------------------------------------


def pseudo_spots(query, types: list[str], coords_um: np.ndarray, sections=None):
    """Visium-like spots over `query`'s cells: `(spot AnnData of summed
    counts, true proportions over `types`, cells per spot)`."""
    import anndata as ad

    from nexus_agent.analysis.reference import _linear

    x = _linear(query)
    labels = query.obs["_label"].to_numpy()
    sections = np.zeros(query.n_obs) if sections is None else np.asarray(sections)
    rows, truth, sizes = [], [], []
    type_index = {t: i for i, t in enumerate(types)}
    for section in np.unique(sections):
        members = np.flatnonzero(sections == section)
        xy = coords_um[members]
        for cx in np.arange(xy[:, 0].min(), xy[:, 0].max(), SPOT_SPACING_UM):
            for cy in np.arange(xy[:, 1].min(), xy[:, 1].max(), SPOT_SPACING_UM):
                inside = members[np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= SPOT_DIAMETER_UM / 2]
                inside = inside[[labels[i] in type_index for i in inside]]
                if len(inside) < MIN_CELLS_PER_SPOT:
                    continue
                rows.append(np.asarray(x[inside].sum(axis=0)).ravel())
                share = np.zeros(len(types))
                for i in inside:
                    share[type_index[labels[i]]] += 1
                truth.append(share / len(inside))
                sizes.append(len(inside))
    spots = ad.AnnData(X=sp.csr_matrix(np.vstack(rows).astype(np.float32)), var=query.var[[]].copy())
    spots.obs_names = [f"spot_{i}" for i in range(spots.n_obs)]
    return spots, np.vstack(truth), np.array(sizes)


def nnls_deconvolution(spots, reference, types: list[str]) -> np.ndarray:
    """Non-negative least squares of each spot's normalized expression on
    the reference's mean profiles, rescaled to sum to 1."""
    from scipy.optimize import nnls

    from nexus_agent.analysis.reference import _linear, _row_normalized, reference_profiles, shared_genes

    q_idx, r_idx, _names = shared_genes(spots.var_names, reference.var_names)
    ref_types, profiles, _dropped = reference_profiles(reference, "_label", r_idx)
    assert ref_types == types
    x = _row_normalized(_linear(spots[:, q_idx])).toarray()
    out = np.zeros((x.shape[0], len(types)))
    for i, row in enumerate(x):
        w, _ = nnls(profiles.T, row)
        out[i] = w / w.sum() if w.sum() > 0 else np.full(len(types), 1 / len(types))
    return out


def stereoscope_deconvolution(spots, reference, types: list[str], *, seed: int = 0) -> np.ndarray:
    """Stereoscope (Andersson et al., Commun Biol 2020), scvi-tools port."""
    import scvi
    from scvi.external import RNAStereoscope, SpatialStereoscope

    from nexus_agent.analysis.reference import shared_genes

    _quiet_scvi()
    scvi.settings.seed = seed
    q_idx, r_idx, names = shared_genes(spots.var_names, reference.var_names)
    ref = _subsample(_integer_counts(reference[:, r_idx]), SCVI_MAX_REFERENCE_CELLS, seed)
    spt = _integer_counts(spots[:, q_idx])
    ref.var_names = spt.var_names = names
    ref.obs["_label"] = ref.obs["_label"].astype("category")
    RNAStereoscope.setup_anndata(ref, labels_key="_label")
    rna = RNAStereoscope(ref)
    rna.train(max_epochs=100, accelerator=SCVI_ACCELERATOR, enable_progress_bar=False)
    SpatialStereoscope.setup_anndata(spt)
    model = SpatialStereoscope.from_rna_model(spt, rna)
    model.train(max_epochs=1000, accelerator=SCVI_ACCELERATOR, enable_progress_bar=False)
    proportions = model.get_proportions()
    return proportions[types].to_numpy()


def _one_hot(calls, types: list[str]) -> np.ndarray:
    out = np.zeros((len(calls), len(types)))
    for i, c in enumerate(calls):
        if c in types:
            out[i, types.index(c)] = 1.0
    return out


def _proportion_scores(estimate: np.ndarray, truth: np.ndarray) -> dict:
    eps = 1e-12
    p, q = np.clip(estimate, eps, None), np.clip(truth, eps, None)
    m = (p + q) / 2
    jsd = 0.5 * (p * np.log(p / m)).sum(1) + 0.5 * (q * np.log(q / m)).sum(1)
    per_type = [np.corrcoef(estimate[:, k], truth[:, k])[0, 1] for k in range(truth.shape[1])
                if truth[:, k].std() > 0 and estimate[:, k].std() > 0]
    return {
        "rmse": float(np.sqrt(((estimate - truth) ** 2).mean())),
        "mean_jsd": float(jsd.mean() / np.log(2)),
        "dominant_accuracy": float((estimate.argmax(1) == truth.argmax(1)).mean()),
        "mean_type_pearson": float(np.mean(per_type)) if per_type else None,
    }


def _coarse_proportions(matrix: np.ndarray, types: list[str], coarse: dict, groups: list[frozenset]) -> np.ndarray:
    """Sum proportions of native `types` into the coarse classes `groups`
    (+ one "other" for unscorable types)."""
    out = np.zeros((matrix.shape[0], len(groups) + 1))
    for k, t in enumerate(types):
        group = coarse.get(t)
        out[:, groups.index(group) if group in groups else len(groups)] += matrix[:, k]
    return out


def deconvolution_pseudo_spots(name: str, data_dir: Path, *, seed: int, shift: bool, scvi: bool) -> dict:
    """Experiment H on one dataset, with or without a simulated platform shift."""
    from nexus_agent.analysis.annotation import annotate_cells
    from nexus_agent.analysis.reference import deconvolve, transfer_labels

    spec = SPLITS[name]
    reference, query = split_reference_query(name, data_dir)
    types = sorted(t for t, n in reference.obs["_label"].value_counts().items() if n >= 10)
    sections = query.obs[spec["section"]].to_numpy() if spec["section"] else None
    spots, truth, sizes = pseudo_spots(query, types, spec["um"](query), sections)
    if shift:
        rng = np.random.default_rng(seed)
        capture = np.exp(rng.normal(0.0, PLATFORM_SHIFT_SD, size=spots.n_vars))
        spots.X = sp.csr_matrix(spots.X.multiply(capture[None, :]))
    reference = reference[reference.obs["_label"].isin(types)].copy()

    estimates, timings, extra = {}, {}, {}
    start = time.perf_counter()
    result = deconvolve(spots, reference, "_label", seed=seed)
    timings["nexus_deconvolution"] = time.perf_counter() - start
    estimates["nexus_deconvolution"] = result.proportions
    correct = result.proportions.argmax(1) == truth.argmax(1)
    extra["nexus_deconvolution"] = {"calibration": _calibration(result.confidences, correct)}

    start = time.perf_counter()
    estimates["nexus_no_platform_correction"] = deconvolve(
        spots, reference, "_label", n_bootstrap=0, platform_correction=False, seed=seed
    ).proportions
    timings["nexus_no_platform_correction"] = time.perf_counter() - start

    start = time.perf_counter()
    estimates["nnls"] = nnls_deconvolution(spots, reference, types)
    timings["nnls"] = time.perf_counter() - start

    if scvi:
        start = time.perf_counter()
        try:
            estimates["stereoscope"] = stereoscope_deconvolution(spots, reference, types, seed=seed)
        except Exception:  # noqa: BLE001
            logger.warning("Stereoscope failed", exc_info=True)
        timings["stereoscope"] = time.perf_counter() - start

    start = time.perf_counter()
    transferred = transfer_labels(spots, reference, "_label", seed=seed)
    estimates["spot_as_cell_transfer"] = _one_hot(
        [transferred.types[i] for i in transferred.probabilities.argmax(1)], types
    )
    timings["spot_as_cell_transfer"] = time.perf_counter() - start

    methods = {m: {**_proportion_scores(e, truth), **extra.get(m, {})} for m, e in estimates.items()}

    # The marker path names marker-list classes, so it joins at that level.
    coarse = coarse_map(name, types)
    groups = sorted({g for g in coarse.values() if g}, key=lambda g: sorted(g))
    truth_coarse = _coarse_proportions(truth, types, coarse, groups)
    for m, e in estimates.items():
        estimate = _coarse_proportions(e, types, coarse, groups)
        methods[m]["coarse_rmse"] = float(np.sqrt(((estimate - truth_coarse) ** 2).mean()))
        methods[m]["coarse_dominant_accuracy"] = float((estimate.argmax(1) == truth_coarse.argmax(1)).mean())
    if spec["tissue"]:
        start = time.perf_counter()
        calls, _c, _cl, _r = annotate_cells(_normalized(spots), spec["tissue"])
        timings["spot_as_cell_markers"] = time.perf_counter() - start
        marker_matrix = np.zeros_like(truth_coarse)
        for i, c in enumerate(calls):
            hits = [g for g, group in enumerate(groups) if c in group]
            marker_matrix[i, hits[0] if hits else len(groups)] = 1.0
        methods["spot_as_cell_markers"] = {
            "coarse_rmse": float(np.sqrt(((marker_matrix - truth_coarse) ** 2).mean())),
            "coarse_dominant_accuracy": float((marker_matrix.argmax(1) == truth_coarse.argmax(1)).mean()),
        }
    return {
        "dataset": name, "seed": seed, "platform_shift": shift, "n_spots": int(spots.n_obs),
        "cells_per_spot": {"mean": float(sizes.mean()), "median": float(np.median(sizes)), "max": int(sizes.max())},
        "n_types": len(types), "methods": methods, "seconds": timings,
    }


def deconvolution_visium(data_dir: Path, *, seed: int = 0, scvi: bool = False) -> dict:
    """Experiment I: real Visium against the Allen MERFISH section."""
    from nexus_agent.analysis.reference import deconvolve, transfer_labels

    spots = _load("visium_hne_adata", data_dir, 0, 0)
    regions = spots.obs["cluster"].astype(str).str.replace(r"_\d+$", "", regex=True).to_numpy()
    reference = _load("allen_merfish_brain", data_dir, 0, 0)
    reference.obs["_label"] = reference.obs["class"].astype(str)
    result = deconvolve(spots, reference, "_label", seed=seed)
    transferred = transfer_labels(spots, reference, "_label", seed=seed)
    estimates = {
        "nexus_deconvolution": result.proportions,
        "spot_as_cell_transfer": _one_hot([transferred.types[i] for i in transferred.probabilities.argmax(1)], result.types),
    }
    if scvi:
        try:
            estimates["stereoscope"] = stereoscope_deconvolution(
                spots, reference[reference.obs["_label"].isin(result.types)].copy(), result.types, seed=seed
            )
        except Exception:  # noqa: BLE001
            logger.warning("Stereoscope failed on Visium", exc_info=True)
    region_names = sorted(set(regions))
    methods = {}
    for method, matrix in estimates.items():
        by_region = {r: matrix[regions == r].mean(axis=0) for r in region_names}
        checks = {}
        for cls, expected in VISIUM_EXPECTED_PEAKS.items():
            if cls not in result.types:
                checks[cls] = {"expected": expected, "observed": None, "pass": None}
                continue
            k = result.types.index(cls)
            observed = max(region_names, key=lambda r: by_region[r][k])
            checks[cls] = {
                "expected": expected, "observed": observed, "pass": observed == expected,
                "share_in_expected": float(by_region[expected][k]),
                "share_elsewhere": float(matrix[regions != expected][:, k].mean()),
            }
        absent = [result.types.index(c) for c in VISIUM_ABSENT_CLASSES if c in result.types]
        methods[method] = {
            "checks": checks,
            "passed": sum(1 for c in checks.values() if c["pass"]),
            "n_checks": sum(1 for c in checks.values() if c["pass"] is not None),
            "share_assigned_to_absent_classes": float(matrix[:, absent].sum(axis=1).mean()) if absent else None,
        }
    return {
        "dataset": "visium_hne_adata <- allen_merfish_brain", "n_spots": int(spots.n_obs), "types": result.types,
        "informative_genes": len(result.genes), "methods": methods,
    }
