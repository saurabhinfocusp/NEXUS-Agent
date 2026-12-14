"""Reference-based cell typing: label transfer for single-cell data,
deconvolution for spot-based data.

Marker-based annotation (`analysis/annotation.py`) names expression
clusters from a short hand-written marker list. When the user can supply a
labelled reference (a single-cell or single-cell-resolution spatial
`AnnData` with a cell-type column), two better-founded options exist, and
which one applies depends on what one row of the query measures:

- **Label transfer** (`transfer_labels`), when a row is one cell (Xenium,
  MERFISH, CosMx, Slide-seq beads). A multinomial logistic regression is
  trained on the reference over the genes both datasets measure -- the
  model CellTypist uses (Dominguez Conde et al., Science 2022). Both are
  log-normalized and z-scored with the *reference's* gene means and SDs,
  as CellTypist does. Z-scoring each dataset on its own looked like a
  guard against platform scale differences, but it centres each dataset on
  its own mix of cell types, and cost 10-40 points of accuracy whenever the
  query's mix differed from the reference's (`benchmark/
  reference_benchmark.py`). Its probabilities
  are calibrated by temperature scaling on a held-out fifth of the
  reference; a cell whose calibrated probability is under
  `MIN_TRANSFER_CONFIDENCE` is left unnamed.
- **Deconvolution** (`deconvolve`), when a row is a spot or bin that
  holds several cells (Visium's 55 um spots, Visium HD bins). Each spot's
  counts are modelled as Poisson draws from a mixture of the reference's
  per-type expression profiles, as in RCTD (Cable et al., Nat Biotechnol
  2022), and the mixture weights -- the spot's cell-type proportions -- are
  fitted by EM. Before that, one gene-wise "platform effect" is estimated
  from the whole sample's pseudo-bulk, again as RCTD does, so a gene the
  spatial chemistry captures 3x less efficiently than the reference
  doesn't bias every spot. A spot's claim is its dominant type; its
  confidence is the share of gene-bootstrap refits that keep that type
  dominant.

Calling a spot by a single cell type is what the marker path does today;
`benchmark/reference_benchmark.py` measures how much that loses against
deconvolution on pseudo-spots with known composition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_SHARED_GENES = 20
MIN_REFERENCE_CELLS_PER_TYPE = 10
MAX_REFERENCE_CELLS = 50_000
CALIBRATION_FRACTION = 0.2
MIN_TRANSFER_CONFIDENCE = 0.5
UNASSESSED_CONFIDENCE = 0.5
Z_CLIP = 10.0
PREDICT_CHUNK = 50_000

INFORMATIVE_GENES_PER_TYPE = 50
MIN_INFORMATIVE_GENES = 50
PROFILE_PSEUDOCOUNT = 1e-6
PLATFORM_EFFECT_MAX_FOLD = 20.0
EM_MAX_ITERATIONS = 500
EM_TOLERANCE = 1e-6
N_BOOTSTRAP = 20
BOOTSTRAP_ITERATIONS = 100
DECONV_CHUNK = 4_000
COMPOSITION_MIN_SHARE = 0.05

# Platforms whose one row is a capture spot or bin rather than a cell.
SPOT_PLATFORM_PREFIXES = ("visium",)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def is_spot_based(adata) -> bool:
    """True when one row of `adata` is a capture spot or bin holding
    several cells: a Visium-family platform tag (`uns["platform"]`, set by
    `scripts/fetch_platform_datasets.py`) or Space Ranger's spot scale
    factors under `uns["spatial"]`."""
    platform = adata.uns.get("platform")
    if isinstance(platform, str) and platform.strip().lower().startswith(SPOT_PLATFORM_PREFIXES):
        return True
    spatial = adata.uns.get("spatial")
    if isinstance(spatial, dict):
        for library in spatial.values():
            scalefactors = library.get("scalefactors", {}) if isinstance(library, dict) else {}
            if "spot_diameter_fullres" in scalefactors:
                return True
    return False


def _is_log_transformed(adata) -> bool:
    if "log1p" in adata.uns:
        return True
    x = adata.X[: min(adata.n_obs, 2000)]
    values = x.data if sp.issparse(x) else np.asarray(x).ravel()
    values = values[values > 0]
    if values.size == 0:
        return False
    return bool(values.max() < 20 and not np.allclose(values, np.round(values)))


def _linear(adata) -> sp.csr_matrix:
    """`adata.X` on a linear (not log) scale, as CSR float64 -- counts or a
    library-size-normalized version of them; both serve, since every
    use below renormalizes per row."""
    x = adata.X
    x = x.tocsr(copy=True) if sp.issparse(x) else sp.csr_matrix(np.asarray(x))
    x = x.astype(np.float64)
    if _is_log_transformed(adata):
        x.data = np.expm1(x.data)
    x.data[x.data < 0] = 0
    x.eliminate_zeros()
    return x


def _row_normalized(x: sp.csr_matrix, target: float | None = None) -> sp.csr_matrix:
    totals = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1.0 if target is None else target, totals, out=np.zeros_like(totals), where=totals > 0)
    return sp.diags(scale) @ x


def shared_genes(query_genes, reference_genes) -> tuple[list[int], list[int], list[str]]:
    """Indices of the genes both datasets measure: exact names first, then a
    case-insensitive match (a mouse reference in `Gad1` style against a
    query in `GAD1` style). Returns `(query_idx, reference_idx, names)`."""
    reference_index = {}
    for j, g in enumerate(reference_genes):
        reference_index.setdefault(str(g), j)
        reference_index.setdefault(str(g).upper(), j)
    q_idx, r_idx, names, used = [], [], [], set()
    for i, g in enumerate(query_genes):
        j = reference_index.get(str(g), reference_index.get(str(g).upper()))
        if j is not None and j not in used:
            used.add(j)
            q_idx.append(i)
            r_idx.append(j)
            names.append(str(g))
    return q_idx, r_idx, names


def _reference_labels(reference, label_key: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """`(keep mask, labels, dropped types)`: cells with a label whose type
    has at least `MIN_REFERENCE_CELLS_PER_TYPE` cells."""
    if label_key not in reference.obs.columns:
        raise ValueError(
            f"the reference has no obs column {label_key!r}; its columns are {list(reference.obs.columns)}"
        )
    labels = reference.obs[label_key].astype(str).to_numpy()
    valid = ~reference.obs[label_key].isna().to_numpy()
    types, counts = np.unique(labels[valid], return_counts=True)
    kept = set(types[counts >= MIN_REFERENCE_CELLS_PER_TYPE])
    dropped = sorted(set(types) - kept)
    keep = valid & np.isin(labels, list(kept))
    if len(kept) < 2:
        raise ValueError(f"the reference needs at least 2 cell types with >= {MIN_REFERENCE_CELLS_PER_TYPE} cells")
    return keep, labels, dropped


def _check_overlap(names: list[str], query_n: int, reference_n: int) -> None:
    if len(names) < MIN_SHARED_GENES:
        raise ValueError(
            f"the query and the reference share only {len(names)} gene(s) (of {query_n} and {reference_n}); "
            f"at least {MIN_SHARED_GENES} are needed -- check that both use the same gene symbols and species"
        )


# Column names tried, in order, when no label column is given.
DEFAULT_LABEL_KEYS = ("cell_type", "celltype", "cell_types", "CellType", "cell_type_label", "annotation", "subclass")
MAX_LABEL_CATEGORIES = 500


def label_columns(reference) -> list[str]:
    """obs columns that could hold cell-type labels: text or categorical,
    with between 2 and `MAX_LABEL_CATEGORIES` distinct values."""
    out = []
    for name, column in reference.obs.items():
        # pandas 3 gives text columns the `str` dtype, pandas 2 `object`.
        if not (
            pd.api.types.is_object_dtype(column)
            or pd.api.types.is_string_dtype(column)
            or isinstance(column.dtype, pd.CategoricalDtype)
        ):
            continue
        if 2 <= column.nunique(dropna=True) <= MAX_LABEL_CATEGORIES:
            out.append(str(name))
    return out


def check_reference(query, reference, label_key: str | None = None) -> dict:
    """Validate a reference against a query before a run is queued, so a
    wrong label column or a gene-symbol mismatch fails at upload rather
    than minutes into the run. With no `label_key`, the first of
    `DEFAULT_LABEL_KEYS` present is used, else the only candidate column.
    Returns a summary; raises `ValueError` with what to fix."""
    candidates = label_columns(reference)
    if not label_key:
        label_key = next((k for k in DEFAULT_LABEL_KEYS if k in reference.obs.columns), None)
        if label_key is None and len(candidates) == 1:
            label_key = candidates[0]
        if label_key is None:
            hint = f"candidates: {', '.join(candidates)}" if candidates else "it has no text or categorical columns"
            raise ValueError(f"name the reference's cell-type label column ({hint})")
    if label_key not in reference.obs.columns:
        hint = f"candidates: {', '.join(candidates)}" if candidates else f"its columns are {list(reference.obs.columns)}"
        raise ValueError(f"the reference has no column {label_key!r} ({hint})")
    _, labels, dropped = _reference_labels(reference, label_key)
    _, _, names = shared_genes(query.var_names, reference.var_names)
    _check_overlap(names, query.n_vars, reference.n_vars)
    types = sorted(set(labels) - set(dropped) - {"nan"})
    return {
        "label_key": label_key,
        "n_cells": int(reference.n_obs),
        "n_types": len(types),
        "dropped_types": dropped,
        "shared_genes": len(names),
    }


# ---------------------------------------------------------------------------
# label transfer
# ---------------------------------------------------------------------------


@dataclass
class TransferResult:
    cell_types: list[str | None]
    confidences: np.ndarray
    probabilities: np.ndarray  # cells x types, calibrated
    types: list[str]
    shared_genes: list[str]
    temperature: float
    holdout_accuracy: float
    dropped_types: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)


def _log_scaled_stats(x: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """log1p(CP10k) of `x`, with its per-gene mean and SD."""
    logged = _row_normalized(x, 1e4).tocsr()
    logged.data = np.log1p(logged.data)
    mean = np.asarray(logged.mean(axis=0)).ravel()
    sq = np.asarray(logged.multiply(logged).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(sq - mean**2, 0))
    std[std == 0] = 1.0
    return logged, mean, std


def _scaled(logged: sp.csr_matrix, mean: np.ndarray, std: np.ndarray, rows=None) -> np.ndarray:
    block = logged[rows] if rows is not None else logged
    return np.clip((block.toarray() - mean) / std, -Z_CLIP, Z_CLIP)


def _fit_temperature(logits: np.ndarray, truth: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax

    def nll(log_t):
        return -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(truth)), truth].mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def transfer_labels(query, reference, label_key: str, *, seed: int = 0) -> TransferResult:
    """Label each query cell with a reference cell type (see module
    docstring). `query` and `reference` may be counts or log-normalized;
    neither is modified."""
    from scipy.special import softmax
    from sklearn.linear_model import LogisticRegression

    keep, labels, dropped = _reference_labels(reference, label_key)
    q_idx, r_idx, names = shared_genes(query.var_names, reference.var_names)
    _check_overlap(names, query.n_vars, reference.n_vars)

    rng = np.random.default_rng(seed)
    # Train on the reference's own mix of types (a random sample of at most
    # MAX_REFERENCE_CELLS): its type frequencies are the classifier's prior.
    # A per-type cap looked fairer but cost 10-15 points of accuracy on
    # MERFISH, by calling abundant types as rare ones.
    chosen = np.flatnonzero(keep)
    if len(chosen) > MAX_REFERENCE_CELLS:
        chosen = np.sort(rng.choice(chosen, size=MAX_REFERENCE_CELLS, replace=False))

    ref_logged, ref_mean, ref_std = _log_scaled_stats(_linear(reference[:, r_idx])[chosen])
    ref_x = _scaled(ref_logged, ref_mean, ref_std)
    types = sorted(set(labels[chosen]))
    y = np.searchsorted(types, labels[chosen])

    # Hold out a stratified fifth for temperature scaling.
    calibration = np.zeros(len(y), dtype=bool)
    for k in range(len(types)):
        idx = np.flatnonzero(y == k)
        n_cal = int(round(len(idx) * CALIBRATION_FRACTION))
        if n_cal and len(idx) - n_cal >= 2:
            calibration[rng.choice(idx, size=n_cal, replace=False)] = True
    clf = LogisticRegression(C=0.1, max_iter=1000)
    clf.fit(ref_x[~calibration], y[~calibration])
    if calibration.any():
        temperature = _fit_temperature(clf.decision_function(ref_x[calibration]), y[calibration])
        holdout_accuracy = float((clf.predict(ref_x[calibration]) == y[calibration]).mean())
    else:
        temperature, holdout_accuracy = 1.0, float("nan")

    q_logged, _q_mean, _q_std = _log_scaled_stats(_linear(query[:, q_idx]))
    probabilities = np.empty((query.n_obs, len(types)), dtype=np.float32)
    for start in range(0, query.n_obs, PREDICT_CHUNK):
        rows = slice(start, start + PREDICT_CHUNK)
        logits = clf.decision_function(_scaled(q_logged, ref_mean, ref_std, rows))
        probabilities[rows] = softmax(logits / temperature, axis=1)

    best = probabilities.argmax(axis=1)
    top = probabilities[np.arange(query.n_obs), best]
    named = top >= MIN_TRANSFER_CONFIDENCE
    cell_types = [types[b] if ok else None for b, ok in zip(best, named)]
    confidences = np.where(named, top, UNASSESSED_CONFIDENCE).astype(float)
    reasoning = [
        f"reference label transfer: logistic regression on {len(names)} shared gene(s), trained on "
        f"{int((~calibration).sum())} reference cell(s) of {len(types)} type(s) ('{label_key}'), log-normalized "
        f"and z-scored with the reference's gene statistics; probabilities temperature-scaled (T={temperature:.2f}) on "
        f"{int(calibration.sum())} held-out reference cell(s) (held-out accuracy {holdout_accuracy:.2f})",
        f"{int(named.sum())}/{query.n_obs} cell(s) named (calibrated probability >= {MIN_TRANSFER_CONFIDENCE}); "
        "calibration was fitted within the reference, so it does not account for any shift between the "
        "reference and this sample",
    ]
    if dropped:
        reasoning.append(f"reference types with < {MIN_REFERENCE_CELLS_PER_TYPE} cells left out: {', '.join(dropped)}")
    return TransferResult(
        cell_types, confidences, probabilities, types, names, temperature, holdout_accuracy, dropped, reasoning
    )


# ---------------------------------------------------------------------------
# deconvolution
# ---------------------------------------------------------------------------


@dataclass
class DeconvolutionResult:
    proportions: np.ndarray  # spots x types, rows sum to 1 (NaN for empty spots)
    dominant: list[str | None]
    confidences: np.ndarray  # gene-bootstrap stability of the dominant type
    types: list[str]
    genes: list[str]
    platform_effect: np.ndarray  # per gene, sample / reference capture
    dropped_types: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)


def reference_profiles(reference, label_key: str, r_idx: list[int]) -> tuple[list[str], np.ndarray, list[str]]:
    """`(types, profiles, dropped)`: each type's mean expression profile over
    the genes `r_idx`, from per-cell-normalized expression (every cell
    weighs the same, whatever its depth), rows summing to 1."""
    keep, labels, dropped = _reference_labels(reference, label_key)
    x = _row_normalized(_linear(reference[:, r_idx]))
    types = sorted(set(labels[keep]))
    profiles = np.vstack([np.asarray(x[np.flatnonzero(keep & (labels == t))].mean(axis=0)).ravel() for t in types])
    profiles += PROFILE_PSEUDOCOUNT
    return types, profiles / profiles.sum(axis=1, keepdims=True), dropped


def informative_genes(profiles: np.ndarray, per_type: int = INFORMATIVE_GENES_PER_TYPE) -> np.ndarray:
    """Column indices of the genes that tell the types apart: for each type,
    the `per_type` genes most over-expressed against the mean of the other
    types (RCTD selects its genes the same way). Small panels keep all
    genes."""
    k, g = profiles.shape
    if g <= max(MIN_INFORMATIVE_GENES, per_type * k):
        return np.arange(g)
    chosen: set[int] = set()
    for t in range(k):
        others = np.delete(profiles, t, axis=0).mean(axis=0)
        lfc = np.log(profiles[t] / others)
        chosen.update(np.argsort(-lfc)[:per_type].tolist())
    return np.array(sorted(chosen))


def _em(x: np.ndarray, profiles: np.ndarray, h: np.ndarray, *, iterations: int, weights=None) -> np.ndarray:
    """Poisson-mixture EM for each row's mixing weights over `profiles`
    (types x genes, rows summing to 1). The update multiplies each weight
    by its type's share of the expected counts; rows stay on the simplex."""
    xw = x if weights is None else x * weights
    depth = xw.sum(axis=1, keepdims=True)
    depth[depth == 0] = 1.0
    for _ in range(iterations):
        expected = h @ profiles
        np.maximum(expected, 1e-300, out=expected)
        updated = h * ((xw / expected) @ profiles.T) / depth
        converged = np.abs(updated - h).max() < EM_TOLERANCE
        h = updated
        if converged:
            break
    return h


def platform_effect(x: sp.csr_matrix, profiles: np.ndarray) -> np.ndarray:
    """Per-gene ratio of the sample's pseudo-bulk to what its fitted bulk
    composition predicts from the reference, clipped to
    `PLATFORM_EFFECT_MAX_FOLD` either way (RCTD's platform-effect step)."""
    bulk = np.asarray(_row_normalized(x).sum(axis=0)).ravel()[None, :]
    k = profiles.shape[0]
    h = _em(bulk, profiles, np.full((1, k), 1.0 / k), iterations=EM_MAX_ITERATIONS)
    expected = (h @ profiles).ravel() * bulk.sum()
    ratio = np.divide(bulk.ravel(), expected, out=np.ones_like(expected), where=expected > 0)
    return np.clip(ratio, 1 / PLATFORM_EFFECT_MAX_FOLD, PLATFORM_EFFECT_MAX_FOLD)


def deconvolve(
    query,
    reference,
    label_key: str,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    platform_correction: bool = True,
    seed: int = 0,
) -> DeconvolutionResult:
    """Cell-type proportions of each spot of `query` (see module docstring).
    `query` and `reference` may be counts or log-normalized; neither is
    modified. `platform_correction=False` skips the platform-effect step
    (the benchmark's ablation)."""
    q_idx, r_idx, names = shared_genes(query.var_names, reference.var_names)
    _check_overlap(names, query.n_vars, reference.n_vars)
    types, profiles, dropped = reference_profiles(reference, label_key, r_idx)
    genes = informative_genes(profiles)
    profiles = profiles[:, genes]
    profiles /= profiles.sum(axis=1, keepdims=True)
    x = _linear(query[:, q_idx])[:, genes].tocsr()

    effect = platform_effect(x, profiles) if platform_correction else np.ones(len(genes))
    adjusted = profiles * effect
    adjusted /= adjusted.sum(axis=1, keepdims=True)

    n, k = x.shape[0], len(types)
    empty = np.asarray(x.sum(axis=1)).ravel() == 0
    proportions = np.full((n, k), 1.0 / k)
    stability = np.zeros(n)
    rng = np.random.default_rng(seed)
    gene_draws = [np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes)) for _ in range(n_bootstrap)]
    for start in range(0, n, DECONV_CHUNK):
        rows = slice(start, start + DECONV_CHUNK)
        block = x[rows].toarray()
        h = _em(block, adjusted, proportions[rows], iterations=EM_MAX_ITERATIONS)
        proportions[rows] = h
        best = h.argmax(axis=1)
        agree = np.zeros(len(best))
        for w in gene_draws:
            hb = _em(block, adjusted, h, iterations=BOOTSTRAP_ITERATIONS, weights=w[None, :].astype(float))
            agree += hb.argmax(axis=1) == best
        stability[rows] = agree / max(n_bootstrap, 1)
    proportions[empty] = np.nan

    best = np.nan_to_num(proportions, nan=-1).argmax(axis=1)
    dominant = [None if empty[i] else types[b] for i, b in enumerate(best)]
    confidences = np.where(empty, UNASSESSED_CONFIDENCE, stability if n_bootstrap else UNASSESSED_CONFIDENCE)
    shifted = int(((effect > 2) | (effect < 0.5)).sum())
    reasoning = [
        f"reference deconvolution: each spot's counts modelled as a Poisson mixture of {k} reference profile(s) "
        f"('{label_key}') over {len(genes)} informative gene(s) of {len(names)} shared; proportions fitted by EM",
        f"platform effect estimated from the pseudo-bulk: {shifted}/{len(genes)} gene(s) captured > 2x "
        "differently from the reference, and the profiles were rescaled for it",
        f"a spot's claim is its dominant type; confidence = share of {n_bootstrap} gene-bootstrap refits that "
        "keep that type dominant",
    ]
    if empty.any():
        reasoning.append(f"{int(empty.sum())} spot(s) have no counts in the shared genes and are not deconvolved")
    if dropped:
        reasoning.append(f"reference types with < {MIN_REFERENCE_CELLS_PER_TYPE} cells left out: {', '.join(dropped)}")
    return DeconvolutionResult(
        proportions, dominant, confidences, types, [names[i] for i in genes], effect, dropped, reasoning
    )


def top_composition(row: np.ndarray, types: list[str], min_share: float = COMPOSITION_MIN_SHARE) -> dict[str, float]:
    """The types making up at least `min_share` of a spot, largest first."""
    if np.isnan(row).any():
        return {}
    order = np.argsort(-row)
    return {types[i]: round(float(row[i]), 3) for i in order if row[i] >= min_share}
