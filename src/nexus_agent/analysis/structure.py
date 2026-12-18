"""Is there any expression structure to annotate? A null test for Analyst.

Spatial has a null control for its claims (`analysis/spatial_domains.py`);
this is cell typing's. Its per-cell confidence (neighbourhood agreement)
stays moderate on pure noise, because clusters of noise still agree with
their own neighbours, so the gate needs a separate question answered: is
there more than one kind of cell here at all?

The test is Horn's parallel analysis, conditional on sequencing depth. If
the leading principal component explains no more variance than it does after
each gene is permuted across cells, there are no populations to name, and
Critic withholds the expression-derived claims (`agents/critic.py`).

**Why conditional on depth.** The first version permuted each gene over all
cells. That also destroys the one thing every sample has, cells sequenced to
different depths, and log-transformed counts of a single population with
real depths carry a strong leading component of their own. On such data
(`benchmark/comparison.py::make_null`, "depth_only") it reported structure on
13 of 14 datasets. So cells are sorted by depth into strata of about
`STRATUM_CELLS`; each gene is centred within its stratum, and permuted only
within it. Whatever depth does to a gene is then in the null too. Nothing is
assumed about the count distribution, so already-normalized input works.

The decision has two parts. A permutation test: with `N_PERMUTATIONS` = 19
the leading eigenvalue must exceed all 19 null ones (p = 0.05). And an
effect size: it must be at least `MIN_EIGENVALUE_RATIO` times the largest
null one, so a sliver of structure that is significant but negligible does
not count. The transform and the ratio were chosen on the development split
by a rule recorded beforehand (`scripts/tune_null_tests.py`,
`examples_out/tuning_choices.json`).
"""

from __future__ import annotations

import numpy as np

N_PERMUTATIONS = 19
MAX_CELLS = 5000
MAX_GENES = 2000
N_COMPONENTS = 10
MIN_CELLS = 30
MIN_GENES = 5
MIN_EIGENVALUE_RATIO = 1.27
# Cells per depth stratum: enough to permute within, few enough that depth
# barely varies inside one.
STRATUM_CELLS = 20
# "counts": log1p of the input; "depth_normalized": log1p after scaling every
# cell to the median depth.
TRANSFORM = "depth_normalized"


def depth_strata(depth: np.ndarray, size: int) -> list[np.ndarray]:
    """Cell indices grouped into consecutive blocks of about `size` cells of
    similar depth."""
    order = np.argsort(depth, kind="stable")
    return np.array_split(order, max(1, int(round(depth.size / size))))


def _top_eigenvalues(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Leading eigenvalues of the correlation matrix of `x` (columns
    standardized already), largest first."""
    from sklearn.utils.extmath import randomized_svd

    _u, s, _vt = randomized_svd(x, n_components=k, n_iter=4, random_state=seed)
    return (s**2) / max(1, x.shape[0] - 1)


def expression_structure(adata, *, seed: int = 0, transform: str = TRANSFORM) -> dict:
    """`{"structured": bool | None, "p_value", "eigenvalue_ratio",
    "significant_components", "top_eigenvalue", "null_max_top_eigenvalue",
    "n_cells", "n_genes", "n_permutations"}`. Expects `adata.X` before
    normalization (log1p is applied here). `structured` is None when the
    sample is too small to test (callers then withhold nothing). Cells are
    subsampled to `MAX_CELLS` and genes restricted to the `MAX_GENES` most
    variable."""
    rng = np.random.default_rng(seed)
    n_obs, n_vars = adata.n_obs, adata.n_vars
    base = {"n_permutations": N_PERMUTATIONS, "method": "parallel analysis (Horn), permuting genes within depth strata"}
    if n_obs < MIN_CELLS or n_vars < MIN_GENES:
        return {**base, "structured": None, "n_cells": int(n_obs), "n_genes": int(n_vars),
                "reason": "too few cells or genes to test"}

    rows = np.sort(rng.choice(n_obs, size=MAX_CELLS, replace=False)) if n_obs > MAX_CELLS else np.arange(n_obs)
    x = adata.X[rows]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    x = np.clip(np.asarray(x, dtype=np.float64), 0, None)
    depth = x.sum(axis=1)
    if transform == "depth_normalized":
        positive = depth > 0
        scale = np.ones_like(depth)
        if positive.any():
            scale[positive] = np.median(depth[positive]) / depth[positive]
        x *= scale[:, None]
    np.log1p(x, out=x)
    sd = x.std(axis=0)
    keep = np.flatnonzero(sd > 0)
    if keep.size > MAX_GENES:
        keep = keep[np.argsort(sd[keep])[::-1][:MAX_GENES]]
    x = x[:, keep]
    strata = depth_strata(depth, STRATUM_CELLS)
    for cells in strata:
        x[cells] -= x[cells].mean(axis=0)
    sd = x.std(axis=0)
    x = x[:, sd > 1e-12] / sd[sd > 1e-12]
    if x.shape[1] < MIN_GENES:
        return {**base, "structured": None, "n_cells": int(len(rows)), "n_genes": int(x.shape[1]),
                "reason": "too few variable genes to test"}
    k = int(min(N_COMPONENTS, x.shape[0] - 1, x.shape[1] - 1))

    def _permuted() -> np.ndarray:
        out = np.empty_like(x)
        for cells in strata:
            out[cells] = rng.permuted(x[cells], axis=0)
        return out

    def _centred(m: np.ndarray) -> np.ndarray:
        return m - m.mean(axis=1, keepdims=True)

    # Each null draw is permuted first and centred after, exactly as the
    # observed data were centred.
    observed = _top_eigenvalues(_centred(x), k, seed)
    null = np.stack([_top_eigenvalues(_centred(_permuted()), k, seed + 1 + i) for i in range(N_PERMUTATIONS)])
    null_max = null.max(axis=0)
    exceed = observed > null_max
    significant = int(np.argmin(exceed)) if not exceed.all() else int(k)
    p_value = float((1 + int((null[:, 0] >= observed[0]).sum())) / (N_PERMUTATIONS + 1))
    ratio = float(observed[0] / null_max[0]) if null_max[0] > 0 else float("inf")
    return {
        **base,
        "structured": bool(exceed[0] and ratio >= MIN_EIGENVALUE_RATIO),
        "eigenvalue_ratio": ratio,
        "p_value": p_value,
        "significant_components": significant,
        "top_eigenvalue": float(observed[0]),
        "null_max_top_eigenvalue": float(null_max[0]),
        "n_cells": int(x.shape[0]),
        "n_genes": int(x.shape[1]),
    }
