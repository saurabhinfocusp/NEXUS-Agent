"""Is there any expression structure to annotate? A null test for Analyst.

Spatial has a null control for its claims (niche coherence against shuffled
coordinates, `analysis/spatial_domains.py`); cell typing had none, and its
per-cell confidence (neighbourhood agreement) stays moderate on pure noise,
because clusters of noise still agree with their own neighbours. This is the
missing control: Horn's parallel analysis. If the leading principal
component of the expression explains no more variance than it does after
each gene is permuted across cells -- which keeps every gene's distribution
and destroys co-expression -- there are no cell populations to name, and
Critic withholds the expression-derived claims (`agents/critic.py`).

The test runs on log1p of the counts *before* library-size normalization,
with each cell's mean across genes removed. Normalizing first couples every
gene to the cell's total, a dependence that permuting genes destroys, so
the null would not be exchangeable with the data; on raw counts it is, and
a real difference in cell size is a per-cell offset that the row centring
removes.

The decision has two parts. A permutation test: with `N_PERMUTATIONS` = 19
the leading eigenvalue must exceed all 19 null ones (p = 0.05). And an
effect size: it must be at least `MIN_EIGENVALUE_RATIO` times the largest
null one, so a sliver of structure that is significant but negligible does
not count. On per-gene-permuted versions of 10 benchmark datasets (5 seeds
each) the ratio was at most 1.003, and on the real datasets 5.6-53; the
value was chosen after seeing those runs, which is why it sits far from both.
"""

from __future__ import annotations

import numpy as np

N_PERMUTATIONS = 19
MAX_CELLS = 5000
MAX_GENES = 2000
N_COMPONENTS = 10
MIN_CELLS = 30
MIN_GENES = 5
MIN_EIGENVALUE_RATIO = 1.5


def _top_eigenvalues(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Leading eigenvalues of the correlation matrix of `x` (columns
    standardized already), largest first."""
    from sklearn.utils.extmath import randomized_svd

    _u, s, _vt = randomized_svd(x, n_components=k, n_iter=4, random_state=seed)
    return (s**2) / max(1, x.shape[0] - 1)


def expression_structure(adata, *, seed: int = 0) -> dict:
    """`{"structured": bool | None, "p_value", "eigenvalue_ratio",
    "significant_components", "top_eigenvalue", "null_max_top_eigenvalue",
    "n_cells", "n_genes", "n_permutations"}`. Expects `adata.X` as counts,
    before normalization (log1p is applied here). `structured` is None
    when the sample is too small to test (callers then withhold nothing).
    Cells are subsampled to `MAX_CELLS` and genes restricted to the
    `MAX_GENES` most variable, which a per-gene permutation leaves unchanged,
    so the null is exact."""
    rng = np.random.default_rng(seed)
    n_obs, n_vars = adata.n_obs, adata.n_vars
    base = {"n_permutations": N_PERMUTATIONS, "method": "parallel analysis (Horn), per-gene permutation"}
    if n_obs < MIN_CELLS or n_vars < MIN_GENES:
        return {**base, "structured": None, "n_cells": int(n_obs), "n_genes": int(n_vars),
                "reason": "too few cells or genes to test"}

    rows = np.sort(rng.choice(n_obs, size=MAX_CELLS, replace=False)) if n_obs > MAX_CELLS else np.arange(n_obs)
    x = adata.X[rows]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    x = np.log1p(np.clip(np.asarray(x, dtype=np.float64), 0, None))
    sd = x.std(axis=0)
    keep = np.flatnonzero(sd > 0)
    if keep.size > MAX_GENES:
        keep = keep[np.argsort(sd[keep])[::-1][:MAX_GENES]]
    if keep.size < MIN_GENES:
        return {**base, "structured": None, "n_cells": int(len(rows)), "n_genes": int(keep.size),
                "reason": "too few variable genes to test"}
    x = x[:, keep]
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    k = int(min(N_COMPONENTS, x.shape[0] - 1, x.shape[1] - 1))

    def _centred(m: np.ndarray) -> np.ndarray:
        return m - m.mean(axis=1, keepdims=True)

    # Each null draw is permuted first and centred after, exactly as the
    # observed data were centred, so observed and null are exchangeable.
    observed = _top_eigenvalues(_centred(x), k, seed)
    null = np.stack(
        [_top_eigenvalues(_centred(rng.permuted(x, axis=0)), k, seed + 1 + i) for i in range(N_PERMUTATIONS)]
    )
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
