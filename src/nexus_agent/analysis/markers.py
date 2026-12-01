"""Marker genes per group, with bootstrap stability.

A marker is a gene significantly higher in one group than in all others:
Scanpy's Wilcoxon rank-sum test (`sc.tl.rank_genes_groups`), Benjamini-
Hochberg adjusted p < `MARKER_MAX_PADJ` and log2 fold change >
`MARKER_MIN_LOGFC`. Stability is how often a gene stays a marker of the
same group when the cells are resampled -- a marker that only appears on
one particular draw of cells is not evidence of anything.

Expects `adata.X` log-normalized (`analyst/ingestion.py::normalize`).
Thresholds are new engineering values, not Article XII numbers.
"""

from __future__ import annotations

import numpy as np

MARKER_MAX_PADJ = 0.05
MARKER_MIN_LOGFC = 0.25
MAX_MARKERS_PER_GROUP = 50
MIN_CELLS_PER_GROUP = 3
N_BOOTSTRAP = 5
BOOTSTRAP_FRACTION = 0.8
# Above this many genes, bootstrap re-tests the top variable genes plus the
# markers found, not the whole transcriptome, to keep runs to minutes.
BOOTSTRAP_MAX_GENES = 2000


def _testable_groups(labels: np.ndarray) -> list[str]:
    values, counts = np.unique(labels, return_counts=True)
    return [str(v) for v, c in zip(values, counts) if c >= MIN_CELLS_PER_GROUP]


def rank_markers(adata, groupby: str, *, max_markers: int = MAX_MARKERS_PER_GROUP) -> dict[str, list[dict]]:
    """`{group: [{"gene", "logfc", "padj", "score"}, ...]}`, strongest first.
    Groups with fewer than `MIN_CELLS_PER_GROUP` cells, or when fewer than
    two groups are testable, get no markers."""
    import scanpy as sc

    labels = adata.obs[groupby].astype(str).to_numpy()
    groups = _testable_groups(labels)
    if len(groups) < 2:
        return {}
    work = adata[np.isin(labels, groups)].copy()
    work.obs[groupby] = work.obs[groupby].astype(str).astype("category")
    sc.tl.rank_genes_groups(work, groupby, method="wilcoxon", use_raw=False, key_added="_markers")
    result = work.uns["_markers"]
    out: dict[str, list[dict]] = {}
    for group in groups:
        names = result["names"][group]
        logfc = result["logfoldchanges"][group]
        padj = result["pvals_adj"][group]
        scores = result["scores"][group]
        markers = [
            {"gene": str(g), "logfc": float(lf), "padj": float(p), "score": float(s)}
            for g, lf, p, s in zip(names, logfc, padj, scores)
            if p < MARKER_MAX_PADJ and lf > MARKER_MIN_LOGFC and np.isfinite(lf)
        ]
        out[group] = markers[:max_markers]
    return out


def _bootstrap_genes(adata, markers: dict[str, list[dict]]) -> list[str]:
    if adata.n_vars <= BOOTSTRAP_MAX_GENES:
        return list(adata.var_names)
    import scanpy as sc

    work = adata.copy()
    sc.pp.highly_variable_genes(work, n_top_genes=BOOTSTRAP_MAX_GENES, flavor="seurat")
    genes = set(work.var_names[work.var["highly_variable"]])
    genes.update(m["gene"] for group in markers.values() for m in group)
    return [g for g in adata.var_names if g in genes]


def marker_stability(
    adata,
    groupby: str,
    markers: dict[str, list[dict]],
    *,
    n_boot: int = N_BOOTSTRAP,
    fraction: float = BOOTSTRAP_FRACTION,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """`{group: {gene: share of resamples in which gene is still a marker of
    group}}` for every marker in `markers`."""
    if not markers:
        return {}
    rng = np.random.default_rng(seed)
    genes = _bootstrap_genes(adata, markers)
    base = adata[:, genes]
    hits = {group: {m["gene"]: 0 for m in ms} for group, ms in markers.items()}
    size = max(2, int(round(fraction * adata.n_obs)))
    for _ in range(n_boot):
        keep = np.sort(rng.choice(adata.n_obs, size=size, replace=False))
        resampled = rank_markers(base[keep], groupby, max_markers=len(genes))
        for group, ms in hits.items():
            found = {m["gene"] for m in resampled.get(group, [])}
            for gene in ms:
                if gene in found:
                    ms[gene] += 1
    return {group: {gene: count / n_boot for gene, count in ms.items()} for group, ms in hits.items()}


def stable_markers(
    markers: dict[str, list[dict]], stability: dict[str, dict[str, float]], *, min_stability: float = 0.6
) -> dict[str, list[dict]]:
    """Markers with their stability attached, keeping those reproduced in at
    least `min_stability` of resamples."""
    out: dict[str, list[dict]] = {}
    for group, ms in markers.items():
        kept = []
        for m in ms:
            s = stability.get(group, {}).get(m["gene"], 0.0)
            if s >= min_stability:
                kept.append({**m, "stability": s})
        out[group] = kept
    return out
