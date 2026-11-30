"""Spatial domains: clusters of cells that share both an expression program
and a tissue neighbourhood.

The Spatial agent used to KMeans expression PCA into exactly four clusters.
Location never entered, so those "niches" were expression clusters, and the
count was fixed whatever the tissue. Here:

1. **Neighbourhood-augmented features** (the idea behind BANKSY, Singhal et
   al., Nat. Genet. 2024): each cell's expression PCs are concatenated with
   the mean PCs of its spatial neighbours, weighted `sqrt(1-l)` and
   `sqrt(l)` with `l = SPATIAL_WEIGHT`. A high weight groups cells by the
   neighbourhood they sit in, which is what a domain is.
2. **Number of domains chosen by silhouette** over
   `MIN_DOMAINS..MAX_DOMAINS`, not fixed.
3. **Stability**: re-cluster bootstrap resamples of the cells. Reported per
   run (mean adjusted Rand index against the full-data labels) and per
   domain (mean best-match Jaccard, Hennig's clusterwise stability). A
   domain that falls apart on resampling is not a finding.
4. **Shuffled-coordinate control**: the same procedure on the same cells
   with their coordinates permuted (within section). Neighbourhood
   smoothing makes clusters look spatially coherent even on random tissue,
   so a domain map only counts as spatial structure when its coherence
   clearly beats the shuffled run's (`MIN_COHERENCE_GAIN`).

Expects `adata.obsm["spatial"]`, log-normalized `adata.X` and the spatial
graph in `adata.obsp["spatial_connectivities"]`
(`analyst/ingestion.py::spatial_knn_graph`). All numbers here are new
engineering values, not Article XII ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPATIAL_WEIGHT = 0.8
MIN_DOMAINS = 2
MAX_DOMAINS = 12
MIN_CELLS_FOR_DOMAINS = 6
# Each candidate domain count must leave at least this many cells per
# domain on average.
MIN_CELLS_PER_DOMAIN = 3
SILHOUETTE_SAMPLE = 3000
N_BOOTSTRAP = 5
BOOTSTRAP_FRACTION = 0.8
MIN_COHERENCE_GAIN = 0.1
N_PCS = 30


@dataclass
class DomainResult:
    labels: np.ndarray
    n_domains: int
    silhouette_by_k: dict[int, float] = field(default_factory=dict)
    stability_ari: float | None = None
    domain_stability: dict[int, float] = field(default_factory=dict)
    coherence: float | None = None
    shuffled_coherence: float | None = None
    reasoning: list[str] = field(default_factory=list)

    @property
    def spatially_structured(self) -> bool | None:
        if self.coherence is None or self.shuffled_coherence is None:
            return None
        return self.coherence - self.shuffled_coherence >= MIN_COHERENCE_GAIN


def _pcs(adata) -> np.ndarray:
    from sklearn.decomposition import PCA

    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    x = np.asarray(x, dtype=np.float64)
    n_comps = max(1, min(N_PCS, adata.n_obs - 1, adata.n_vars - 1))
    pcs = PCA(n_components=n_comps, random_state=0).fit_transform(x)
    scale = pcs[:, 0].std() or 1.0
    return pcs / scale


def _row_normalized(adjacency):
    import scipy.sparse as sp

    a = sp.csr_matrix((adjacency > 0).astype(np.float64))
    degree = np.asarray(a.sum(axis=1)).ravel()
    degree[degree == 0] = 1.0
    return sp.diags(1.0 / degree) @ a


def augmented_features(pcs: np.ndarray, adjacency, spatial_weight: float = SPATIAL_WEIGHT) -> np.ndarray:
    neighbour_mean = _row_normalized(adjacency) @ pcs
    return np.hstack([np.sqrt(1.0 - spatial_weight) * pcs, np.sqrt(spatial_weight) * neighbour_mean])


def coherence(labels: np.ndarray, adjacency) -> float:
    """Mean share of a cell's spatial neighbours in its own domain."""
    a = _row_normalized(adjacency).tocoo()
    agree = np.zeros(labels.size)
    np.add.at(agree, a.row, a.data * (labels[a.row] == labels[a.col]))
    return float(agree.mean())


def _kmeans(features: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    n_init = 10 if features.shape[0] <= 20000 else 4
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(features)


def _choose_k(features: np.ndarray) -> tuple[int, dict[int, float], np.ndarray]:
    from sklearn.metrics import silhouette_score

    n = features.shape[0]
    k_max = min(MAX_DOMAINS, n // MIN_CELLS_PER_DOMAIN)
    scores: dict[int, float] = {}
    best: tuple[float, int, np.ndarray] | None = None
    for k in range(MIN_DOMAINS, max(MIN_DOMAINS, k_max) + 1):
        labels = _kmeans(features, k)
        if len(np.unique(labels)) < 2:
            continue
        score = float(
            silhouette_score(features, labels, sample_size=min(n, SILHOUETTE_SAMPLE), random_state=0)
        )
        scores[k] = score
        if best is None or score > best[0]:
            best = (score, k, labels)
    if best is None:
        return 1, scores, np.zeros(n, dtype=int)
    return best[1], scores, best[2]


def _bootstrap_stability(features: np.ndarray, labels: np.ndarray, k: int, seed: int = 0):
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    n = features.shape[0]
    size = max(k + 1, int(round(BOOTSTRAP_FRACTION * n)))
    aris: list[float] = []
    jaccard: dict[int, list[float]] = {int(c): [] for c in np.unique(labels)}
    for b in range(N_BOOTSTRAP):
        keep = np.sort(rng.choice(n, size=size, replace=False))
        relabel = _kmeans(features[keep], k, seed=b + 1)
        original = labels[keep]
        aris.append(float(adjusted_rand_score(original, relabel)))
        for c in jaccard:
            in_c = original == c
            if not in_c.any():
                continue
            best = max(
                np.sum(in_c & (relabel == r)) / np.sum(in_c | (relabel == r)) for r in np.unique(relabel)
            )
            jaccard[c].append(float(best))
    return float(np.mean(aris)), {c: float(np.mean(v)) if v else 0.0 for c, v in jaccard.items()}


def _shuffled_coherence(adata, pcs: np.ndarray, k: int, seed: int = 0) -> float:
    """Re-run feature building + clustering with coordinates permuted
    (within each section), and measure the resulting coherence on the
    shuffled graph."""
    import anndata as ad

    from nexus_agent.analysis.sections import section_key
    from nexus_agent.analyst.ingestion import spatial_knn_graph

    rng = np.random.default_rng(seed)
    coords = np.asarray(adata.obsm["spatial"]).copy()
    key = section_key(adata)
    if key is None:
        coords = coords[rng.permutation(adata.n_obs)]
    else:
        sections = adata.obs[key].astype(str).to_numpy()
        for s in np.unique(sections):
            idx = np.flatnonzero(sections == s)
            coords[idx] = coords[idx[rng.permutation(idx.size)]]
    shuffled = ad.AnnData(obs=adata.obs.copy())
    shuffled.obsm["spatial"] = coords
    spatial_knn_graph(shuffled)
    adjacency = shuffled.obsp["spatial_connectivities"]
    labels = _kmeans(augmented_features(pcs, adjacency), k)
    return coherence(labels, adjacency)


def detect_domains(adata, *, with_controls: bool = True) -> DomainResult:
    """Assign every cell a spatial domain (int label). See module docstring."""
    n = adata.n_obs
    if n < MIN_CELLS_FOR_DOMAINS:
        return DomainResult(
            labels=np.zeros(n, dtype=int),
            n_domains=1,
            reasoning=[f"only {n} cell(s); fewer than {MIN_CELLS_FOR_DOMAINS}, so one domain, not assessed"],
        )

    adjacency = adata.obsp["spatial_connectivities"]
    pcs = _pcs(adata)
    features = augmented_features(pcs, adjacency)
    k, scores, labels = _choose_k(features)
    result = DomainResult(labels=labels, n_domains=k, silhouette_by_k=scores)
    if k == 1:
        result.reasoning.append("no domain count from 2 upward separated the cells; one domain")
        return result

    result.reasoning.append(
        f"{k} spatial domain(s) from KMeans on expression PCs + neighbourhood-mean PCs "
        f"(spatial weight {SPATIAL_WEIGHT}); k chosen by silhouette "
        f"({', '.join(f'k={kk}: {s:.2f}' for kk, s in sorted(scores.items()))})"
    )
    result.coherence = coherence(labels, adjacency)
    if not with_controls:
        return result

    result.stability_ari, result.domain_stability = _bootstrap_stability(features, labels, k)
    result.reasoning.append(
        f"bootstrap stability over {N_BOOTSTRAP} resamples of {BOOTSTRAP_FRACTION:.0%} of cells: "
        f"mean ARI {result.stability_ari:.2f}; per-domain Jaccard "
        + ", ".join(f"{c}: {s:.2f}" for c, s in sorted(result.domain_stability.items()))
    )
    try:
        result.shuffled_coherence = _shuffled_coherence(adata, pcs, k)
        verdict = "spatially structured" if result.spatially_structured else "NOT clearly spatially structured"
        result.reasoning.append(
            f"neighbour coherence {result.coherence:.2f} vs {result.shuffled_coherence:.2f} with coordinates "
            f"shuffled -> {verdict} (needs a gain of >= {MIN_COHERENCE_GAIN})"
        )
    except Exception as exc:  # noqa: BLE001 -- a failed control is reported, not fatal
        result.reasoning.append(f"shuffled-coordinate control could not run ({exc})")
    return result
