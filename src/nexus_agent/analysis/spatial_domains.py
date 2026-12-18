"""Spatial domains: clusters of cells that share both an expression program
and a tissue neighbourhood.

The Spatial agent used to KMeans expression PCA into exactly four clusters.
Location never entered, so those "niches" were expression clusters, and the
count was fixed whatever the tissue. Here:

1. **Neighbourhood-augmented features** (the idea behind BANKSY, Singhal et
   al., Nat. Genet. 2024): each cell's expression PCs are concatenated with
   the mean PCs of its spatial neighbours, weighted `sqrt(1-l)` and
   `sqrt(l)` with `l = SPATIAL_WEIGHT`. A high weight groups cells by the
   neighbourhood they sit in; a low one mostly by their own expression.
   The weight was 0.8 (BANKSY's domain setting), then 0.2 (held-out mean
   ARI 0.30 -> 0.38; `scripts/tune_niches.py`), and is now 0: niches are
   expression communities, and space enters through the controls below
   and the per-cell confidence. `scripts/calibrate_niches.py` chose it on
   the development split by a rule recorded beforehand
   (`examples_out/tuning_choices.json`): any neighbourhood weight let
   shuffled-coordinate runs pass the structure test (0.2: 5 of 63
   development and 3 of 48 held-out runs, all small sections), weight 0
   none, at the same accuracy (held-out ARI 0.37 against 0.38 at 0.2).
   Smoothing over neighbours makes random tissue look coherent; without
   it, coherence above the shuffled control can only come from expression
   that is spatially organized. Analyst's fused domains keep 0.2
   (`FUSED_SPATIAL_WEIGHT`).
2. **Louvain community detection** on a kNN graph of those features
   (`N_NEIGHBORS`, resolution `DOMAIN_RESOLUTION`), as BANKSY itself
   clusters them (Leiden there; networkx's Louvain here, since leidenalg
   isn't a dependency). The number of domains follows from the graph, not
   from a fixed or silhouette-chosen k. Communities smaller than
   `MIN_CELLS_PER_DOMAIN` are folded into the nearest domain.

   Previously KMeans with k chosen by silhouette over 2..12. Silhouette
   favours the coarsest split, so it picked 2 domains on both MERFISH
   brain sets. Against published labels (`benchmark/comparison.py`, 2,000
   cells, same features) the switch moved ARI from 0.20 to 0.68 on Allen
   MERFISH, 0.12 to 0.37 on Moffitt MERFISH and 0.27 to 0.56 on the
   Visium H&E brain regions, with spatial coherence still well above the
   shuffled control.
3. **Stability**: re-cluster bootstrap resamples of the cells. Reported per
   run (mean adjusted Rand index against the full-data labels) and per
   domain (mean best-match Jaccard, Hennig's clusterwise stability). A
   domain that falls apart on resampling is not a finding.
4. **Shuffled-coordinate control**: the same procedure on the same cells
   with their coordinates permuted (within section). Neighbourhood
   smoothing makes clusters look spatially coherent even on random tissue,
   so a domain map only counts as spatial structure when its coherence
   clearly beats the shuffled run's (`MIN_COHERENCE_GAIN`).
5. **Depth-matched control**: the same, but coordinates are permuted only
   among cells of similar sequencing depth (`DEPTH_BLOCK_CELLS`). Depth is
   itself organised in tissue, so clusters that merely split cells by depth
   are coherent and beat the plain shuffle: a single simulated population
   with real depths and positions passed it on 5 Visium sections. Here they
   don't, because the depth map survives this permutation. Coherence must
   beat both controls.

Expects `adata.obsm["spatial"]`, log-normalized `adata.X` and the spatial
graph in `adata.obsp["spatial_connectivities"]`
(`analyst/ingestion.py::spatial_knn_graph`). All numbers here are new
engineering values, not Article XII ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Spatial's niches (see module docstring), and Analyst's fused domains,
# whose image results were measured at 0.2.
SPATIAL_WEIGHT = 0.0
FUSED_SPATIAL_WEIGHT = 0.2
DOMAIN_RESOLUTION = 0.5
# Spatial's retry after a veto: fewer, larger niches.
COARSE_DOMAIN_RESOLUTION = 0.25
N_NEIGHBORS = 15
MIN_CELLS_FOR_DOMAINS = 6
# Smaller communities are merged into the nearest domain.
MIN_CELLS_PER_DOMAIN = 3
SILHOUETTE_SAMPLE = 3000
N_BOOTSTRAP = 5
BOOTSTRAP_FRACTION = 0.8
MIN_COHERENCE_GAIN = 0.1
DEPTH_BLOCK_CELLS = 20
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
    depth_matched_coherence: float | None = None
    # Per cell: how much nearer its own domain's centroid is than the next
    # nearest, in the clustering features (`cell_margins`).
    margins: np.ndarray | None = None
    reasoning: list[str] = field(default_factory=list)

    @property
    def spatially_structured(self) -> bool | None:
        """None when not assessed (too few cells, or a control failed)."""
        if self.coherence is None or self.shuffled_coherence is None:
            return None
        null = max(self.shuffled_coherence, self.depth_matched_coherence or 0.0)
        return self.coherence - null >= MIN_COHERENCE_GAIN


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
    if spatial_weight == 0:
        return pcs
    neighbour_mean = _row_normalized(adjacency) @ pcs
    return np.hstack([np.sqrt(1.0 - spatial_weight) * pcs, np.sqrt(spatial_weight) * neighbour_mean])


def coherence(labels: np.ndarray, adjacency) -> float:
    """Mean share of a cell's spatial neighbours in its own domain."""
    a = _row_normalized(adjacency).tocoo()
    agree = np.zeros(labels.size)
    np.add.at(agree, a.row, a.data * (labels[a.row] == labels[a.col]))
    return float(agree.mean())


def neighbour_agreement(labels: np.ndarray, adjacency) -> np.ndarray:
    """Per cell, the share of its spatial neighbours given the same domain,
    Laplace-smoothed as `(same + 1) / (neighbours + 2)` so a cell with few
    neighbours isn't scored 0 or 1 on thin evidence; a cell with no
    neighbours scores 0.5."""
    import scipy.sparse as sp

    a = sp.coo_matrix((adjacency > 0).astype(np.float64))
    same = np.zeros(labels.size)
    np.add.at(same, a.row, (labels[a.row] == labels[a.col]).astype(float))
    total = np.asarray(sp.csr_matrix(adjacency > 0).sum(axis=1)).ravel()
    return (same + 1.0) / (total + 2.0)


def cell_margins(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per cell, `(d_other - d_own) / (d_other + d_own)` in [-1, 1]: `d_own`
    the distance to its domain's centroid in the clustering features,
    `d_other` to the nearest other centroid. Near 0 a cell sits between two
    domains; 1 with one domain only."""
    domains = np.unique(labels)
    if domains.size < 2:
        return np.ones(labels.size)
    centroids = np.vstack([features[labels == d].mean(axis=0) for d in domains])
    index = np.searchsorted(domains, labels)
    own = np.empty(labels.size)
    other = np.empty(labels.size)
    for start in range(0, labels.size, 20000):  # bounded memory at 10^5-10^6 cells
        block = slice(start, start + 20000)
        dist = np.sqrt(((features[block, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
        rows = np.arange(dist.shape[0])
        own[block] = dist[rows, index[block]]
        dist[rows, index[block]] = np.inf
        other[block] = dist.min(axis=1)
    total = own + other
    return np.where(total > 0, (other - own) / np.where(total > 0, total, 1.0), 0.0)


@dataclass(frozen=True)
class NicheCalibration:
    """A logistic model of the chance that a cell's niche call is right
    (its published label is its niche's majority label), fitted on the
    development split by `scripts/calibrate_niches.py` for one spatial
    weight. Inputs are label-free: neighbour agreement, margin and the
    niche's bootstrap stability (Jaccard)."""

    spatial_weight: float
    intercept: float
    agreement: float
    margin: float
    stability: float
    # The niche stability assumed when bootstrap stability wasn't computed:
    # its mean on the development split.
    mean_stability: float
    source: str


# The development-split fit for the deployed `SPATIAL_WEIGHT`
# (`examples_out/niche_calib_fit.json`, 21 datasets x 3 seeds, 3,000 cells).
# On the 16 held-out datasets it halved per-cell calibration error (ECE
# 0.23 -> 0.12) and brought a run's mean confidence nearer its niche
# purity (mean error 0.18 -> 0.12; `niche_calib_eval.json`). It ranks cells
# only weakly (AUC ~0.6) and varies little between runs (run means 0.65-0.68 where niche purity ranged 0.31-0.96), so it
# says how often a niche call is right, not which runs' niches are wrong:
# the shuffled-coordinate control is what withholds unstructured niches.
# Its floor is ~0.56 (agreement 1/8, margin -1), above Critic's veto line,
# so Spatial is never vetoed on confidence.
NICHE_CALIBRATION: NicheCalibration | None = NicheCalibration(
    spatial_weight=0.0,
    intercept=0.4879,
    agreement=0.2513,
    margin=0.2757,
    stability=0.0096,
    mean_stability=0.7575,
    source="scripts/calibrate_niches.py fit, development split, 2026-12-17",
)


def niche_confidence(
    agreement: np.ndarray,
    margins: np.ndarray | None,
    labels: np.ndarray,
    domain_stability: dict[int, float],
    calibration: NicheCalibration | None = None,
) -> np.ndarray:
    """Per-cell confidence in its niche: the calibrated probability when a
    calibration for this spatial weight exists, else neighbour agreement."""
    if calibration is None or margins is None or abs(calibration.spatial_weight - SPATIAL_WEIGHT) > 1e-9:
        return agreement
    stability = np.array([domain_stability.get(int(d), calibration.mean_stability) for d in labels])
    z = (
        calibration.intercept
        + calibration.agreement * agreement
        + calibration.margin * margins
        + calibration.stability * stability
    )
    return 1.0 / (1.0 + np.exp(-z))


def _kmeans(features: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    n_init = 10 if features.shape[0] <= 20000 else 4
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(features)


def _choose_k(features: np.ndarray, k_max: int = 12) -> tuple[int, dict[int, float], np.ndarray]:
    """KMeans with k chosen by silhouette over 2..k_max: the previous domain
    method, kept as a baseline for `benchmark/comparison.py`."""
    from sklearn.metrics import silhouette_score

    n = features.shape[0]
    k_max = min(k_max, n // MIN_CELLS_PER_DOMAIN)
    scores: dict[int, float] = {}
    best: tuple[float, int, np.ndarray] | None = None
    for k in range(2, max(2, k_max) + 1):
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


def louvain(
    features: np.ndarray, *, resolution: float = DOMAIN_RESOLUTION, n_neighbors: int = N_NEIGHBORS, seed: int = 0
) -> np.ndarray:
    """Louvain communities of the symmetrized kNN graph of `features`,
    labelled 0..k-1 by decreasing size."""
    import networkx as nx
    from sklearn.neighbors import kneighbors_graph

    n = features.shape[0]
    if n < 3:
        return np.zeros(n, dtype=int)
    graph = kneighbors_graph(features, n_neighbors=min(n_neighbors, n - 1), include_self=False)
    graph = graph.maximum(graph.T)
    communities = nx.community.louvain_communities(nx.from_scipy_sparse_array(graph), resolution=resolution, seed=seed)
    labels = np.empty(n, dtype=int)
    for i, members in enumerate(sorted(communities, key=len, reverse=True)):
        labels[list(members)] = i
    return labels


def leiden(
    features: np.ndarray, *, resolution: float = DOMAIN_RESOLUTION, n_neighbors: int = N_NEIGHBORS, seed: int = 0
) -> np.ndarray:
    """Leiden communities (RB configuration model, as Scanpy's `leiden`) of
    the same symmetrized kNN graph `louvain` uses, labelled 0..k-1 by
    decreasing size. Leiden guarantees connected communities, which
    Louvain does not."""
    import igraph as ig
    import leidenalg
    import scipy.sparse as sp
    from sklearn.neighbors import kneighbors_graph

    n = features.shape[0]
    if n < 3:
        return np.zeros(n, dtype=int)
    graph = kneighbors_graph(features, n_neighbors=min(n_neighbors, n - 1), include_self=False)
    graph = sp.triu(graph.maximum(graph.T), k=1).tocoo()
    g = ig.Graph(n=n, edges=list(zip(graph.row.tolist(), graph.col.tolist())), directed=False)
    partition = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition, resolution_parameter=resolution, seed=seed
    )
    raw = np.asarray(partition.membership)
    order = sorted(np.unique(raw), key=lambda c: -(raw == c).sum())
    remap = {c: i for i, c in enumerate(order)}
    return np.array([remap[c] for c in raw], dtype=int)


def _fold_small(features: np.ndarray, labels: np.ndarray, min_size: int = MIN_CELLS_PER_DOMAIN) -> np.ndarray:
    """Merge communities under `min_size` cells into the domain with the
    nearest centroid, then relabel 0..k-1 by decreasing size."""
    labels = labels.copy()
    sizes = {c: int((labels == c).sum()) for c in np.unique(labels)}
    keep = [c for c, s in sizes.items() if s >= min_size]
    if keep and len(keep) < len(sizes):
        centroids = np.vstack([features[labels == c].mean(axis=0) for c in keep])
        for c, s in sizes.items():
            if s < min_size:
                idx = np.flatnonzero(labels == c)
                dist = ((features[idx, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                labels[idx] = np.asarray(keep)[dist.argmin(axis=1)]
    order = sorted(np.unique(labels), key=lambda c: -(labels == c).sum())
    remap = {c: i for i, c in enumerate(order)}
    return np.array([remap[c] for c in labels], dtype=int)


def cluster_domains(features: np.ndarray, seed: int = 0, resolution: float = DOMAIN_RESOLUTION) -> np.ndarray:
    return _fold_small(features, louvain(features, seed=seed, resolution=resolution))


def _bootstrap_stability(
    features: np.ndarray, labels: np.ndarray, k: int, seed: int = 0, resolution: float = DOMAIN_RESOLUTION
):
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    n = features.shape[0]
    size = max(k + 1, int(round(BOOTSTRAP_FRACTION * n)))
    aris: list[float] = []
    jaccard: dict[int, list[float]] = {int(c): [] for c in np.unique(labels)}
    for b in range(N_BOOTSTRAP):
        keep = np.sort(rng.choice(n, size=size, replace=False))
        relabel = cluster_domains(features[keep], seed=b + 1, resolution=resolution)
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


def _shuffled_coherence(
    adata, pcs: np.ndarray, seed: int = 0, depth: np.ndarray | None = None, resolution: float = DOMAIN_RESOLUTION
) -> float:
    """Re-run feature building + clustering with coordinates permuted
    (within each section, and with `depth` only among cells of similar
    depth), and measure the resulting coherence on the shuffled graph."""
    import anndata as ad

    from nexus_agent.analysis.sections import section_key
    from nexus_agent.analysis.structure import depth_strata
    from nexus_agent.analyst.ingestion import spatial_knn_graph

    rng = np.random.default_rng(seed)
    coords = np.asarray(adata.obsm["spatial"]).copy()
    key = section_key(adata)
    sections = np.zeros(adata.n_obs) if key is None else adata.obs[key].astype(str).to_numpy()
    for s in np.unique(sections):
        idx = np.flatnonzero(sections == s)
        blocks = [idx] if depth is None else [idx[b] for b in depth_strata(depth[idx], DEPTH_BLOCK_CELLS)]
        for block in blocks:
            coords[block] = coords[block[rng.permutation(block.size)]]
    shuffled = ad.AnnData(obs=adata.obs.copy())
    shuffled.obsm["spatial"] = coords
    spatial_knn_graph(shuffled)
    adjacency = shuffled.obsp["spatial_connectivities"]
    labels = cluster_domains(augmented_features(pcs, adjacency), resolution=resolution)
    return coherence(labels, adjacency)


def detect_domains(adata, *, with_controls: bool = True, resolution: float = DOMAIN_RESOLUTION) -> DomainResult:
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
    labels = cluster_domains(features, resolution=resolution)
    k = int(len(np.unique(labels)))
    result = DomainResult(labels=labels, n_domains=k)
    if k == 1:
        result.reasoning.append("Louvain found a single community; one domain")
        return result

    from sklearn.metrics import silhouette_score

    result.silhouette_by_k = {
        k: float(silhouette_score(features, labels, sample_size=min(n, SILHOUETTE_SAMPLE), random_state=0))
    }
    result.reasoning.append(
        f"{k} spatial domain(s) from Louvain (resolution {resolution}) on a {N_NEIGHBORS}-NN graph of "
        f"expression PCs" + (f" + neighbourhood-mean PCs (spatial weight {SPATIAL_WEIGHT}; BANKSY-style)" if SPATIAL_WEIGHT else "")
        + f"; communities "
        f"under {MIN_CELLS_PER_DOMAIN} cells folded into the nearest domain; silhouette {result.silhouette_by_k[k]:.2f}"
    )
    result.coherence = coherence(labels, adjacency)
    result.margins = cell_margins(features, labels)
    if not with_controls:
        return result

    result.stability_ari, result.domain_stability = _bootstrap_stability(features, labels, k, resolution=resolution)
    result.reasoning.append(
        f"bootstrap stability over {N_BOOTSTRAP} resamples of {BOOTSTRAP_FRACTION:.0%} of cells: "
        f"mean ARI {result.stability_ari:.2f}; per-domain Jaccard "
        + ", ".join(f"{c}: {s:.2f}" for c, s in sorted(result.domain_stability.items()))
    )
    try:
        from nexus_agent.analyst.ingestion import DEPTH_KEY

        result.shuffled_coherence = _shuffled_coherence(adata, pcs, resolution=resolution)
        if DEPTH_KEY in adata.obs:
            result.depth_matched_coherence = _shuffled_coherence(
                adata, pcs, depth=adata.obs[DEPTH_KEY].to_numpy(), resolution=resolution
            )
        verdict = "spatially structured" if result.spatially_structured else "NOT clearly spatially structured"
        result.reasoning.append(
            f"neighbour coherence {result.coherence:.2f} vs {result.shuffled_coherence:.2f} with coordinates "
            "shuffled"
            + (
                f" and {result.depth_matched_coherence:.2f} shuffled among cells of similar depth"
                if result.depth_matched_coherence is not None
                else ""
            )
            + f" -> {verdict} (needs a gain of >= {MIN_COHERENCE_GAIN} over each)"
        )
    except Exception as exc:  # noqa: BLE001 -- a failed control is reported, not fatal
        result.reasoning.append(f"shuffled-coordinate control could not run ({exc})")
    return result
