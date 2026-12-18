"""Panel-aware gene-set over-representation analysis.

Why not just send the gene list to Enrichr: Enrichr tests against the whole
genome. A targeted panel (MERFISH's 161 genes, all chosen for one tissue)
then "enriches" for whatever the panel was designed around, whatever the
sample does -- a 161-gene hypothalamus panel comes back enriched for
neuroactive ligand-receptor interaction and addiction pathways on any
input. The correct background is the genes that were *measured*.

So libraries are fetched once (`gseapy.get_library`, cached per process,
or read from the data catalog's pinned snapshot) and tested locally: a one-sided hypergeometric test of the query genes
against each gene set, both restricted to the measured genes that the
library annotates at all, with Benjamini-Hochberg FDR across all terms
tested. Only terms with `FDR < ENRICHMENT_MAX_FDR` are reported.

Why "that the library annotates": marker lists are biased towards
well-studied genes, so against every measured gene (most of which no
pathway contains) almost any list looks enriched. This is the
GOseq/g:Profiler "annotated domain" convention.

**Detection bias.** The background alone is not enough. A marker has to be
detected well enough to be significant, so marker lists are drawn from the
well-expressed genes, and well-expressed genes share pathways (ribosome,
translation, oxidative phosphorylation) whatever the tissue does. Random
genes matched to the real markers' detection rates came back "enriched" in
43% of lists on average over the development datasets with the plain
hypergeometric test. So, as GOseq does for transcript length (Young et al.
2010), each gene gets a weight, how often genes detected as often as it is
become markers in this sample (`selection_weights`), and a term is tested
with Wallenius' noncentral hypergeometric distribution at the odds its
genes' weights imply. The benchmark's "matched" design measures this
(`benchmark/comparison.py::enrichment_false_positives`); lists drawn evenly
from the background cannot, because they satisfy the test's null exactly.

Terms with more than `MAX_SET_SIZE_IN_LIBRARY` genes in the library are not
tested, whatever the panel measures of them: ontology parents and root terms
are too generic to describe a niche.

Every library and every group of a run is corrected together
(`enrich_groups`), so the FDR is the run's, not one library's.

Library gene sets are upper-case human-style symbols (Enrichr serves its
mouse libraries the same way); matching is case-insensitive
(`analysis/species.py::symbol_key`). Reactome and MSigDB Hallmark are human
gene sets: for mouse samples they are matched by symbol, which the report
discloses as a limitation.
"""

from __future__ import annotations

import logging
import os
import time
from functools import lru_cache

import numpy as np

from nexus_agent.analysis.species import Species, symbol_key

logger = logging.getLogger(__name__)

ENRICHMENT_MAX_FDR = 0.05
MIN_OVERLAP = 2
# Gene sets with fewer measured members than this can't be tested with any
# power; larger than the max are too generic to say anything.
MIN_SET_SIZE_IN_BACKGROUND = 3
MAX_SET_SIZE_IN_BACKGROUND = 500
# The same cap on the term's size in the library itself. Counting only the
# measured members lets a 161-gene panel test "Signal Transduction" (2,465
# genes in Reactome) or another ontology parent as if it were specific; such
# umbrella and root terms ("REACTOME root term") say nothing about a niche.
MAX_SET_SIZE_IN_LIBRARY = 500
# Smoothing of the detection-bias weights, as a share of the measured genes,
# and the smallest weight relative to the largest.
WEIGHT_BANDWIDTH = 0.02
MIN_RELATIVE_WEIGHT = 1e-3

LIBRARIES: dict[str, list[str]] = {
    "human": ["KEGG_2021_Human", "Reactome_2022", "MSigDB_Hallmark_2020", "GO_Biological_Process_2023", "WikiPathway_2023_Human"],
    "mouse": ["KEGG_2019_Mouse", "Reactome_2022", "MSigDB_Hallmark_2020", "GO_Biological_Process_2023", "WikiPathways_2024_Mouse"],
}
# Libraries that are not native to the species they are used for.
CROSS_SPECIES_LIBRARIES: dict[str, set[str]] = {
    "human": set(),
    "mouse": {"Reactome_2022", "MSigDB_Hallmark_2020", "GO_Biological_Process_2023"},
}


def libraries_for(species: Species) -> list[str]:
    return LIBRARIES["mouse" if species == "mouse" else "human"]


def catalog_name(name: str, organism: str) -> str:
    """The library's name in the data catalog (`data/catalog.py`)."""
    return f"enrichr/{organism}/{name}"


LIBRARY_FETCH_ATTEMPTS = 3
LIBRARY_FETCH_BACKOFF_SECONDS = 2.0


def _library_lock_path(name: str) -> str:
    """gseapy streams every download into `~/.cache/gseapy/Enrichr.<name>.gmt.tmp`
    and renames it -- one path per library name, shared by every process and
    by both organisms. Two processes fetching the same library at once
    collide: the second rename finds the file gone, raises, and Biology
    skips the library, so a run's pathways depended on what else was
    running. The lock sits beside that file."""
    from gseapy.utils import DEFAULT_CACHE_PATH

    os.makedirs(DEFAULT_CACHE_PATH, exist_ok=True)
    return os.path.join(DEFAULT_CACHE_PATH, f".nexus-Enrichr.{name}.lock")


@lru_cache(maxsize=16)
def fetch_live_library(name: str, organism: str) -> dict[str, list[str]]:
    """The raw `{term: genes}` from Enrichr. Network on first call per
    process. Fetches of the same library are serialized across processes on
    this machine (`_library_lock_path`) and retried; the last failure is
    raised. Live data still changes over time: pin it with
    `scripts/snapshot_reference_data.py` and `DATA_CATALOG_MODE`."""
    import fcntl

    import gseapy as gp

    with open(_library_lock_path(name), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            for attempt in range(1, LIBRARY_FETCH_ATTEMPTS + 1):
                try:
                    library = gp.get_library(name=name, organism=organism)
                    return {term: list(genes) for term, genes in library.items()}
                except Exception:
                    if attempt == LIBRARY_FETCH_ATTEMPTS:
                        raise
                    logger.warning("fetching Enrichr library %s (%s) failed, attempt %d of %d; retrying",
                                   name, organism, attempt, LIBRARY_FETCH_ATTEMPTS, exc_info=True)
                    time.sleep(LIBRARY_FETCH_BACKOFF_SECONDS * attempt)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    raise AssertionError("unreachable")


def fetch_library(name: str, organism: str) -> dict[str, tuple[str, ...]]:
    """`{term: genes}` for one Enrichr library: the pinned catalog snapshot
    when `data_catalog_mode` provides one, else a live fetch. Raises on
    failure (callers record it and move on)."""
    from nexus_agent.data import catalog

    library = catalog.pinned(catalog.GENE_SET_LIBRARY, catalog_name(name, organism))
    if library is None:
        library = fetch_live_library(name, organism)
    return {term: tuple(symbol_key(g) for g in genes) for term, genes in library.items()}


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def selection_weights(lists: list[list[str]], genes: list[str], detection: np.ndarray) -> dict[str, float]:
    """Per measured gene (by `symbol_key`), the relative chance that a gene
    detected as often as it is ends up in one of `lists`: the share of lists
    each gene is in, smoothed over genes ranked by `detection` and made
    non-decreasing (as GOseq constrains its weighting function; it also stops
    a small panel's curve from tracing the marker genes themselves). Genes
    detected equally often get the same weight."""
    from scipy.ndimage import gaussian_filter1d
    from sklearn.isotonic import IsotonicRegression

    keys = [symbol_key(g) for g in genes]
    n = len(keys)
    if n == 0 or not lists:
        return {k: 1.0 for k in keys}
    index = {k: i for i, k in enumerate(keys)}
    chosen = np.zeros(n)
    for names in lists:
        for g in names:
            if symbol_key(g) in index:
                chosen[index[symbol_key(g)]] += 1.0 / len(lists)
    detection = np.asarray(detection, dtype=np.float64)
    _, group = np.unique(detection, return_inverse=True)
    tied = np.bincount(group, weights=chosen) / np.bincount(group)
    order = np.argsort(detection, kind="stable")
    smooth = gaussian_filter1d(tied[group][order], max(5.0, WEIGHT_BANDWIDTH * n), mode="nearest")
    curve = IsotonicRegression(increasing=True).fit_transform(np.arange(n), smooth)
    # No gene is impossible: a floor keeps odds finite.
    curve = np.maximum(curve, max(curve.max() * MIN_RELATIVE_WEIGHT, 1e-12))
    by_group = np.bincount(group[order], weights=curve) / np.bincount(group)
    return dict(zip(keys, by_group[group]))


def _term_tests(
    query: list[str],
    background: list[str],
    gene_sets: dict[str, tuple[str, ...]],
    annotated_universe: bool,
    weights: dict[str, float] | None,
) -> tuple[list[dict], int]:
    """`(a row per term with >= MIN_OVERLAP hits, number of terms tested)`,
    without multiple-testing correction."""
    from scipy.stats import hypergeom, nchypergeom_wallenius

    annotated = {g for genes in gene_sets.values() for g in genes}
    spelling = {symbol_key(g): str(g) for g in background}
    universe = set(spelling) & annotated if annotated_universe else set(spelling)
    hits = {symbol_key(g) for g in query} & universe
    n_universe, n_query = len(universe), len(hits)
    if n_query == 0:
        return [], 0
    total_weight = sum(weights[g] for g in universe) if weights is not None else 0.0

    rows, n_tested = [], 0
    for term, genes in gene_sets.items():
        if len(set(genes)) > MAX_SET_SIZE_IN_LIBRARY:
            continue
        members = set(genes) & universe
        set_size = len(members)
        if not (MIN_SET_SIZE_IN_BACKGROUND <= set_size <= MAX_SET_SIZE_IN_BACKGROUND):
            continue
        # Counted even without enough overlap to test, so dropping
        # zero-overlap terms doesn't make the correction lenient.
        n_tested += 1
        overlap = hits & members
        k = len(overlap)
        if k < MIN_OVERLAP:
            continue
        bias = 1.0
        if weights is not None and set_size < n_universe:
            inside = sum(weights[g] for g in members)
            outside = (total_weight - inside) / (n_universe - set_size)
            bias = (inside / set_size) / outside
        if abs(bias - 1.0) < 1e-6:
            p = float(hypergeom.sf(k - 1, n_universe, set_size, n_query))
        else:
            p = float(nchypergeom_wallenius.sf(k - 1, n_universe, set_size, n_query, bias))
        # Haldane-corrected odds ratio of the 2x2 table.
        a, b = k + 0.5, n_query - k + 0.5
        c, d = set_size - k + 0.5, n_universe - set_size - n_query + k + 0.5
        rows.append(
            {
                "term": term,
                "p_value": min(1.0, max(0.0, p)),
                "odds_ratio": float((a * d) / (b * c)),
                "detection_bias": float(bias),
                "overlap": sorted(spelling[g] for g in overlap),
                "set_size": set_size,
                "query_size": n_query,
                "background_size": n_universe,
            }
        )
    return rows, n_tested


def _add_fdr(rows: list[dict], n_tested: int) -> list[dict]:
    if not rows:
        return []
    p = np.array([r["p_value"] for r in rows] + [1.0] * max(0, n_tested - len(rows)))
    for row, q in zip(rows, benjamini_hochberg(p)):
        row["fdr"] = float(q)
    return sorted(rows, key=lambda r: r["p_value"])


def over_representation(
    query: list[str],
    background: list[str],
    gene_sets: dict[str, tuple[str, ...]],
    *,
    annotated_universe: bool = True,
    weights: dict[str, float] | None = None,
) -> list[dict]:
    """One list against one library: every term tested, with p, BH FDR, odds
    ratio and overlapping genes (in the sample's own spelling), sorted by p.
    Caller filters on FDR. `weights` (`selection_weights`) corrects for
    detection bias.

    The universe is the background genes the library annotates. With
    `annotated_universe=False` it is every background gene; that, and a
    call without `weights`, exist for the benchmark's comparisons. The
    pipeline uses `enrich_groups`."""
    return _add_fdr(*_term_tests(query, background, gene_sets, annotated_universe, weights))


def enrich_groups(
    groups: dict[str, list[str]],
    background: list[str],
    libraries: dict[str, dict[str, tuple[str, ...]]],
    detection: np.ndarray,
) -> list[dict]:
    """What Biology runs: every group's genes against every library, weighted
    for detection bias, with one BH correction over all of them. Rows as
    `over_representation`, plus `group` and `library`. `detection`: share of
    cells each background gene is detected in."""
    weights = selection_weights(list(groups.values()), background, detection)
    rows, n_tested = [], 0
    for library, gene_sets in libraries.items():
        for group, query in groups.items():
            found, tested = _term_tests(query, background, gene_sets, True, weights)
            n_tested += tested
            rows.extend({**r, "group": group, "library": library} for r in found)
    return _add_fdr(rows, n_tested)
