"""Panel-aware gene-set over-representation analysis.

Why not just send the gene list to Enrichr: Enrichr tests against the whole
genome. A targeted panel (MERFISH's 161 genes, all chosen for one tissue)
then "enriches" for whatever the panel was designed around, whatever the
sample does -- a 161-gene hypothalamus panel comes back enriched for
neuroactive ligand-receptor interaction and addiction pathways on any
input. The correct background is the genes that were *measured*.

So libraries are fetched once (`gseapy.get_library`, cached per process)
and tested locally: a one-sided hypergeometric test of the query genes
against each gene set, both restricted to the measured genes that the
library annotates at all, with Benjamini-Hochberg FDR across all terms
tested. Only terms with `FDR < ENRICHMENT_MAX_FDR` are reported.

Why "that the library annotates": marker lists are biased towards
well-studied genes, so against every measured gene (most of which no
pathway contains) almost any list looks enriched. Measured on random panel
gene lists (`benchmark/comparison.py`, experiment C), 16-45% of them came
back with a significant KEGG term against all measured genes, and 0-1%
against the annotated measured genes (expected: <= 5%). This is the
GOseq/g:Profiler "annotated domain" convention.

Library gene sets are upper-case human-style symbols (Enrichr serves its
mouse libraries the same way); matching is case-insensitive
(`analysis/species.py::symbol_key`). Reactome and MSigDB Hallmark are human
gene sets: for mouse samples they are matched by symbol, which the report
discloses as a limitation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from nexus_agent.analysis.species import Species, symbol_key

ENRICHMENT_MAX_FDR = 0.05
MIN_OVERLAP = 2
# Gene sets with fewer measured members than this can't be tested with any
# power; larger than the max are too generic to say anything.
MIN_SET_SIZE_IN_BACKGROUND = 3
MAX_SET_SIZE_IN_BACKGROUND = 500

LIBRARIES: dict[str, list[str]] = {
    "human": ["KEGG_2021_Human", "Reactome_2022", "MSigDB_Hallmark_2020"],
    "mouse": ["KEGG_2019_Mouse", "Reactome_2022", "MSigDB_Hallmark_2020"],
}
# Libraries that are not native to the species they are used for.
CROSS_SPECIES_LIBRARIES: dict[str, set[str]] = {
    "human": set(),
    "mouse": {"Reactome_2022", "MSigDB_Hallmark_2020"},
}


def libraries_for(species: Species) -> list[str]:
    return LIBRARIES["mouse" if species == "mouse" else "human"]


def catalog_name(name: str, organism: str) -> str:
    """The library's name in the data catalog (`data/catalog.py`)."""
    return f"enrichr/{organism}/{name}"


@lru_cache(maxsize=16)
def fetch_live_library(name: str, organism: str) -> dict[str, list[str]]:
    """The raw `{term: genes}` from Enrichr. Network on first call per
    process."""
    import gseapy as gp

    return {term: list(genes) for term, genes in gp.get_library(name=name, organism=organism).items()}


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


def over_representation(
    query: list[str],
    background: list[str],
    gene_sets: dict[str, tuple[str, ...]],
) -> list[dict]:
    """Every term tested, with p, BH FDR, odds ratio and overlapping genes
    (in the sample's own spelling), sorted by p. Caller filters on FDR."""
    from scipy.stats import hypergeom

    annotated = {g for genes in gene_sets.values() for g in genes}
    spelling = {symbol_key(g): str(g) for g in background}
    universe = set(spelling) & annotated
    hits = {symbol_key(g) for g in query} & universe
    n_universe, n_query = len(universe), len(hits)
    if n_query == 0:
        return []

    rows = []
    for term, genes in gene_sets.items():
        members = set(genes) & universe
        set_size = len(members)
        if not (MIN_SET_SIZE_IN_BACKGROUND <= set_size <= MAX_SET_SIZE_IN_BACKGROUND):
            continue
        overlap = hits & members
        k = len(overlap)
        if k < MIN_OVERLAP:
            continue
        p = float(hypergeom.sf(k - 1, n_universe, set_size, n_query))
        # Haldane-corrected odds ratio of the 2x2 table.
        a, b = k + 0.5, n_query - k + 0.5
        c, d = set_size - k + 0.5, n_universe - set_size - n_query + k + 0.5
        rows.append(
            {
                "term": term,
                "p_value": p,
                "odds_ratio": float((a * d) / (b * c)),
                "overlap": sorted(spelling[g] for g in overlap),
                "set_size": set_size,
                "query_size": n_query,
                "background_size": n_universe,
            }
        )
    if not rows:
        return []
    # BH over every term the query could have hit, not only those with
    # overlap >= MIN_OVERLAP, so dropping zero-overlap terms doesn't make
    # the correction lenient.
    n_tested = sum(
        1
        for genes in gene_sets.values()
        if MIN_SET_SIZE_IN_BACKGROUND <= len(set(genes) & universe) <= MAX_SET_SIZE_IN_BACKGROUND
    )
    p_all = np.array([r["p_value"] for r in rows] + [1.0] * max(0, n_tested - len(rows)))
    fdr = benjamini_hochberg(p_all)[: len(rows)]
    for row, q in zip(rows, fdr):
        row["fdr"] = float(q)
    return sorted(rows, key=lambda r: r["p_value"])
