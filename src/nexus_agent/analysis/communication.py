"""Ligand-receptor communication between spatially adjacent domains.

Squidpy's `ligrec` (a CellPhoneDB-style permutation test) scores every
ligand-receptor pair between every ordered pair of groups, adjacent or not.
Signalling needs proximity, so results are kept only for domain pairs that
actually touch in the tissue: the same domain (signalling within it), or
two domains whose neighbourhood-enrichment z-score is positive (they sit
next to each other more than chance).

Interactions are CellPhoneDB's curated ligand-receptor pairs, fetched
through OmniPath (network, once per process). Multi-subunit complexes are
scored by their least expressed subunit (`complex_policy="min"`). Mouse
samples match the human symbols by case (`analysis/species.py`).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from nexus_agent.analysis.species import Species, to_species_symbol

LIGREC_PERMUTATIONS = 200
LIGREC_MIN_EXPRESSING_FRACTION = 0.1
LIGREC_MAX_FDR = 0.05
TOP_INTERACTIONS_PER_PAIR = 5


LIGAND_RECEPTOR_CATALOG_NAME = "omnipath/CellPhoneDB"


def _cellphonedb_pairs() -> tuple[tuple[str, str], ...]:
    """CellPhoneDB ligand-receptor pairs: the pinned catalog snapshot when
    `data_catalog_mode` provides one (`data/catalog.py`), else OmniPath live."""
    from nexus_agent.data import catalog

    pairs = catalog.pinned(catalog.LIGAND_RECEPTOR, LIGAND_RECEPTOR_CATALOG_NAME)
    if pairs is not None:
        return tuple((str(s), str(t)) for s, t in pairs)
    return fetch_live_cellphonedb_pairs()


@lru_cache(maxsize=1)
def fetch_live_cellphonedb_pairs() -> tuple[tuple[str, str], ...]:
    import omnipath as op

    df = op.interactions.import_intercell_network(
        interactions_params={"resources": "CellPhoneDB"},
        transmitter_params={"categories": "ligand"},
        receiver_params={"categories": "receptor"},
    )
    pairs = df[["genesymbol_intercell_source", "genesymbol_intercell_target"]].drop_duplicates()
    return tuple((str(s), str(t)) for s, t in pairs.itertuples(index=False))


def _species_symbol(name: str, species: Species) -> str:
    name = name.removeprefix("COMPLEX:")
    return "_".join(to_species_symbol(part, species) for part in name.split("_"))


def interactions_for(species: Species) -> pd.DataFrame:
    pairs = [(_species_symbol(s, species), _species_symbol(t, species)) for s, t in _cellphonedb_pairs()]
    return pd.DataFrame(pairs, columns=["source", "target"]).drop_duplicates()


def adjacent_pairs(nhood_zscore: np.ndarray, categories: list[str]) -> set[tuple[str, str]]:
    pairs = set()
    for i, a in enumerate(categories):
        for j, b in enumerate(categories):
            if i == j or nhood_zscore[i, j] > 0:
                pairs.add((a, b))
    return pairs


def spatial_ligand_receptor(adata, cluster_key: str, species: Species, nhood_zscore: np.ndarray | None) -> list[dict]:
    """Significant interactions between adjacent domains, strongest first:
    `{"source", "target", "ligand", "receptor", "mean", "fdr"}`. Raises on
    failure (network, too few genes); the caller records that."""
    import squidpy as sq

    categories = [str(c) for c in adata.obs[cluster_key].cat.categories]
    result = sq.gr.ligrec(
        adata,
        cluster_key,
        interactions=interactions_for(species),
        use_raw=False,
        n_perms=LIGREC_PERMUTATIONS,
        threshold=LIGREC_MIN_EXPRESSING_FRACTION,
        corr_method="fdr_bh",
        corr_axis="clusters",
        seed=0,
        copy=True,
        show_progress_bar=False,
    )
    means, pvalues = result["means"], result["pvalues"]
    spelling = {str(g).upper(): str(g) for g in adata.var_names}

    def _named(symbol) -> str:
        return "_".join(spelling.get(part.upper(), part) for part in str(symbol).split("_"))

    allowed = adjacent_pairs(nhood_zscore, categories) if nhood_zscore is not None else None

    found: list[dict] = []
    for column in pvalues.columns:
        source, target = str(column[0]), str(column[1])
        if allowed is not None and (source, target) not in allowed:
            continue
        p = pvalues[column]
        significant = p[p < LIGREC_MAX_FDR].index
        rows = [
            {
                "source": source,
                "target": target,
                "ligand": _named(ligand),
                "receptor": _named(receptor),
                "mean": float(means.loc[(ligand, receptor), column]),
                "fdr": float(p.loc[(ligand, receptor)]),
            }
            for ligand, receptor in significant
        ]
        found.extend(sorted(rows, key=lambda r: -r["mean"])[:TOP_INTERACTIONS_PER_PAIR])
    return sorted(found, key=lambda r: -r["mean"])
