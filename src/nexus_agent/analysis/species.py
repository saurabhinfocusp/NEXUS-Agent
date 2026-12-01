"""Species detection from gene symbols.

Pathway libraries, interaction databases and marker lists are species
specific, and the pipeline used to assume human for every sample -- the
bundled Squidpy datasets are all mouse. Gene-symbol style is a reliable
signal between the two species the pipeline supports: human symbols are
upper case (`GAD1`, `MT-CO1`), mouse symbols are title case (`Gad1`,
`mt-Co1`).

Cross-species mapping here is by symbol case only (`GAD1` <-> `Gad1`). That
is right for most one-to-one orthologs and wrong for genes renamed between
species; callers disclose it as a limitation rather than treating it as an
ortholog map.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

Species = Literal["human", "mouse", "unknown"]

# Share of letter-bearing symbols that must follow one convention before the
# species is called. New engineering value.
SPECIES_CALL_FRACTION = 0.7

NCBI_TAXON = {"human": 9606, "mouse": 10090}
GPROFILER_ORGANISM = {"human": "hsapiens", "mouse": "mmusculus"}


def detect_species(var_names: Iterable[str]) -> Species:
    """`human`, `mouse`, or `unknown` (Ensembl ids, other species, synthetic
    `GENE0`-style names that are upper case but not real symbols are still
    called human -- callers treat human as the default library anyway)."""
    upper = title = 0
    for raw in var_names:
        name = str(raw)
        letters = [c for c in name if c.isalpha()]
        if len(letters) < 2:
            continue
        if name.startswith(("ENSG", "ENSMUSG")):
            return "human" if name.startswith("ENSG") else "mouse"
        if all(c.isupper() for c in letters):
            upper += 1
        elif letters[0].isupper() and any(c.islower() for c in letters[1:]):
            title += 1
    total = upper + title
    if total == 0:
        return "unknown"
    if upper / total >= SPECIES_CALL_FRACTION:
        return "human"
    if title / total >= SPECIES_CALL_FRACTION:
        return "mouse"
    return "unknown"


def resolve_species(var_names: Iterable[str], override: str | None = None) -> Species:
    """The goal's explicit species if set, else detected."""
    if override in ("human", "mouse"):
        return override  # type: ignore[return-value]
    return detect_species(var_names)


def to_species_symbol(human_symbol: str, species: Species) -> str:
    """Map a human-style symbol to `species` by case (see module docstring)."""
    if species == "mouse":
        return human_symbol[:1].upper() + human_symbol[1:].lower()
    return human_symbol.upper()


def symbol_key(symbol: str) -> str:
    """Case-insensitive key used to match a sample's genes against
    upper-case library gene sets."""
    return str(symbol).upper()
