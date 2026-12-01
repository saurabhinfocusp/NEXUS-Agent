"""Multi-section samples.

One AnnData often holds several tissue sections with their own coordinate
frames -- Squidpy's MERFISH demo is 12 hypothalamus slices, each scaled to
[0, 1] x [0, 1]. Built as one point cloud, the spatial k-NN graph links
cells from different slices that merely share coordinates, and every
neighbourhood statistic downstream is wrong. Graphs must be built per
section (Squidpy's `library_key`).

The section column is found by name, not guessed from any categorical:
cluster labels (`leiden`, `cluster`, `cell_type`) are categorical too and
must never be mistaken for sections.
"""

from __future__ import annotations

SECTION_KEY_CANDIDATES = ("library_id", "section", "section_id", "slice", "slice_id", "sample_id", "sample", "batch", "Bregma", "fov")
MAX_SECTIONS = 500
MIN_CELLS_PER_SECTION = 3


def section_key(adata) -> str | None:
    """The obs column naming each cell's tissue section, or None for a
    single-section sample."""
    for key in SECTION_KEY_CANDIDATES:
        if key not in adata.obs.columns:
            continue
        counts = adata.obs[key].astype(str).value_counts()
        if 2 <= len(counts) <= MAX_SECTIONS and counts.min() >= MIN_CELLS_PER_SECTION:
            return key
    return None


def ensure_categorical_section(adata, key: str | None) -> None:
    """Squidpy's `library_key` requires a categorical column."""
    if key is not None and adata.obs[key].dtype.name != "category":
        adata.obs[key] = adata.obs[key].astype(str).astype("category")
