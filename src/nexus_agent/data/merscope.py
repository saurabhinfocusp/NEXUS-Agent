"""Read a Vizgen MERSCOPE cell export into AnnData.

MERSCOPE's analysis writes `cell_by_gene.csv` (one row per cell, index
column the cell id, one column per gene, plus `Blank-*` control
barcodes) and `cell_metadata.csv` (same cell ids; `fov`, `volume` and the
cell centre `center_x`/`center_y` in microns). Public releases often add a
suffix (`cell_by_gene_S1R1.csv`); only the stem is matched.

Blank barcodes are dropped from the matrix and their per-cell sum kept in
obs. FOV numbers go to `fov_id`, not `fov`: `analysis/sections.py` treats a
`fov` column as separate sections, and MERSCOPE FOVs are tiles of one
section in global coordinates (as for CosMx, `data/cosmx.py`).
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BLANK_PATTERN = re.compile(r"^Blank-\d+$", re.IGNORECASE)
NAME_PATTERNS = {
    "matrix": re.compile(r"cell_by_gene[^/]*\.csv(\.gz)?$", re.IGNORECASE),
    "metadata": re.compile(r"cell_metadata[^/]*\.csv(\.gz)?$", re.IGNORECASE),
}
METADATA_KEEP = ("volume", "anisotropy", "transcript_count", "perimeter_area_ratio", "solidity")


def is_merscope_name(name: str) -> bool:
    base = Path(name).name
    return any(p.search(base) for p in NAME_PATTERNS.values())


def find_merscope_files(paths: list[Path], names: list[str] | None = None) -> dict[str, Path] | None:
    found: dict[str, list[Path]] = {"matrix": [], "metadata": []}
    for path, name in zip(paths, names or [p.name for p in paths]):
        for role, pattern in NAME_PATTERNS.items():
            if pattern.search(Path(name).name):
                found[role].append(path)
    if not found["matrix"]:
        return None
    if len(found["matrix"]) > 1 or len(found["metadata"]) > 1:
        raise ValueError("a MERSCOPE export needs exactly one cell_by_gene.csv and one cell_metadata.csv")
    if not found["metadata"]:
        raise ValueError("a MERSCOPE cell_by_gene.csv needs its cell_metadata.csv for the cell positions")
    return {"matrix": found["matrix"][0], "metadata": found["metadata"][0]}


def _read_csv(path: Path) -> pd.DataFrame:
    with open(path, "rb") as fh:
        gzipped = fh.read(2) == b"\x1f\x8b"
    if gzipped:
        with gzip.open(path, "rt") as fh:
            return pd.read_csv(fh, index_col=0)
    return pd.read_csv(path, index_col=0)


def read_merscope(matrix_path: str | Path, metadata_path: str | Path) -> ad.AnnData:
    counts = _read_csv(Path(matrix_path))
    meta = _read_csv(Path(metadata_path))
    counts.index = counts.index.astype(str)
    meta.index = meta.index.astype(str)
    missing = [c for c in ("center_x", "center_y") if c not in meta.columns]
    if missing:
        raise ValueError(f"the MERSCOPE cell_metadata.csv has no {missing} column(s)")
    counts = counts[~counts.index.duplicated()]
    meta = meta[~meta.index.duplicated()]
    keep = counts.index.isin(meta.index)
    if not keep.any():
        raise ValueError("no cell of cell_by_gene.csv is in cell_metadata.csv: are they from the same export?")
    counts = counts[keep]
    meta = meta.loc[counts.index]

    blank = np.array([bool(BLANK_PATTERN.match(str(c))) for c in counts.columns])
    values = counts.to_numpy(dtype=np.float32)
    obs = pd.DataFrame(index=counts.index)
    if "fov" in meta.columns:
        obs["fov_id"] = meta["fov"].to_numpy()
    obs["n_blank_counts"] = values[:, blank].sum(axis=1)
    for column in METADATA_KEEP:
        if column in meta.columns:
            obs[column] = meta[column].to_numpy()
    adata = ad.AnnData(
        X=sp.csr_matrix(values[:, ~blank]),
        obs=obs,
        var=pd.DataFrame(index=[str(c) for c, b in zip(counts.columns, blank) if not b]),
    )
    adata.var_names_make_unique()
    adata.obsm["spatial"] = meta[["center_x", "center_y"]].to_numpy(dtype=float)
    adata.uns["platform"] = "MERSCOPE"
    adata.uns["merscope"] = {"n_blank_columns": int(blank.sum())}
    return adata
