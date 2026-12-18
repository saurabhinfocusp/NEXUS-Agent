"""Read a 10x Genomics Xenium output bundle into AnnData.

Xenium Onboard Analysis writes, among much else, the cell-feature matrix
(`cell_feature_matrix.h5`, or the `cell_feature_matrix/` mtx folder) and a
per-cell table (`cells.csv.gz`, or `cells.parquet` from 2.0) with each
cell's centroid in microns (`x_centroid`, `y_centroid`). The matrix alone
is a valid 10x `.h5`, but without the cell table it has no coordinates, so
both are read together. 10x's download names carry a sample prefix
(`Xenium_..._cell_feature_matrix.h5`); only the suffix is matched.

Negative-control probes, codewords and unassigned/deprecated codewords are
dropped (`gex_only=True` keeps "Gene Expression" features only); their
per-cell counts, when the cell table has them, stay in obs for QC.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

MATRIX_SUFFIXES = ("cell_feature_matrix.h5",)
CELLS_SUFFIXES = ("cells.csv.gz", "cells.csv", "cells.parquet")
OBS_COLUMNS = (
    "transcript_counts", "control_probe_counts", "control_codeword_counts",
    "unassigned_codeword_counts", "total_counts", "cell_area", "nucleus_area",
)


def is_xenium_name(name: str) -> bool:
    lowered = Path(name).name.lower()
    return lowered.endswith(MATRIX_SUFFIXES + CELLS_SUFFIXES)


def find_xenium_files(paths: list[Path], names: list[str] | None = None) -> dict[str, Path] | None:
    """`{"matrix", "cells"}` among `paths` (original `names` if given), or
    None if no Xenium matrix is there. A matrix without its cell table is
    refused: its cells would have no position."""
    matrix, cells = [], []
    for path, name in zip(paths, names or [p.name for p in paths]):
        lowered = Path(name).name.lower()
        if lowered.endswith(MATRIX_SUFFIXES):
            matrix.append(path)
        elif lowered.endswith(CELLS_SUFFIXES):
            cells.append((lowered, path))
    if not matrix:
        return None
    if len(matrix) > 1:
        raise ValueError(f"a Xenium bundle has one cell_feature_matrix.h5; got {len(matrix)}")
    if not cells:
        raise ValueError(
            "a Xenium cell_feature_matrix.h5 needs its cells.csv.gz (or cells.parquet) for the cell positions"
        )
    # Prefer the CSV (no extra dependency) when both are present.
    cells.sort(key=lambda item: item[0].endswith(".parquet"))
    return {"matrix": matrix[0], "cells": cells[0][1]}


def _read_cells(path: Path) -> pd.DataFrame:
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head == b"PAR1":
        return pd.read_parquet(path)
    if head[:2] == b"\x1f\x8b":
        with gzip.open(path, "rt") as fh:
            return pd.read_csv(fh)
    return pd.read_csv(path)


def read_xenium(matrix_path: str | Path, cells_path: str | Path) -> ad.AnnData:
    import scanpy as sc

    adata = sc.read_10x_h5(str(matrix_path), gex_only=True)
    adata.var_names_make_unique()
    cells = _read_cells(Path(cells_path))
    missing = [c for c in ("cell_id", "x_centroid", "y_centroid") if c not in cells.columns]
    if missing:
        raise ValueError(f"the Xenium cell table has no {missing} column(s); is it cells.csv.gz?")
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.drop_duplicates("cell_id").set_index("cell_id")
    adata.obs_names = adata.obs_names.astype(str)
    keep = adata.obs_names.isin(cells.index)
    if not keep.any():
        raise ValueError("no cell of the matrix is in the cell table: are they from the same Xenium run?")
    adata = adata[keep].copy()
    cells = cells.loc[adata.obs_names]
    adata.obsm["spatial"] = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
    for column in OBS_COLUMNS:
        if column in cells.columns:
            adata.obs[column] = cells[column].to_numpy()
    adata.uns["platform"] = "Xenium"
    adata.uns["xenium"] = {"n_cells_in_table": int(len(cells)), "matched_fraction": float(np.mean(keep))}
    return adata
