"""Read Bruker (NanoString) CosMx SMI flat-file exports into AnnData.

CosMx is cyclic in situ hybridization on a tissue section: RNA panels of
~1,000 genes, the 6K Discovery panel, or whole transcriptome, and protein
panels of ~64-plex (or both, on the same cells). AtoMx exports one set of
comma-separated "flat files" per slide:

- `*_exprMat_file.csv[.gz]`: one row per cell (`fov`, `cell_ID`), one
  column per target. RNA panels include control columns -- negative probes
  (`Negative*`, `NegPrb*`), `SystemControl*` and `FalseCode*` -- that are
  not genes; protein panels include isotype controls (`... IgG...`).
- `*_metadata_file.csv[.gz]`: per-cell geometry, global centroid in
  pixels (`CenterX_global_px`/`CenterY_global_px`), immunofluorescence
  morphology stains (`Mean.DAPI`, `Mean.CD45`, ...) and, in curated public
  releases, a `cell_type` column.
- `*_fov_positions_file.csv[.gz]`: field-of-view offsets in pixels and mm,
  which give the pixel size.

The result has RNA counts in X (controls removed; their per-cell sums are
kept in obs for QC), coordinates in microns in `obsm["spatial"]`, and a
protein panel, when given, in `obsm["protein"]` -- measured on the same
cells but not used by the RNA analyses.

FOVs are tiles of one continuous section in global coordinates, so the FOV
number is stored as `fov_id`, not `fov`: `analysis/sections.py` treats a
`fov` column as separate sections and would cut the spatial graph at every
tile border. A sample spanning several slides gets a `section` column.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Microns per pixel of CosMx's global coordinates when no FOV file says
# otherwise (Bruker's stated 0.12028 um/px for the SMI instrument).
DEFAULT_UM_PER_PX = 0.12028
CONTROL_PATTERN = re.compile(r"^(Negative|NegPrb|SystemControl|FalseCode)\d*$")
PROTEIN_CONTROL_PATTERN = re.compile(r"igg", re.IGNORECASE)
KEY_COLUMNS = ("fov", "cell_ID")
METADATA_KEEP = (
    "cell_type", "Area", "Area.um2", "AspectRatio", "qcCellsFlagged", "propNegative", "slide_ID", "tissue", "Panel",
)
CHUNK_ROWS = 50_000

EXPR_SUFFIX = "_exprMat_file.csv"
METADATA_SUFFIX = "_metadata_file.csv"
FOV_SUFFIX = "_fov_positions_file.csv"


def _base(name: str) -> str:
    name = Path(name).name
    return name[:-3] if name.lower().endswith(".gz") else name


def is_cosmx_name(name: str) -> bool:
    return _base(name).endswith((EXPR_SUFFIX, METADATA_SUFFIX, FOV_SUFFIX))


def find_cosmx_files(paths: list[Path], names: list[str] | None = None) -> dict[str, Path] | None:
    """`{"expr", "metadata", "fov"}` paths among `paths` (an upload or an
    extracted archive), or None if they don't form a CosMx export. `names`,
    when given, are the files' original names (a staged upload's path
    doesn't keep it). A protein export with the same names can't be told
    apart from an RNA one by name, so only one expression matrix is
    accepted here."""
    found: dict[str, list[Path]] = {"expr": [], "metadata": [], "fov": []}
    for path, name in zip(paths, names or [p.name for p in paths]):
        base = _base(name)
        if base.endswith(EXPR_SUFFIX):
            found["expr"].append(path)
        elif base.endswith(METADATA_SUFFIX):
            found["metadata"].append(path)
        elif base.endswith(FOV_SUFFIX):
            found["fov"].append(path)
    if not found["expr"]:
        return None
    if len(found["expr"]) > 1 or len(found["metadata"]) > 1:
        raise ValueError(
            "a CosMx export needs exactly one *_exprMat_file.csv and one *_metadata_file.csv; "
            f"got {len(found['expr'])} and {len(found['metadata'])}"
        )
    if not found["metadata"]:
        raise ValueError("a CosMx *_exprMat_file.csv needs its *_metadata_file.csv for the cell coordinates")
    return {"expr": found["expr"][0], "metadata": found["metadata"][0], "fov": (found["fov"] or [None])[0]}


def _open_text(path: Path):
    # By content, not name: a staged upload's path has no extension.
    with open(path, "rb") as fh:
        gzipped = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if gzipped else open(path)


def _cell_keys(frame: pd.DataFrame) -> pd.Index:
    return pd.Index(frame["fov"].astype(int).astype(str) + "_" + frame["cell_ID"].astype(int).astype(str))


def _read_matrix(path: Path) -> tuple[pd.Index, list[str], sp.csr_matrix]:
    """Stream an exprMat file in row chunks into a sparse matrix. Rows with
    `cell_ID` 0 (transcripts outside any cell) are dropped."""
    keys, blocks, columns = [], [], None
    with _open_text(path) as fh:
        for chunk in pd.read_csv(fh, chunksize=CHUNK_ROWS):
            missing = [c for c in KEY_COLUMNS if c not in chunk.columns]
            if missing:
                raise ValueError(f"{Path(path).name} has no {missing} column(s); is it a CosMx exprMat file?")
            chunk = chunk[chunk["cell_ID"].astype(int) != 0]
            if columns is None:
                columns = [c for c in chunk.columns if c not in (*KEY_COLUMNS, "cell")]
            keys.append(_cell_keys(chunk))
            blocks.append(sp.csr_matrix(chunk[columns].to_numpy(dtype=np.float32)))
    if columns is None:
        raise ValueError(f"{Path(path).name} is empty")
    return pd.Index(np.concatenate([k.to_numpy() for k in keys])), columns, sp.vstack(blocks, format="csr")


def _um_per_px(fov_path: Path | None) -> float:
    if fov_path is None:
        return DEFAULT_UM_PER_PX
    with _open_text(fov_path) as fh:
        fov = pd.read_csv(fh)
    if {"x_global_px", "x_global_mm"} <= set(fov.columns):
        usable = fov[fov["x_global_px"] > 0]
        if len(usable):
            return float(np.median(usable["x_global_mm"] * 1000.0 / usable["x_global_px"]))
    return DEFAULT_UM_PER_PX


def read_cosmx(
    expr_path: str | Path,
    metadata_path: str | Path,
    fov_path: str | Path | None = None,
    *,
    protein_expr_path: str | Path | None = None,
) -> ad.AnnData:
    """An AnnData of one CosMx export (see the module docstring)."""
    keys, columns, matrix = _read_matrix(Path(expr_path))
    with _open_text(Path(metadata_path)) as fh:
        meta = pd.read_csv(fh, low_memory=False)
    missing = [c for c in (*KEY_COLUMNS, "CenterX_global_px", "CenterY_global_px") if c not in meta.columns]
    if missing:
        raise ValueError(f"{Path(metadata_path).name} has no {missing} column(s); is it a CosMx metadata file?")
    meta.index = _cell_keys(meta)
    meta = meta[~meta.index.duplicated()]
    keep = keys.isin(meta.index)
    if not keep.any():
        raise ValueError("no cell of the exprMat file is in the metadata file: are they from the same export?")
    keys, matrix = keys[keep], matrix[np.flatnonzero(keep)]
    meta = meta.loc[keys]

    control = np.array([bool(CONTROL_PATTERN.match(c)) for c in columns])
    genes = [c for c, is_control in zip(columns, control) if not is_control]
    obs = pd.DataFrame(index=keys.astype(str))
    obs["fov_id"] = meta["fov"].astype(int).to_numpy()
    for prefix, label in (("Negative", "negprobe"), ("NegPrb", "negprobe"), ("SystemControl", "systemcontrol"),
                          ("FalseCode", "falsecode")):
        idx = [i for i, c in enumerate(columns) if c.startswith(prefix) and control[i]]
        if idx:
            name = f"n_{label}_counts"
            counts = np.asarray(matrix[:, idx].sum(axis=1)).ravel()
            obs[name] = obs[name].to_numpy() + counts if name in obs else counts
    for column in METADATA_KEEP:
        if column in meta.columns:
            values = meta[column].to_numpy()
            obs[column] = pd.Categorical(values.astype(str)) if values.dtype == object else values
    if "cell_type" in obs and hasattr(obs["cell_type"], "cat"):
        # A blank label is "not typed" (failed the release's QC), not a type.
        obs["cell_type"] = obs["cell_type"].cat.remove_categories(
            [c for c in obs["cell_type"].cat.categories if c in ("", "nan")]
        )
    if "slide_ID" in obs and obs["slide_ID"].nunique() > 1:
        obs["section"] = obs["slide_ID"].astype(str)

    adata = ad.AnnData(X=matrix[:, np.flatnonzero(~control)].tocsr(), obs=obs, var=pd.DataFrame(index=genes))
    adata.var_names_make_unique()
    scale = _um_per_px(Path(fov_path) if fov_path else None)
    adata.obsm["spatial"] = meta[["CenterX_global_px", "CenterY_global_px"]].to_numpy(dtype=float) * scale
    stains = [c for c in meta.columns if c.startswith("Mean.")]
    if stains:
        adata.obsm["morphology_stains"] = pd.DataFrame(
            meta[stains].to_numpy(dtype=np.float32), index=adata.obs_names, columns=[c[5:] for c in stains]
        )
    adata.uns["platform"] = "CosMx"
    adata.uns["cosmx"] = {"um_per_px": scale, "n_control_columns": int(control.sum())}

    if protein_expr_path is not None:
        p_keys, p_columns, p_matrix = _read_matrix(Path(protein_expr_path))
        position = pd.Series(np.arange(len(p_keys)), index=p_keys)
        position = position[~position.index.duplicated()]
        rows = position.reindex(keys)
        found = rows.notna().to_numpy()
        protein = np.full((adata.n_obs, len(p_columns)), np.nan, dtype=np.float32)
        protein[found] = p_matrix[rows[found].astype(int).to_numpy()].toarray()
        adata.obsm["protein"] = pd.DataFrame(protein, index=adata.obs_names, columns=p_columns)
        adata.uns["cosmx"]["protein_controls"] = [c for c in p_columns if PROTEIN_CONTROL_PATTERN.search(c)]
        adata.uns["cosmx"]["protein_matched_fraction"] = float(found.mean())
    return adata
