"""Download public spatial datasets from several platforms and write each as
one `.h5ad` (raw counts in X, coordinates in obsm["spatial"], published
labels in obs where they exist) into data/anndata/, next to the Squidpy
sets `scripts/run_benchmark.py` already reads.

No account or token needed: 10x's CDN (Xenium, via direct links; Visium and
Targeted Visium, via `squidpy.datasets.visium`) and the Allen Brain Cell
Atlas's public S3 bucket (MERFISH).

    name                         platform          species  tissue       genes   labels
    allen_merfish_brain          MERFISH (Zhuang)  mouse    brain        1,122   class/subclass (Allen taxonomy)
    xenium_mouse_brain           Xenium            mouse    brain          248   -
    xenium_human_breast          Xenium            human    breast         313   -
    xenium_human_lymph_node      Xenium            human    lymph node     377   -
    visium_human_lymph_node      Visium            human    lymph node    WTA    -
    visium_human_breast          Visium            human    breast        WTA    -
    targeted_visium_breast       Targeted Visium   human    breast       ~1,000  -
    parent_visium_breast         Visium (parent)   human    breast        WTA    -   (same tissue as above)

Usage:
    python scripts/fetch_platform_datasets.py            # all
    python scripts/fetch_platform_datasets.py xenium_human_breast allen_merfish_brain
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "anndata"
RAW_DIR = REPO_ROOT / "data" / "external"

XENIUM_BASE = "https://cf.10xgenomics.com/samples/xenium"
XENIUM = {
    "xenium_mouse_brain": "1.0.2/Xenium_V1_FF_Mouse_Brain_MultiSection_1/Xenium_V1_FF_Mouse_Brain_MultiSection_1",
    "xenium_human_breast": "1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1",
    "xenium_human_lymph_node": (
        "1.5.0/Xenium_V1_hLymphNode_nondiseased_section/Xenium_V1_hLymphNode_nondiseased_section"
    ),
}
VISIUM = {
    "visium_human_lymph_node": "V1_Human_Lymph_Node",
    "visium_human_breast": "V1_Breast_Cancer_Block_A_Section_1",
    "targeted_visium_breast": "Targeted_Visium_Human_BreastCancer_Immunology",
    "parent_visium_breast": "Parent_Visium_Human_BreastCancer",
}
ALLEN_BUCKET = "allen-brain-cell-atlas"
ALLEN_DATASET = "Zhuang-ABCA-4"
# One coronal section is plenty, and keeps the sample single-section.
ALLEN_SECTION = "Zhuang-ABCA-4.002"

ALL = ["allen_merfish_brain", *XENIUM, *VISIUM]


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "nexus-agent-dataset-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    tmp.rename(dest)
    return dest


def fetch_xenium(name: str):
    import pandas as pd
    import scanpy as sc

    stem = XENIUM[name]
    folder = RAW_DIR / name
    matrix = _download(f"{XENIUM_BASE}/{stem}_cell_feature_matrix.h5", folder / "cell_feature_matrix.h5")
    cells = _download(f"{XENIUM_BASE}/{stem}_cells.csv.gz", folder / "cells.csv.gz")
    adata = sc.read_10x_h5(matrix, gex_only=True)  # drops negative-control probes/codewords
    adata.var_names_make_unique()
    with gzip.open(cells, "rt") as fh:
        meta = pd.read_csv(fh).set_index("cell_id")
    meta.index = meta.index.astype(str)
    adata = adata[adata.obs_names.isin(meta.index)].copy()
    meta = meta.loc[adata.obs_names]
    adata.obsm["spatial"] = meta[["x_centroid", "y_centroid"]].to_numpy()
    for col in ("transcript_counts", "cell_area", "nucleus_area"):
        if col in meta:
            adata.obs[col] = meta[col].to_numpy()
    adata = adata[adata.X.sum(axis=1).A1 >= 10].copy()  # 10x's own minimum for clustering
    adata.uns["platform"] = "Xenium"
    return adata


def fetch_visium(name: str):
    import squidpy as sq

    adata = sq.datasets.visium(VISIUM[name], base_dir=RAW_DIR / "visium")
    adata.var_names_make_unique()
    adata.uns["platform"] = "Targeted Visium" if name.startswith("targeted") else "Visium"
    return adata


def fetch_allen_merfish():
    import anndata as ad
    import pandas as pd
    import s3fs

    fs = s3fs.S3FileSystem(anon=True)
    folder = RAW_DIR / "allen_merfish_brain"
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "raw.h5ad": f"{ALLEN_BUCKET}/expression_matrices/{ALLEN_DATASET}/20230830/{ALLEN_DATASET}-raw.h5ad",
        "cells.csv": f"{ALLEN_BUCKET}/metadata/{ALLEN_DATASET}/20241115/views/cell_metadata_with_cluster_annotation.csv",
        "genes.csv": f"{ALLEN_BUCKET}/metadata/{ALLEN_DATASET}/20241115/gene.csv",
    }
    for local, key in files.items():
        if not (folder / local).exists():
            fs.get(key, str(folder / local))

    cells = pd.read_csv(folder / "cells.csv", dtype={"cell_label": str}).set_index("cell_label")
    cells = cells[cells["brain_section_label"] == ALLEN_SECTION]
    adata = ad.read_h5ad(folder / "raw.h5ad", backed="r")
    keep = adata.obs_names.isin(cells.index)
    adata = adata[keep].to_memory()
    genes = pd.read_csv(folder / "genes.csv").set_index("gene_identifier")
    adata.var_names = [str(genes.loc[g, "gene_symbol"]) if g in genes.index else str(g) for g in adata.var_names]
    adata.var_names_make_unique()
    meta = cells.loc[adata.obs_names]
    adata.obsm["spatial"] = meta[["x", "y"]].to_numpy()
    for col in ("class", "subclass", "neurotransmitter"):
        adata.obs[col] = meta[col].astype(str).to_numpy()
    adata.uns["platform"] = "MERFISH"
    return adata


def fetch(name: str) -> Path:
    if name == "allen_merfish_brain":
        adata = fetch_allen_merfish()
    elif name in XENIUM:
        adata = fetch_xenium(name)
    else:
        adata = fetch_visium(name)
    adata.obs_names = adata.obs_names.astype(str)
    for key in list(adata.uns):  # keep the .h5ad small and portable
        if key not in ("platform",):
            del adata.uns[key]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.h5ad"
    adata.write_h5ad(out, compression="gzip")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"any of: {', '.join(ALL)} (default: all)")
    args = parser.parse_args()
    names = args.datasets or ALL
    unknown = [n for n in names if n not in ALL]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {', '.join(ALL)}")
    import anndata as ad

    for name in names:
        print(f"fetching {name} ...", flush=True)
        try:
            out = fetch(name)
        except Exception as exc:
            print(f"  failed: {exc!r}")
            continue
        a = ad.read_h5ad(out, backed="r")
        print(f"  {out}  {a.n_obs} cells x {a.n_vars} genes  [{a.uns.get('platform')}]", flush=True)


if __name__ == "__main__":
    main()
