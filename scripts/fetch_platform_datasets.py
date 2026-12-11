"""Download public spatial datasets across platforms and 10x chemistries, and
write each as one `.h5ad` (raw counts in X, coordinates in obsm["spatial"],
published labels in obs where they exist) into data/anndata/, next to the
Squidpy sets `scripts/run_benchmark.py` already reads. The tissue image is
kept beside the raw files and its path recorded in `uns["image"]`.

No account or token needed: 10x's CDN (direct links, or Squidpy's mirror of
it), the Allen Brain Cell Atlas's public S3 bucket (MERFISH) and Bruker's
public CosMx bucket. CosMx releases are zips of flat files dominated by the
per-transcript table (33 GB of the lymph node's 35 GB); only the expression
matrix, cell metadata and FOV positions are read out of them, with HTTP range
requests, so nothing else is downloaded. The lymph node carries Bruker's
published cell types; the breast section has RNA and protein on the same
cells (protein in obsm["protein"]).

    name                              chemistry                        species tissue      image
    allen_merfish_brain               MERFISH (Zhuang)                 mouse   brain       -
    xenium_mouse_brain                Xenium v1 (248-gene panel)       mouse   brain       -
    xenium_human_breast               Xenium v1 (313)                  human   breast      H&E (full res)
    xenium_human_lymph_node           Xenium v1 (377)                  human   lymph node  -
    xenium_prime_human_skin           Xenium Prime 5K                  human   skin        H&E (full res)
    xenium_prime_human_lymph_node     Xenium Prime 5K                  human   lymph node  H&E (full res)
    xenium_prime_mouse_brain          Xenium Prime 5K                  mouse   brain       H&E (full res)
    visium_human_lymph_node           Visium v1 fresh frozen           human   lymph node  hires H&E
    visium_human_breast               Visium v1 fresh frozen           human   breast      hires H&E
    visium_mouse_kidney               Visium v1 fresh frozen           mouse   kidney      hires H&E
    visium_ffpe_human_breast          Visium v1 FFPE (probes)          human   breast      hires H&E
    visium_ffpe_mouse_kidney          Visium v1 FFPE (probes)          mouse   kidney      hires H&E
    targeted_visium_breast            Targeted Visium (~1,000 genes)   human   breast      hires H&E
    parent_visium_breast              Visium v1 (its parent library)   human   breast      hires H&E
    cytassist_ffpe_human_lung         Visium CytAssist v2 FFPE         human   lung        hires H&E
    cytassist_ffpe_human_colorectal   Visium CytAssist v2 FFPE, 11 mm  human   intestine   hires H&E
    cytassist_ffpe_mouse_brain        Visium CytAssist v2 FFPE         mouse   brain       hires H&E
    cytassist_ff_mouse_brain          Visium CytAssist v2 fresh frozen mouse   brain       hires H&E
    visium_hd_mouse_brain             Visium HD (16 um bins)           mouse   brain       hires H&E
    visium_hd_human_lung              Visium HD (16 um bins)           human   lung        hires H&E
    cosmx_human_lymph_node            CosMx SMI 6K Discovery (6,175)   human   lymph node  -
    cosmx_human_frontal_cortex        CosMx SMI 6K (6,078, pre-release) human  brain       -
    cosmx_human_breast                CosMx SMI WTx + 64-plex protein  human   breast      -

"hires H&E" is Space Ranger's ~2,000 px tissue image; `--full-res-images`
also fetches the full-resolution Visium/CytAssist TIFFs (~0.5-3 GB each).
Visium HD's binned outputs are 4-5 GB archives; they're streamed and only
the 16 um bins are kept.

Usage:
    python scripts/fetch_platform_datasets.py                 # all
    python scripts/fetch_platform_datasets.py xenium_prime_human_skin cytassist_ffpe_human_lung
"""

from __future__ import annotations

import argparse
import io
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "anndata"
RAW_DIR = REPO_ROOT / "data" / "external"
TENX = "https://cf.10xgenomics.com/samples"

# name -> how to fetch it.
DATASETS: dict[str, dict] = {
    "allen_merfish_brain": {"kind": "allen", "platform": "MERFISH"},
    "xenium_mouse_brain": {
        "kind": "xenium", "platform": "Xenium",
        "stem": "xenium/1.0.2/Xenium_V1_FF_Mouse_Brain_MultiSection_1/Xenium_V1_FF_Mouse_Brain_MultiSection_1",
    },
    "xenium_human_breast": {
        "kind": "xenium", "platform": "Xenium", "he": True,
        "stem": "xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1",
    },
    "xenium_human_lymph_node": {
        "kind": "xenium", "platform": "Xenium",
        "stem": "xenium/1.5.0/Xenium_V1_hLymphNode_nondiseased_section/Xenium_V1_hLymphNode_nondiseased_section",
    },
    "xenium_prime_human_skin": {
        "kind": "xenium", "platform": "Xenium Prime 5K", "he": True,
        "stem": "xenium/3.0.0/Xenium_Prime_Human_Skin_FFPE/Xenium_Prime_Human_Skin_FFPE",
    },
    "xenium_prime_human_lymph_node": {
        "kind": "xenium", "platform": "Xenium Prime 5K", "he": True,
        "stem": "xenium/3.0.0/Xenium_Prime_Human_Lymph_Node_Reactive_FFPE/Xenium_Prime_Human_Lymph_Node_Reactive_FFPE",
    },
    "xenium_prime_mouse_brain": {
        "kind": "xenium", "platform": "Xenium Prime 5K", "he": True,
        "stem": "xenium/3.0.0/Xenium_Prime_Mouse_Brain_Coronal_FF/Xenium_Prime_Mouse_Brain_Coronal_FF",
    },
    "visium_human_lymph_node": {"kind": "squidpy_visium", "platform": "Visium", "sample": "V1_Human_Lymph_Node"},
    "visium_human_breast": {"kind": "squidpy_visium", "platform": "Visium", "sample": "V1_Breast_Cancer_Block_A_Section_1"},
    "visium_mouse_kidney": {"kind": "squidpy_visium", "platform": "Visium", "sample": "V1_Mouse_Kidney"},
    "visium_ffpe_human_breast": {
        "kind": "squidpy_visium", "platform": "Visium FFPE", "sample": "Visium_FFPE_Human_Breast_Cancer",
    },
    "visium_ffpe_mouse_kidney": {"kind": "squidpy_visium", "platform": "Visium FFPE", "sample": "Visium_FFPE_Mouse_Kidney"},
    "targeted_visium_breast": {
        "kind": "squidpy_visium", "platform": "Targeted Visium", "sample": "Targeted_Visium_Human_BreastCancer_Immunology",
    },
    "parent_visium_breast": {"kind": "squidpy_visium", "platform": "Visium", "sample": "Parent_Visium_Human_BreastCancer"},
    "cytassist_ffpe_human_lung": {
        "kind": "spaceranger", "platform": "Visium CytAssist FFPE",
        "stem": "spatial-exp/2.0.0/CytAssist_FFPE_Human_Lung_Squamous_Cell_Carcinoma/"
        "CytAssist_FFPE_Human_Lung_Squamous_Cell_Carcinoma",
    },
    "cytassist_ffpe_human_colorectal": {
        "kind": "spaceranger", "platform": "Visium CytAssist FFPE",
        "stem": "spatial-exp/2.0.1/CytAssist_11mm_FFPE_Human_Colorectal_Cancer/CytAssist_11mm_FFPE_Human_Colorectal_Cancer",
    },
    "cytassist_ffpe_mouse_brain": {
        "kind": "spaceranger", "platform": "Visium CytAssist FFPE",
        "stem": "spatial-exp/2.0.0/CytAssist_FFPE_Mouse_Brain_Rep1/CytAssist_FFPE_Mouse_Brain_Rep1",
    },
    "cytassist_ff_mouse_brain": {
        "kind": "spaceranger", "platform": "Visium CytAssist FF",
        "stem": "spatial-exp/2.1.0/CytAssist_FreshFrozen_Mouse_Brain_Rep2/CytAssist_FreshFrozen_Mouse_Brain_Rep2",
    },
    "visium_hd_mouse_brain": {
        "kind": "visium_hd", "platform": "Visium HD",
        "stem": "spatial-exp/3.0.0/Visium_HD_Mouse_Brain/Visium_HD_Mouse_Brain",
    },
    "visium_hd_human_lung": {
        "kind": "visium_hd", "platform": "Visium HD",
        "stem": "spatial-exp/3.0.0/Visium_HD_Human_Lung_Cancer_post_Xenium_Prime_5K_Experiment2/"
        "Visium_HD_Human_Lung_Cancer_post_Xenium_Prime_5K_Experiment2",
    },
}
COSMX_BUCKET = "https://smi-public.objects.liquidweb.services"
DATASETS.update({
    "cosmx_human_lymph_node": {
        "kind": "cosmx", "platform": "CosMx 6K",
        "zip": "LN28_6k/flat_files.zip",
        "expr": "S0_exprMat_file.csv.gz", "metadata": "S0_metadata_file.csv.gz", "fov": "S0_fov_positions_file.csv.gz",
    },
    "cosmx_human_frontal_cortex": {
        "kind": "cosmx", "platform": "CosMx 6K",
        "zip": "6k_release/flatFiles.zip",
        "expr": "S3/S3_exprMat_file.csv.gz", "metadata": "S3/S3_metadata_file.csv.gz",
        "fov": "S3/S3_fov_positions_file.csv.gz",
    },
    "cosmx_human_breast": {
        "kind": "cosmx", "platform": "CosMx WTx + protein",
        "zip": "multiomic_breast/Flatfiles_RNA.zip",
        "expr": "Flatfiles_RNA/flatFiles/BreastCancer/BreastCancer_exprMat_file.csv.gz",
        "metadata": "Flatfiles_RNA/flatFiles/BreastCancer/BreastCancer_metadata_file.csv.gz",
        "fov": "Flatfiles_RNA/flatFiles/BreastCancer/BreastCancer_fov_positions_file.csv.gz",
        "protein_zip": "multiomic_breast/Flatfiles_Protein.zip",
        "protein_expr": "Flatfiles_Protein/flatFiles/BreastCancer/BreastCancer_exprMat_file.csv.gz",
    },
})
ALL = list(DATASETS)
HD_BIN = "square_016um"

ALLEN_BUCKET = "allen-brain-cell-atlas"
ALLEN_DATASET = "Zhuang-ABCA-4"
# One coronal section is plenty, and keeps the sample single-section.
ALLEN_SECTION = "Zhuang-ABCA-4.002"


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "nexus-agent-dataset-fetch"})
    return urllib.request.urlopen(request, timeout=300)


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(url) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh, length=1 << 22)
    tmp.rename(dest)
    return dest


def _extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")


def _image_record(path: Path | None, kind: str, coordinates: str) -> dict:
    """`uns["image"]`: where the image is and how `obsm["spatial"]` maps to
    it. Strings only, so it survives .h5ad round trips."""
    if path is None or not path.exists():
        return {}
    return {"path": str(path.relative_to(REPO_ROOT)), "kind": kind, "coordinates": coordinates}


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------


def fetch_xenium(name: str, spec: dict, full_res: bool):
    from nexus_agent.data.xenium import read_xenium

    stem = f"{TENX}/{spec['stem']}"
    folder = RAW_DIR / name
    matrix = _download(f"{stem}_cell_feature_matrix.h5", folder / "cell_feature_matrix.h5")
    cells = _download(f"{stem}_cells.csv.gz", folder / "cells.csv.gz")
    # The same reader as a Xenium upload (drops control probes/codewords).
    adata = read_xenium(matrix, cells)
    adata = adata[adata.X.sum(axis=1).A1 >= 10].copy()  # 10x's own minimum for clustering
    image = None
    if spec.get("he"):
        try:
            image = _download(f"{stem}_he_image.ome.tif", folder / "he_image.ome.tif")
        except Exception as exc:  # an optional extra; the expression data stands alone
            print(f"  H&E image not fetched: {exc!r}")
    # Post-run H&E: not registered to the Xenium coordinate frame here (10x
    # ships a separate alignment matrix for some datasets).
    adata.uns["image"] = _image_record(image, "H&E, full resolution (post-Xenium stain)", "unregistered (microns vs pixels)")
    return adata


def _hires_from_squidpy(adata, name: str) -> Path | None:
    from skimage.io import imsave

    for library in (adata.uns.get("spatial") or {}).values():
        image = (library.get("images") or {}).get("hires")
        if image is None:
            continue
        path = RAW_DIR / name / "tissue_hires_image.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = image if image.dtype.kind == "u" else (image * 255).clip(0, 255).astype("uint8")
        imsave(path, arr, check_contrast=False)
        scale = library.get("scalefactors", {}).get("tissue_hires_scalef")
        return path, scale
    return None


def fetch_squidpy_visium(name: str, spec: dict, full_res: bool):
    import squidpy as sq

    adata = sq.datasets.visium(spec["sample"], base_dir=RAW_DIR / "visium", include_hires_tiff=full_res)
    adata.var_names_make_unique()
    found = _hires_from_squidpy(adata, name)
    if found:
        path, scale = found
        adata.uns["image"] = _image_record(path, "H&E, Space Ranger hires", f"full-res pixels x {scale} (tissue_hires_scalef)")
    return adata


def _read_spaceranger(folder: Path, matrix: Path):
    """Space Ranger 1/2/3 `spatial/` folder + a filtered matrix ->
    AnnData with full-resolution pixel coordinates."""
    import json

    import pandas as pd
    import scanpy as sc

    adata = sc.read_10x_h5(matrix)
    adata.var_names_make_unique()
    spatial = folder / "spatial"
    if (spatial / "tissue_positions.parquet").exists():
        pos = pd.read_parquet(spatial / "tissue_positions.parquet")
    elif (spatial / "tissue_positions.csv").exists():
        pos = pd.read_csv(spatial / "tissue_positions.csv")
    else:
        pos = pd.read_csv(
            spatial / "tissue_positions_list.csv", header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        )
    pos = pos.set_index("barcode")
    pos.index = pos.index.astype(str)
    adata = adata[adata.obs_names.isin(pos.index)].copy()
    pos = pos.loc[adata.obs_names]
    adata = adata[pos["in_tissue"].to_numpy() == 1].copy()
    pos = pos.loc[adata.obs_names]
    adata.obsm["spatial"] = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    adata.obs["array_row"] = pos["array_row"].to_numpy()
    adata.obs["array_col"] = pos["array_col"].to_numpy()
    scale = None
    if (spatial / "scalefactors_json.json").exists():
        scale = json.loads((spatial / "scalefactors_json.json").read_text()).get("tissue_hires_scalef")
    image = spatial / "tissue_hires_image.png"
    adata.uns["image"] = _image_record(image, "H&E, Space Ranger hires", f"full-res pixels x {scale} (tissue_hires_scalef)")
    return adata


def fetch_spaceranger(name: str, spec: dict, full_res: bool):
    stem = f"{TENX}/{spec['stem']}"
    folder = RAW_DIR / name
    matrix = _download(f"{stem}_filtered_feature_bc_matrix.h5", folder / "filtered_feature_bc_matrix.h5")
    archive = _download(f"{stem}_spatial.tar.gz", folder / "spatial.tar.gz")
    if not (folder / "spatial").exists():
        _extract_tar(archive, folder)
    if full_res:
        try:
            _download(f"{stem}_tissue_image.tif", folder / "tissue_image.tif")
        except Exception as exc:
            print(f"  full-resolution image not fetched: {exc!r}")
    return _read_spaceranger(folder, matrix)


def fetch_visium_hd(name: str, spec: dict, full_res: bool):
    """Stream the binned-outputs archive and keep only the 16 um bins: the
    2 um and 8 um levels are most of its 4-5 GB and nothing here uses them."""
    folder = RAW_DIR / name
    target = folder / HD_BIN
    if not (target / "filtered_feature_bc_matrix.h5").exists():
        folder.mkdir(parents=True, exist_ok=True)
        with _open(f"{TENX}/{spec['stem']}_binned_outputs.tar.gz") as response:
            with tarfile.open(fileobj=response, mode="r|gz") as tar:
                for member in tar:
                    parts = Path(member.name).parts
                    if HD_BIN not in parts or not member.isfile():
                        continue
                    rel = Path(*parts[parts.index(HD_BIN):])
                    if rel.parts[1:2] == ("raw_feature_bc_matrix",) or rel.name.startswith("raw_"):
                        continue
                    dest = folder / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1 << 22)
    # The binned archive holds each bin size's positions and scale factors
    # but no images; Space Ranger HD ships those in the run-level spatial
    # archive. Its hires image shares the bins' tissue_hires_scalef.
    hires = target / "spatial" / "tissue_hires_image.png"
    if not hires.exists():
        archive = _download(f"{TENX}/{spec['stem']}_spatial.tar.gz", folder / "spatial.tar.gz")
        if not (folder / "spatial").exists():
            _extract_tar(archive, folder)
        if (folder / "spatial" / "tissue_hires_image.png").exists():
            shutil.copyfile(folder / "spatial" / "tissue_hires_image.png", hires)
    return _read_spaceranger(target, target / "filtered_feature_bc_matrix.h5")


def fetch_allen_merfish(name: str, spec: dict, full_res: bool):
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
    return adata


class _HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP range
    requests, so `zipfile` can read one member of a large remote zip
    without downloading the rest."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nexus-agent-dataset-fetch"})
        with urllib.request.urlopen(request, timeout=120) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "nexus-agent-dataset-fetch"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _zip_member(url: str, member: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(url), buffer_size=1 << 23)) as archive:
        with archive.open(member) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, length=1 << 23)
    tmp.rename(dest)
    return dest


def fetch_cosmx(name: str, spec: dict, full_res: bool):
    from nexus_agent.data.cosmx import read_cosmx

    folder = RAW_DIR / name
    url = f"{COSMX_BUCKET}/{spec['zip']}"
    files = {role: _zip_member(url, spec[role], folder / Path(spec[role]).name) for role in ("expr", "metadata", "fov")}
    protein = None
    if spec.get("protein_zip"):
        protein = _zip_member(
            f"{COSMX_BUCKET}/{spec['protein_zip']}", spec["protein_expr"], folder / ("protein_" + Path(spec["protein_expr"]).name)
        )
    adata = read_cosmx(files["expr"], files["metadata"], files["fov"], protein_expr_path=protein)
    adata = adata[np.asarray(adata.X.sum(axis=1)).ravel() >= 10].copy()  # same floor as Xenium above
    cosmx = adata.uns.get("cosmx", {})
    adata.uns.clear()
    adata.uns["cosmx"] = {k: v for k, v in cosmx.items() if not isinstance(v, list)}
    if protein is not None:
        adata.uns["cosmx"]["protein_controls"] = ",".join(cosmx.get("protein_controls", []))
    return adata


READERS = {
    "allen": fetch_allen_merfish,
    "xenium": fetch_xenium,
    "squidpy_visium": fetch_squidpy_visium,
    "spaceranger": fetch_spaceranger,
    "visium_hd": fetch_visium_hd,
    "cosmx": fetch_cosmx,
}


def fetch(name: str, *, full_res: bool = False) -> Path:
    spec = DATASETS[name]
    adata = READERS[spec["kind"]](name, spec, full_res)
    adata.obs_names = adata.obs_names.astype(str)
    image = adata.uns.get("image") or {}
    cosmx = adata.uns.get("cosmx")
    for key in list(adata.uns):  # keep the .h5ad small and portable
        del adata.uns[key]
    if cosmx:
        adata.uns["cosmx"] = cosmx
    adata.uns["platform"] = spec["platform"]
    if image:
        adata.uns["image"] = image
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.h5ad"
    adata.write_h5ad(out, compression="gzip")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help="dataset names from the table above (default: all)")
    parser.add_argument("--full-res-images", action="store_true", help="also fetch full-resolution Visium TIFFs")
    args = parser.parse_args()
    names = args.datasets or ALL
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {', '.join(ALL)}")
    import anndata as ad

    failed = []
    for name in names:
        print(f"fetching {name} ...", flush=True)
        try:
            out = fetch(name, full_res=args.full_res_images)
        except Exception as exc:
            print(f"  failed: {exc!r}", flush=True)
            failed.append(name)
            continue
        a = ad.read_h5ad(out, backed="r")
        image = (a.uns.get("image") or {}).get("path", "no image")
        print(f"  {out.name}: {a.n_obs} cells x {a.n_vars} genes [{a.uns.get('platform')}] image: {image}", flush=True)
    if failed:
        print(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
