"""Download public spatial datasets across platforms and 10x chemistries, and
write each as one `.h5ad` (raw counts in X, coordinates in obsm["spatial"],
published labels in obs where they exist) into data/anndata/, next to the
Squidpy sets `scripts/run_benchmark.py` already reads. The tissue image is
kept beside the raw files and its path recorded in `uns["image"]`.

No account or token needed: 10x's CDN (direct links, or Squidpy's mirror of
it), the Allen Brain Cell Atlas's public S3 bucket (MERFISH), Bruker's
public CosMx bucket and CZ CELLxGENE Discover's dataset files. CosMx
releases are zips of flat files dominated by the per-transcript table (33 GB
of the lymph node's 35 GB); only the expression matrix, cell metadata and
FOV positions are read out of them, with HTTP range requests, so nothing
else is downloaded. The lymph node carries Bruker's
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

From CZ CELLxGENE Discover (curated, pinned dataset versions; labels are the
authors', in Cell Ontology terms; "region" is an expert annotation):

    name                                chemistry     species tissue                 labels
    slideseq_human_lymph_node_melanoma  Slide-seqV2   human   melanoma LN metastasis cell types
    slideseq_human_liver_metastasis     Slide-seqV2   human   breast-cancer liver met cell types
    slideseq_human_kidney               Slide-seqV2   human   kidney                 cell types
    slideseq_human_aorta                Slide-seqV2   human   aorta                  cell types
    slideseq_mouse_ovary                Slide-seqV2   mouse   ovary                  cell types
    slideseq_mouse_embryo               Slide-seqV2   mouse   E9.0 embryo            -
    merfish_mouse_brain_aging           MERFISH (374) mouse   brain (one slice)      cell types
    merfish_mouse_motor_cortex          MERFISH (254) mouse   motor cortex (1 slice) cell types
    visium_human_breast_tnbc            Visium        human   breast (TNBC)          pathologist regions
    visium_human_breast_idc             Visium        human   breast (IDC)           pathologist regions
    visium_human_colorectal             Visium        human   colorectal cancer      pathologist regions
    visium_human_thymus                 Visium        human   thymus                 cortex/medulla
    visium_human_fetal_lung             Visium        human   fetal lung             anatomical regions
    visium_human_muscle                 Visium        human   muscle (DMD)           fibre type/histology
    visium_mouse_liver                  Visium        mouse   liver                  zonation
    visium_human_spleen                 Visium        human   fetal spleen           -
    visium_human_heart_infarct          Visium        human   heart (infarct)        -
    visium_human_skin                   Visium        human   skin                   -
    visium_human_decidua                Visium        human   decidua               -
    visium_human_bronchus               Visium        human   bronchus               -
    visium_mouse_colon                  Visium        mouse   colon                  -
    visium_mouse_thymus                 Visium        mouse   thymus                 -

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

from nexus_agent.vision.spots import scalefactors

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
# CZ CELLxGENE Discover's curated spatial collections: one dataset per
# collection, pinned by the dataset version's file name. Raw counts, Cell
# Ontology cell types, Ensembl ids with symbols in var["feature_name"].
# `region`: an expert region annotation kept as obs["region"] (pathologist,
# histology or anatomy; Visium's own `cell_type` is a deconvolution output
# and isn't kept as truth). `subset`: one section of a multi-section set.
CELLXGENE_URL = "https://datasets.cellxgene.cziscience.com"
CELLXGENE = {
    # name: (asset, platform, region column, subset)
    "slideseq_human_lymph_node_melanoma": ("564954ae-1126-47cd-9736-474b61fd390d", "Slide-seqV2", None, None),
    "slideseq_human_liver_metastasis": ("55185bb7-deba-497f-bb8e-a2fe098bdcc7", "Slide-seqV2", None, None),
    "slideseq_human_kidney": ("158413b4-8845-42f3-8b69-2c1ef646edcb", "Slide-seqV2", None, None),
    "slideseq_human_aorta": ("c2a7b918-e360-41f4-987a-bb19bb0b9662", "Slide-seqV2", None, None),
    "slideseq_mouse_ovary": ("799f3cf2-3780-44f7-b2ef-8602089a693c", "Slide-seqV2", None, None),
    "slideseq_mouse_embryo": ("d6e09509-5f7a-433f-b11f-ea36a2093e43", "Slide-seqV2", None, None),
    "merfish_mouse_brain_aging": ("c93d78c2-ee17-4504-8d1c-17cf093ad7b5", "MERFISH", None, ("slice", "2")),
    "merfish_mouse_motor_cortex": ("a12f3e3e-4570-4ac7-b0da-0d46f3cbef42", "MERFISH", None, ("slice_id", "mouse1_slice153")),
    "visium_human_breast_tnbc": ("8161db97-75ff-4a60-a360-e73b4da28555", "Visium", "pathologist_annotation", None),
    "visium_human_breast_idc": ("58a6f5de-f847-495d-84a5-4766c76dcbc0", "Visium", "Classification", None),
    "visium_human_colorectal": ("9ff3a1ac-8e44-4c39-a578-e2ab93853b6c", "Visium", "Pathologist annotation", None),
    "visium_human_thymus": ("8d9d916a-8031-40f3-99f8-ead96050db42", "Visium", "annotations_level_0", None),
    "visium_human_fetal_lung": ("4c1eff62-777a-48b8-b576-8b8930f52932", "Visium", "regions", None),
    "visium_human_muscle": ("9a7ae599-7914-4105-8805-42e8c04c63e1", "Visium", "Annotation", None),
    "visium_mouse_liver": ("f23952d7-442e-40b9-833f-9a1d95137a6b", "Visium", "zonationGroup", None),
    "visium_human_spleen": ("1ca48065-dbb5-4587-b0e7-536a3b2dd0ac", "Visium", None, None),
    "visium_human_heart_infarct": ("9081ff7f-a51a-43f5-83dc-11cdd2247ed2", "Visium", None, None),
    "visium_human_skin": ("63ca7edd-d55d-4a80-a0e6-4bc3bafa07a9", "Visium", None, None),
    "visium_human_decidua": ("c895d14c-02a3-4d05-9dc5-332dee731bd6", "Visium", None, None),
    "visium_human_bronchus": ("3e5559b4-e6ba-4d3d-877e-8a5bfb9da3a6", "Visium", None, None),
    "visium_mouse_colon": ("3255d9c6-4d7c-45ac-8fb9-2b6c867a6a45", "Visium", None, None),
    "visium_mouse_thymus": ("4b3eb5a4-9873-4a2a-9975-46ccb2641cbf", "Visium", None, None),
}
DATASETS.update({
    name: {"kind": "cellxgene", "platform": platform, "asset": asset, "region": region, "subset": subset}
    for name, (asset, platform, region, subset) in CELLXGENE.items()
})
# The datasets STORM (arXiv:2604.03630) reports spatial-domain ARIs on, so
# NEXUS and OmiCLIP can be scored on the same sections:
# - Zurich kidney (KC1-3) and lung (LC1-5) cancer with tertiary lymphoid
#   structures, Visium FFPE (Zenodo 14620362, CC-BY-4.0): Space Ranger
#   outputs read out of the 2 GB archive by range requests (not its TIFFs);
#   expert labels (`ground_truth`: tumour / normal / TLS / inflamed) from
#   the archive's preprocessed .h5ad.
# - HER2+ breast cancer, legacy ST, 100 um spots (Andersson et al. 2021;
#   Zenodo 3957257, CC-BY-4.0): the 8 pathologist-annotated sections. The
#   archives are 7z-encrypted with passwords published in the authors'
#   README (github.com/almaan/her2st); needs the `7z` binary.
TLS_ZIP = "https://zenodo.org/api/records/14620362/files/TLS_VISIUM_USZ.zip/content"
HER2ST = "https://zenodo.org/api/records/3957257/files"
HER2ST_PASSWORDS = {"counts_images": "zNLXkYk3Q9znUseS", "meta": "yUx44SzG6NdB32gY"}
DATASETS.update({
    **{f"tls_kidney_{s.lower()}": {"kind": "zurich_tls", "platform": "Visium FFPE", "sample": s} for s in ("KC1", "KC2", "KC3")},
    **{f"tls_lung_{s.lower()}": {"kind": "zurich_tls", "platform": "Visium FFPE", "sample": s}
       for s in ("LC1", "LC2", "LC3", "LC4", "LC5")},
    **{f"her2st_{s.lower()}": {"kind": "her2st", "platform": "Spatial Transcriptomics (ST)", "sample": s}
       for s in ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")},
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
        if not isinstance(library, dict):  # CELLxGENE adds uns["spatial"]["is_single"]
            continue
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

    adata = sc.read_10x_mtx(matrix) if Path(matrix).is_dir() else sc.read_10x_h5(matrix)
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
        factors = json.loads((spatial / "scalefactors_json.json").read_text())
        scale = factors.get("tissue_hires_scalef")
        adata.uns["spatial"] = {folder.name: {"scalefactors": factors}}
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


def fetch_cellxgene(name: str, spec: dict, full_res: bool):
    """A CELLxGENE spatial .h5ad -> raw counts (`raw.X` when the curated X
    is normalized) under gene symbols, in-tissue spots only, coordinates in
    obsm["spatial"], and only the obs columns the benchmark reads."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    path = _download(f"{CELLXGENE_URL}/{spec['asset']}.h5ad", RAW_DIR / "cellxgene" / f"{spec['asset']}.h5ad")
    src = ad.read_h5ad(path)
    if spec["subset"]:
        column, value = spec["subset"]
        src = src[src.obs[column].astype(str) == value].copy()
    if "in_tissue" in src.obs:
        src = src[src.obs["in_tissue"].astype(int) == 1].copy()
    counts, var = (src.raw.X, src.raw.var) if src.raw is not None else (src.X, src.var)
    counts = sp.csr_matrix(counts, dtype=np.float32)
    symbols = var["feature_name"].astype(str) if "feature_name" in var else pd.Series(var.index, index=var.index)
    obs = pd.DataFrame(index=src.obs_names.astype(str))
    obs["cell_type"] = src.obs["cell_type"].astype(str).to_numpy()
    if spec["region"]:
        obs["region"] = src.obs[spec["region"]].astype(str).to_numpy()
    if "spatial" in src.obsm:
        coords = np.asarray(src.obsm["spatial"], dtype=float)
    elif "spatial_coords" in src.obsm:
        coords = np.asarray(src.obsm["spatial_coords"], dtype=float)
    else:
        coords = src.obs[["center_x", "center_y"]].to_numpy(dtype=float)
    adata = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=symbols.to_numpy()))
    adata.var_names_make_unique()
    adata.obsm["spatial"] = coords[:, :2]
    found = _hires_from_squidpy(src, name)  # CELLxGENE keeps Visium's images in uns["spatial"]
    if found:
        path, scale = found
        adata.uns["image"] = _image_record(path, "H&E, Space Ranger hires", f"full-res pixels x {scale} (tissue_hires_scalef)")
        adata.uns["spatial"] = {
            lib: {"scalefactors": dict(v["scalefactors"])} for lib, v in src.uns["spatial"].items() if isinstance(v, dict)
        }
    detected = np.asarray((adata.X > 0).sum(axis=0)).ravel() > 0
    adata = adata[:, detected].copy()  # the curated matrix pads every annotated gene
    return adata[np.asarray(adata.X.sum(axis=1)).ravel() >= 10].copy()


def fetch_zurich_tls(name: str, spec: dict, full_res: bool):
    """Space Ranger outputs + the expert region labels for one Zurich section."""
    import anndata as ad

    sample, folder = spec["sample"], RAW_DIR / "storm_tls" / spec["sample"]
    root = f"TLS_VISIUM_USZ/10x_Visium/{sample}"
    for member in ("filtered_feature_bc_matrix/barcodes.tsv.gz", "filtered_feature_bc_matrix/features.tsv.gz",
                   "filtered_feature_bc_matrix/matrix.mtx.gz", "spatial/tissue_positions.csv",
                   "spatial/scalefactors_json.json", "spatial/tissue_hires_image.png"):
        _zip_member(TLS_ZIP, f"{root}/{member}", folder / member)
    labelled = _zip_member(TLS_ZIP, f"TLS_VISIUM_USZ/h5ad_preprocessed/{sample}.h5ad", RAW_DIR / "storm_tls" / f"{sample}.h5ad")
    adata = _read_spaceranger(folder, folder / "filtered_feature_bc_matrix")
    labels = ad.read_h5ad(labelled, backed="r").obs["ground_truth"].astype(str)
    adata.obs["region"] = labels.reindex(adata.obs_names).fillna("UNASSIGNED").to_numpy()
    return adata


def _7z_extract(archive: Path, password: str, dest: Path) -> None:
    import subprocess

    subprocess.run(["7z", "x", "-y", f"-o{dest}", f"-p{password}", str(archive)], check=True, capture_output=True)


def fetch_her2st(name: str, spec: dict, full_res: bool):
    """One annotated HER2+ section: counts (spots named by array x/y),
    pixel positions from the spot selection, pathologist labels, and the
    H&E image downscaled to Space Ranger's hires size. ST spots are 100 um
    across on a 200 um grid, so the spot diameter is half the median
    nearest-neighbour distance; it and the downscale factor are written as
    Space Ranger-style scale factors for spot-level Vision."""
    import pandas as pd
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    from skimage.io import imread, imsave
    from skimage.transform import rescale

    import anndata as ad

    sample, root = spec["sample"], RAW_DIR / "storm_her2st"
    out = root / "x"
    archives = {f: _download(f"{HER2ST}/{f}.zip/content", root / f"{f}.zip")
                for f in ("count-matrices", "spot-selections", "meta", "images")}
    if not (out / "count-matrices" / f"{sample}.tsv.gz").exists():
        _7z_extract(archives["count-matrices"], HER2ST_PASSWORDS["counts_images"], out)
    if not (out / f"{sample}_selection.tsv.gz").exists():
        _7z_extract(archives["spot-selections"], HER2ST_PASSWORDS["meta"], out)
    if not (out / f"{sample}_labeled_coordinates.tsv").exists():
        _7z_extract(archives["meta"], HER2ST_PASSWORDS["meta"], out)
    if not (out / "images" / "HE" / f"{sample}.jpg").exists():
        _7z_extract(archives["images"], HER2ST_PASSWORDS["counts_images"], out)

    counts = pd.read_csv(out / "count-matrices" / f"{sample}.tsv.gz", sep="\t", index_col=0)
    selection = pd.read_csv(out / f"{sample}_selection.tsv.gz", sep="\t")
    selection = selection[selection["selected"] == 1]
    selection.index = [f"{x}x{y}" for x, y in zip(selection["x"], selection["y"])]
    keep = counts.index.intersection(selection.index)
    counts, selection = counts.loc[keep], selection.loc[keep]
    labels = pd.read_csv(out / f"{sample}_labeled_coordinates.tsv", sep="\t").dropna(subset=["x", "y"])
    labels.index = [f"{int(round(x))}x{int(round(y))}" for x, y in zip(labels["x"], labels["y"])]
    labels = labels[~labels.index.duplicated()]

    adata = ad.AnnData(X=sp.csr_matrix(counts.to_numpy(dtype=np.float32)),
                       obs=pd.DataFrame(index=counts.index.astype(str)), var=pd.DataFrame(index=counts.columns.astype(str)))
    adata.var_names_make_unique()
    adata.obs["region"] = labels["label"].reindex(adata.obs_names).fillna("undetermined").to_numpy()
    coords = selection[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
    adata.obsm["spatial"] = coords
    spacing = float(np.median(cKDTree(coords).query(coords, k=2)[0][:, 1]))

    image = imread(out / "images" / "HE" / f"{sample}.jpg")
    scale = min(1.0, 2000 / max(image.shape[:2]))
    path = RAW_DIR / name / "tissue_hires_image.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    hires = (rescale(image, scale, channel_axis=-1, anti_aliasing=True) * 255).astype("uint8") if scale < 1 else image
    imsave(path, hires, check_contrast=False)
    adata.uns["spatial"] = {sample: {"scalefactors": {"tissue_hires_scalef": scale, "spot_diameter_fullres": spacing / 2}}}
    adata.uns["image"] = _image_record(path, "H&E (ST), downscaled", f"full-res pixels x {scale:.4g}")
    return adata


READERS = {
    "allen": fetch_allen_merfish,
    "xenium": fetch_xenium,
    "squidpy_visium": fetch_squidpy_visium,
    "spaceranger": fetch_spaceranger,
    "visium_hd": fetch_visium_hd,
    "cosmx": fetch_cosmx,
    "cellxgene": fetch_cellxgene,
    "zurich_tls": fetch_zurich_tls,
    "her2st": fetch_her2st,
}


def fetch(name: str, *, full_res: bool = False) -> Path:
    spec = DATASETS[name]
    adata = READERS[spec["kind"]](name, spec, full_res)
    adata.obs_names = adata.obs_names.astype(str)
    image = adata.uns.get("image") or {}
    cosmx = adata.uns.get("cosmx")
    factors = scalefactors(adata)
    for key in list(adata.uns):  # keep the .h5ad small and portable
        del adata.uns[key]
    if cosmx:
        adata.uns["cosmx"] = cosmx
    if factors:
        # Space Ranger's spot registration to the image: what spot-level
        # Vision (vision/spots.py) needs, without the image arrays.
        adata.uns["spatial"] = {"library": {"scalefactors": factors}}
    adata.uns["platform"] = spec["platform"]
    if image:
        adata.uns["image"] = image
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.h5ad"
    tmp = out.with_suffix(".h5ad.part")
    adata.write_h5ad(tmp, compression="gzip")
    tmp.replace(out)  # atomic: a benchmark reading the old file keeps it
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
