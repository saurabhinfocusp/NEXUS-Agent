"""Turn HEST-1k into fusion-pretraining data without keeping its images.

HEST-1k (MahmoodLab/hest on Hugging Face, gated: accept its terms first)
pairs ~1,300 whole-slide H&E images with spatial expression. The images are
1.1 TB, and pretraining needs only one morphology vector per spot. So, per
sample: download the slide and the expression file to a temporary folder,
cut the patch under every spot exactly as Vision does
(`vision/spots.py::spot_patches`: the square circumscribing the spot),
embed it with OmiCLIP, keep the embeddings and the counts, delete the
slide. Downloads run `--download-workers` at a time over plain HTTP (the
hf-xet backend stalled mid-file; one connection gives ~5 MB/s, four ~21
MB/s), with a read timeout and retries. Disk use is bounded by the samples
in flight (at most twice the worker count) plus megabytes per sample kept.

Two embeddings per spot: from the full-resolution patch, and from the same
patch first shrunk to the size a spot has in Space Ranger's 2,000-pixel
hires image (`HIRES_MAX_SIDE`). Vision embeds whatever image it is given,
and the benchmark gives it hires images (spots ~15 px across), so a fusion
base trained on full-resolution patches alone could meet blurrier input
than it was trained on.

Selection (`select_samples`, written to `manifest.csv` with the reason
for every sample left out):
- Visium and legacy Spatial Transcriptomics only: Vision's spot mode is
  for capture spots; Xenium and Visium HD in HEST are cells and bins.
- No sample from a study or 10x dataset our benchmark scores on
  (`EXCLUDED_STUDIES`, `EXCLUDED_IDS`), so the image benchmark stays a test
  on data the base never saw. Ambiguous relatives are excluded too.
- At most `MAX_PER_STUDY` samples per study, so one large study (an ALS
  spinal-cord atlas has over 300 sections) cannot dominate.

Output, per sample, in OUT_DIR/<id>/:
  expression.h5ad   raw counts (CSR), obsm["spatial"] (full-res pixels),
                    uns["spatial"] scale factors; spots under tissue only
  morphology.npz    `fullres`, `hireslike`: (n_spots, 768) float16 OmiCLIP
                    image latents, rows aligned with expression.h5ad;
                    `obs_names`; `encoder` (Vision's model_version)

    python scripts/prepare_hest.py --list-only            # selection only
    NEXUS_DEVICE=cuda python scripts/prepare_hest.py      # everything
    NEXUS_DEVICE=cuda python scripts/prepare_hest.py --limit 3

Resumable: a sample whose morphology.npz exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
# Before huggingface_hub is imported: plain HTTP, and a read timeout so a
# stalled connection fails and is retried instead of hanging.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
DOWNLOAD_ATTEMPTS = 3

REPO_ID = "MahmoodLab/hest"
METADATA_FILE = "HEST_v1_3_0.csv"
TECHNOLOGIES = ("Visium", "Spatial Transcriptomics")
MAX_PER_STUDY = 24
HIRES_MAX_SIDE = 2000  # Space Ranger's tissue_hires_image long side
MIN_HIRES_DIAMETER_PX = 8  # vision/spots.py::MIN_SPOT_DIAMETER_PX
READ_MARGIN_PX = 2

# Studies our benchmark scores on (title substring -> why).
EXCLUDED_STUDIES = {
    "Spatial deconvolution of HER2-positive breast cancer": "HER2+ ST sections A1-H1 are image-benchmark test sets (same study and patients)",
    "Charting the Heterogeneity of Colorectal Cancer Consensus Molecular Subtypes": "source of the CELLxGENE colorectal Visium test set",
    "A spatially resolved atlas of the human lung characterizes a gland-associated immune niche": "likely source of the CELLxGENE bronchus Visium set",
}
# 10x public samples that are, or may be, benchmark datasets.
EXCLUDED_IDS = {
    "TENX52": "Mouse Brain Section (Coronal) = squidpy visium_hne_adata (V1_Adult_Mouse_Brain)",
    "TENX67": "adult mouse brain coronal; possible relative of visium_fluo_adata",
    "TENX80": "adult mouse brain coronal; possible relative of visium_fluo_adata",
    "TENX16": "V1_Human_Lymph_Node = visium_human_lymph_node",
    "TENX13": "V1_Breast_Cancer_Block_A_Section_1 = visium_human_breast",
    "TENX14": "same tissue block as visium_human_breast",
    "TENX22": "V1_Mouse_Kidney = visium_mouse_kidney",
    "TENX39": "Visium_FFPE_Human_Breast_Cancer = visium_ffpe_human_breast",
    "TENX45": "Visium_FFPE_Mouse_Kidney = visium_ffpe_mouse_kidney",
    "TENX23": "Targeted_Visium_Human_BreastCancer_Immunology = targeted_visium_breast",
    "TENX24": "Parent_Visium_Human_BreastCancer = parent_visium_breast",
    "TENX62": "human lung cancer FFPE; possible match of cytassist_ffpe_human_lung",
    "TENX72": "human lung cancer 11 mm FFPE; possible match of cytassist_ffpe_human_lung",
    "TENX70": "CytAssist_11mm_FFPE_Human_Colorectal_Cancer = cytassist_ffpe_human_colorectal",
    "TENX69": "CytAssist fresh-frozen mouse brain; possible match of cytassist_ff_mouse_brain",
    "TENX77": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
    "TENX78": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
    "TENX79": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
    "TENX82": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
    "TENX83": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
    "TENX84": "CytAssist mouse brain preservation series; relatives of cytassist_*_mouse_brain",
}
# Studies held at the default cap whatever --max-per-study says: many
# near-identical sections of a tissue the training set already has plenty of.
ALWAYS_CAPPED = {
    "Spatiotemporal dynamics of molecular pathology in amyotrophic lateral": "ALS spinal cord time course (302 sections)",
    "Molecular Atlas of the Adult Mouse Brain": "mouse brain atlas; brain is already the largest organ",
}
# Kept, but related to a benchmark cohort; reported in the manifest.
FLAGGED_STUDIES = {
    "Tertiary lymphoid structures generate and propagate anti-tumor antibody-producing plasma cells in renal cell cancer":
        "different cohort (renal cell cancer) from the Zurich TLS test sections, same kind of structure",
}


def select_samples(meta: pd.DataFrame, max_per_study: int = MAX_PER_STUDY) -> pd.DataFrame:
    """Every sample with `use` (bool) and `reason`; deterministic. Studies in
    `ALWAYS_CAPPED` keep `MAX_PER_STUDY` even when `max_per_study` is
    larger."""
    out = meta.copy()
    out["use"] = True
    out["reason"] = ""
    out["flag"] = ""

    def drop(mask, reason):
        mask = mask & out["use"]
        out.loc[mask, "use"] = False
        out.loc[mask, "reason"] = reason

    drop(~out["st_technology"].isin(TECHNOLOGIES), "technology not Visium/ST (cells or bins, not capture spots)")
    for title, reason in EXCLUDED_STUDIES.items():
        drop(out["dataset_title"].fillna("").str.contains(title, regex=False), "benchmark overlap: " + reason)
    for sample_id, reason in EXCLUDED_IDS.items():
        drop(out["id"] == sample_id, "benchmark overlap: " + reason)
    for title, note in FLAGGED_STUDIES.items():
        out.loc[out["dataset_title"].fillna("").str.contains(title, regex=False), "flag"] = note
    # Cap per study: keep the first samples by id within each title.
    kept = out[out["use"]].sort_values("id")
    titles = kept["dataset_title"].fillna("")
    rank = kept.groupby(titles).cumcount()
    cap = titles.map(lambda t: MAX_PER_STUDY if any(k in t for k in ALWAYS_CAPPED) else max_per_study)
    over = kept.index[rank >= cap]
    out.loc[over, "use"] = False
    out.loc[over, "reason"] = [f"study cap: at most {c} samples per study" for c in cap[rank >= cap]]
    return out


def _download(sample_id: str, tmp: Path) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    paths = {}
    for kind, name in (("meta", f"metadata/{sample_id}.json"), ("st", f"st/{sample_id}.h5ad"), ("wsi", f"wsis/{sample_id}.tif")):
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:  # resumes a partial file on retry
                paths[kind] = Path(hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=str(tmp)))
                break
            except Exception:
                if attempt == DOWNLOAD_ATTEMPTS:
                    raise
                time.sleep(10 * attempt)
    return paths


def _spot_diameter_px(adata, meta: dict) -> float:
    from nexus_agent.vision.spots import scalefactors

    factors = scalefactors(adata)
    if factors and factors.get("spot_diameter_fullres"):
        return float(factors["spot_diameter_fullres"])
    pixel = meta.get("pixel_size_um_embedded") or meta.get("pixel_size_um_estimated")
    return float(meta["spot_diameter"]) / float(pixel)


def _read_patches(wsi: Path, centres: np.ndarray, diameter: float) -> tuple[list[np.ndarray], tuple[int, int], np.ndarray]:
    """Square patch circumscribing each spot from the slide's full-resolution
    level, edge-padded at the border as `vision/spots.py::spot_patches`
    does, read region by region instead of loading the whole slide.

    A spot whose centre lies outside the slide (a few edge spots on some
    sections) has no image; it gets no patch and is False in the returned
    mask, so the caller drops it."""
    import tifffile
    import zarr

    half = max(1, int(round(diameter / 2)))
    # is_shaped=False: some HEST slides carry tifffile "shaped" metadata that
    # disagrees with their pages, which makes series[0] fail ("incompatible
    # keyframe", a zero-sized chunk) or come back with the wrong shape. The
    # full-resolution level is the largest page, read directly.
    with tifffile.TiffFile(wsi, is_shaped=False) as tif:
        page = max(tif.pages, key=lambda p: p.shape[0] * p.shape[1])
        level0 = zarr.open(page.aszarr(), mode="r")
        height, width = level0.shape[:2]
        inside = (centres[:, 0] >= 0) & (centres[:, 0] < width) & (centres[:, 1] >= 0) & (centres[:, 1] < height)
        if not inside.any():
            raise ValueError(f"no spot centre lies on the {width}x{height} slide")
        centres = centres[inside]
        patches = []
        # Read in horizontal bands so each band is one contiguous read.
        order = np.argsort(centres[:, 1])
        band_rows = max(4 * half, 2048)
        out: dict[int, np.ndarray] = {}
        i = 0
        while i < len(order):
            y0 = int(round(centres[order[i], 1])) - half
            j = i
            while j < len(order) and int(round(centres[order[j], 1])) + half <= y0 + band_rows:
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]
            r0 = max(0, y0)
            r1 = min(height, int(round(centres[idx, 1].max())) + half)
            band = np.asarray(level0[r0:r1, :, :3]) if level0.ndim == 3 else np.asarray(level0[r0:r1, :])
            if band.ndim == 2:
                band = np.repeat(band[..., None], 3, axis=-1)
            padded = np.pad(band, ((half + (r0 - y0 if y0 < 0 else 0), half), (half, half), (0, 0)), mode="edge")
            for k in idx:
                x, y = centres[k]
                r = int(round(y)) - r0 + half + (r0 - y0 if y0 < 0 else 0)
                c = int(round(x)) + half
                out[int(k)] = padded[r - half : r + half, c - half : c + half]
            i = j
        patches = [out[k] for k in range(len(centres))]
        return patches, (height, width), inside


def _hires_like(patches: list[np.ndarray], diameter: float, image_hw: tuple[int, int]) -> list[np.ndarray]:
    from PIL import Image

    side = max(MIN_HIRES_DIAMETER_PX, int(round(diameter * HIRES_MAX_SIDE / max(image_hw))))
    return [np.asarray(Image.fromarray(np.ascontiguousarray(p)).resize((side, side), Image.BILINEAR)) for p in patches]


def process(sample_id: str, paths: dict[str, Path], out_dir: Path, embedder) -> dict:
    import anndata as ad
    import scipy.sparse as sp

    started = time.time()
    meta = json.loads(paths["meta"].read_text())
    adata = ad.read_h5ad(paths["st"])
    if "in_tissue" in adata.obs:
        adata = adata[adata.obs["in_tissue"].astype(int) == 1].copy()
    centres = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    diameter = _spot_diameter_px(adata, meta)
    patches, image_hw, inside = _read_patches(paths["wsi"], centres, diameter)
    off_slide = int((~inside).sum())
    if off_slide:
        adata, centres = adata[inside].copy(), centres[inside]
    fullres = embedder.image_latents(patches).astype(np.float16)
    hireslike = embedder.image_latents(_hires_like(patches, diameter, image_hw)).astype(np.float16)

    keep = ad.AnnData(
        X=sp.csr_matrix(adata.X).astype(np.float32),
        obs=pd.DataFrame(index=adata.obs_names.astype(str)),
        var=pd.DataFrame(index=adata.var_names.astype(str)),
    )
    keep.obsm["spatial"] = centres
    if "spatial" in adata.uns:
        keep.uns["spatial"] = {lib: {"scalefactors": dict(v.get("scalefactors", {}))} for lib, v in adata.uns["spatial"].items()}
    target = out_dir / sample_id
    target.mkdir(parents=True, exist_ok=True)
    keep.write_h5ad(target / "expression.h5ad", compression="gzip")
    np.savez(
        target / "morphology.npz", fullres=fullres, hireslike=hireslike,
        obs_names=np.asarray(keep.obs_names, dtype=str), encoder=np.asarray(embedder.model_version),
    )
    return {
        "id": sample_id, "n_spots": int(keep.n_obs), "n_genes": int(keep.n_vars), "spot_diameter_px": round(diameter, 1),
        "image_hw": list(image_hw), "off_slide_spots": off_slide, "seconds": round(time.time() - started, 1),
        "kept_mb": round(sum(f.stat().st_size for f in target.iterdir()) / 1e6, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "hest_pretrain")
    parser.add_argument("--tmp-dir", type=Path, default=REPO_ROOT / "data" / "hest_tmp")
    parser.add_argument("--limit", type=int, default=None, help="process at most this many samples")
    parser.add_argument("--download-workers", type=int, default=8, help="samples downloaded in parallel")
    parser.add_argument("--batch-size", type=int, default=256, help="OmiCLIP inference batch size")
    parser.add_argument("--max-per-study", type=int, default=MAX_PER_STUDY,
                        help=f"samples per study (studies in ALWAYS_CAPPED stay at {MAX_PER_STUDY})")
    parser.add_argument("--list-only", action="store_true", help="write the manifest and stop")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(hf_hub_download(REPO_ID, METADATA_FILE, repo_type="dataset", local_dir=str(args.out_dir / "_meta")))
    selection = select_samples(pd.read_csv(meta_path), args.max_per_study)
    selection.to_csv(args.out_dir / "manifest.csv", index=False)
    chosen = selection[selection["use"]]
    print(f"{len(selection)} samples in {METADATA_FILE}; {len(chosen)} selected "
          f"({int(chosen['spots_under_tissue'].sum()):,} spots); reasons for the rest:")
    print(selection.loc[~selection["use"], "reason"].str.split(":").str[0].value_counts().to_string())
    if args.list_only:
        return

    from nexus_agent.vision import omiclip

    # Inference only, one large GPU: bigger batches, same embeddings.
    omiclip.BATCH_SIZE = args.batch_size
    embedder = omiclip.OmiclipEmbedder()
    todo = [s for s in chosen["id"] if not (args.out_dir / s / "morphology.npz").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    log = (args.out_dir / "prepared.jsonl").open("a")

    # Downloads run in parallel; the GPU embeds whichever sample is ready.
    # The queue bound keeps at most ~2x the worker count of samples on disk.
    ready: Queue = Queue(maxsize=args.download_workers)
    pending = iter(todo)
    lock = threading.Lock()

    def fetch() -> None:
        while True:
            with lock:
                sample_id = next(pending, None)
            if sample_id is None:
                ready.put(None)
                return
            tmp = args.tmp_dir / sample_id
            try:
                ready.put((sample_id, tmp, _download(sample_id, tmp), None))
            except Exception as exc:  # noqa: BLE001 -- logged per sample, run continues
                ready.put((sample_id, tmp, None, exc))

    for _ in range(args.download_workers):
        threading.Thread(target=fetch, daemon=True).start()
    done, finished_workers = 0, 0
    while finished_workers < args.download_workers:
        item = ready.get()
        if item is None:
            finished_workers += 1
            continue
        sample_id, tmp, paths, error = item
        try:
            if error is not None:
                raise error
            row = process(sample_id, paths, args.out_dir, embedder)
            done += 1
            print(f"[{done}/{len(todo)}] {sample_id}: {row['n_spots']} spots, {row['seconds']} s, kept {row['kept_mb']} MB",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"id": sample_id, "error": f"{type(exc).__name__}: {exc}"}
            print(f"[skip] {sample_id}: {row['error']}", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        log.write(json.dumps(row) + "\n")
        log.flush()


if __name__ == "__main__":
    main()
