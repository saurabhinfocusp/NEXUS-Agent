"""Run the real pipeline on an example dataset and save its report.

Needs local infra (`docker compose up -d`): inputs go through MinIO like a
webapp upload, and the real path logs provenance/messages to Postgres.

Sources:

  synthetic         A generated image of 4 nuclei + a matching 4-cell
                    expression file (image + expression, fused). No download.
  dsb2018           One fluorescence-nuclei image from the bundled DSB2018
                    benchmark set (image only: segmentation + embedding).
  squidpy NAME      A public spatial dataset Squidpy downloads on first use
                    (expression only): seqfish, merfish, slideseqv2,
                    visium_hne_adata, visium_fluo_adata.
  h5ad PATH         Any local .h5ad carrying obsm["spatial"] -- e.g. the
                    st/<ID>.h5ad of a HEST-1k sample fetched with
                    scripts/download_hest_sample.py (expression only).

Why real data runs expression-only: Analyst fuses image and expression
only when Vision's segmented cells and the expression rows are the same
cells, 1:1. A public dataset's histology image and its Visium spots never
are (thousands of nuclei against a few thousand 55 um spots), and this
pipeline does not register the two (Art. XII §1).

Examples:
    python scripts/run_example.py synthetic
    python scripts/run_example.py dsb2018
    python scripts/run_example.py squidpy seqfish --spatial --enrichment
    python scripts/run_example.py h5ad hest_data/st/TENX95.h5ad --max-cells 1500 --spatial
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DSB2018_IMAGES = REPO_ROOT / "data" / "benchmark" / "dsb2018" / "test" / "images"
SQUIDPY_DATASETS = ("seqfish", "merfish", "slideseqv2", "visium_hne_adata", "visium_fluo_adata")
# Known tissue of each bundled dataset (seqFISH is a whole mouse embryo:
# no single tissue, so left unspecified).
DATASET_TISSUE = {
    "merfish": "brain",
    "slideseqv2": "brain",
    "visium_hne_adata": "brain",
    "visium_fluo_adata": "brain",
}


def _synthetic_sample():
    """4 separated nuclei, and 4 cells' counts in two expression programs."""
    import pandas as pd
    from anndata import AnnData
    from skimage.draw import disk

    image = np.zeros((128, 128), dtype=np.uint8)
    for cy, cx in [(32, 32), (32, 96), (96, 32), (96, 96)]:
        rr, cc = disk((cy, cx), 10, shape=image.shape)
        image[rr, cc] = 200
    rng = np.random.default_rng(0)
    counts = rng.poisson(5, size=(4, 20)).astype(np.float32)
    counts[:2, :10] += 60
    counts[2:, 10:] += 60
    adata = AnnData(
        X=counts,
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(4)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(20)]),
    )
    return image, adata


def _dsb2018_image(index: int) -> np.ndarray:
    import skimage.io

    images = sorted(DSB2018_IMAGES.glob("*.tif"))
    if not images:
        raise SystemExit(f"no DSB2018 images under {DSB2018_IMAGES}")
    return skimage.io.imread(images[index % len(images)])


def _squidpy_adata(name: str):
    import squidpy as sq

    return getattr(sq.datasets, name)()


def _subsample(adata, max_cells: int | None):
    if max_cells is None or adata.n_obs <= max_cells:
        return adata
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
    subsampled = adata[keep].copy()
    # Read by the Spatial agent so the report discloses the subsampling.
    subsampled.uns["nexus_subsample"] = {"from": int(adata.n_obs), "to": int(max_cells), "seed": 0}
    return subsampled


def _as_raw_counts(adata):
    """Analyst normalizes (total-count + log1p) itself; hand it raw counts
    when the file keeps them in `.raw` or `layers["counts"]`."""
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    elif adata.raw is not None and adata.raw.n_vars == adata.n_vars:
        adata.X = adata.raw.X.copy()
    elif adata.raw is not None and set(adata.var_names) <= set(adata.raw.var_names):
        # e.g. Slide-seqV2: X is log-normalized over 4,000 selected genes,
        # raw keeps counts for all genes -- take the counts of the same 4,000.
        adata.X = adata.raw[:, adata.var_names].X.copy()
    return adata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["synthetic", "dsb2018", "squidpy", "h5ad"])
    parser.add_argument("target", nargs="?", help="squidpy dataset name, or the .h5ad path")
    parser.add_argument("--image-index", type=int, default=0, help="which DSB2018 test image (default 0)")
    parser.add_argument(
        "--max-cells",
        type=int,
        default=2000,
        help="randomly subsample expression data to this many cells/spots, for CPU run time (default 2000; 0 = all)",
    )
    parser.add_argument("--spatial", action="store_true", help="also run the Spatial Transcriptomics agent")
    parser.add_argument("--enrichment", action="store_true", help="also run the Biology (enrichment) agent; needs network")
    parser.add_argument("--report", type=Path, default=None, help="where to write the HTML report (default examples_out/)")
    parser.add_argument(
        "--tissue",
        default=None,
        help="tissue of origin (e.g. brain, liver, lymph node, tumor): picks candidate cell types and "
        "enables the cell-type plausibility check; default: the dataset's known tissue, else unspecified",
    )
    parser.add_argument("--species", choices=["human", "mouse"], default=None, help="override species detection")
    args = parser.parse_args()

    from nexus_agent.data.object_store import put_anndata, put_array
    from nexus_agent.graph.build import compile_with_memory
    from nexus_agent.shared.schemas import AnalyticalGoal

    image = adata = None
    if args.source == "synthetic":
        image, adata = _synthetic_sample()
    elif args.source == "dsb2018":
        image = _dsb2018_image(args.image_index)
    elif args.source == "squidpy":
        if args.target not in SQUIDPY_DATASETS:
            parser.error(f"squidpy needs a dataset name: one of {', '.join(SQUIDPY_DATASETS)}")
        adata = _squidpy_adata(args.target)
    else:
        if not args.target:
            parser.error("h5ad needs a path")
        import anndata as ad

        adata = ad.read_h5ad(args.target)

    if adata is not None and args.source != "synthetic":
        if "spatial" not in adata.obsm and (args.spatial or image is None):
            parser.error("this expression data has no obsm['spatial'] coordinates, so it can't be analysed spatially")
        adata = _as_raw_counts(_subsample(adata, args.max_cells or None))

    if (args.spatial or args.enrichment) and adata is None:
        parser.error("--spatial/--enrichment need expression data")

    run_id = uuid.uuid4()
    image_uri = put_array(f"examples/{run_id}/image.npy", image) if image is not None else None
    expression_uri = put_anndata(f"examples/{run_id}/expression.h5ad", adata) if adata is not None else None
    modalities = [m for m, uri in (("image", image_uri), ("expression", expression_uri)) if uri]

    if args.source == "synthetic":
        sample_id = "synthetic"
    elif args.source == "dsb2018":
        sample_id = f"dsb2018-{args.image_index}"
    elif args.source == "squidpy":
        sample_id = f"squidpy-{args.target}"
    else:
        sample_id = Path(args.target).stem
    print(f"run {run_id}: {sample_id}, modalities={modalities}", end="")
    if adata is not None:
        print(f", {adata.n_obs} cells/spots x {adata.n_vars} genes", end="")
    if image is not None:
        print(f", image {image.shape}", end="")
    print("\nrunning the pipeline (real CPU inference; minutes, not seconds)...")

    graph = compile_with_memory()
    result = graph.invoke(
        {
            "run_id": run_id,
            "task_id": uuid.uuid4(),
            "trace_id": uuid.uuid4(),
            "goal": AnalyticalGoal(
                sample_id=sample_id,
                modalities=modalities,
                run_spatial_analysis=args.spatial,
                run_enrichment_analysis=args.enrichment,
                tissue=args.tissue or DATASET_TISSUE.get(args.target if args.source == "squidpy" else ""),
                species=args.species,
            ),
            "history": [],
            "verdict": None,
            "force_verdict": None,
            "stub_confidence_override": None,
            "image_uri": image_uri,
            "expression_uri": expression_uri,
        },
        config={"configurable": {"thread_id": str(run_id)}, "recursion_limit": 50},
    )

    print()
    for message in result["history"]:
        n_items = len(message.payload.get("claims") or message.payload.get("cells") or [])
        items = f", {n_items} claim(s)/cell(s)" if n_items else ""
        print(f"  {message.from_agent.value:>8} -> {message.to_agent.value:<12} confidence {message.confidence:.2f}{items}")
    verdict = result.get("verdict")
    print(f"\nverdict: {verdict.value if verdict is not None else 'none (stopped before Critic, e.g. QC fail)'}")

    report_html = result.get("report_html")
    if report_html:
        report_path = args.report or REPO_ROOT / "examples_out" / f"{sample_id}-{run_id.hex[:8]}.html"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_html)
        print(f"report: {report_path}")
        print("  (heatmaps in it are s3:// links; open them through the webapp's /api/artifacts/heatmap)")
    elif verdict is not None and verdict.value == "pass":
        print("no report: an image-only run segments and embeds cells but makes no claims to report on")
    else:
        print("no report: the run went to human review -- see `GET /review/escalations` in the webapp")


if __name__ == "__main__":
    main()
