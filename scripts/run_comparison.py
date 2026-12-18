"""Compare the agentic system's results with published labels and simpler
baselines (`nexus_agent/benchmark/comparison.py` describes each experiment).

Usage:
    python scripts/run_comparison.py                          # A-C, 3 seeds
    python scripts/run_comparison.py --seeds 0 1 2 3 4 --max-cells 3000
    python scripts/run_comparison.py --end-to-end              # also D (needs docker compose + network)
    python scripts/run_comparison.py --output examples_out/comparison.json
    python scripts/run_comparison.py --platforms --end-to-end   # the multi-platform set
                                                                # (scripts/fetch_platform_datasets.py)

A and B need no network or infra. C fetches one KEGG library from Enrichr
once. D runs the whole agent graph on each dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fmt(mean_sd: tuple[float, float], digits: int = 2) -> str:
    return f"{mean_sd[0]:.{digits}f}±{mean_sd[1]:.{digits}f}"


def main() -> None:
    from nexus_agent.benchmark import comparison as cmp
    from nexus_agent.benchmark.spatial_benchmark import DATASETS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = {**DATASETS, **cmp.PLATFORM_DATASETS}
    parser.add_argument("datasets", nargs="*", help=f"any of: {', '.join(known)} (default: the Squidpy five)")
    parser.add_argument("--platforms", action="store_true", help="use the multi-platform datasets instead")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--e2e-seeds", type=int, nargs="+", default=[0],
                        help="subsample seeds for D (the graph is deterministic, so a dataset with at most "
                             "--max-cells cells gives the same run for every seed)")
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--skip-enrichment", action="store_true", help="skip C (needs network once)")
    parser.add_argument("--end-to-end", action="store_true", help="also run D (needs Postgres, MinIO, network)")
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "examples_out" / "reports",
                        help="where D saves each run's report.md, map, tables and HTML (one folder per dataset)")
    parser.add_argument(
        "--null", default="",
        help="with --end-to-end, also run D on null data: comma list of shuffle_coords,permute_genes,depth_only",
    )
    parser.add_argument(
        "--keep-db-rows", action="store_true",
        help="with --end-to-end, keep each run's message/evidence/escalation rows in the shared database "
             "(default: deleted once the run's report is saved)",
    )
    parser.add_argument(
        "--catalog-mode", choices=["off", "prefer", "required"], default=None,
        help="with --end-to-end, read Enrichr/OmniPath/markers from the data catalog's pinned snapshots "
             "(scripts/snapshot_reference_data.py) instead of fetching live; default: DATA_CATALOG_MODE",
    )
    parser.add_argument("--experiments", default="ABCEF", help="letters to run (D also needs --end-to-end)")
    parser.add_argument("--c2s", action="store_true",
                        help="add C2S-Scale (Gemma-2 2B) to B; needs a GPU and downloads ~6 GB once")
    parser.add_argument("--image", action="store_true",
                        help="D with the tissue image too (Visium-family data whose spots are registered to it)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.catalog_mode is not None:
        from nexus_agent.data import catalog
        from nexus_agent.shared.config import settings

        settings.data_catalog_mode = args.catalog_mode
        catalog.clear_caches()

    names = args.datasets or list(cmp.PLATFORM_DATASETS if args.platforms else DATASETS)
    unknown = [n for n in names if n not in known]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {', '.join(known)}")
    names = [n for n in names if (args.data_dir / f"{n}.h5ad").exists()]
    results: dict = {
        "niches": [], "cell_typing": [], "enrichment": [], "end_to_end": [], "targeted": None, "image_qc": [], "image_niches": [],
    }

    for name in names:
        has_labels = bool(cmp.spec_for(name).get("label"))
        for seed in args.seeds if has_labels and ({"A", "B"} & set(args.experiments)) else []:
            if "A" in args.experiments:
                print(f"[A] niches {name} seed={seed}", flush=True)
                results["niches"].append(cmp.compare_niches(name, args.data_dir, max_cells=args.max_cells, seed=seed))
            if "B" in args.experiments and cmp.scores_cell_types(name):
                print(f"[B] cell typing {name} seed={seed}", flush=True)
                results["cell_typing"].append(
                    cmp.compare_cell_typing(name, args.data_dir, max_cells=args.max_cells, seed=seed, c2s=args.c2s)
                )
        if not args.skip_enrichment and "C" in args.experiments:
            print(f"[C] enrichment false positives {name}", flush=True)
            try:
                results["enrichment"].append(cmp.enrichment_false_positives(name, args.data_dir))
            except Exception as exc:  # network
                print(f"    skipped: {exc}")
        if "M" in args.experiments and cmp.spec_for(name).get("label"):
            for seed in args.seeds:
                print(f"[M] image niches {name} seed={seed}", flush=True)
                try:
                    results["image_niches"].append(
                        cmp.image_niches(name, args.data_dir, REPO_ROOT, max_cells=args.max_cells, seed=seed)
                    )
                except Exception as exc:  # no image registered to the spots
                    print(f"    skipped: {exc!r}")
                    break
        if "F" in args.experiments:
            print(f"[F] image QC {name}", flush=True)
            try:
                results["image_qc"].append(cmp.image_qc(name, args.data_dir, REPO_ROOT))
            except Exception as exc:
                print(f"    failed: {exc!r}")
        if args.end_to_end:
            for seed in args.e2e_seeds:
                print(f"[D] end-to-end {name} seed={seed}", flush=True)
                results["end_to_end"].append(
                    cmp.end_to_end(name, args.data_dir, max_cells=args.max_cells, seed=seed, report_dir=args.report_dir,
                                   keep_db_rows=args.keep_db_rows, image=args.image)
                )
                for kind in filter(None, args.null.split(",")):
                    print(f"[D] end-to-end {name} seed={seed} null={kind}", flush=True)
                    results["end_to_end"].append(
                        cmp.end_to_end(name, args.data_dir, max_cells=args.max_cells, seed=seed, report_dir=args.report_dir,
                                       null=kind, keep_db_rows=args.keep_db_rows, image=args.image)
                    )

    if "E" in args.experiments and {"targeted_visium_breast", "parent_visium_breast"} <= set(names):
        print("[E] targeted panel vs whole transcriptome", flush=True)
        results["targeted"] = cmp.targeted_vs_parent(args.data_dir, max_cells=args.max_cells)

    summary = cmp.summarize_niches(results["niches"])
    results["niche_summary"] = summary
    print("\nA. Niches vs published labels (mean±sd over seeds)")
    print(f"{'dataset':18} {'method':15} {'k':>9} {'ARI':>11} {'NMI':>11} {'ARI coarse':>11} {'coh gain':>11}")
    for dataset, methods in summary.items():
        for method, m in methods.items():
            print(
                f"{dataset:18} {method:15} {_fmt(m['k'], 1):>9} {_fmt(m['ari']):>11} {_fmt(m['nmi']):>11} "
                f"{_fmt(m['ari_coarse']):>11} {_fmt(m['coherence_gain']):>11}"
            )

    if results["cell_typing"]:
        print("\nB. Cell typing vs published cell types (mean over seeds)")
        print(f"{'dataset':12} {'method':22} {'coverage':>9} {'acc named':>10} {'correct/all':>12}")
        for dataset in sorted({r["dataset"] for r in results["cell_typing"]}):
            rows = [r for r in results["cell_typing"] if r["dataset"] == dataset]
            for method in rows[0]["methods"]:
                vals = [r["methods"][method] for r in rows]
                mean = lambda k: sum(v[k] or 0 for v in vals) / len(vals)  # noqa: E731
                print(f"{dataset:12} {method:22} {mean('coverage'):>9.2f} {mean('accuracy_named'):>10.2f} "
                      f"{mean('correct_of_all'):>12.2f}")

    if results["enrichment"]:
        print("\nC. Enrichment on random panel gene lists (should be ~0.05)")
        print(f"{'dataset':18} {'panel':>6} {'list':>5} {'FPR panel bg':>13} {'FPR genome bg':>14}")
        for r in results["enrichment"]:
            fpr = r["false_positive_rate"]
            print(f"{r['dataset']:18} {r['panel_genes']:>6} {r['list_size']:>5} {fpr['panel']:>13.2f} {fpr['genome']:>14.2f}")

    if results["end_to_end"]:
        print("\nD. End-to-end agent runs")
        for r in results["end_to_end"]:
            print(json.dumps(r, indent=None))

    if results["image_qc"]:
        print("\nF. Image QC on each dataset's own tissue image")
        for r in results["image_qc"]:
            if r.get("image"):
                print(f"{r['dataset']:32} {r['kind'][:34]:34} focus={r['image_focus_score']:.4f} "
                      f"coverage={r['image_tissue_coverage_fraction']:.2f} -> {r['verdict']}")
            else:
                print(f"{r['dataset']:32} no image")

    if results["targeted"]:
        print("\nE. Targeted panel vs whole transcriptome (same spots)")
        print(json.dumps(results["targeted"], indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
