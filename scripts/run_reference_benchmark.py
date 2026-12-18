"""Benchmark reference-based cell typing: label transfer and deconvolution
(`nexus_agent/benchmark/reference_benchmark.py` describes each experiment).

Usage:
    python scripts/run_reference_benchmark.py                       # G, X, H, I; 3 seeds
    python scripts/run_reference_benchmark.py --scvi                # + scANVI and Stereoscope
    python scripts/run_reference_benchmark.py --experiments GX --max-cells 3000
    python scripts/run_reference_benchmark.py --output examples_out/reference_benchmark.json

Needs only the local datasets (`data/anndata/`); no infra or network.
`--scvi` trains scvi-tools models on CPU, a few minutes per run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRANSFER_DATASETS = ["merfish", "allen_merfish_brain", "seqfish", "slideseqv2"]
DECONVOLUTION_DATASETS = ["merfish", "allen_merfish_brain"]


def _mean_sd(values) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    return f"{np.mean(values):.3f}±{np.std(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def _summarize(runs: list[dict], metrics: list[str]) -> None:
    by_dataset: dict[str, list[dict]] = {}
    for run in runs:
        key = run["dataset"] + (" (platform shift)" if run.get("platform_shift") else "")
        by_dataset.setdefault(key, []).append(run)
    for dataset, rs in by_dataset.items():
        print(f"\n  {dataset}")
        methods = sorted({m for r in rs for m in r["methods"]})
        for m in methods:
            cells = []
            for metric in metrics:
                values = [r["methods"].get(m, {}).get(metric) for r in rs]
                if any(v is not None for v in values):
                    cells.append(f"{metric} {_mean_sd(values)}")
            secs = [r.get("seconds", {}).get(m) for r in rs]
            if any(s is not None for s in secs):
                cells.append(f"{_mean_sd(secs)} s")
            print(f"    {m:32s} " + "  ".join(cells))


def main() -> None:
    import torch

    from nexus_agent.benchmark import reference_benchmark as rb

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default="GXHI")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=5000, help="query cells per label-transfer run")
    parser.add_argument("--scvi", action="store_true", help="also run scANVI and Stereoscope (scvi-tools)")
    parser.add_argument("--threads", type=int, default=16, help="torch CPU threads for the scvi baselines")
    parser.add_argument("--scvi-accelerator", default="auto", choices=["auto", "cpu", "gpu"],
                        help="where the scvi baselines train (auto: a GPU if one is visible)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    rb.SCVI_ACCELERATOR = args.scvi_accelerator

    results: dict = {"transfer_within": [], "transfer_across": [], "deconvolution": [], "visium": None,
                     "settings": {"seeds": args.seeds, "max_cells": args.max_cells, "scvi": args.scvi,
                                 "scvi_accelerator": args.scvi_accelerator}}

    def save() -> None:
        # After every run, so a timeout keeps what finished.
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=1, default=float))
    available = lambda names: [n for n in names if (args.data_dir / f"{n}.h5ad").exists()]  # noqa: E731

    if "G" in args.experiments:
        for name in available(TRANSFER_DATASETS):
            for seed in args.seeds:
                print(f"[G] label transfer within {name}, seed {seed}", flush=True)
                results["transfer_within"].append(
                    rb.transfer_within(name, args.data_dir, max_cells=args.max_cells, seed=seed, scvi=args.scvi)
                )
                save()
    if "X" in args.experiments and len(available(["merfish", "allen_merfish_brain"])) == 2:
        for seed in args.seeds:
            print(f"[X] label transfer Allen -> Moffitt, seed {seed}", flush=True)
            results["transfer_across"].append(
                rb.transfer_across(args.data_dir, max_cells=args.max_cells, seed=seed, scvi=args.scvi)
            )
            save()
    if "H" in args.experiments:
        for name in available(DECONVOLUTION_DATASETS):
            for shift in (False, True):
                for seed in args.seeds if shift else args.seeds[:1]:
                    print(f"[H] deconvolution of {name} pseudo-spots, shift={shift}, seed {seed}", flush=True)
                    results["deconvolution"].append(
                        rb.deconvolution_pseudo_spots(name, args.data_dir, seed=seed, shift=shift, scvi=args.scvi)
                    )
                    save()
    if "I" in args.experiments and len(available(["visium_hne_adata", "allen_merfish_brain"])) == 2:
        print("[I] deconvolution of real Visium", flush=True)
        results["visium"] = rb.deconvolution_visium(args.data_dir, scvi=args.scvi)
        save()

    print("\n== G. label transfer within a dataset ==")
    _summarize(results["transfer_within"], ["correct_of_all", "coverage", "argmax_accuracy", "coarse_correct_of_all"])
    for r in results["transfer_within"][:: len(args.seeds)]:
        cal = r["methods"]["nexus_transfer"]["calibration"]
        print(f"    calibration {r['dataset']}: mean confidence {cal['mean_confidence']:.3f}, accuracy "
              f"{cal['accuracy']:.3f}, ECE {cal['ece']:.3f}, top-15% accuracy {cal['accuracy_top15pct']:.3f}")
    print("\n== X. label transfer across datasets (coarse classes) ==")
    _summarize(results["transfer_across"], ["coarse_correct_of_all", "coverage"])
    print("\n== H. deconvolution of pseudo-spots ==")
    _summarize(results["deconvolution"], ["rmse", "mean_jsd", "dominant_accuracy", "coarse_rmse"])
    if results["visium"]:
        print("\n== I. real Visium ==")
        for m, r in results["visium"]["methods"].items():
            print(f"    {m:32s} {r['passed']}/{r['n_checks']} expected peaks; share assigned to absent "
                  f"(cerebellar) classes {r['share_assigned_to_absent_classes']}")
            for cls, c in r["checks"].items():
                print(f"      {cls:20s} expected {c['expected']:30s} observed {c['observed']}")

    save()
    if args.output:
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
