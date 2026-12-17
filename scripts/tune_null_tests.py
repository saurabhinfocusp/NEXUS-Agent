"""Choose the settings of the two null tests that gate claims, on the
development split, then score them once on the held-out one.

    python scripts/tune_null_tests.py --split dev     --output examples_out/null_tests_dev.json
    python scripts/tune_null_tests.py --split heldout --output examples_out/null_tests_heldout.json

Every labelled dataset is run as measured and under three nulls
(`benchmark/comparison.py::make_null`: shuffled coordinates, permuted genes,
depth only). Recorded per run: the expression test's eigenvalue ratio and p
for each candidate transform, and the niches' coherence beside both controls.
The rule that turns these into settings is in
`examples_out/tuning_choices.json` ("null_tests"), written before the run.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONDITIONS = (None, "shuffle_coords", "permute_genes", "depth_only")
TRANSFORMS = ("counts", "depth_normalized")


def one(job: tuple[str, int, int, float]) -> list[dict]:
    warnings.filterwarnings("ignore")
    import numpy as np

    from nexus_agent.agents.qc import QC_MIN_COUNTS_PER_CELL
    from nexus_agent.analysis.spatial_domains import detect_domains
    from nexus_agent.analysis.structure import expression_structure
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
    from nexus_agent.benchmark.comparison import _load, make_null

    name, max_cells, seed, dispersion = job
    base = _load(name, ROOT / "data" / "anndata", max_cells, seed)
    rows = []
    for kind in CONDITIONS:
        adata = base.copy() if kind is None else make_null(base, kind, seed, dispersion=dispersion)
        adata = adata[np.asarray(adata.X.sum(axis=1)).ravel() >= QC_MIN_COUNTS_PER_CELL].copy()
        row = {"dataset": name, "seed": seed, "null": kind, "n_cells": int(adata.n_obs)}
        for transform in TRANSFORMS:
            r = expression_structure(adata, seed=seed, transform=transform)
            row[transform] = {k: r.get(k) for k in ("eigenvalue_ratio", "p_value", "structured")}
        normalize(adata)
        spatial_knn_graph(adata)
        d = detect_domains(adata)
        row["niches"] = {
            "n": d.n_domains, "coherence": d.coherence, "shuffled": d.shuffled_coherence,
            "depth_matched": d.depth_matched_coherence, "structured": d.spatially_structured,
        }
        rows.append(row)
    return rows


def main() -> None:
    from nexus_agent.benchmark.splits import DEV, HELDOUT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "heldout", "unlabelled"), required=True)
    parser.add_argument("--max-cells", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--dispersion", type=float, default=0.0,
                        help="overdispersion of the depth_only null (0: Poisson)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = {"dev": DEV, "heldout": HELDOUT}.get(args.split) or sorted(
        p.stem for p in (ROOT / "data" / "anndata").glob("*.h5ad") if p.stem not in {*DEV, *HELDOUT}
    )
    jobs = [
        (n, args.max_cells, s, args.dispersion)
        for n in names for s in range(args.first_seed, args.first_seed + args.seeds)
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for done in pool.map(one, jobs):
            rows.extend(done)
            print(done[0]["dataset"], done[0]["seed"], "done", flush=True)
    args.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
