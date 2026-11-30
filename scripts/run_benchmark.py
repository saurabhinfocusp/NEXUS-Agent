"""Score the spatial analysis against the published labels of the bundled
Squidpy datasets (`nexus_agent/benchmark/spatial_benchmark.py`), with the
previous niche method alongside for comparison.

Usage:
    python scripts/run_benchmark.py                       # all five datasets
    python scripts/run_benchmark.py merfish visium_hne_adata --max-cells 3000
    python scripts/run_benchmark.py --output examples_out/benchmark.json

Datasets are read from data/anndata/ (download them first, e.g. with
`python scripts/run_example.py squidpy <name>` or `squidpy.datasets.<name>()`).
No network, Postgres or object store needed. A few minutes on CPU at the
default 2,000 cells per dataset.

Columns: old/new ARI = niche labels vs the published label; coh/shuf =
neighbour coherence of the niches vs the same method on shuffled
coordinates (spatial structure is the gap between the two); stab = bootstrap
ARI of the new domains; clust ARI = annotation clusters vs the label;
named = share of cells given a cell type; acc = accuracy of those names
against MERFISH's published classes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from nexus_agent.benchmark.spatial_benchmark import DATASETS, benchmark_dataset, format_table

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"any of: {', '.join(DATASETS)} (default: all)")
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--output", type=Path, default=None, help="also write the full results as JSON")
    args = parser.parse_args()

    names = args.datasets or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {', '.join(DATASETS)}")
    results = []
    for name in names:
        path = args.data_dir / f"{name}.h5ad"
        if not path.exists():
            print(f"skipping {name}: {path} not found")
            continue
        print(f"benchmarking {name} ...", flush=True)
        results.append(benchmark_dataset(name, args.data_dir, max_cells=args.max_cells, seed=args.seed))

    print()
    print(format_table(results))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
