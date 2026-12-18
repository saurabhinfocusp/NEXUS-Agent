"""Can CellGemma predict a perturbation's response from a spatial panel?

    python scripts/run_perturbation_benchmark.py --output examples_out/perturbation_benchmark.json

Needs a GPU, `google/cellgemma-e4b` (~15.5 GB, downloaded on first use)
and the Papalexi et al. 2021 screen from scPerturb:

    curl -L -o data/external/perturbseq/PapalexiSatija2021_eccite_RNA.h5ad \\
      "https://zenodo.org/records/7041849/files/PapalexiSatija2021_eccite_RNA.h5ad?download=1"

Panels are taken from the fetched spatial datasets' genes
(`scripts/fetch_platform_datasets.py`); a missing one is skipped. See
`benchmark/perturbation_benchmark.py` for the design. One generation batch
(25 targets, up to 8,192 tokens each) takes roughly 10-20 min.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "Xenium lymph node (377)": "xenium_human_lymph_node",
    "Xenium Prime 5K": "xenium_prime_human_lymph_node",
    "CosMx 6K": "cosmx_human_lymph_node",
}


def main() -> None:
    import anndata as ad

    from nexus_agent.benchmark import perturbation_benchmark as pb

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen", type=Path,
                        default=REPO_ROOT / "data/external/perturbseq/PapalexiSatija2021_eccite_RNA.h5ad")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "examples_out" / "perturbation_benchmark.json")
    args = parser.parse_args()

    panels: dict[str, set[str] | None] = {"Whole transcriptome": None}
    for label, name in PANELS.items():
        path = args.data_dir / f"{name}.h5ad"
        if path.exists():
            panels[label] = {g.upper() for g in ad.read_h5ad(path, backed="r").var_names}
        else:
            print(f"skipping panel {label}: {path} not found")

    result = pb.run(args.screen, panels, seeds=tuple(args.seeds), targets=args.targets,
                    max_new_tokens=args.max_new_tokens, log=lambda m: print(m, flush=True))
    result["panels"] = {k: (len(v) if v is not None else None) for k, v in panels.items()}
    result["summary"] = pb.summarize(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, default=float))

    print(f"\n{'targets':24} {'panel':26} {'scope':12} {'method':16} {'r(all)':>7} {'r(DEGs)':>8} {'P@20':>6} {'P@50':>6}")
    for row in result["summary"]:
        def f(key):
            v = row.get(key)
            return f"{v:.2f}" if isinstance(v, float) and v == v else "-"
        print(f"{row['targets']:24} {row['panel']:26} {row['scope']:12} {row['method']:16} "
              f"{f('pearson_delta'):>7} {f('pearson_delta_degs'):>8} {f('precision_at_20'):>6} {f('precision_at_50'):>6}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
