"""How much spatial structure can be lost before the niche test stops seeing it?

Permutes the coordinates of a growing share of each sample's cells and runs
the same `detect_domains` the Spatial agent calls. Share 0 is the sample as
measured. No infrastructure needed; about 3 minutes on 64 cores.

    python scripts/eval_partial_shuffle.py --output examples_out/partial_shuffle_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)
# The 14 datasets of the depth-only pilot, so the two can be read together.
DATASETS = (
    "allen_merfish_brain",
    "cosmx_human_lymph_node",
    "her2st_a1",
    "merfish",
    "slideseq_human_kidney",
    "slideseqv2",
    "tls_kidney_kc1",
    "tls_lung_lc1",
    "visium_hne_adata",
    "visium_human_breast_idc",
    "visium_human_colorectal",
    "visium_human_fetal_lung",
    "visium_mouse_kidney",
    "xenium_human_lymph_node",
)


def evaluate(job: tuple[str, int, int]) -> list[dict]:
    name, seed, max_cells = job
    from nexus_agent.analysis.spatial_domains import detect_domains
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
    from nexus_agent.benchmark.comparison import _load

    base = _load(name, Path("data/anndata"), max_cells, seed)
    base = base[np.asarray(base.X.sum(1)).ravel() >= 10].copy()
    rows = []
    for share in SHARES:
        rng = np.random.default_rng(seed)
        adata = base.copy()
        xy = np.asarray(adata.obsm["spatial"]).copy()
        moved = rng.choice(adata.n_obs, int(share * adata.n_obs), replace=False)
        xy[moved] = xy[rng.permutation(moved)]
        adata.obsm["spatial"] = xy
        normalize(adata)
        spatial_knn_graph(adata)
        d = detect_domains(adata)
        rows.append({"dataset": name, "seed": seed, "moved": share, "n": adata.n_obs, "niches": d.n_domains,
                     "structured": bool(d.spatially_structured), "coherence": d.coherence,
                     "shuffled": d.shuffled_coherence, "depth_matched": d.depth_matched_coherence})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("examples_out/partial_shuffle_sensitivity.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(name, seed, args.max_cells) for name in DATASETS for seed in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(evaluate, jobs) for row in result]
    args.output.write_text(json.dumps(rows, indent=1, default=float))
    for share in SHARES:
        hits = [r["structured"] for r in rows if r["moved"] == share]
        print(f"{share:.0%} of cells moved: {sum(hits)}/{len(hits)} runs spatially structured")


if __name__ == "__main__":
    main()
