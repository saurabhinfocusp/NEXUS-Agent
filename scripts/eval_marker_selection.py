"""How much do marker p-values gain from testing groups on the cells that made them?

Niches are clusters of the same cells and genes that are then tested for
markers, so a Wilcoxon p-value per marker is computed after the data chose
the groups ("double dipping"): even a single population yields "markers".
Count splitting (Neufeld et al., Biostatistics 2024) gives a valid test for
Poisson counts: each count is split binomially into two independent halves,
niches are found on one half and markers tested on the other.

For each dataset, as measured and as the depth-only null (Poisson draws from
one pooled profile, so count splitting is exact there), this runs the
pipeline's own niche and marker functions twice -- as the pipeline does, and
with count splitting -- and records how many markers and stable markers each
finds. Datasets stored as non-integer values are skipped (no counts to
split). No infrastructure needed.

    python scripts/eval_marker_selection.py --output examples_out/marker_selection.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# The 14 datasets of the depth-only pilot (scripts/eval_partial_shuffle.py).
DATASETS = (
    "allen_merfish_brain", "cosmx_human_lymph_node", "her2st_a1", "merfish", "slideseq_human_kidney", "slideseqv2",
    "tls_kidney_kc1", "tls_lung_lc1", "visium_hne_adata", "visium_human_breast_idc", "visium_human_colorectal",
    "visium_human_fetal_lung", "visium_mouse_kidney", "xenium_human_lymph_node",
)
CONDITIONS = (None, "depth_only")


def _counts(adata):
    import scipy.sparse as sp

    x = sp.csr_matrix(adata.X, dtype=np.float64)
    if x.nnz and not np.allclose(x.data, np.round(x.data)):
        return None
    x.data = np.round(x.data)
    return x


def _markers(adata, labels) -> dict:
    """Markers as the pipeline keeps them (at most `MAX_MARKERS_PER_GROUP`
    per group, then stable ones), and every significant gene uncapped -- the
    cap saturates on rich data and would hide the difference."""
    from nexus_agent.analysis.markers import marker_stability, rank_markers, stable_markers

    adata.obs["group"] = [f"niche_{label}" for label in labels]
    markers = rank_markers(adata, "group")
    stable = stable_markers(markers, marker_stability(adata, "group", markers))
    significant = rank_markers(adata, "group", max_markers=adata.n_vars)
    return {"markers": sum(map(len, markers.values())), "stable_markers": sum(map(len, stable.values())),
            "significant_genes": sum(map(len, significant.values()))}


def _niches(adata):
    from nexus_agent.analysis.spatial_domains import detect_domains
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

    normalize(adata)
    spatial_knn_graph(adata)
    return detect_domains(adata).labels


def evaluate(job: tuple[str, str | None, int, int]) -> dict:
    name, null, seed, max_cells = job
    from nexus_agent.analyst.ingestion import normalize
    from nexus_agent.benchmark.comparison import _load, make_null

    adata = _load(name, Path("data/anndata"), max_cells, seed)
    adata = adata[np.asarray(adata.X.sum(1)).ravel() >= 10].copy()
    if null:
        adata = make_null(adata, null, seed)
    row = {"dataset": name, "null": null, "seed": seed, "n_cells": int(adata.n_obs)}
    counts = _counts(adata)
    if counts is None:
        return {**row, "skipped": "values are not integer counts"}

    naive = adata.copy()
    naive.X = counts.copy()
    labels = _niches(naive)
    row["niches"] = int(len(set(labels)))
    row.update(_markers(naive, labels))

    rng = np.random.default_rng(seed)
    train_counts = counts.copy()
    train_counts.data = rng.binomial(counts.data.astype(np.int64), 0.5).astype(np.float64)
    test_counts = counts - train_counts
    train, test = adata.copy(), adata.copy()
    train.X, test.X = train_counts, test_counts
    split_labels = _niches(train)
    normalize(test)
    row["split_niches"] = int(len(set(split_labels)))
    row.update({f"split_{k}": v for k, v in _markers(test, split_labels).items()})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("examples_out/marker_selection.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(name, null, seed, args.max_cells) for name in DATASETS for null in CONDITIONS for seed in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    args.output.write_text(json.dumps(rows, indent=1))
    for null in CONDITIONS:
        done = [r for r in rows if r["null"] == null and "skipped" not in r]
        for key in ("significant_genes", "stable_markers"):
            print(f"{null or 'real'}: {len(done)} runs; {key} as run {sum(r[key] for r in done)}, "
                  f"with count splitting {sum(r['split_' + key] for r in done)}")


if __name__ == "__main__":
    main()
