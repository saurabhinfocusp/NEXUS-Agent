"""Sweep marker-annotation settings against published cell types on the
development split (`benchmark/splits.py`), never on the held-out one.

Settings swept (module constants of `analysis/annotation.py`, patched per
run; all label-free at run time):
  features      `all`: PCA on every gene (current); `hvg`: 2,000 highly
                variable genes, scaled, then PCA (`tune_niches.hvg_pcs`)
  max_clusters  cap on the over-clustering k (current 20)
  margin        MIN_MARGIN, best type over runner-up (current 0.1)
  min_score     MIN_GROUP_SCORE (current 0.2)

    python scripts/tune_annotation.py --output examples_out/tune_annotation_dev.json
    python scripts/tune_annotation.py --split heldout --configs all:20:0.1:0.2 hvg:40:0.1:0.2 \
        --output examples_out/tune_annotation_heldout.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

FEATURES = ("all", "hvg")
MAX_CLUSTERS = (20, 40)
MARGINS = (0.05, 0.1)
MIN_SCORES = (0.1, 0.2)


def run_one(name: str, seed: int, max_cells: int, configs: list[tuple], data_dir: str) -> list[dict]:
    from nexus_agent.analysis import annotation, spatial_domains
    from nexus_agent.benchmark.comparison import _prepared, _score, label_map_for, spec_for
    from tune_niches import hvg_pcs

    spec = spec_for(name)
    adata = _prepared(name, Path(data_dir), max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    label_map = label_map_for(name, truth, spec["tissue"])
    original_pcs = spatial_domains._pcs
    hvg = hvg_pcs(adata)
    out = []
    for features, max_k, margin, min_score in configs:
        started = time.time()
        spatial_domains._pcs = (lambda a, _h=hvg: _h) if features == "hvg" else original_pcs
        annotation.MAX_ANNOTATION_CLUSTERS = max_k
        annotation.MIN_MARGIN = margin
        annotation.MIN_GROUP_SCORE = min_score
        try:
            called, _conf, _clusters, _r = annotation.annotate_cells(adata, spec["tissue"])
        finally:
            spatial_domains._pcs = original_pcs
        score = _score(truth, called, label_map)
        out.append({
            "dataset": name, "seed": seed, "features": features, "max_clusters": max_k, "margin": margin,
            "min_score": min_score, **{k: v for k, v in score.items() if k != "per_class_recall"},
            "seconds": round(time.time() - started, 2),
        })
    return out


def _parse(config: str) -> tuple:
    features, max_k, margin, min_score = config.split(":")
    return features, int(max_k), float(margin), float(min_score)


def main() -> None:
    from nexus_agent.benchmark.comparison import scores_cell_types
    from nexus_agent.benchmark.splits import DEV, HELDOUT, RESOLUTION

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--configs", nargs="*", default=None, help="features:max_clusters:margin:min_score")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.split == "heldout" and not args.configs:
        parser.error("--split heldout needs --configs: only settings chosen on DEV are scored there")
    configs = [_parse(c) for c in args.configs] if args.configs else [
        (f, k, m, s) for f in FEATURES for k in MAX_CLUSTERS for m in MARGINS for s in MIN_SCORES
    ]
    names = [
        n for n in (DEV if args.split == "dev" else HELDOUT)
        if RESOLUTION[n] == "cell" and scores_cell_types(n) and (args.data_dir / f"{n}.h5ad").exists()
    ]
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, n, s, args.max_cells, configs, str(args.data_dir)): (n, s)
            for n in names for s in args.seeds
        }
        for future, (n, s) in futures.items():
            rows = future.result()
            results.extend(rows)
            print(f"{n} seed={s}: {len(rows)} configs", flush=True)
    args.output.write_text(json.dumps({"split": args.split, "datasets": names, "runs": results}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
