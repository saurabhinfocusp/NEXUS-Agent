"""Sweep niche-calling settings against published labels on the
development split (`benchmark/splits.py`), never on the held-out one.

Settings swept, all label-free at run time:
  features    `all`: PCA on every gene, log-normalized, unscaled (current);
              `hvg`: Scanpy's 2,000 highly variable genes, scaled, then PCA
  lambda      weight of the spatial-neighbour mean in the BANKSY-style
              features (0 = expression only; current 0.8)
  resolution  community-detection resolution (current 0.5)
  algorithm   `louvain` (networkx; current) or `leiden` (leidenalg)

    python scripts/tune_niches.py --output examples_out/tune_niches_dev.json
    python scripts/tune_niches.py --split heldout --configs hvg:0.2:1.0:leiden all:0.8:0.5:louvain \
        --output examples_out/tune_niches_heldout.json

The held-out run takes `--configs` so only the settings chosen on DEV (and
the current ones, for comparison) are ever scored there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

FEATURES = ("all", "hvg")
LAMBDAS = (0.0, 0.2, 0.5, 0.8)
RESOLUTIONS = (0.3, 0.5, 1.0, 1.5, 2.0)
ALGORITHMS = ("louvain", "leiden")


def hvg_pcs(adata, n_top: int = 2000, n_comps: int = 30):
    import numpy as np
    import scanpy as sc
    from sklearn.decomposition import PCA

    work = adata.copy()
    n_top = min(n_top, work.n_vars)
    if n_top < work.n_vars:
        sc.pp.highly_variable_genes(work, n_top_genes=n_top, flavor="seurat")
        work = work[:, work.var["highly_variable"].to_numpy()].copy()
    sc.pp.scale(work, max_value=10)
    x = np.asarray(work.X.toarray() if hasattr(work.X, "toarray") else work.X, dtype=np.float64)
    x = np.nan_to_num(x)
    n_comps = max(1, min(n_comps, work.n_obs - 1, work.n_vars - 1))
    pcs = PCA(n_components=n_comps, random_state=0).fit_transform(x)
    return pcs / (pcs[:, 0].std() or 1.0)


def run_one(name: str, seed: int, max_cells: int, configs: list[tuple[str, float, float, str]], data_dir: str) -> list[dict]:
    import numpy as np
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from nexus_agent.analysis.spatial_domains import _fold_small, _pcs, augmented_features, leiden, louvain
    from nexus_agent.benchmark.comparison import MISSING_LABELS, _prepared, spec_for

    spec = spec_for(name)
    adata = _prepared(name, Path(data_dir), max_cells, seed)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    scored = np.array([t.strip().lower() not in MISSING_LABELS for t in truth])
    truth = truth[scored]
    adjacency = adata.obsp["spatial_connectivities"]
    pcs = {"all": _pcs(adata)}
    if any(f == "hvg" for f, *_ in configs):
        pcs["hvg"] = hvg_pcs(adata)
    out = []
    for features, lam, res, algorithm in configs:
        started = time.time()
        x = augmented_features(pcs[features], adjacency, spatial_weight=lam) if lam > 0 else pcs[features]
        labels = _fold_small(x, (leiden if algorithm == "leiden" else louvain)(x, resolution=res))
        out.append({
            "dataset": name, "seed": seed, "features": features, "lambda": lam, "resolution": res, "algorithm": algorithm,
            "k": int(len(set(labels.tolist()))), "n_labels": int(len(set(truth))),
            "ari": float(adjusted_rand_score(truth, labels[scored])),
            "nmi": float(normalized_mutual_info_score(truth, labels[scored])),
            "seconds": round(time.time() - started, 2),
        })
    return out


def _parse(config: str) -> tuple[str, float, float, str]:
    features, lam, res, *algorithm = config.split(":")
    return features, float(lam), float(res), (algorithm[0] if algorithm else "louvain")


def main() -> None:
    from nexus_agent.benchmark.splits import DEV, HELDOUT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--configs", nargs="*", default=None, help="features:lambda:resolution[:algorithm] (default: full grid)")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=ALGORITHMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.split == "heldout" and not args.configs:
        parser.error("--split heldout needs --configs: only settings chosen on DEV are scored there")
    configs = [_parse(c) for c in args.configs] if args.configs else [
        (f, lam, res, a) for a in args.algorithms for f in FEATURES for lam in LAMBDAS for res in RESOLUTIONS
    ]
    names = [n for n in (DEV if args.split == "dev" else HELDOUT) if (args.data_dir / f"{n}.h5ad").exists()]
    os.environ.setdefault("OMP_NUM_THREADS", "4")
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
