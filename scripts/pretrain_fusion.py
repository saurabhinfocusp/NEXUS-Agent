"""Pretrain the fusion transformer on paired morphology + expression data
and write a fusion base (`nexus_agent/analyst/pretrain.py`).

Each sample is two files, row-aligned (cell/spot i in one is cell/spot i in
the other):

  <name>.morphology.npy   (n_cells, 1024) Vision embeddings
  <name>.h5ad             raw counts, with obsm["spatial"] coordinates

Usage:
    python scripts/pretrain_fusion.py SAMPLE_DIR --output fusion_base.pt
    python scripts/pretrain_fusion.py SAMPLE_DIR --upload fusion/base.pt
    python scripts/pretrain_fusion.py --hest data/hest_pretrain --device cuda \
        --output examples_out/fusion_hest.pt

`--hest` reads `scripts/prepare_hest.py`'s output instead: per sample
`expression.h5ad` (raw counts) and `morphology.npz` (OmiCLIP latents of
full-resolution and hires-scale spot patches, both used as views). Human
Ensembl ids are mapped to symbols with the HGNC table
(`--hgnc`, https://www.genenames.org); genes match across samples
case-insensitively, and the projector keeps genes measured in
`--min-gene-fraction` of samples. Whole studies are held out for
validation (`--validation-fraction`), and the base keeps the weights of the
epoch with the lowest held-out loss. Training runs on spatial crops of
`--max-nodes` spots, each section centred on its own mean (inputs and
targets; `--no-centre` turns it off), inputs standardized inside the model
(`--no-scale-inputs`), hidden values fed as a learned marker
(`--no-hidden-marker`), with a cosine learning-rate schedule.

The held-out loss is compared with two predictors that learn nothing: each
hidden value as the mean of its visible spatial neighbours, and as the
section's mean. A base that beats neither is using nothing beyond them; the
JSON log records `beats_baselines`, and the script says so.

`--morphology-model-version` must name the Vision encoder that produced the
`.morphology.npy` files (the `embedding_model_version` on Vision's cells);
it defaults to the deployment's configured encoder. Analyst refuses to
feed the base embeddings from any other encoder.

`--upload` puts the base in the configured object store and prints the
`FUSION_CHECKPOINT_URI` to set. Switching a deployment to a new base makes
Analyst ignore cell-type checkpoints trained on the old one until a new
checkpoint is fine-tuned and promoted.

This script does not produce the morphology embeddings -- export them from
a Vision run. Nothing here checks that the result is biologically useful;
validate a base (see `nexus_agent/benchmark/`) before deploying it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np

from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
from nexus_agent.analyst.pretrain import pretrain_fusion, save_fusion_base


def load_samples(sample_dir: Path) -> list[tuple[np.ndarray, ad.AnnData]]:
    samples = []
    for h5ad_path in sorted(sample_dir.glob("*.h5ad")):
        morphology_path = h5ad_path.with_suffix(".morphology.npy")
        if not morphology_path.exists():
            raise FileNotFoundError(f"{h5ad_path.name} has no matching {morphology_path.name}")
        adata = ad.read_h5ad(h5ad_path)
        if "spatial" not in adata.obsm:
            raise ValueError(f"{h5ad_path.name} has no obsm['spatial']")
        normalize(adata)
        spatial_knn_graph(adata)
        samples.append((np.load(morphology_path), adata))
    if not samples:
        raise FileNotFoundError(f"no .h5ad samples found in {sample_dir}")
    return samples


MIN_GENES = 5000  # targeted panels (~1,100 genes) would be mostly imputed


def hgnc_map(path: Path) -> dict[str, str]:
    import pandas as pd

    table = pd.read_csv(path, sep="\t", usecols=["symbol", "ensembl_gene_id"], dtype=str).dropna()
    return dict(zip(table["ensembl_gene_id"], table["symbol"], strict=True))


def _read_hest(sample_dir: Path, ensembl: dict[str, str]) -> ad.AnnData:
    """Raw counts with gene symbols; Ensembl ids (version suffix dropped)
    mapped through HGNC, unmapped ones dropped, duplicates summed away by
    keeping the first."""
    adata = ad.read_h5ad(sample_dir / "expression.h5ad")
    names = [str(g) for g in adata.var_names]
    if sum(n.upper().startswith("ENSG") for n in names) > len(names) / 2:
        mapped = [ensembl.get(n.split(".")[0]) for n in names]
        keep = [i for i, m in enumerate(mapped) if m]
        adata = adata[:, keep].copy()
        adata.var_names = [mapped[i] for i in keep]
    adata.var_names = adata.var_names.astype(str)
    return adata[:, ~adata.var_names.duplicated()].copy()


def _projector_rows(args) -> ad.AnnData:
    sample_dir, ensembl, n_cells, seed = args
    adata = _read_hest(sample_dir, ensembl)
    rng = np.random.default_rng(seed)
    if adata.n_obs > n_cells:
        adata = adata[np.sort(rng.choice(adata.n_obs, n_cells, replace=False))].copy()
    return normalize(adata)


def _prepare(args):
    from nexus_agent.analyst.pretrain import prepare_sample

    sample_dir, ensembl, projector = args
    adata = normalize(_read_hest(sample_dir, ensembl))
    spatial_knn_graph(adata)
    with np.load(sample_dir / "morphology.npz") as npz:
        order = {name: i for i, name in enumerate(npz["obs_names"])}
        rows = np.array([order[name] for name in adata.obs_names])
        views = (npz["fullres"][rows], npz["hireslike"][rows])
    return prepare_sample(views, adata, projector)


def _hest_samples(root: Path, ensembl: dict[str, str]) -> tuple[list[str], dict[str, str], str]:
    import h5py
    import pandas as pd

    manifest = pd.read_csv(root / "manifest.csv").set_index("id")
    ids, encoders = [], set()
    for sample_dir in sorted(p.parent for p in root.glob("*/morphology.npz")):
        with h5py.File(sample_dir / "expression.h5ad", "r") as h5:
            n_genes = len(h5["var"][h5["var"].attrs["_index"]])
        if n_genes < MIN_GENES:
            print(f"skip {sample_dir.name}: {n_genes} genes (targeted panel)")
            continue
        with np.load(sample_dir / "morphology.npz") as npz:
            encoders.add(str(npz["encoder"]))
        ids.append(sample_dir.name)
    if len(encoders) != 1:
        raise ValueError(f"samples were embedded by different encoders: {sorted(encoders)}")
    study = {i: str(manifest.loc[i, "dataset_title"]) for i in ids}
    return ids, study, encoders.pop()


def _split_by_study(ids: list[str], study: dict[str, str], fraction: float) -> tuple[list[str], list[str]]:
    """Hold out whole studies (sections of one study are near-duplicates),
    taken in a fixed hash order until `fraction` of samples is reached."""
    order = sorted(set(study.values()), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    held: set[str] = set()
    for name in order:
        if sum(study[i] in held for i in ids) >= fraction * len(ids):
            break
        held.add(name)
    return [i for i in ids if study[i] not in held], [i for i in ids if study[i] in held]


def main_hest(args) -> None:
    from nexus_agent.analyst.pretrain import ExpressionProjector, save_fusion_base, train_fusion

    started = time.time()
    ensembl = hgnc_map(args.hgnc)
    ids, study, encoder = _hest_samples(args.hest, ensembl)
    train_ids, val_ids = _split_by_study(ids, study, args.validation_fraction)
    print(f"{len(ids)} samples ({len(set(study.values()))} studies): {len(train_ids)} train, {len(val_ids)} validation")

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_projector_rows, [(args.hest / i, ensembl, args.projector_cells, args.seed) for i in train_ids]))
        projector = ExpressionProjector.fit(rows, min_sample_fraction=args.min_gene_fraction)
        del rows
        print(f"projector: {len(projector.gene_names)} genes ({time.time() - started:.0f} s)")
        prepared = list(pool.map(_prepare, [(args.hest / i, ensembl, projector) for i in ids], chunksize=4))
    by_id = dict(zip(ids, prepared, strict=True))
    train, validation = [by_id[i] for i in train_ids], [by_id[i] for i in val_ids]
    print(f"prepared {sum(s.n for s in prepared):,} spots ({time.time() - started:.0f} s)")

    log = []

    baseline = {}

    metrics_by_epoch: dict[int, dict] = {}

    def on_metrics(epoch: int, metrics: dict) -> None:
        metrics_by_epoch[epoch] = metrics

    def on_epoch(epoch: int, train_loss: float, held_out: float | None, baselines: dict | None) -> None:
        baseline.update(baselines)
        log.append({"epoch": epoch, "train": train_loss, "validation": held_out, "seconds": round(time.time() - started),
                    **{f"validation_{k}": v for k, v in metrics_by_epoch.get(epoch, {}).items()}})
        extra = metrics_by_epoch.get(epoch)
        if extra:
            print(f"          contrastive {extra['contrastive']:.4f}  retrieval top-1 {extra['retrieval_top1']:.3f} "
                  f"(chance {extra['chance']:.4f})", flush=True)
        print(
            f"epoch {epoch:3d}  train {train_loss:.4f}  validation {held_out:.4f}  "
            f"(neighbours {baselines['neighbours']:.4f}, mean {baselines['mean']:.4f})",
            flush=True,
        )

    base, _losses = train_fusion(
        train, projector=projector, validation=validation, epochs=args.epochs, lr=args.lr,
        mask_fraction=args.mask_fraction, seed=args.seed, morphology_model_version=encoder,
        morphology_dim=args.morphology_dim, max_nodes=args.max_nodes, device=args.device, on_epoch=on_epoch,
        centre_per_section=not args.no_centre, lr_schedule=args.lr_schedule, weight_decay=args.weight_decay,
        scale_inputs=not args.no_scale_inputs, hidden_marker=not args.no_hidden_marker,
        contrastive_weight=args.contrastive_weight, contrastive_temperature=args.contrastive_temperature,
        on_metrics=on_metrics,
    )
    data = save_fusion_base(base)
    # The epoch train_fusion kept: held-out reconstruction, plus the
    # weighted contrastive term when there is one.
    best = min(log, key=lambda r: r["validation"] + args.contrastive_weight * r.get("validation_contrastive", 0.0))
    bar = min(baseline.values())
    beats = best["validation"] < bar
    print(f"best validation {best['validation']:.4f} at epoch {best['epoch']}; base {base.base_id} ({encoder})")
    print(
        f"baselines: neighbours {baseline['neighbours']:.4f}, mean {baseline['mean']:.4f}: "
        + ("the base beats both" if beats else "the base does NOT beat both -- do not deploy")
    )
    if args.output:
        args.output.write_bytes(data)
        args.output.with_suffix(".json").write_text(json.dumps({
            "base_id": base.base_id, "encoder": encoder, "train_ids": train_ids, "validation_ids": val_ids,
            "n_genes": len(projector.gene_names), "baselines": baseline,
            "best_validation": best["validation"], "beats_baselines": bool(beats), "args": {k: str(v) for k, v in vars(args).items()}, "epochs": log,
        }, indent=1))
        print(f"wrote {args.output}")
    if args.upload:
        from nexus_agent.data.object_store import put_bytes

        print(f"FUSION_CHECKPOINT_URI={put_bytes(args.upload, data)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample_dir", type=Path, nargs="?")
    parser.add_argument("--hest", type=Path, help="train on scripts/prepare_hest.py output instead of SAMPLE_DIR")
    parser.add_argument("--hgnc", type=Path, default=Path("data/reference/hgnc/hgnc_complete_set.txt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-nodes", type=int, default=2048)
    parser.add_argument("--morphology-dim", type=int, default=1024, help="--hest: pad latents to Vision's width")
    parser.add_argument("--min-gene-fraction", type=float, default=0.8)
    parser.add_argument("--projector-cells", type=int, default=128, help="--hest: spots per sample for the projector")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-centre", action="store_true", help="--hest: do not centre each section on its mean")
    parser.add_argument("--no-scale-inputs", action="store_true", help="--hest: feed inputs unstandardized")
    parser.add_argument("--no-hidden-marker", action="store_true", help="--hest: feed hidden values as zeros")
    parser.add_argument("--contrastive-weight", type=float, default=0.0,
                        help="--hest: weight of the image/expression InfoNCE term (0: reconstruction only)")
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="write the base to this local file")
    parser.add_argument("--upload", metavar="KEY", help="put the base in the object store under this key")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mask-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--morphology-model-version",
        help="Vision encoder that produced the morphology files (default: the configured VISION_EMBEDDER)",
    )
    args = parser.parse_args()
    if not (args.output or args.upload):
        parser.error("give --output and/or --upload")
    if args.hest:
        main_hest(args)
        return
    if args.sample_dir is None:
        parser.error("give SAMPLE_DIR or --hest")

    from nexus_agent.vision.embedding import configured_embedder_version

    samples = load_samples(args.sample_dir)
    morphology_model_version = args.morphology_model_version or configured_embedder_version()
    base, losses = pretrain_fusion(
        samples,
        epochs=args.epochs,
        lr=args.lr,
        mask_fraction=args.mask_fraction,
        seed=args.seed,
        morphology_model_version=morphology_model_version,
    )
    data = save_fusion_base(base)
    print(f"trained on {len(samples)} sample(s), {sum(a.n_obs for _m, a in samples)} cells")
    print(f"masked reconstruction loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"fusion base id: {base.base_id} ({len(base.projector.gene_names)} genes, {morphology_model_version})")

    if args.output:
        args.output.write_bytes(data)
        print(f"wrote {args.output}")
    if args.upload:
        from nexus_agent.data.object_store import put_bytes

        print(f"FUSION_CHECKPOINT_URI={put_bytes(args.upload, data)}")


if __name__ == "__main__":
    main()
