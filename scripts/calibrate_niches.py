"""Calibrate Spatial's niche confidence against published labels, and choose
the niche spatial weight with Critic's gate in the objective.

Why: with the spatial weight at 0.2, niches agree better with published
labels, but Spatial's confidence -- the share of a cell's six spatial
neighbours in its niche -- fell, and Critic now escalates real MERFISH runs
(confidence 0.35-0.39 against a 0.4 veto line). That confidence was never
measured against accuracy. Here it is.

A niche call is *right* when the cell's published label is the majority
label of its niche (cluster purity, the usual per-cell reading of a
clustering). Three label-free measures predict it: neighbour agreement,
the cell's margin between its niche's centroid and the next nearest
(`analysis/spatial_domains.py::cell_margins`) and its niche's bootstrap
stability. A logistic model of them, fitted on the development split, is
the calibrated confidence.

Steps, each its own command so the held-out split is touched once, after
the choice is recorded:

    # 1. per-cell measures for every candidate weight (3,000 cells x 3 seeds)
    python scripts/calibrate_niches.py collect --split dev --output examples_out/niche_calib_dev.npz
    # 2. fit per weight, gate each dev dataset with leave-one-cohort-out
    #    models, apply the selection rule, write the choice
    python scripts/calibrate_niches.py fit examples_out/niche_calib_dev.npz --output examples_out/niche_calib_fit.json
    # 3. only then: held-out labelled datasets, and unlabelled ones (gate only)
    python scripts/calibrate_niches.py collect --split heldout --lambdas 0.2 <chosen> --output examples_out/niche_calib_heldout.npz
    python scripts/calibrate_niches.py collect --split unlabelled --lambdas 0.2 <chosen> --output examples_out/niche_calib_unlabelled.npz
    python scripts/calibrate_niches.py evaluate examples_out/niche_calib_fit.json \\
        examples_out/niche_calib_heldout.npz examples_out/niche_calib_unlabelled.npz --output examples_out/niche_calib_eval.json

Selection rule (recorded in `examples_out/tuning_choices.json` before step
1 was run): a weight is admissible when no shuffled-coordinate run is
called spatially structured and at least 90% of real runs pass the gate
(spatially structured and mean calibrated confidence >= Critic's veto
threshold, 0.4); among admissible weights, the highest mean ARI wins. If
none is admissible, the highest gate pass rate wins, ties by ARI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8)
VETO = 0.4  # agents/critic.py::VETO_CONFIDENCE_THRESHOLD
MIN_GATE_PASS = 0.9
FEATURES = ("agreement", "margin", "stability")


def _unlabelled_names(data_dir: Path) -> list[str]:
    from nexus_agent.benchmark.comparison import spec_for
    from nexus_agent.benchmark.splits import DEV, HELDOUT

    names = []
    for path in sorted(data_dir.glob("*.h5ad")):
        try:
            spec = spec_for(path.stem)
        except KeyError:
            continue
        if path.stem not in DEV + HELDOUT and not spec.get("label"):
            names.append(path.stem)
    return names


def run_one(name: str, seed: int, max_cells: int, lambdas: list[float], data_dir: str) -> list[dict]:
    from sklearn.metrics import adjusted_rand_score

    from nexus_agent.analysis.spatial_domains import (
        MIN_COHERENCE_GAIN, _bootstrap_stability, _pcs, augmented_features, cell_margins, cluster_domains,
        coherence, neighbour_agreement,
    )
    from nexus_agent.benchmark.comparison import MISSING_LABELS, _prepared, _shuffled_graph, spec_for

    spec = spec_for(name)
    adata = _prepared(name, Path(data_dir), max_cells, seed)
    adjacency = adata.obsp["spatial_connectivities"]
    shuffled = [_shuffled_graph(adata, seed=100 + seed), _shuffled_graph(adata, seed=200 + seed)]
    truth = adata.obs[spec["label"]].astype(str).to_numpy() if spec.get("label") else None
    scored = (
        np.array([t.strip().lower() not in MISSING_LABELS for t in truth]) if truth is not None else None
    )
    pcs = _pcs(adata)
    out = []
    for lam in lambdas:
        started = time.time()
        features = augmented_features(pcs, adjacency, spatial_weight=lam)
        labels = cluster_domains(features)
        k = int(len(np.unique(labels)))
        coh = coherence(labels, adjacency)
        # The run's control, as detect_domains does it: cluster on a
        # coordinate-shuffled graph.
        s_labels = cluster_domains(augmented_features(pcs, shuffled[0], spatial_weight=lam))
        s_coh = coherence(s_labels, shuffled[0])
        # A null run: the tissue *is* the shuffled one, its control a second shuffle.
        s2_coh = coherence(cluster_domains(augmented_features(pcs, shuffled[1], spatial_weight=lam)), shuffled[1])
        stability_ari, jaccard = (None, {}) if k < 2 else _bootstrap_stability(features, labels, k)
        row = {
            "dataset": name, "seed": seed, "lambda": lam, "k": k, "n_cells": int(adata.n_obs),
            "coherence": coh, "shuffled_coherence": s_coh,
            "structured": bool(k > 1 and coh - s_coh >= MIN_COHERENCE_GAIN),
            "null_structured": bool(s_coh - s2_coh >= MIN_COHERENCE_GAIN),
            "stability_ari": stability_ari,
            "agreement": neighbour_agreement(labels, adjacency).astype(np.float32),
            "margin": cell_margins(features, labels).astype(np.float32),
            "stability": np.array([jaccard.get(int(d), 1.0) for d in labels], dtype=np.float32),
            # Null runs' per-cell measures, to see what a confidence says on noise.
            "null_agreement_mean": float(neighbour_agreement(s_labels, shuffled[0]).mean()),
        }
        if truth is not None:
            t, lab = truth[scored], labels[scored]
            majority = {}
            for d in np.unique(lab):
                values, counts = np.unique(t[lab == d], return_counts=True)
                majority[d] = values[counts.argmax()]
            correct = np.full(adata.n_obs, -1, dtype=np.int8)
            correct[np.flatnonzero(scored)] = np.array([t_i == majority[d] for t_i, d in zip(t, lab)], dtype=np.int8)
            row["correct"] = correct
            row["ari"] = float(adjusted_rand_score(t, lab))
        row["seconds"] = round(time.time() - started, 1)
        out.append(row)
    return out


def collect(args) -> None:
    from nexus_agent.benchmark.splits import DEV, HELDOUT

    if args.split == "unlabelled":
        names = _unlabelled_names(args.data_dir)
    else:
        names = [n for n in (DEV if args.split == "dev" else HELDOUT) if (args.data_dir / f"{n}.h5ad").exists()]
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, n, s, args.max_cells, args.lambdas, str(args.data_dir)): (n, s)
            for n in names for s in args.seeds
        }
        for future, (n, s) in futures.items():
            try:
                rows.extend(future.result())
                print(f"{n} seed={s} done", flush=True)
            except Exception as exc:  # noqa: BLE001 -- report and go on
                print(f"{n} seed={s} FAILED: {exc!r}", flush=True)
    arrays = {}
    meta = []
    for i, r in enumerate(rows):
        for key in ("agreement", "margin", "stability", "correct"):
            if key in r:
                arrays[f"{i}_{key}"] = r.pop(key)
        meta.append(r)
    np.savez_compressed(args.output, meta=json.dumps({"split": args.split, "rows": meta}), **arrays)
    print(f"wrote {args.output} ({len(meta)} runs)")


def _load(path: Path) -> list[dict]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    rows = meta["rows"]
    for i, r in enumerate(rows):
        for key in ("agreement", "margin", "stability", "correct"):
            if f"{i}_{key}" in data:
                r[key] = data[f"{i}_{key}"]
        r["split"] = meta["split"]
    return rows


def _design(r: dict) -> np.ndarray:
    return np.column_stack([r["agreement"], r["margin"], r["stability"]]).astype(np.float64)


def _fit(rows: list[dict]):
    """Logistic regression on scored cells, each dataset weighted equally
    (its seeds share the dataset's weight)."""
    from sklearn.linear_model import LogisticRegression

    per_dataset: dict[str, int] = {}
    for r in rows:
        per_dataset[r["dataset"]] = per_dataset.get(r["dataset"], 0) + int((r["correct"] >= 0).sum())
    xs, ys, ws = [], [], []
    for r in rows:
        m = r["correct"] >= 0
        xs.append(_design(r)[m])
        ys.append(r["correct"][m])
        ws.append(np.full(int(m.sum()), 1.0 / per_dataset[r["dataset"]]))
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(np.vstack(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    return model


def _predict(model, r: dict) -> np.ndarray:
    return model.predict_proba(_design(r))[:, 1]


def _ece(conf: np.ndarray, ok: np.ndarray, bins: int = 10) -> float:
    from nexus_agent.benchmark.comparison import reliability

    return reliability(conf.tolist(), ok.astype(bool).tolist(), bins)["ece"]


def _summary(rows: list[dict], conf_by_run: list[np.ndarray]) -> dict:
    """Gate outcome and calibration per run, pooled over runs."""
    runs = []
    for r, conf in zip(rows, conf_by_run):
        raw = float(r["agreement"].mean())
        entry = {
            "dataset": r["dataset"], "seed": r["seed"], "lambda": r["lambda"], "k": r["k"], "ari": r.get("ari"),
            "structured": r["structured"], "null_structured": r["null_structured"],
            "raw_confidence": raw, "calibrated_confidence": float(conf.mean()),
            "gate_raw": bool(r["structured"] and raw >= VETO),
            "gate_calibrated": bool(r["structured"] and conf.mean() >= VETO),
        }
        if "correct" in r:
            m = r["correct"] >= 0
            entry["purity"] = float(r["correct"][m].mean())
            entry["ece_raw"] = _ece(r["agreement"][m], r["correct"][m])
            entry["ece_calibrated"] = _ece(conf[m], r["correct"][m])
        runs.append(entry)

    def mean(key, subset=runs):
        values = [e[key] for e in subset if e.get(key) is not None]
        return float(np.mean(values)) if values else None

    datasets = sorted({e["dataset"] for e in runs})
    per_dataset = {d: {k: mean(k, [e for e in runs if e["dataset"] == d]) for k in (
        "ari", "purity", "raw_confidence", "calibrated_confidence", "ece_raw", "ece_calibrated")} for d in datasets}
    return {
        "n_runs": len(runs),
        "mean_ari": mean("ari"),
        "gate_pass_raw": mean("gate_raw"),
        "gate_pass_calibrated": mean("gate_calibrated"),
        "structured": mean("structured"),
        "null_structured": mean("null_structured"),
        # Dataset-level ECE: is a run's mean confidence its purity?
        "run_level_error_raw": mean("raw_err", [{**e, "raw_err": abs(e["raw_confidence"] - e["purity"])}
                                                 for e in runs if "purity" in e]),
        "run_level_error_calibrated": mean("cal_err", [{**e, "cal_err": abs(e["calibrated_confidence"] - e["purity"])}
                                                        for e in runs if "purity" in e]),
        "ece_raw": mean("ece_raw"),
        "ece_calibrated": mean("ece_calibrated"),
        "per_dataset": per_dataset,
        "runs": runs,
    }


def fit(args) -> None:
    from nexus_agent.benchmark.splits import cohort_of

    rows = _load(args.dev)
    lambdas = sorted({r["lambda"] for r in rows})
    result: dict = {"selection_rule": __doc__.split("Selection rule")[1].strip(), "by_lambda": {}}
    for lam in lambdas:
        sub = [r for r in rows if r["lambda"] == lam]
        # Leave one cohort out: a dataset's gate uses a model that never saw
        # its cohort, so the dev gate isn't fitted to itself.
        loco = []
        for r in sub:
            train = [q for q in sub if cohort_of(q["dataset"]) != cohort_of(r["dataset"])]
            loco.append(_predict(_fit(train), r))
        model = _fit(sub)
        summary = _summary(sub, loco)
        stab = float(np.mean([r["stability"].mean() for r in sub]))
        summary["model"] = {
            "intercept": float(model.intercept_[0]),
            **{f: float(c) for f, c in zip(FEATURES, model.coef_[0])},
            "mean_stability": stab,
        }
        summary["admissible"] = bool(summary["null_structured"] == 0 and summary["gate_pass_calibrated"] >= MIN_GATE_PASS)
        result["by_lambda"][str(lam)] = summary
        print(f"lambda={lam}: ARI {summary['mean_ari']:.3f}  gate raw {summary['gate_pass_raw']:.2f} "
              f"calibrated {summary['gate_pass_calibrated']:.2f}  structured {summary['structured']:.2f}  "
              f"null structured {summary['null_structured']:.2f}  ECE {summary['ece_raw']:.3f} -> "
              f"{summary['ece_calibrated']:.3f}  admissible {summary['admissible']}", flush=True)
    by = result["by_lambda"]
    admissible = [lam for lam in by if by[lam]["admissible"]]
    if admissible:
        chosen = max(admissible, key=lambda lam: by[lam]["mean_ari"])
    else:
        chosen = max(by, key=lambda lam: (by[lam]["gate_pass_calibrated"], by[lam]["mean_ari"]))
    result["chosen_lambda"] = float(chosen)
    result["chosen_model"] = by[chosen]["model"]
    args.output.write_text(json.dumps(result, indent=2))
    print(f"chosen lambda {chosen}; wrote {args.output}")


def evaluate(args) -> None:
    from types import SimpleNamespace

    fitted = json.loads(args.fit.read_text())
    out: dict = {"chosen_lambda": fitted["chosen_lambda"], "splits": {}}
    for path in args.data:
        rows = _load(path)
        split = rows[0]["split"] if rows else path.stem
        out["splits"][split] = {}
        for lam in sorted({r["lambda"] for r in rows}):
            sub = [r for r in rows if r["lambda"] == lam]
            m = fitted["by_lambda"][str(lam)]["model"]
            model = SimpleNamespace(predict_proba=lambda x, m=m: np.column_stack([
                np.zeros(len(x)),
                1.0 / (1.0 + np.exp(-(m["intercept"] + x @ np.array([m[f] for f in FEATURES])))),
            ]))
            summary = _summary(sub, [_predict(model, r) for r in sub])
            out["splits"][split][str(lam)] = summary
            print(f"{split} lambda={lam}: ARI {summary['mean_ari']}  gate raw {summary['gate_pass_raw']:.2f} "
                  f"calibrated {summary['gate_pass_calibrated']:.2f}  null structured {summary['null_structured']:.2f}  "
                  f"ECE {summary['ece_raw']} -> {summary['ece_calibrated']}", flush=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--split", choices=("dev", "heldout", "unlabelled"), required=True)
    c.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    c.add_argument("--max-cells", type=int, default=3000)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    c.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("dev", type=Path)
    f.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("fit", type=Path)
    e.add_argument("data", type=Path, nargs="+")
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"collect": collect, "fit": fit, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
