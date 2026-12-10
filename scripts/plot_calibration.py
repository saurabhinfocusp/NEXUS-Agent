"""Reliability plot for the confidence on cell-type claims: does a claim made
with confidence 0.8 turn out right about 80% of the time?

For each dataset with published cell-type labels (MERFISH, Allen MERFISH,
Slide-seqV2), runs the expression-only annotation on a few random subsets
and compares each named cell's claimed confidence with whether its type
matches the published label. Two confidences are shown: the per-cell
neighbourhood agreement the Analyst now reports, and the cluster bootstrap
share it reported before (`analysis/annotation.py` explains both).

Usage:
    python scripts/plot_calibration.py                     # 3 seeds x 2,000 cells
    python scripts/plot_calibration.py --seeds 0 1 2 3 4 --output examples_out/calibration.png

Needs the datasets in data/anndata/ (see scripts/run_benchmark.py); no
network or infra. Writes the PNG and a JSON of the numbers beside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"merfish": "MERFISH (Moffitt)", "allen_merfish_brain": "MERFISH (Allen)", "slideseqv2": "Slide-seqV2"}

# Reference categorical palette, slots 1-2 (dataviz skill: validated
# defaults). Text and guides stay in neutral inks.
NOW = "#257de0"
BEFORE = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GUIDE = "#d6d6d6"


def collect(data_dir: Path, seeds: list[int], max_cells: int) -> dict:
    from nexus_agent.analysis import annotation as an
    from nexus_agent.benchmark import comparison as cmp

    out: dict = {}
    for name in DATASETS:
        if not (data_dir / f"{name}.h5ad").exists():
            print(f"skipping {name}: not in {data_dir}")
            continue
        now_conf, before_conf, correct = [], [], []
        for seed in seeds:
            print(f"{name} seed={seed}", flush=True)
            spec = cmp.spec_for(name)
            adata = cmp._prepared(name, data_dir, max_cells, seed)
            truth = adata.obs[spec["label"]].astype(str).to_numpy()
            label_map = cmp.TYPE_LABEL_MAPS.get(name) or {t: m for t in set(truth) if (m := cmp.allen_types(t))}
            types, confidences, clusters, _r = an.annotate_cells(adata, spec["tissue"])
            # The previous confidence: the cell's cluster's bootstrap share.
            cluster_of = _cluster_bootstrap(adata, clusters, types)
            for i, (t, call) in enumerate(zip(truth, types)):
                if call is None or t not in label_map:
                    continue
                now_conf.append(float(confidences[i]))
                before_conf.append(float(cluster_of[i]))
                correct.append(bool(call in label_map[t]))
        out[name] = {
            "now": cmp.reliability(now_conf, correct),
            "before": cmp.reliability(before_conf, correct),
        }
    return out


def _cluster_bootstrap(adata, clusters: list[dict], types: list) -> np.ndarray:
    """Bootstrap share of the cluster each cell belongs to, recovered by
    re-running the same deterministic clustering `annotate_cells` used."""
    from nexus_agent.analysis import annotation as an
    from nexus_agent.analysis.spatial_domains import _kmeans, _pcs

    labels = _kmeans(_pcs(adata), an.annotation_cluster_count(adata.n_obs))
    by_name = {c["cluster"]: c.get("confidence") for c in clusters}
    return np.array([by_name.get(f"cluster_{c}") or an.UNASSESSED_CONFIDENCE for c in labels])


def plot(results: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GUIDE})
    names = list(results)
    fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 8.2), squeeze=False)
    for col, name in enumerate(names):
        r = results[name]
        ax = axes[0][col]
        ax.plot([0, 1], [0, 1], color=GUIDE, lw=1.5, ls="--", zorder=1)
        for key, color in (("before", BEFORE), ("now", NOW)):
            bins = [b for b in r[key]["bins"] if b["n"] >= 20]  # tiny bins are noise
            x = [b["mean_confidence"] for b in bins]
            y = [b["accuracy"] for b in bins]
            ax.plot(x, y, color=color, lw=2, zorder=3, solid_capstyle="round")
            ax.scatter(x, y, s=[max(30, min(260, b["n"] / 8)) for b in bins], color=color,
                       edgecolor="white", linewidth=2, zorder=4)
        ax.text(0.98, 0.04, f"calibration error (ECE)\nbefore {r['before']['ece']:.2f}   now {r['now']['ece']:.2f}",
                ha="right", va="bottom", fontsize=9, color=TEXT, linespacing=1.5)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_title(DATASETS[name], loc="left", fontsize=12, color=TEXT, pad=10)
        ax.set_xlabel("claimed confidence (bin mean)")
        if col == 0:
            ax.set_ylabel("share of claims actually correct")
        ax.grid(color=GUIDE, lw=0.6, alpha=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax = axes[1][col]
        for key, color in (("before", BEFORE), ("now", NOW)):
            sel = sorted(r[key]["selective"], key=lambda s: s["kept"])
            ax.step([s["kept"] for s in sel], [s["accuracy"] for s in sel], where="post", color=color, lw=2)
        ax.axhline(r["now"]["accuracy"], color=GUIDE, lw=1, ls=":")
        ax.text(0.02, r["now"]["accuracy"] - 0.055, f"all named cells: {r['now']['accuracy']:.0%} correct",
                color=TEXT_2, fontsize=8)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("share of claims kept (highest confidence first)")
        if col == 0:
            ax.set_ylabel("accuracy of the claims kept")
        ax.grid(color=GUIDE, lw=0.6, alpha=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Is a cell-type claim's confidence the chance it is right?", x=0.01, ha="left",
                 fontsize=14, color=TEXT)
    fig.text(0.01, 0.945, "Top: reliability (dot size = claims in the bin; bins under 20 claims hidden). "
             "Bottom: keeping only the most confident claims -- a useful confidence makes the line rise to the left.",
             fontsize=9, color=TEXT_2)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=NOW, lw=2, marker="o", markersize=8, markeredgecolor="white", label="now: neighbour agreement"),
        Line2D([], [], color=BEFORE, lw=2, marker="o", markersize=8, markeredgecolor="white", label="before: cluster bootstrap"),
        Line2D([], [], color=GUIDE, lw=1.5, ls="--", label="perfectly calibrated"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "anndata")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "examples_out" / "calibration.png")
    args = parser.parse_args()

    results = collect(args.data_dir, args.seeds, args.max_cells)
    plot(results, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(results, indent=2))
    for name, r in results.items():
        print(f"{name:20} now ECE {r['now']['ece']:.3f} (mean conf {r['now']['mean_confidence']:.2f}, "
              f"acc {r['now']['accuracy']:.2f})   before ECE {r['before']['ece']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
