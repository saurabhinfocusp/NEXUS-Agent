"""Figures 2-5 of the paper, drawn from the result files in examples_out/.

    python paper/figures/make_figures.py

Writes fig2_accuracy, fig3_calibration, fig4_scaling and fig5_image (.pdf, .svg, .png)
beside this script. Every panel reads the same file the matching
Supplementary Table reads (paper/make_supplementary.py), so the figures and
the tables cannot disagree. Figure 3 is the reliability plot written by
scripts/plot_calibration.py (examples_out/calibration.png), copied here.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RESULTS = ROOT / "examples_out"
DATA = ROOT / "data" / "anndata"

# Reference categorical palette (dataviz skill, references/palette.md), in
# fixed order; text and guides in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c8c8c8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.5, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
})


def load(name: str) -> dict:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else {}


def label(ax, letter: str, title: str, y: float = 1.06) -> None:
    ax.text(-0.02, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax.text(0.0, y, title, transform=ax.transAxes, fontsize=7, ha="left", va="bottom", color=INK)


def grid(ax, axis="x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_DIR / stem}.{{pdf,svg,png}}")


PRETTY = {
    "merfish": "MERFISH (Moffitt)", "allen_merfish_brain": "MERFISH (Allen)", "slideseqv2": "Slide-seqV2",
    "seqfish": "seqFISH", "visium_hne_adata": "Visium H&E brain", "visium_fluo_adata": "Visium fluo. brain",
}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " "))


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------


def panel_enrichment(ax) -> None:
    runs = [r for split in ("dev", "heldout", "unlabelled") for r in load(f"enrichment_null_{split}.json")]
    designs = [("matched", "like real markers\n(matched detection)"), ("annotated", "annotated\nmeasured genes"),
               ("measured", "all measured\ngenes")]
    tests = [("nexus", "NEXUS, detection-weighted", SERIES[0]), ("panel", "NEXUS before (unweighted)", SERIES[3]),
             ("measured", "all measured genes", SERIES[2]), ("genome", "whole genome", SERIES[1])]
    rng = np.random.default_rng(0)
    ticks, names = [], []
    for i, (design, name) in enumerate(designs):
        base = i * (len(tests) + 1.2)
        ticks.append(base + (len(tests) - 1) / 2)
        names.append(name)
        for k, (test, test_name, color) in enumerate(tests):
            xs = np.array([r["by_design"][design][test] for r in runs if design in r["by_design"]])
            y = base + k
            ax.scatter(xs, y + rng.uniform(-0.28, 0.28, len(xs)), s=6, color=color, alpha=0.55, linewidth=0,
                       label=test_name if i == 0 else None, zorder=2)
            ax.plot([xs.mean()] * 2, [y - 0.4, y + 0.4], color=INK, lw=1.2, zorder=3)
            ax.text(1.04, y, f"{xs.mean():.0%}", fontsize=5.5, va="center", color=INK_2)
    ax.text(1.04, -1.0, "mean", fontsize=5.5, va="center", color=INK_2)
    ax.axvline(0.05, color=INK_2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(0.06, -1.0, "nominal 5%", color=INK_2, fontsize=5.5, va="center")
    ax.set_yticks(ticks, names, fontsize=5.8)
    ax.set_ylabel("how the function-free lists were drawn")
    ax.set_ylim(designs.__len__() * (len(tests) + 1.2) - 0.8, -1.6)
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("lists reported as enriched (one point per dataset)")
    grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=5.5, handletextpad=0.2,
              columnspacing=0.8, title="background / test", title_fontsize=5.5)
    label(ax, "a", f"Enrichment on function-free lists ({len(runs)} datasets)")


def panel_cell_typing(ax) -> None:
    methods = [("nexus_cluster_markers", "NEXUS markers"), ("agent_style_top_markers", "agent-style"),
               ("per_cell_argmax", "per-cell argmax")]
    runs = load("bigdata_accuracy.json").get("cell_typing", [])
    datasets = ["allen_merfish_brain", "merfish", "slideseqv2"]
    height = 0.26
    for k, (key, name) in enumerate(methods):
        values = []
        for d in datasets:
            vals = [r["methods"][key]["correct_of_all"] for r in runs if r["dataset"] == d and key in r["methods"]]
            values.append(float(np.mean(vals)) if vals else np.nan)
        pos = np.arange(len(datasets)) + (k - 1) * height
        ax.barh(pos, values, height=height - 0.04, color=SERIES[k], label=name)
        for p, v in zip(pos, values):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=5.2, color=INK_2)
    ax.set_yticks(np.arange(len(datasets)), [pretty(d) for d in datasets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("share of all cells named correctly (full dataset)")
    grid(ax)
    ax.legend(loc="lower right", fontsize=5.5, handlelength=1.0, borderaxespad=0.1)
    label(ax, "b", "Cell-type annotation")


def panel_niches(ax) -> None:
    summary = load("bigdata_accuracy.json").get("niche_summary", {})
    methods = [("nexus", "NEXUS niches"), ("scanpy_louvain", "Louvain on expression"), ("expr_k4", "k-means, k = 4")]
    datasets = [d for d in ("allen_merfish_brain", "visium_hne_adata", "visium_fluo_adata", "merfish", "seqfish",
                            "slideseqv2") if d in summary]
    y = np.arange(len(datasets))
    for k, (key, name) in enumerate(methods):
        xs = [summary[d].get(key, {}).get("ari", [np.nan])[0] for d in datasets]
        ax.scatter(xs, y, s=16, color=SERIES[k], label=name, zorder=3 - k, edgecolor="white", linewidth=0.4)
    for i, d in enumerate(datasets):
        vals = [summary[d].get(key, {}).get("ari", [np.nan])[0] for key, _ in methods]
        ax.plot([np.nanmin(vals), np.nanmax(vals)], [i, i], color=MUTED, lw=0.6, zorder=1)
    ax.axvline(0.70, color=INK_2, lw=0.6, ls=(0, (3, 2)))
    ax.text(0.71, -0.55, "required for\nproduction (0.70)", color=INK_2, fontsize=5.2, va="top")
    ax.set_yticks(y, [pretty(d) for d in datasets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("agreement with published regions (ARI, full dataset)")
    grid(ax)
    ax.legend(loc="lower right", fontsize=5.5, handletextpad=0.2, borderaxespad=0.1)
    label(ax, "d", "Spatial niches")


def _kidney_map(ax, dataset: str, title: str, colors: dict[str, str]) -> None:
    import anndata as ad
    import pandas as pd

    cells = pd.read_csv(RESULTS / "reports" / dataset / "cells.csv", dtype={"cell_id": str})
    adata = ad.read_h5ad(DATA / f"{dataset}.h5ad", backed="r")
    coords = pd.DataFrame(np.asarray(adata.obsm["spatial"]), index=adata.obs_names.astype(str), columns=["x", "y"])
    adata.file.close()
    cells = cells.join(coords, on="cell_id")
    unnamed = cells["cell_type"].isna()
    ax.scatter(cells.loc[unnamed, "x"], cells.loc[unnamed, "y"], s=1.3, color="#e9e9e9", linewidths=0, rasterized=True)
    for cell_type, color in colors.items():
        sel = cells["cell_type"].fillna("") == cell_type
        if cell_type == "Other":
            sel = ~unnamed & ~cells["cell_type"].isin([c for c in colors if c != "Other"])
        ax.scatter(cells.loc[sel, "x"], cells.loc[sel, "y"], s=1.3, color=color, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.axis("off")
    named = 1 - unnamed.mean()
    ax.text(0.5, -0.04, f"{title}\n{named:.0%} of spots named", transform=ax.transAxes, ha="center", va="top",
            fontsize=5.8, color=INK)


def panel_kidney(axes, legend_ax) -> None:
    import pandas as pd

    counts: Counter = Counter()
    for dataset in ("visium_mouse_kidney", "visium_ffpe_mouse_kidney"):
        types = pd.read_csv(RESULTS / "reports" / dataset / "cells.csv")["cell_type"].dropna()
        counts.update(types)
    top = [t for t, _ in counts.most_common(7)]
    colors = {t: SERIES[i] for i, t in enumerate(top)}
    colors["Other"] = "#8a8a8a"
    _kidney_map(axes[0], "visium_mouse_kidney", "fresh frozen", colors)
    _kidney_map(axes[1], "visium_ffpe_mouse_kidney", "FFPE", colors)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=3.5, color=c, label=t) for t, c in colors.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", markersize=3.5, color="#e9e9e9", label="not named"))
    legend_ax.axis("off")
    legend_ax.legend(handles=handles, loc="upper center", ncol=3, fontsize=5.2, handletextpad=0.1,
                     labelspacing=0.35, columnspacing=0.8)
    label(axes[0], "c", "Cell-type calls, mouse kidney (no published labels)", y=1.14)


def panel_nulls(ax) -> None:
    first = load("comparison_null_before_fix.json").get("end_to_end", [])
    now = load("gate_validation.json").get("end_to_end", [])
    pilot = [json.loads(line) for line in (RESULTS / "review_pilots" / "depth_null_full_graph.jsonl").read_text().splitlines()]
    outcomes = [("niches reported", SERIES[0]), ("niches withheld, rest reported", SERIES[2]),
                ("nothing reported", SERIES[1])]

    def outcome(r):
        if r.get("verdict") != "pass":
            return outcomes[2][0]
        return outcomes[1][0] if "spatial" in (r.get("withheld") or []) else outcomes[0][0]

    def of(runs, kind):
        return [r for r in runs if r.get("null") == kind]

    rows = [("real, now", of(now, None)),
            ("shuffled, first Critic", of(first, "shuffle_coords")), ("shuffled, now", of(now, "shuffle_coords")),
            ("permuted, first Critic", of(first, "permute_genes")), ("permuted, now", of(now, "permute_genes")),
            ("depth only, before", pilot), ("depth only, now", of(now, "depth_only"))]
    left = np.zeros(len(rows))
    y = np.arange(len(rows))
    counts = [Counter(outcome(r) for r in runs) for _, runs in rows]
    for name, color in outcomes:
        n = np.array([c.get(name, 0) for c in counts])
        widths = n / np.array([max(1, len(runs)) for _, runs in rows])
        ax.barh(y, widths, left=left, color=color, height=0.68, label=name, edgecolor="white", linewidth=0.8)
        for yi, l, w, k in zip(y, left, widths, n):
            if w > 0.05:
                ax.text(l + w / 2, yi, f"{k}", ha="center", va="center", fontsize=5.5, color="white")
        left += widths
    ax.set_yticks(y, [f"{name} ({len(runs)})" for name, runs in rows], fontsize=5.3)
    for i in (0.5, 2.5, 4.5):
        ax.axhline(i, color=GRID, lw=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("share of whole runs (number of datasets in brackets)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.24), ncol=2, fontsize=5.3, handlelength=1.0,
              columnspacing=0.8)
    label(ax, "e", "What whole runs report, by kind of null")


def figure_2() -> None:
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], width_ratios=[1, 1], hspace=0.55, wspace=0.62,
                          left=0.17, right=0.97, top=0.96, bottom=0.07)
    panel_enrichment(fig.add_subplot(gs[0:2, 0].subgridspec(2, 1, height_ratios=[1, 0.06])[0]))
    panel_cell_typing(fig.add_subplot(gs[0, 1]))
    panel_niches(fig.add_subplot(gs[1, 1]))
    kidney = gs[2, 0].subgridspec(2, 2, wspace=0.05, hspace=0.45, height_ratios=[1, 0.32])
    panel_kidney([fig.add_subplot(kidney[0, 0]), fig.add_subplot(kidney[0, 1])], fig.add_subplot(kidney[1, :]))
    panel_nulls(fig.add_subplot(gs[2, 1]))
    save(fig, "fig2_accuracy")


# ---------------------------------------------------------------------------
# Figure 4
# ---------------------------------------------------------------------------


def _log_stats(path: Path) -> tuple[float | None, float | None]:
    """(minutes, peak GB) from a `/usr/bin/time -v` log."""
    if not path.exists():
        return None, None
    text = path.read_text(errors="replace")
    t = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    minutes = None
    if t:
        parts = [float(p) for p in t.group(1).split(":")]
        seconds = parts[-1] + 60 * parts[-2] + (3600 * parts[-3] if len(parts) == 3 else 0)
        minutes = seconds / 60
    return minutes, (int(m.group(1)) / 1e6 if m else None)


def figure_4() -> None:
    runs = []
    for path in sorted((RESULTS / "bigdata_full").glob("*.json")):
        r = (load(f"bigdata_full/{path.name}").get("end_to_end") or [{}])[0]
        # Time is the graph's own (`seconds`): the process's wall clock also
        # counts saving the report and deleting the run's database rows,
        # 33 of 67 minutes on the 372k-cell lymph node.
        _, gb = _log_stats(path.with_suffix(".log"))
        if r.get("seconds") is not None:
            runs.append((r["dataset"], r["n_cells"], r["n_genes"], r["seconds"] / 60, gb))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.7], "wspace": 0.55})

    def colour(n_genes):
        return SERIES[1] if n_genes > 10000 else SERIES[0]

    short = {"visium_hd_mouse_brain": "HD mouse brain", "visium_hd_human_lung": "HD human lung",
             "xenium_human_breast": "Xenium breast", "xenium_mouse_brain": "Xenium mouse brain",
             "xenium_prime_human_skin": "Prime skin", "xenium_human_lymph_node": "Xenium lymph node"}
    # Label positions in data coordinates (thousands of cells, minutes or GB),
    # placed in empty space and joined to their point by a leader line.
    spots = {
        "time": {"visium_hd_mouse_brain": (50, 21), "visium_hd_human_lung": (45, 7),
                 "xenium_human_breast": (240, 24), "xenium_mouse_brain": (250, 8),
                 "xenium_prime_human_skin": (150, 3), "xenium_human_lymph_node": (320, 29)},
        "memory": {"visium_hd_mouse_brain": (215, 33), "visium_hd_human_lung": (215, 29.5),
                   "xenium_human_breast": (220, 10), "xenium_mouse_brain": (220, 2.5),
                   "xenium_prime_human_skin": (20, 17), "xenium_human_lymph_node": (330, 17)},
    }
    for ax, which, ylabel, letter, title in ((axes[0], "time", "graph run time (min)", "a", "Run time, full datasets"),
                                             (axes[1], "memory", "peak memory (GB)", "b", "Peak memory, full datasets")):
        for d, n, g, minutes, gb in runs:
            value = minutes if which == "time" else gb
            ax.scatter(n / 1000, value, s=22, color=colour(g), edgecolor="white", linewidth=0.5, zorder=3)
            tx, ty = spots[which].get(d, (n / 1000 + 10, value + 2))
            ax.annotate(short.get(d, pretty(d)), (n / 1000, value), xytext=(tx, ty), textcoords="data",
                        fontsize=4.8, color=INK_2, ha="center", va="center",
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5, "shrinkA": 1, "shrinkB": 3})
        ax.set_xlabel("cells / bins (thousands)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 420)
        ax.set_ylim(0, None)
        grid(ax, "both")
        label(ax, letter, title)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=4, color=SERIES[0], label="panel (≤ 5,000 genes)"),
               plt.Line2D([], [], marker="o", ls="", markersize=4, color=SERIES[1],
                          label="whole transcriptome (18–19k genes)")]
    axes[1].legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.78), fontsize=5.0, handletextpad=0.1)

    before, _ = _log_stats(RESULTS / "bigdata_scaling" / "visium_hd_human_lung_30000.log")
    after, _ = _log_stats(RESULTS / "bigdata_scaling" / "visium_hd_human_lung_30000_fixed.log")
    ax = axes[2]
    ax.bar([0, 1], [before or 0, after or 0], color=[MUTED, SERIES[0]], width=0.6)
    for x, v in ((0, before), (1, after)):
        if v is not None:
            ax.text(x, v + 1, f"{v:.0f} min", ha="center", fontsize=5.5, color=INK_2)
    ax.set_xticks([0, 1], ["per-claim\nwrites", "batched\nevidence"])
    ax.set_ylabel("wall clock (min)")
    grid(ax, "y")
    label(ax, "c", "30k Visium HD bins")
    save(fig, "fig4_scaling")


def figure_3() -> None:
    source = RESULTS / "calibration.png"
    if source.exists():
        shutil.copyfile(source, OUT_DIR / "fig3_calibration.png")
        print(f"copied {source} -> {OUT_DIR / 'fig3_calibration.png'}")


# ---------------------------------------------------------------------------
# Figure 5
# ---------------------------------------------------------------------------

IMAGE_NICHES = ("comparison_image_niches.json", "comparison_storm_sets.json")
IMAGE_E2E = ("e2e_image_visium.json", "e2e_image_storm.json", "e2e_image_storm_seeds12.json")
EXPR_E2E = ("e2e_expr_visium.json", "e2e_expr_storm.json", "e2e_expr_storm_seeds12.json")
COHORTS = ["Visium", "TLS kidney", "TLS lung", "HER2+ breast (ST)"]


def cohort(name: str) -> str:
    if name.startswith("tls_kidney"):
        return "TLS kidney"
    if name.startswith("tls_lung"):
        return "TLS lung"
    return "HER2+ breast (ST)" if name.startswith("her2st") else "Visium"


def panel_image_niches(ax) -> None:
    per: dict[str, dict[str, list[float]]] = {}
    for name in IMAGE_NICHES:
        for r in load(name).get("image_niches", []):
            for method, v in r["methods"].items():
                per.setdefault(r["dataset"], {}).setdefault(method, []).append(v["ari"])
    features = [("expression", "expression"), ("morphology", "image"), ("expression+morphology", "both")]
    y = np.arange(len(COHORTS))
    offsets = (-0.22, 0.0, 0.22)
    for k, ((feature, name), dy) in enumerate(zip(features, offsets)):
        for method, filled in (("nexus", True), ("oracle_k", False)):
            xs = []
            for c in COHORTS:
                vals = [np.mean(m[f"{feature}|{method}"]) for d, m in per.items() if cohort(d) == c]
                xs.append(np.mean(vals) if vals else np.nan)
            ax.scatter(xs, y + dy, s=18, zorder=3, linewidth=0.8,
                       facecolor=SERIES[k] if filled else "white", edgecolor=SERIES[k],
                       label=f"{name}, {'NEXUS niches' if filled else 'k-means, true k'}")
    counts = {c: sum(cohort(d) == c for d in per) for c in COHORTS}
    ax.set_yticks(y, [f"{c} (n = {counts[c]})" for c in COHORTS])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("agreement with published regions (mean ARI)")
    grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=5.2, handletextpad=0.2, columnspacing=0.8, ncol=3)
    label(ax, "a", "Niches from expression, image or both")


def panel_image_confidence(ax) -> None:
    """One point per section: Analyst's confidence with and without the
    image, each run paired with the other modality's run on the same
    subsample, averaged over seeds where the section was subsampled."""

    def runs(names, image):
        out = {}
        for name in names:
            for r in load(name).get("end_to_end", []):
                if r.get("null") is None and bool(r.get("image")) == image and "analyst" in (r.get("confidence") or {}):
                    out[(r["dataset"], r.get("seed", 0))] = r["confidence"]["analyst"]
        return out

    image, expr = runs(IMAGE_E2E, True), runs(EXPR_E2E, False)
    pairs: dict[str, list] = {}
    for key, conf in image.items():
        if key in expr:
            pairs.setdefault(key[0], []).append((expr[key], conf))
    for k, c in enumerate(COHORTS):
        pts = [(sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)) for d, v in pairs.items() if cohort(d) == c]
        ax.scatter([x for x, _ in pts], [y for _, y in pts], s=16, color=SERIES[k], edgecolor="white", linewidth=0.4,
                   label=c, zorder=3)
    ax.plot([0.15, 0.75], [0.15, 0.75], color=MUTED, lw=0.6, zorder=1)
    ax.axvline(0.4, color=INK_2, lw=0.6, ls=(0, (3, 2)))
    ax.axhline(0.4, color=INK_2, lw=0.6, ls=(0, (3, 2)))
    ax.text(0.395, 0.72, "veto below 0.4", color=INK_2, fontsize=5.2, ha="right", va="top")
    ax.set_xlim(0.15, 0.75)
    ax.set_ylim(0.15, 0.75)
    ax.set_xlabel("Analyst confidence, expression only")
    ax.set_ylabel("Analyst confidence, image + expression")
    grid(ax, "both")
    ax.legend(loc="lower right", fontsize=5.2, handletextpad=0.2, borderaxespad=0.1)
    label(ax, "b", "Same sections, with and without the image")


def figure_5() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.45})
    panel_image_niches(a)
    panel_image_confidence(b)
    save(fig, "fig5_image")


def main() -> None:
    figure_2()
    figure_3()
    figure_4()
    figure_5()


if __name__ == "__main__":
    main()
