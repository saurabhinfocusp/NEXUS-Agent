"""Build paper/supplementary_information.md from the benchmark result files.

    python paper/make_supplementary.py

Every number in the supplementary tables is read from a file under
examples_out/ (named in each table's caption), so the document can be
regenerated after a rerun. Explanatory text is written here; tables are
generated.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "examples_out"
DATA = ROOT / "data" / "anndata"


def load(name: str) -> dict:
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else {}


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join("" if c is None else str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f2(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def msd(pair, d=2):
    if not pair:
        return "n/a"
    m, s = pair
    return f"{m:.{d}f} ± {s:.{d}f}"


def log_stats(path: Path) -> tuple[str, str]:
    """Wall-clock time and peak memory from a `/usr/bin/time -v` log."""
    if not path.exists():
        return "n/a", "n/a"
    text = path.read_text(errors="replace")
    t = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    return (t.group(1) if t else "n/a"), (f"{int(m.group(1)) / 1e6:.1f} GB" if m else "n/a")


METHOD_NAMES = {
    "nexus": "NEXUS (BANKSY + Louvain)",
    "scanpy_louvain": "Louvain on expression",
    "expr_k4": "k-means, k = 4",
    "expr_auto": "k-means, silhouette k",
    "nexus_kmeans_silhouette": "previous NEXUS (k-means, silhouette k)",
    "expr_oracle_k": "k-means on expression, true k",
    "nexus_oracle_k": "NEXUS features, true k",
    "nexus_cluster_markers": "NEXUS (cluster markers + margin)",
    "per_cell_argmax": "per-cell argmax of marker scores",
    "agent_style_top_markers": "agent-style (Louvain + top-10 marker overlap)",
}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def datasets_table() -> str:
    import anndata as ad

    from nexus_agent.benchmark import comparison as cmp
    from nexus_agent.benchmark.spatial_benchmark import DATASETS

    species = {}
    for name in ("comparison_final.json", "comparison_10x.json"):
        for r in load(name).get("end_to_end", []):
            species[r["dataset"]] = r.get("species")
    images = {}
    for name in ("comparison_10x.json", "comparison_10x_images_existing.json", "comparison_10x_hd_images.json"):
        for r in load(name).get("image_qc", []):
            images[r["dataset"]] = r.get("kind") or "none"
    rows = []
    for name in [*DATASETS, *cmp.PLATFORM_DATASETS]:
        path = DATA / f"{name}.h5ad"
        if not path.exists():
            continue
        a = ad.read_h5ad(path, backed="r")
        n_obs, n_vars = a.n_obs, a.n_vars
        a.file.close()
        spec = cmp.spec_for(name)
        rows.append([name, spec.get("platform", ""), spec.get("tissue", ""), species.get(name) or "",
                     f"{n_obs:,}", f"{n_vars:,}", spec.get("label") or "none", images.get(name, "not assessed")])
    return table(["dataset", "technology", "tissue", "species", "cells / spots", "genes", "published label", "image"], rows)


def marker_tables() -> tuple[str, str]:
    db = json.loads((ROOT / "src/nexus_agent/analysis/cell_markers.json").read_text())
    rows = []
    for compartment, types in db["compartments"].items():
        for cell_type, markers in types.items():
            rows.append([compartment, cell_type.replace("|", " / "), len(markers), ", ".join(markers)])
    tissues = [[t, ", ".join(c)] for t, c in db["tissues"].items()]
    return (table(["compartment", "cell type (/ subprogramme)", "markers", "genes"], rows),
            table(["tissue", "compartments scored"], tissues))


def niche_table(name: str) -> str:
    summary = load(name).get("niche_summary", {})
    rows = []
    for dataset, methods in summary.items():
        for method, m in methods.items():
            rows.append([dataset, METHOD_NAMES.get(method, method), msd(m.get("k"), 1), msd(m.get("ari")),
                         msd(m.get("nmi")), msd(m.get("coherence_gain"))])
    return table(["dataset", "method", "niches (k)", "ARI", "NMI", "coherence gain"], rows)


def cell_typing_table(name: str) -> str:
    agg: dict = {}
    for r in load(name).get("cell_typing", []):
        for method, m in r["methods"].items():
            agg.setdefault((r["dataset"], method), []).append(m)
    rows = []
    for (dataset, method), ms in agg.items():
        mean = lambda k: sum(m[k] for m in ms) / len(ms)  # noqa: E731
        rows.append([dataset, METHOD_NAMES.get(method, method), ms[0]["n_scorable"], pct(mean("coverage")),
                     pct(mean("accuracy_named")), f2(mean("correct_of_all"))])
    return table(["dataset", "method", "scorable cells", "coverage", "precision (named)", "correct of all"], rows)


def recall_table(name: str) -> str:
    rows = []
    seen = set()
    for r in load(name).get("cell_typing", []):
        if r["dataset"] in seen:
            continue
        seen.add(r["dataset"])
        for cls, v in sorted(r["methods"]["nexus_cluster_markers"].get("per_class_recall", {}).items(), key=lambda kv: -kv[1]["n"]):
            other = r["methods"]["agent_style_top_markers"].get("per_class_recall", {}).get(cls, {})
            rows.append([r["dataset"], cls, v["n"], pct(v["recall"]), pct(other.get("recall"))])
    return table(["dataset", "published class", "cells", "recall, NEXUS", "recall, agent-style"], rows)


def calibration_tables() -> tuple[str, str]:
    cal = load("calibration.json")
    summary, bins = [], []
    for dataset, r in cal.items():
        for key, label in (("before", "cluster bootstrap (before)"), ("now", "neighbour agreement (now)")):
            c = r[key]
            near = min(c["selective"], key=lambda s: abs(s["kept"] - 0.15))
            summary.append([dataset, label, c["n"], f2(c["mean_confidence"]), f2(c["accuracy"]), f2(c["ece"], 3),
                            f"{near['accuracy']:.0%} (top {near['kept']:.0%})"])
            for b in c["bins"]:
                if b["n"]:
                    bins.append([dataset, label, f"{b['lo']:.1f}–{b['hi']:.1f}", b["n"], f2(b["mean_confidence"]),
                                 f2(b["accuracy"])])
    return (table(["dataset", "confidence", "claims", "mean confidence", "accuracy", "ECE",
                   "accuracy of the most confident ~15%"], summary),
            table(["dataset", "confidence", "bin", "claims", "mean confidence", "accuracy"], bins))


def enrichment_table() -> str:
    rows = []
    for name in ("comparison_e2e.json", "comparison_10x.json"):
        for r in load(name).get("enrichment", []):
            rows.append([r["dataset"], r["panel_genes"], r["annotated_panel_genes"], r["library"], r["n_trials"],
                         pct(r["false_positive_rate"]["panel"]), pct(r["false_positive_rate"]["genome"]),
                         f2(r["mean_significant_terms"]["panel"]), f2(r["mean_significant_terms"]["genome"])])
    return table(["dataset", "measured genes", "annotated by library", "library", "random lists",
                  "FPR, annotated background", "FPR, genome background", "terms/list, annotated", "terms/list, genome"], rows)


def end_to_end_table() -> str:
    rows = []
    for name in ("comparison_final.json", "comparison_10x.json"):
        for r in load(name).get("end_to_end", []):
            c = r.get("confidence", {})
            rows.append([r["dataset"], f"{r['n_cells']:,}", r.get("verdict"), r.get("qc_verdict"), f2(c.get("analyst")),
                         f2(c.get("spatial")), f2(c.get("biology")), r.get("n_niches"), pct(r.get("named_cells")),
                         r.get("n_pathways"), r.get("n_interactions"), len(r.get("flags", [])), f"{r['seconds']:.0f}"])
    return table(["dataset", "cells", "Critic", "QC", "Analyst conf.", "Spatial conf.", "Biology conf.", "niches",
                  "named", "pathways", "L-R pairs", "flags", "seconds"], rows)


def targeted_table() -> str:
    t = load("comparison_final.json").get("targeted") or {}
    if not t:
        return "_not available_"
    rows = [[name, r["n_genes"], r["n_niches"], f2(r["stability_ari"]), f2(r["coherence"]), f2(r["shuffled_coherence"]),
             pct(r["named_fraction"]), ", ".join(r["cell_types"])] for name, r in t["runs"].items()]
    out = table(["library", "genes", "niches", "stability ARI", "coherence", "shuffled coherence", "named", "cell types"], rows)
    return out + (f"\n\nOn {t['shared_spots']:,} shared spots: niche ARI between libraries "
                  f"{t['niche_ari_targeted_vs_parent']:.2f}; spots named in both {t['spots_named_in_both']:.1%}; "
                  f"type agreement where both named {t['type_agreement_where_both_named']:.1%}.")


def image_table() -> str:
    rows = []
    for name in ("comparison_10x_images_existing.json", "comparison_10x.json", "comparison_10x_hd_images.json"):
        for r in load(name).get("image_qc", []):
            if not r.get("kind"):
                continue
            rows.append([r["dataset"], r["kind"], "×".join(str(s) for s in r["preview_shape"][:2]),
                         f"{r['image_focus_score']:.4f}", f2(r["image_tissue_coverage_fraction"]), r["verdict"]])
    return table(["dataset", "image", "preview (px)", "focus (Laplacian var.)", "tissue coverage", "verdict"], rows)


def scaling_table() -> tuple[str, str]:
    ladder = []
    for path in sorted((OUT / "bigdata_scaling").glob("*.json")):
        r = load(f"bigdata_scaling/{path.name}").get("end_to_end", [{}])[0]
        t, m = log_stats(path.with_suffix(".log"))
        label = "after batching evidence" if "fixed" in path.stem else "before"
        ladder.append([r.get("dataset"), f"{r.get('n_cells', 0):,}", label, r.get("verdict"), t, m])
    full = []
    for path in sorted((OUT / "bigdata_full").glob("*.json")):
        r = load(f"bigdata_full/{path.name}").get("end_to_end", [{}])[0]
        t, m = log_stats(path.with_suffix(".log"))
        c = r.get("confidence", {})
        full.append([r.get("dataset"), f"{r.get('n_cells', 0):,}", f"{r.get('n_genes', 0):,}", r.get("verdict"),
                     f2(c.get("analyst")), f2(c.get("spatial")), r.get("n_niches"), pct(r.get("named_cells")),
                     r.get("n_pathways"), t, m])
    return (table(["dataset", "cells", "code", "Critic", "wall clock", "peak memory"], ladder),
            table(["dataset", "cells", "genes", "Critic", "Analyst conf.", "Spatial conf.", "niches", "named",
                   "pathways", "wall clock", "peak memory"], full))


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# reference-based cell typing (examples_out/reference_benchmark.json)
# ---------------------------------------------------------------------------

REFERENCE_METHOD_NAMES = {
    "nexus_transfer": "NEXUS label transfer",
    "knn": "kNN (k = 15, reference PCA)",
    "scanvi": "scANVI",
    "nexus_markers": "NEXUS markers (previous)",
    "agent_style_top_markers": "Agent-style top markers",
    "nexus_deconvolution": "NEXUS deconvolution",
    "nexus_no_platform_correction": "NEXUS deconvolution, no platform correction",
    "nnls": "NNLS",
    "stereoscope": "Stereoscope",
    "spot_as_cell_transfer": "One label per spot (label transfer)",
    "spot_as_cell_markers": "One label per spot (markers, previous)",
}


def _mean_sd(runs: list[dict], method: str, key: str, d: int = 2) -> str:
    values = [r["methods"].get(method, {}).get(key) for r in runs]
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.{d}f}"
    import statistics

    return f"{statistics.mean(values):.{d}f} ± {statistics.pstdev(values):.{d}f}"


def _seconds(runs: list[dict], method: str) -> str:
    values = [r.get("seconds", {}).get(method) for r in runs]
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.1f}" if values else "–"


def _by_dataset(runs: list[dict], key=lambda r: r["dataset"]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in runs:
        out.setdefault(key(r), []).append(r)
    return out


def reference_transfer_table(section: str, columns: list[tuple[str, str]]) -> str:
    runs = load("reference_benchmark.json").get(section, [])
    if not runs:
        return "*Result file missing.*"
    rows = []
    for dataset, rs in _by_dataset(runs).items():
        methods = [m for m in REFERENCE_METHOD_NAMES if any(m in r["methods"] for r in rs)]
        for m in methods:
            rows.append([dataset, REFERENCE_METHOD_NAMES[m], *[_mean_sd(rs, m, k) for _, k in columns], _seconds(rs, m)])
    return table(["dataset", "method", *[c for c, _ in columns], "seconds"], rows)


def reference_calibration_table() -> str:
    runs = load("reference_benchmark.json").get("transfer_within", [])
    rows = []
    for dataset, rs in _by_dataset(runs).items():
        cal = [r["methods"]["nexus_transfer"]["calibration"] for r in rs]
        avg = lambda k: sum(c[k] for c in cal) / len(cal)  # noqa: E731
        rows.append([dataset, f2(avg("mean_confidence")), f2(avg("accuracy")), f2(avg("ece")), f2(avg("accuracy_top15pct"))])
    return table(["dataset", "mean confidence", "accuracy (argmax)", "ECE", "accuracy, top 15% by confidence"], rows)


def deconvolution_table() -> str:
    runs = load("reference_benchmark.json").get("deconvolution", [])
    if not runs:
        return "*Result file missing.*"
    rows = []
    groups = _by_dataset(runs, key=lambda r: f"{r['dataset']}{' + platform shift' if r['platform_shift'] else ''}")
    for label, rs in groups.items():
        for m in [m for m in REFERENCE_METHOD_NAMES if any(m in r["methods"] for r in rs)]:
            rows.append([
                label, REFERENCE_METHOD_NAMES[m], _mean_sd(rs, m, "rmse", 3), _mean_sd(rs, m, "mean_jsd", 3),
                _mean_sd(rs, m, "dominant_accuracy"), _mean_sd(rs, m, "mean_type_pearson"),
                _mean_sd(rs, m, "coarse_rmse", 3), _seconds(rs, m),
            ])
    return table(["pseudo-spots", "method", "RMSE", "JSD", "dominant-type accuracy", "mean per-type r",
                  "coarse RMSE", "seconds"], rows)


def deconvolution_geometry_table() -> str:
    runs = load("reference_benchmark.json").get("deconvolution", [])
    rows, seen = [], set()
    for r in runs:
        if r["dataset"] in seen:
            continue
        seen.add(r["dataset"])
        c = r["cells_per_spot"]
        rows.append([r["dataset"], r["n_spots"], r["n_types"], f"{c['mean']:.1f}", f"{c['median']:.0f}", c["max"]])
    return table(["dataset", "spots", "reference types", "cells per spot (mean)", "median", "max"], rows)


def deconvolution_calibration_table() -> str:
    runs = load("reference_benchmark.json").get("deconvolution", [])
    rows = []
    for label, rs in _by_dataset(runs, key=lambda r: f"{r['dataset']}{' + platform shift' if r['platform_shift'] else ''}").items():
        cal = [r["methods"]["nexus_deconvolution"]["calibration"] for r in rs]
        avg = lambda k: sum(c[k] for c in cal) / len(cal)  # noqa: E731
        rows.append([label, f2(avg("mean_confidence")), f2(avg("accuracy")), f2(avg("ece")), f2(avg("accuracy_top15pct"))])
    return table(["pseudo-spots", "mean confidence", "dominant-type accuracy", "ECE", "accuracy, top 15% by confidence"], rows)


def visium_table() -> str:
    v = load("reference_benchmark.json").get("visium")
    if not v:
        return "*Result file missing.*"
    rows = []
    for m, r in v["methods"].items():
        for cls, c in r["checks"].items():
            rows.append([REFERENCE_METHOD_NAMES.get(m, m), cls, c["expected"], c["observed"] or "n/a",
                         "yes" if c["pass"] else ("n/a" if c["pass"] is None else "no"),
                         f2(c.get("share_in_expected")), f2(c.get("share_elsewhere"))])
        rows.append([REFERENCE_METHOD_NAMES.get(m, m), "**total**", "", "", f"**{r['passed']}/{r['n_checks']}**", "",
                     f"absent classes: {pct(r['share_assigned_to_absent_classes'])}"])
    return table(["method", "reference class", "expected peak region", "observed peak region", "as expected",
                  "mean share in expected region", "mean share elsewhere"], rows)


def main() -> None:
    markers, tissues = marker_tables()
    cal_summary, cal_bins = calibration_tables()
    ladder, full = scaling_table()
    import subprocess

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    doc = f"""# Supplementary Information

**NEXUS-Agent: a governed multi-agent system for spatial omics analysis with measured confidence and auditable evidence**

*Generated by `paper/make_supplementary.py` from the result files in `examples_out/` (repository commit `{commit}`). Every table names the file it is read from; rerunning the benchmark and this script regenerates the document.*

## Contents

- Supplementary Note 1 — The design specification
- Supplementary Note 2 — Benchmark design: experiments, baselines and metrics
- Supplementary Note 3 — How to read the comparisons
- Supplementary Note 4 — Provenance, caveats and known inconsistencies
- Supplementary Note 5 — Reference-based cell typing: design, benchmark and caveats
- Supplementary Tables 1–18

---

## Supplementary Note 1 — The design specification

NEXUS-Agent's behaviour is fixed by a written specification, `CONSTITUTION.md` in the repository, organized in twelve articles: I Mission and scope; II Core principles; III Multi-agent architecture; IV Logic engine and error recovery; V Multimodal data fusion; VI Explainability and evidentiary standards; VII Human-in-the-loop and evolutionary learning; VIII Validation and cross-platform robustness; IX Governance and amendment; X Ethical and operational commitments; XI Roadmap alignment; XII Technical reference specification. Amendments are versioned and recorded in a ratification log. The provisions most relevant to this paper are: claims must pass the Critic (Art. III–IV); confidence must be computed from data and disclosed, and low-confidence findings may not be presented with the weight of high-confidence ones (Art. VI §2); each claim must carry an attribution map where image evidence was used, a gene-importance score where omics evidence was used, and a literature citation or an explicit flag that none was found (Art. VI §1); evidence must be retrievable independently of the report (Art. VI §3); degradation across platforms must be measured and disclosed (Art. VIII §2); and production readiness requires domain ARI ≥ 0.70, cell-typing macro-F1 ≥ 0.80 and a cross-platform drop of ≤ 10 points (Art. XII §7). The full text is provided as a separate file.

## Supplementary Note 2 — Benchmark design

All experiments are implemented in `src/nexus_agent/benchmark/comparison.py` and run with `scripts/run_comparison.py`. NEXUS methods are the same functions the agents call (`src/nexus_agent/analysis/`), so the benchmark measures what runs in the pipeline.

**Experiment A — niches against published regions.** For each labelled dataset, cells are subsampled (2,000 per seed, seeds 0–2) or used in full, normalized (counts per cell, log1p) and reduced to principal components. Methods: *NEXUS* — Louvain communities (resolution 0.5) of a 15-nearest-neighbour graph of BANKSY-style features (principal components concatenated with the spatial-neighbour mean, weight 0.8); *Louvain on expression* — Scanpy's default neighbour graph and Louvain; *k-means, k = 4*; *k-means, silhouette k* — k chosen by mean silhouette; *previous NEXUS* — k-means with silhouette k on BANKSY features; and two oracle methods given the true number of regions. Scores: adjusted Rand index (ARI) and normalized mutual information (NMI) against the published label; ARI against a coarsened label; and coherence gain, the share of a cell's spatial neighbours in its own niche minus the same share after shuffling coordinates.

**Experiment B — cell typing against published labels.** Published labels are mapped to the marker database's types (`TYPE_LABEL_MAPS`, or Allen subclass rules in `allen_types`); cells whose label has no counterpart are not scorable. Methods: *NEXUS* — cluster-level marker scoring with a score floor (0.2 s.d.), a margin over other lineages (0.1) and significant-marker support; *per-cell argmax* — each cell takes its highest marker score; *agent-style* — Louvain clusters named by the overlap of their top-10 markers with each type's markers, which is what a code-writing agent typically produces. Scores: coverage (share of scorable cells given a name), precision among named cells, and correct of all (share of all scorable cells named correctly). Per-class recall is in Supplementary Table 8.

**Calibration.** For each named cell, its confidence is compared with whether its type matches the published label. Confidences are binned into 10 equal-width bins; expected calibration error (ECE) is the bin-size-weighted mean |mean confidence − accuracy|. Selective accuracy sorts claims by confidence and reports the accuracy of the claims kept at each threshold. "Before" is the cluster's bootstrap stability; "now" is per-cell neighbourhood agreement (share of the cell's 15 expression neighbours whose own top type equals the call). `scripts/plot_calibration.py`, 3 seeds × 2,000 cells.

**Experiment C — enrichment false positives.** From each dataset's measured genes, 50 random 30-gene lists are drawn; each is tested for over-representation (hypergeometric, Benjamini–Hochberg) in a species-matched KEGG library, under (i) NEXUS's background, the measured genes annotated by the library, and (ii) a whole-genome background. The false-positive rate (FPR) is the share of lists with any term at FDR < 0.05; with no real signal, a sound test should be near or below 5%.

**Experiment D — end to end.** The complete agent graph (Coordinator, QC, Analyst, Spatial, Biology, Critic, report) runs on each dataset with Postgres, object storage and network, with spatial and enrichment analysis enabled and the language-model layer off. Recorded: Critic verdict, QC verdict, each agent's confidence, niches, share of cells named, pathways, ligand–receptor pairs, Critic's plausibility flags and wall-clock time.

**Experiment E — targeted panel vs whole transcriptome.** The 10x Targeted Visium breast panel (1,056 genes) and its parent whole-transcriptome library are the same spots sequenced two ways; on 3,000 shared spots, niches and cell types from each library are compared.

**Experiment F — image QC.** Each dataset's own tissue image (Space Ranger high-resolution H&E, or the post-Xenium H&E) is scored for focus (variance of the Laplacian on a ≤2,000-pixel preview) and tissue coverage (Otsu threshold, background side taken from the image border).

**Scaling.** End-to-end runs on the largest datasets, either subsampled (10k, 30k cells) or at full size, each wrapped in `/usr/bin/time -v` for wall-clock time and peak resident memory, and in a cgroup limited to 120 GB (60 GB for the 372k rerun). CPU only; shared 128-core server with 251 GB of memory.

## Supplementary Note 3 — How to read the comparisons

- **Higher is better** for ARI, NMI, coverage, precision, correct-of-all and recall; **lower is better** for ECE and FPR.
- **ARI vs NMI.** ARI penalizes splitting a region into many pieces more than NMI does; a method with many niches can have high NMI and low ARI.
- **Published labels are not always regions.** On MERFISH, Slide-seqV2 and Allen, the labels used are cell classes; methods without spatial smoothing are favoured there, which partly explains why expression clustering beats NEXUS niches.
- **Correct of all** is the most demanding cell-typing score: a method that names few cells but names them right scores low, as does one that names everything but wrongly.
- **Calibration is not accuracy.** A well-calibrated system can be inaccurate as long as it says so; the useful property is that its confidence can be used to choose which claims to trust (selective accuracy).
- **Seeds.** At 2,000 cells the three seeds differ in the subsample and the clustering; at full size only the clustering seed differs and results were identical, so full-size standard deviations are zero.
- **Unlabelled datasets** (most 10x datasets) contribute to C, D, E, F and scaling but not to accuracy; for them, plausibility (e.g. kidney anatomy) is reported, not accuracy.

## Supplementary Note 4 — Provenance, caveats and known inconsistencies

- End-to-end results for the first 13 datasets (`comparison_final.json`) were produced before per-cell confidence calibration and the kidney marker compartment were added; the 12 10x datasets in `comparison_10x.json` were run before the kidney change too (their kidney rows show the old, liver-type calls). Accuracy results (Experiments A, B, calibration) were rerun after these changes.
- The figure of 16–45% FPR for an all-measured-genes background quoted in the main text comes from an earlier run recorded in the repository's ROADMAP; the current result files contain the annotated and whole-genome backgrounds only. It should be regenerated before submission.
- The 372k Xenium lymph node full-size run was repeated after the evidence-fetch fix while the 705k run was executing on the same machine; its wall clock (Supplementary Table 14) is inflated by that contention. The earlier, uncontended run took 38 min 28 s but its report lacked per-claim evidence.
- The 705k-cell Xenium Prime lymph node run had not finished when this document was generated; it is absent from Supplementary Table 14 if its result file is missing.
- `ROADMAP.md` states a targeted-vs-parent niche ARI of 0.96; the result file gives the value in Supplementary Table 12, which is the one to use.

---

## Supplementary Table 1 | Datasets

Cells/spots and genes from `data/anndata/*.h5ad`; species from the end-to-end runs; image kind from Experiment F.

{datasets_table()}

## Supplementary Table 2 | Marker database

`src/nexus_agent/analysis/cell_markers.json`. A type with a subprogramme (shown "type / subprogramme") is scored on its own markers and reported as the parent type.

{markers}

## Supplementary Table 3 | Tissue-to-compartment mapping

Only types in a tissue's compartments are candidates; types outside them are flagged by Critic as implausible.

{tissues}

## Supplementary Table 4 | Niches vs published labels, 2,000 cells × 3 seeds (mean ± s.d.)

`examples_out/comparison_final.json`.

{niche_table("comparison_final.json")}

## Supplementary Table 5 | Niches vs published labels, full dataset size

`examples_out/bigdata_accuracy.json`. Three seeds; standard deviations are zero because the full dataset is used (Supplementary Note 3).

{niche_table("bigdata_accuracy.json")}

## Supplementary Table 6 | Cell typing, 2,000 cells (mean over seeds)

`examples_out/comparison_final.json`.

{cell_typing_table("comparison_final.json")}

## Supplementary Table 7 | Cell typing, full dataset size

`examples_out/bigdata_accuracy.json`.

{cell_typing_table("bigdata_accuracy.json")}

## Supplementary Table 8 | Per-class recall, full dataset size (seed 0)

`examples_out/bigdata_accuracy.json`. Classes with zero recall for NEXUS mostly lack usable markers on the panel or are subtypes the marker list does not separate.

{recall_table("bigdata_accuracy.json")}

## Supplementary Table 9 | Calibration of cell-type confidence

`examples_out/calibration.json` (3 seeds × 2,000 cells).

{cal_summary}

### Supplementary Table 9b | Reliability bins

{cal_bins}

## Supplementary Table 10 | Enrichment false positives on random gene lists (all 25 datasets)

`examples_out/comparison_e2e.json` (13 datasets) and `examples_out/comparison_10x.json` (12 datasets).

{enrichment_table()}

## Supplementary Table 11 | End-to-end runs (all 25 datasets; up to 3,000 cells)

`examples_out/comparison_final.json` and `examples_out/comparison_10x.json`. See Supplementary Note 4 for which code version each was run with.

{end_to_end_table()}

## Supplementary Table 12 | Targeted panel vs whole transcriptome (same spots)

`examples_out/comparison_final.json`.

{targeted_table()}

## Supplementary Table 13 | Image QC

`examples_out/comparison_10x_images_existing.json`, `comparison_10x.json`, `comparison_10x_hd_images.json`. Focus thresholds and the flag/fail rules are in `src/nexus_agent/agents/qc.py`.

{image_table()}

## Supplementary Table 14 | Run time and memory

### 14a | Subsampled runs, and the evidence-batching fix

`examples_out/bigdata_scaling/`. The 100,000-cell step before the fix did not finish within 2 h.

{ladder}

### 14b | Full dataset size

`examples_out/bigdata_full/`.

{full}

## Supplementary Note 5 — Reference-based cell typing

When a labelled reference is supplied, Analyst types cells from it instead of from the marker database (`src/nexus_agent/analysis/reference.py`). Which method applies depends on what one row of the sample measures: a cell (Xenium, MERFISH, CosMx, Slide-seq) or a capture spot or bin holding several cells (Visium, Visium HD), detected from the platform tag or Space Ranger's spot scale factors, or set in the goal.

**Label transfer** trains a multinomial logistic regression (L2, C = 0.1) on the reference over the genes both datasets measure, after log-normalization and z-scoring with the reference's gene means and standard deviations — the model and scaling CellTypist uses. Training uses a random sample of at most 50,000 reference cells in their natural proportions. Probabilities are temperature-scaled on a stratified held-out fifth of the reference; a cell whose calibrated probability is below 0.5 is left unnamed. Critic flags the reference as a likely mismatch when fewer than 70% of cells are named.

**Deconvolution** models each spot's counts as Poisson draws from a mixture of the reference's per-type mean profiles (per-cell-normalized, so each reference cell weighs the same) over informative genes — the 50 genes per type most over-expressed against the other types — and fits the mixture weights by expectation–maximization, as in RCTD. A gene-wise platform effect is first estimated from the sample's pseudo-bulk and the profiles rescaled for it. A spot's claim is its dominant type, with the types making up at least 5% of it; its confidence is the share of 20 gene-bootstrap refits in which the dominant type is unchanged. Claims remain provisional (single modality, Art. V §1).

**Benchmark** (`src/nexus_agent/benchmark/reference_benchmark.py`, `scripts/run_reference_benchmark.py --scvi`, seeds 0–2, 5,000 query cells per run):

- *G, label transfer within a dataset.* Reference and query are alternate Bregma sections (Moffitt MERFISH) or, within one section (Allen MERFISH, seqFISH, Slide-seqV2), ten alternating bands along x, so the two sets are spatially disjoint but sample the same regions. Left and right halves were used first and abandoned: the posterior half of the sagittal Allen section holds the cerebellum, 66% of its cells, which the anterior half lacks, so no method could exceed 0.34 (seqFISH: 0.76). Native labels are scored directly; marker-based methods are scored at the marker database's classes ("coarse").
- *X, label transfer across datasets.* Allen MERFISH subclasses (reference) onto Moffitt MERFISH (query): different lab, panel (94 shared genes), region and taxonomy. Coarse scores only.
- *H, deconvolution of pseudo-spots.* Circles 55 µm across every 100 µm (Visium's geometry, on a square grid) over the query sections or bands of Moffitt and Allen MERFISH; a spot's counts are the summed counts of its cells and its truth their type fractions ("Ambiguous" Moffitt cells removed). Repeated with each gene's counts multiplied by a log-normal factor (s.d. 0.7) to simulate a platform shift. Scores: RMSE and Jensen–Shannon divergence (base 2) of the proportions, accuracy of the dominant type, mean per-type Pearson correlation, and RMSE after summing proportions into the marker classes.
- *I, real Visium.* The 10x adult mouse brain Visium section against the Allen MERFISH section's 16 classes, checked against five expectations fixed before the run: each listed class should have its highest mean proportion in the named region.

Baselines: the previous marker-based method; agent-style top-marker overlap; kNN (15 neighbours, 50 principal components of the reference); NNLS on the reference's mean profiles; and, from scvi-tools 1.5, scANVI (scVI 50 epochs then scANVI 20 epochs on reference and query with dataset as batch, reference capped at 20,000 cells) and Stereoscope (100 + 1,000 epochs). scvi-tools models need integer counts, so Moffitt's volume-normalized values were rounded for them.

**Caveats.**
- Two design choices were made while developing this benchmark, on the same datasets: training on the reference's natural mix (a per-type cap of 500 cells cost 10–15 points on Moffitt) and z-scoring with the reference's statistics (per-dataset z-scoring cost 10–40 points when the two datasets' cell-type mixes differed). Two other candidates were tested and not adopted because they did not help consistently: a composition-aware gene shift for transfer, and converting deconvolved transcript shares to cell shares. These results are therefore not a held-out evaluation.
- Within-dataset transfer has no platform shift and is the easy case; the cross-dataset experiment is the realistic one.
- Pseudo-spots sum whole cells; real spots capture parts of cells, with diffusion and lower efficiency.
- In experiment I, one expectation was wrong in a way visible only afterwards: Allen's "01 IT-ET Glut" class includes hippocampal CA pyramidal neurons, so a peak in the pyramidal layer is anatomically correct. It is scored as written.
- The Allen section lacks thalamic and most hypothalamic classes; the share of Visium proportions assigned to its cerebellar classes, which the Visium section does not contain, is reported as a measure of absorption by the nearest wrong type.

## Supplementary Table 15 | Label transfer within a dataset (experiment G; mean ± s.d. over 3 seeds)

`examples_out/reference_benchmark.json` → `transfer_within`. *Correct of all*: share of query cells named with their exact published label (unnamed counts as wrong). *Coarse*: share of scorable cells whose call falls in the right marker class.

{reference_transfer_table("transfer_within", [("correct of all", "correct_of_all"), ("coverage", "coverage"), ("coarse correct of all", "coarse_correct_of_all")])}

### Supplementary Table 15b | Calibration of label-transfer confidence

Calibrated probability of the most likely type against whether it is the published label, all query cells, mean over seeds.

{reference_calibration_table()}

## Supplementary Table 16 | Label transfer across datasets: Allen MERFISH → Moffitt MERFISH (experiment X)

`examples_out/reference_benchmark.json` → `transfer_across`. Coarse classes only; taxonomies differ.

{reference_transfer_table("transfer_across", [("coarse correct of all", "coarse_correct_of_all"), ("coverage", "coverage")])}

## Supplementary Table 17 | Deconvolution of pseudo-spots (experiment H)

`examples_out/reference_benchmark.json` → `deconvolution`. Lower is better for RMSE and JSD. Without a shift, one run (seed 0); with a shift, mean ± s.d. over 3 shift seeds.

### 17a | Pseudo-spot geometry

{deconvolution_geometry_table()}

### 17b | Accuracy of the estimated proportions

{deconvolution_table()}

### 17c | Calibration of the dominant-type confidence (gene-bootstrap stability)

{deconvolution_calibration_table()}

## Supplementary Table 18 | Deconvolution of real Visium: expected anatomical peaks (experiment I)

`examples_out/reference_benchmark.json` → `visium`. 10x adult mouse brain Visium (2,688 spots) against the Allen MERFISH section's classes; expected regions fixed before the run.

{visium_table()}
"""
    (Path(__file__).parent / "supplementary_information.md").write_text(doc)
    print("wrote paper/supplementary_information.md")


if __name__ == "__main__":
    main()
