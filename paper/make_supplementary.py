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

import numpy as np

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
    "c2s_scale_2b": "C2S-Scale 2B (zero-shot)",
}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def datasets_table() -> str:
    import anndata as ad

    from nexus_agent.benchmark import comparison as cmp
    from nexus_agent.benchmark.spatial_benchmark import DATASETS

    species = {}
    for name in ("comparison_e2e_gated.json", *CELLXGENE_E2E, "e2e_expr_storm.json", *IMAGE_E2E):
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


ENRICHMENT_FILE = "comparison_enrichment.json"


def _cellxgene_names() -> set[str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_platform_datasets

    return set(fetch_platform_datasets.CELLXGENE)


def enrichment_rows(cellxgene: bool) -> list[list]:
    """Experiment C on the 28 main datasets or the 22 CELLxGENE ones, from
    `comparison_enrichment.json` (all three backgrounds)."""
    added = _cellxgene_names()
    rows = []
    for r in load(ENRICHMENT_FILE).get("enrichment", []):
        if (r["dataset"] in added) != cellxgene:
            continue
        fpr, terms = r["false_positive_rate"], r["mean_significant_terms"]
        rows.append([r["dataset"], r["panel_genes"], r["annotated_panel_genes"], r["library"], r["n_trials"],
                     pct(fpr["panel"]), pct(fpr.get("measured")), pct(fpr["genome"]),
                     f2(terms["panel"]), f2(terms.get("measured")), f2(terms["genome"])])
    return rows


ENRICHMENT_HEADER = ["dataset", "measured genes", "annotated by library", "library", "random lists",
                     "FPR, annotated measured genes (NEXUS)", "FPR, all measured genes", "FPR, genome",
                     "terms/list, annotated", "terms/list, all measured", "terms/list, genome"]


SPLITS = ("dev", "heldout", "unlabelled")


def design_enrichment_table() -> str:
    """Enrichment on function-free lists, by how the lists were drawn."""
    rows = []
    designs = (("matched", "random genes matched to real markers' detection"), ("annotated", "annotated measured genes"),
               ("measured", "all measured genes"))
    for split in SPLITS:
        runs = load(f"enrichment_null_{split}.json")
        if not runs:
            continue
        for design, text in designs:
            have = [r["by_design"][design] for r in runs if design in r["by_design"]]
            cells = []
            for test in ("nexus", "panel", "measured", "genome"):
                xs = [h[test] for h in have]
                cells.append(f"{pct(sum(xs) / len(xs))} (max {pct(max(xs))})")
            rows.append([split, len(have), text, *cells])
        level = [r["run_level"]["false_positive_rate"] for r in runs if r["run_level"]["n_runs"]]
        rows.append([split, len(level), "whole run, matched lists (any niche, any library)",
                     f"{pct(sum(level) / len(level))} (max {pct(max(level))})", "", "", ""])
    return table(["split", "datasets", "lists drawn from", "NEXUS (detection-weighted)", "NEXUS before (unweighted)",
                  "all measured genes", "whole genome"], rows)


def structure_validation_table() -> str:
    """Both structure tests on unused seeds, with the fixed settings."""
    from nexus_agent.analysis.structure import MIN_EIGENVALUE_RATIO

    label = {None: "real", "shuffle_coords": "shuffled coordinates", "permute_genes": "permuted genes",
             "depth_only": "depth only"}
    rows = []
    for suffix, draws in (("", "Poisson"), ("nb_", "negative binomial, dispersion 0.5")):
        for split in SPLITS:
            runs = load(f"null_tests_validation_{suffix}{split}.json")
            for kind in (None, "shuffle_coords", "permute_genes", "depth_only"):
                if suffix and kind != "depth_only":
                    continue
                rs = [r for r in runs if r["null"] == kind]
                if not rs:
                    continue
                ratios = [r["depth_normalized"]["eigenvalue_ratio"] or 0.0 for r in rs]
                expressed = sum(r["depth_normalized"]["p_value"] <= 0.05 and x >= MIN_EIGENVALUE_RATIO
                                for r, x in zip(rs, ratios))
                spatial = sum(r["niches"]["n"] > 1 and r["niches"]["coherence"]
                              - max(r["niches"]["shuffled"], r["niches"]["depth_matched"]) >= 0.1 for r in rs)
                rows.append([split, label[kind], draws if kind == "depth_only" else "–", len(rs),
                             f"{min(ratios):.2f}–{max(ratios):.2f}", expressed, spatial])
    return table(["split", "condition", "draws", "runs", "eigenvalue ratio (range)", "expression structure found",
                  "spatial structure found"], rows)


def gate_tables() -> tuple[str, str]:
    runs = load("gate_validation.json").get("end_to_end", [])
    label = {None: "real", "shuffle_coords": "shuffled coordinates", "permute_genes": "permuted genes",
             "depth_only": "depth only"}
    summary = []
    for kind in label:
        rs = [r for r in runs if r.get("null") == kind]
        passed = [r for r in rs if r["verdict"] == "pass"]
        withheld = lambda r, a: a in (r.get("withheld") or [])  # noqa: E731
        summary.append([label[kind], len(rs), sum(r.get("qc_verdict") == "fail" for r in rs), len(passed),
                        sum(r["verdict"] == "escalate" for r in rs), sum(bool(r["vetoed_agents"]) for r in rs),
                        sum(bool(r["vetoed_agents"]) for r in passed), sum(not withheld(r, "spatial") for r in passed),
                        sum(not withheld(r, "biology") and (r.get("n_pathways") or 0) > 0 for r in passed)])
    rows = []
    for r in sorted(runs, key=lambda r: r["dataset"]):
        if r.get("null") is not None:
            continue
        c = r.get("confidence", {})
        rows.append([r["dataset"], r.get("qc_verdict"), r.get("verdict") or "– (QC fail)",
                     " → ".join(r.get("critic_verdicts") or []) or "–", ", ".join(r.get("withheld") or []) or "–",
                     f2(c.get("analyst")), f2(c.get("spatial")), f2(c.get("biology")), pct(r.get("named_cells")),
                     r.get("n_niches"), r.get("n_pathways")])
    return (table(["condition", "runs", "QC fail", "Critic pass", "escalated", "runs with a veto", "of those, recovered",
                   "niches reported", "pathways reported"], summary),
            table(["dataset", "QC", "final verdict", "Critic verdicts", "withheld", "Analyst conf.", "Spatial conf.",
                   "Biology conf.", "named", "niches", "pathways"], rows))


def literature_read() -> str:
    about = ROOT / "data" / "literature" / "corpus.about.json"
    return f"{json.loads(about.read_text())['abstracts_read']:,}" if about.exists() else "?"


def literature_table() -> str:
    d = load("literature_support.json")
    names = {"support": "sentence naming call and gene", "similarity_only": "similarity only"}
    rows = []
    for key, r in d.get("rules", {}).items():
        rule, setting = key.split("/")
        rows.append([names[rule], "originally specified" if "constitution" in setting else "calibrated", f2(r["threshold"]),
                     *(pct(r.get(k)) for k in ("cell_type_real", "cell_type_mismatched", "pathway_real", "pathway_mismatched"))])
    return table(["citation rule", "threshold", "cosine", "cell type, real", "cell type, mismatched", "pathway, real",
                  "pathway, mismatched"], rows)


def enrichment_table() -> str:
    return table(ENRICHMENT_HEADER, enrichment_rows(cellxgene=False))


def end_to_end_table(names: tuple[str, ...] = ("comparison_e2e_gated.json",)) -> str:
    rows = []
    for name in names:
        for r in load(name).get("end_to_end", []):
            c = r.get("confidence", {})
            rows.append([r["dataset"], f"{r['n_cells']:,}", r.get("verdict"), " → ".join(r.get("critic_verdicts") or []) or "–",
                         r.get("qc_verdict"), f2(c.get("analyst")),
                         f2(c.get("spatial")), f2(c.get("biology")), r.get("n_niches"), pct(r.get("named_cells")),
                         r.get("n_pathways"), r.get("n_interactions"), len(r.get("flags", [])), f"{r['seconds']:.0f}"])
    return table(["dataset", "cells", "final verdict", "Critic verdicts", "QC", "Analyst conf.", "Spatial conf.", "Biology conf.", "niches",
                  "named", "pathways", "L-R pairs", "flags", "seconds"], rows)


def null_tables() -> tuple[str, str]:
    """Experiment D on real data and on two nulls, before the Critic fix
    (`comparison_null_before_fix.json`) and after it (`comparison_null.json`):
    a summary per condition, and every run after the fix."""
    after = load("comparison_null.json").get("end_to_end", [])
    before = load("comparison_null_before_fix.json").get("end_to_end", [])
    if not after:
        return "*(no results: run `scripts/run_comparison.py ... --end-to-end --null shuffle_coords,permute_genes`)*", ""
    label = {None: "real", "shuffle_coords": "shuffled coordinates", "permute_genes": "permuted genes"}

    def spatial_reported(r):
        return r.get("verdict") == "pass" and "spatial" not in (r.get("withheld") or [])

    def cells_reported(r):
        return r.get("verdict") == "pass" and "analyst" not in (r.get("withheld") or [])

    per = []
    for version, runs in (("before fix", before), ("after fix", after)):
        for kind in (None, "shuffle_coords", "permute_genes"):
            rs = [r for r in runs if r.get("null") == kind]
            if not rs:
                continue
            count = lambda v: sum(r.get("verdict") == v for r in rs)  # noqa: E731
            per.append([version, label[kind], len(rs), count("pass"), count("escalate"),
                        sum(bool(r.get("vetoed_agents")) for r in rs),
                        sum(cells_reported(r) for r in rs), sum(spatial_reported(r) for r in rs)])
    rows = []
    for r in after:
        c = r.get("confidence", {})
        rows.append([r["dataset"], label.get(r.get("null"), r.get("null")), r.get("verdict"),
                     " → ".join(r.get("critic_verdicts") or []) or "–", ", ".join(r.get("withheld") or []) or "–",
                     r.get("expression_structure"), r.get("spatially_structured"), f2(c.get("analyst")),
                     f2(c.get("spatial")), f2(c.get("biology")), pct(r.get("named_cells")), r.get("n_pathways")])
    return (
        table(["code", "condition", "runs", "Critic pass", "escalated", "runs with a veto",
               "cell types reported", "niches reported"], per),
        table(["dataset", "condition", "final verdict", "Critic verdicts", "withheld", "expression structure",
               "spatial structure", "Analyst conf.", "Spatial conf.", "Biology conf.", "named", "pathways"], rows),
    )


CELLXGENE_E2E = tuple(f"comparison_cellxgene_e2e_{i}.json" for i in range(6))
IMAGE_E2E = ("e2e_image_visium.json", "e2e_image_storm.json", "e2e_image_storm_seeds12.json")
EXPR_E2E = ("comparison_e2e_gated.json", *CELLXGENE_E2E, "e2e_expr_visium.json", "e2e_expr_storm.json",
            "e2e_expr_storm_seeds12.json")
IMAGE_NICHES = ("comparison_image_niches.json", "comparison_storm_sets.json")
IMAGE_METHODS = [(f"{feature}|{method}", f"{short}, {label}")
                 for feature, short in (("expression", "expr."), ("morphology", "image"), ("expression+morphology", "both"))
                 for method, label in (("nexus", "NEXUS"), ("oracle_k", "true k"))]


def cohort(name: str) -> str:
    if name.startswith("tls_kidney"):
        return "TLS kidney"
    if name.startswith("tls_lung"):
        return "TLS lung"
    if name.startswith("her2st"):
        return "HER2+ breast (ST)"
    return "Visium"


def extended_null_tables() -> tuple[str, str]:
    """Experiment D with both nulls on the CELLxGENE datasets (final Critic)."""
    runs = [r for name in CELLXGENE_E2E for r in load(name).get("end_to_end", [])]
    if not runs:
        return "_not available_", ""
    label = {None: "real", "shuffle_coords": "shuffled coordinates", "permute_genes": "permuted genes"}
    per = []
    for kind in (None, "shuffle_coords", "permute_genes"):
        rs = [r for r in runs if r.get("null") == kind]
        count = lambda v: sum(r.get("verdict") == v for r in rs)  # noqa: E731
        per.append([label[kind], len(rs), sum(r.get("qc_verdict") == "fail" for r in rs), count("pass"), count("escalate"),
                    sum(r.get("verdict") == "pass" and "analyst" not in (r.get("withheld") or []) for r in rs),
                    sum(r.get("verdict") == "pass" and "spatial" not in (r.get("withheld") or []) for r in rs),
                    sum(bool(r.get("spatially_structured")) for r in rs),
                    sum(r.get("expression_structure") is True for r in rs)])
    rows = []
    for r in sorted(runs, key=lambda r: (r["dataset"], str(r.get("null")))):
        c = r.get("confidence", {})
        rows.append([r["dataset"], label.get(r.get("null")), r.get("qc_verdict"), r.get("verdict") or "– (QC fail)",
                     " → ".join(r.get("critic_verdicts") or []) or "–", ", ".join(r.get("withheld") or []) or "–",
                     r.get("expression_structure"), r.get("spatially_structured"), f2(c.get("analyst")),
                     f2(c.get("spatial")), f2(c.get("biology")), r.get("n_niches"), r.get("n_pathways")])
    return (
        table(["condition", "runs", "QC fail", "Critic pass", "escalated", "cell types reported", "niches reported",
               "spatial test says structured", "expression test says structured"], per),
        table(["dataset", "condition", "QC", "final verdict", "Critic verdicts", "withheld", "expression structure",
               "spatial structure", "Analyst conf.", "Spatial conf.", "Biology conf.", "niches", "pathways"], rows),
    )


def image_niche_tables() -> tuple[str, str]:
    """Niches from expression, morphology and both (per dataset, mean over
    seeds) and per-cohort means; with the registration check."""
    per: dict[str, dict] = {}
    for name in IMAGE_NICHES:
        for r in load(name).get("image_niches", []):
            e = per.setdefault(r["dataset"], {"reg": r["registration"], "n": r["n_scored"], "k": r["n_labels"], "m": {}})
            for method, v in r["methods"].items():
                e["m"].setdefault(method, []).append(v["ari"])
    if not per:
        return "_not available_", ""
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    rows, by_cohort = [], {}
    for dataset, e in per.items():
        reg = e["reg"]
        rows.append([dataset, cohort(dataset), e["k"], e["n"], reg["image_level"], f"{reg['spot_diameter_px']:.0f}",
                     f"{reg['spot_tissue_fraction']:.2f} / {reg['image_tissue_fraction']:.2f} / {reg['shifted_tissue_fraction']:.2f}",
                     *[_agg(e["m"][m]) for m, _ in IMAGE_METHODS]])
        for m, _ in IMAGE_METHODS:
            by_cohort.setdefault(cohort(dataset), {}).setdefault(m, []).append(mean(e["m"][m]))
    summary = [[c, len(next(iter(ms.values()))), *[f2(mean(ms[m])) for m, _ in IMAGE_METHODS]] for c, ms in by_cohort.items()]
    labels = [label for _, label in IMAGE_METHODS]
    return (table(["cohort", "sections", *labels], summary),
            table(["dataset", "cohort", "labels", "scored spots", "image", "spot Ø (px)",
                   "tissue: spots / image / shifted", *labels], rows))


FUSION_RUNS = (
    ("v3", "fusion_hest_v3.json", "fusion_domains_eval_v3.json", "reconstruction"),
    ("v4", "fusion_hest_v4.json", "fusion_domains_eval_v4.json", "reconstruction"),
    ("v5", "fusion_hest_v5_contrastive.json", "fusion_domains_eval_v5.json", "reconstruction + contrastive"),
)
HEST_MANIFEST = ROOT / "data" / "hest_pretrain" / "manifest.csv"


def fusion_training_table() -> str:
    """One row per pretraining run: data, best epoch, held-out loss against
    the two baselines, and (contrastive run) image-to-expression retrieval."""
    titles = {}
    if HEST_MANIFEST.exists():
        with HEST_MANIFEST.open() as fh:
            titles = {r["id"]: r["dataset_title"] for r in csv.DictReader(fh)}
    rows = []
    for tag, name, _, objective in FUSION_RUNS:
        run = load(name)
        if not run:
            continue
        epochs = run["epochs"]
        contrastive = "validation_contrastive" in epochs[0]
        best = min(epochs, key=lambda e: e["validation"] + (e["validation_contrastive"] if contrastive else 0.0))
        ids = run["train_ids"] + run["validation_ids"]
        studies = len({titles[i] for i in ids if i in titles}) or "n/a"
        bar = min(run["baselines"].values())
        margin = (bar - run["best_validation"]) / bar
        retrieval = (f"{best['validation_retrieval_top1']:.1%} (chance {best['validation_chance']:.2%})"
                     if contrastive else "—")
        rows.append([tag, objective, len(run["train_ids"]), len(run["validation_ids"]), studies, run["n_genes"],
                     best["epoch"], f"{run['best_validation']:.4f}", f"{run['baselines']['neighbours']:.4f}",
                     f"{run['baselines']['mean']:.4f}", f"{margin:+.1%}",
                     "passes" if run["beats_baselines"] else "fails", retrieval,
                     f"{epochs[-1]['seconds'] / 60:.0f} min"])
    if not rows:
        return "_not available_"
    return table(["run", "objective", "train samples", "held-out samples", "studies", "genes", "best epoch",
                  "held-out error", "neighbour average", "section mean", "margin over best baseline", "baseline check",
                  "retrieval top-1 at best epoch", "training time"], rows)


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def fusion_domain_tables() -> tuple[str, str, str]:
    """Analyst-style domains on the 25 image sections from expression, the
    untrained fusion and each trained base: cohort means, confidence vs
    accuracy, and every section."""
    evals = {tag: load(ev) for tag, _, ev, _ in FUSION_RUNS}
    evals = {tag: rows for tag, rows in evals.items() if rows}
    if not evals:
        return "_not available_", "", ""
    first = next(iter(evals.values()))
    columns = [("expression", "expression", None), ("untrained fusion", "fused_untrained", None)]
    columns += [(f"trained fusion {tag}", "fused_trained", tag) for tag in evals]

    def value(dataset: str, key: str, tag: str | None, how: str, field: str):
        rows = evals[tag] if tag else first
        row = next(r for r in rows if r["dataset"] == dataset)
        return row[key][how][field]

    datasets = [r["dataset"] for r in first]
    groups: dict[str, list[str]] = {}
    for d in datasets:
        groups.setdefault(cohort(d), []).append(d)
    groups["all"] = datasets
    groups["all but TLS kidney"] = [d for d in datasets if cohort(d) != "TLS kidney"]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731

    summary = []
    for how, label in (("analyst", "Louvain (Analyst)"), ("kmeans", "k-means, silhouette k (replaced)")):
        for g, ds in groups.items():
            summary.append([label, g, len(ds), *[f2(mean([value(d, k, t, how, "ari") for d in ds]))
                                                for _, k, t in columns]])
    wins = ["sections where it beats expression", "", len(datasets), "—"]
    wins += [sum(value(d, k, t, "analyst", "ari") > value(d, "expression", None, "analyst", "ari") for d in datasets)
             for _, k, t in columns[1:]]
    summary.append(wins)

    confidence = []
    for name, k, t in columns:
        conf = [value(d, k, t, "analyst", "confidence") for d in datasets]
        ari = [value(d, k, t, "analyst", "ari") for d in datasets]
        domains = [value(d, k, t, "analyst", "k") for d in datasets]
        confidence.append([name, f2(mean(conf)), f2(min(conf)) + "–" + f2(max(conf)), f2(mean(ari)),
                           f2(_pearson(conf, ari)), f"{mean(domains):.1f}"])

    per = []
    for d in datasets:
        row = next(r for r in evals.get("v4", first) if r["dataset"] == d)
        per.append([d, cohort(d), row["n"], pct(row["coverage"]),
                    *[f"{value(d, k, t, 'analyst', 'ari'):.2f} ({value(d, k, t, 'analyst', 'k')})"
                      for _, k, t in columns]])
    names = [n for n, _, _ in columns]
    return (table(["clustering", "cohort", "sections", *names], summary),
            table(["representation", "mean confidence", "range", "mean ARI", "correlation, confidence vs ARI",
                   "mean domains"], confidence),
            table(["dataset", "cohort", "spots", "gene coverage (v4 projector)", *names], per))


def _e2e_runs(names: tuple[str, ...], image: bool) -> dict[tuple[str, int], dict]:
    """Real-data runs (no null) keyed by (dataset, seed); later files win."""
    runs = {}
    for name in names:
        for r in load(name).get("end_to_end", []):
            if r.get("null") is None and bool(r.get("image")) == image:
                runs[(r["dataset"], r.get("seed", 0))] = r
    return runs


def _agg(values: list, d: int = 2) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{d}f}"
    m = sum(values) / len(values)
    sd = (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5
    return f"{m:.{d}f} ± {sd:.{d}f}"


def _verdicts(runs: list[dict]) -> str:
    from collections import Counter

    counts = Counter(r.get("verdict") or "QC fail" for r in runs)
    return ", ".join(f"{v} ×{n}" if n > 1 else v for v, n in counts.items()) or "n/a"


def image_e2e_table() -> str:
    """Experiment D with the tissue image beside the expression-only run on
    the same subsample (mean ± s.d. over seeds where a section was
    subsampled)."""
    image = _e2e_runs(IMAGE_E2E, image=True)
    expr = _e2e_runs(EXPR_E2E, image=False)
    rows = []
    for dataset in dict.fromkeys(d for d, _ in image):
        seeds = sorted(s for d, s in image if d == dataset)
        im = [image[(dataset, s)] for s in seeds]
        ex = [expr[(dataset, s)] for s in seeds if (dataset, s) in expr]
        get = lambda runs, *path: [_dig(r, path) for r in runs]  # noqa: E731
        rows.append([dataset, cohort(dataset), f"{im[0]['n_cells']:,}", len(seeds), _verdicts(im), _verdicts(ex),
                     _agg(get(im, "vision", "confidence")), _agg(get(im, "confidence", "analyst")),
                     _agg(get(ex, "confidence", "analyst")), _agg(get(im, "modality_agreement")),
                     _agg(get(im, "label_ari", "analyst_domains")), _agg(get(im, "label_ari", "spatial_niches")),
                     _agg(get(ex, "label_ari", "spatial_niches")), f"{sum(r['seconds'] for r in im) / len(im):.0f}"])
    return table(["dataset", "cohort", "spots", "seeds", "verdict, image + expr.", "verdict, expr. only", "Vision conf.",
                  "Analyst conf., image + expr.", "Analyst conf., expr. only", "modality agreement",
                  "ARI, Analyst domains (fused)", "ARI, Spatial niches (image run)", "ARI, Spatial niches (expr. only)",
                  "seconds (image run)"], rows)


def _dig(r: dict, path: tuple[str, ...]):
    for key in path:
        r = (r or {}).get(key) if isinstance(r, dict) else None
    return r


def determinism_table() -> str:
    """The same section run twice with identical input (seed 0)."""
    again = _e2e_runs(("e2e_determinism_check.json",), image=True)
    first = _e2e_runs(IMAGE_E2E, image=True)
    rows = []
    for key, r in again.items():
        f = first.get(key)
        if not f:
            continue
        same = lambda *p: "identical" if _dig(r, p) == _dig(f, p) else f"{_dig(f, p)} → {_dig(r, p)}"  # noqa: E731
        rows.append([key[0], same("verdict"), same("confidence", "analyst"), same("confidence", "spatial"),
                     same("confidence", "biology"), same("vision", "confidence"), same("label_ari", "analyst_domains"),
                     same("label_ari", "spatial_niches"), same("n_niches")])
    return table(["dataset", "verdict", "Analyst conf.", "Spatial conf.", "Biology conf.", "Vision conf.",
                  "ARI, Analyst domains", "ARI, Spatial niches", "niches"], rows) if rows else "_not available_"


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
                     r.get("n_pathways"), f"{r['seconds'] / 60:.1f} min" if r.get("seconds") else "–", t, m])
    return (table(["dataset", "cells", "code", "Critic", "wall clock", "peak memory"], ladder),
            table(["dataset", "cells", "genes", "Critic", "Analyst conf.", "Spatial conf.", "niches", "named",
                   "pathways", "graph time", "wall clock", "peak memory"], full))


# ---------------------------------------------------------------------------
# Niche confidence calibration and the niche weight (scripts/calibrate_niches.py)
# ---------------------------------------------------------------------------


def _within_dataset_auc(npz: str, model: dict, lam: float) -> float | None:
    """Mean over datasets of the AUC of the calibrated probability for a
    cell's niche call being right, from the per-cell arrays."""
    from sklearn.metrics import roc_auc_score

    path = OUT / npz
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    rows = json.loads(str(data["meta"]))["rows"]
    per: dict[str, tuple[list, list]] = {}
    for i, r in enumerate(rows):
        if r["lambda"] != lam or f"{i}_correct" not in data:
            continue
        ok = data[f"{i}_correct"]
        m = ok >= 0
        z = (model["intercept"] + model["agreement"] * data[f"{i}_agreement"] + model["margin"] * data[f"{i}_margin"]
             + model["stability"] * data[f"{i}_stability"])
        conf = 1.0 / (1.0 + np.exp(-z))
        per.setdefault(r["dataset"], ([], []))[0].extend(conf[m].tolist())
        per[r["dataset"]][1].extend(ok[m].tolist())
    aucs = [roc_auc_score(y, c) for c, y in per.values() if 0 < np.mean(y) < 1]
    return float(np.mean(aucs)) if aucs else None


def _spearman(xs: list[float], ys: list[float]) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(xs, ys).statistic)


def niche_calibration_tables() -> tuple[str, str, str, str]:
    fit, ev = load("niche_calib_fit.json"), load("niche_calib_eval.json")
    if not fit:
        return ("(not run)",) * 4

    def row(name, lam, n, sm):
        cal = [r for r in sm["runs"] if r.get("purity") is not None]
        rho = _spearman([r["calibrated_confidence"] for r in cal], [r["purity"] for r in cal]) if cal else None
        rho_raw = _spearman([r["raw_confidence"] for r in cal], [r["purity"] for r in cal]) if cal else None
        return [name, lam, n, f2(sm["mean_ari"], 3) if sm["mean_ari"] is not None else "–",
                f"{round(sm['null_structured'] * sm['n_runs'])} of {sm['n_runs']}",
                pct(sm["structured"]), pct(sm["gate_pass_raw"]), pct(sm["gate_pass_calibrated"]),
                f"{f2(sm['ece_raw'])} → {f2(sm['ece_calibrated'])}" if sm["ece_raw"] is not None else "–",
                f"{f2(sm['run_level_error_raw'])} → {f2(sm['run_level_error_calibrated'])}"
                if sm["run_level_error_raw"] is not None else "–",
                f"{f2(rho_raw)} / {f2(rho)}" if rho is not None else "–"]

    header = ["split", "weight", "runs", "mean ARI", "shuffled runs called structured", "real runs structured",
              "gate pass, agreement", "gate pass, calibrated", "per-cell ECE", "run-level error",
              "Spearman with purity, agreement / calibrated"]
    by = fit["by_lambda"]
    dev = [row("development (LOCO)", lam, sm["n_runs"], sm) + ["yes" if sm["admissible"] else "no"]
           for lam, sm in sorted(by.items(), key=lambda kv: float(kv[0]))]
    dev_t = table(header + ["admissible"], dev)
    later = []
    for split, name in (("heldout", "held-out"), ("unlabelled", "unlabelled")):
        for lam, sm in sorted(ev.get("splits", {}).get(split, {}).items(), key=lambda kv: float(kv[0])):
            later.append(row(name, lam, sm["n_runs"], sm))
    later_t = table(header, later)
    per = []
    chosen = str(fit["chosen_lambda"])
    for split, sm in (("development", by[chosen]), ("held-out", ev["splits"]["heldout"][chosen])):
        for d, v in sm["per_dataset"].items():
            per.append([d, split, f2(v["ari"]), pct(v["purity"]), f2(v["raw_confidence"]),
                        f2(v["calibrated_confidence"]), f2(v["ece_raw"]), f2(v["ece_calibrated"])])
    per_t = table(["dataset", "split", "ARI", "niche purity", "agreement (raw)", "calibrated", "ECE raw",
                   "ECE calibrated"], per)
    m = fit["chosen_model"]
    auc_dev = _within_dataset_auc("niche_calib_dev.npz", m, fit["chosen_lambda"])
    auc_ho = _within_dataset_auc("niche_calib_heldout.npz", m, fit["chosen_lambda"])
    lo = 1 / (1 + np.exp(-(m["intercept"] + m["agreement"] * 0.125 + m["margin"] * -1)))
    hi = 1 / (1 + np.exp(-(m["intercept"] + m["agreement"] * 0.875 + m["margin"] + m["stability"])))
    model_t = table(["term", "coefficient"], [["intercept", f2(m["intercept"], 4)],
                    ["neighbour agreement", f2(m["agreement"], 4)], ["centroid margin", f2(m["margin"], 4)],
                    ["niche bootstrap stability", f2(m["stability"], 4)],
                    ["(stability used when a niche has none)", f2(m["mean_stability"], 4)]])
    model_t += (f"\n\nRange of the calibrated confidence: {lo:.2f} (agreement 0.125, the Laplace-smoothed minimum, margin −1, stability 0) to "
                f"{hi:.2f} (agreement 0.875, the Laplace-smoothed maximum with six neighbours, margin 1, stability 1). "
                f"Within-dataset AUC of the calibrated probability for a cell's niche call being right: "
                f"{f2(auc_dev)} on the development split and {f2(auc_ho)} on the held-out split (mean over datasets).")
    return dev_t, later_t, per_t, model_t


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


def c2s_tables() -> tuple[str, str]:
    """Experiment B with C2S-Scale (`comparison_c2s.json`): scores, mean ±
    s.d. over seeds; and C2S-Scale's most frequent answers."""
    from collections import Counter

    runs = load("comparison_c2s.json").get("cell_typing", [])
    if not runs:
        return "*(no results: run `scripts/run_comparison.py ... --experiments B --c2s`)*", ""
    rows, answers = [], []
    for dataset, rs in _by_dataset(runs).items():
        for method in rs[0]["methods"]:
            seconds = [r["methods"][method].get("seconds") for r in rs if r["methods"][method].get("seconds")]
            rows.append([dataset, METHOD_NAMES.get(method, method), _mean_sd(rs, method, "coverage"),
                         _mean_sd(rs, method, "accuracy_named"), _mean_sd(rs, method, "correct_of_all"),
                         f"{sum(seconds) / len(seconds):.0f}" if seconds else "–"])
        counts: Counter = Counter()
        for r in rs:
            for answer, n in r["methods"].get("c2s_scale_2b", {}).get("top_answers", []):
                counts[answer] += n
        top = ", ".join(f"{a} ({n})" for a, n in counts.most_common(6))
        answers.append([dataset, top])
    return (
        table(["dataset", "method", "coverage", "precision (named)", "correct of all", "seconds (GPU)"], rows),
        table(["dataset", "most frequent answers (cells, over 3 seeds)"], answers),
    )


def main() -> None:
    markers, tissues = marker_tables()
    cal_summary, cal_bins = calibration_tables()
    ladder, full = scaling_table()
    c2s_scores, c2s_answers = c2s_tables()
    null_summary, null_runs = null_tables()
    ext_null_summary, ext_null_runs = extended_null_tables()
    gate_summary, gate_runs = gate_tables()
    img_summary, img_rows = image_niche_tables()
    fusion_cohorts, fusion_confidence, fusion_sections = fusion_domain_tables()
    calib_dev, calib_later, calib_per, calib_model = niche_calibration_tables()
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
- Supplementary Note 6 — Related systems: what each publishes about verification, confidence and controls
- Supplementary Note 7 — 38 further datasets, and image with expression at spot level
- Supplementary Note 8 — Training the fusion network on HEST-1k
- Supplementary Note 9 — Calibrating niche confidence, and choosing the niche weight with the gate in the objective
- Supplementary Note 10 — Depth-only nulls, matched gene lists and literature support: three corrections
- Supplementary Tables 1–29

---

## Supplementary Note 1 — The design specification

NEXUS-Agent's behaviour is fixed by a written specification, `CONSTITUTION.md` in the repository, organized in twelve articles: I Mission and scope; II Core principles; III Multi-agent architecture; IV Logic engine and error recovery; V Multimodal data fusion; VI Explainability and evidentiary standards; VII Human-in-the-loop and evolutionary learning; VIII Validation and cross-platform robustness; IX Governance and amendment; X Ethical and operational commitments; XI Roadmap alignment; XII Technical reference specification. Amendments are versioned and recorded in a ratification log. The provisions most relevant to this paper are: claims must pass the Critic (Art. III–IV); confidence must be computed from data and disclosed, and low-confidence findings may not be presented with the weight of high-confidence ones (Art. VI §2); each claim must carry an attribution map where image evidence was used, a gene-importance score where omics evidence was used, and a literature citation or an explicit flag that none was found (Art. VI §1); evidence must be retrievable independently of the report (Art. VI §3); degradation across platforms must be measured and disclosed (Art. VIII §2); and production readiness requires domain ARI ≥ 0.70, cell-typing macro-F1 ≥ 0.80 and a cross-platform drop of ≤ 10 points (Art. XII §7). The full text is provided as a separate file.

## Supplementary Note 2 — Benchmark design

All experiments are implemented in `src/nexus_agent/benchmark/comparison.py` and run with `scripts/run_comparison.py`. NEXUS methods are the same functions the agents call (`src/nexus_agent/analysis/`), so the benchmark measures what runs in the pipeline.

**Experiment A — niches against published regions.** For each labelled dataset, cells are subsampled (2,000 per seed, seeds 0–2) or used in full, normalized (counts per cell, log1p) and reduced to principal components. Methods: *NEXUS* — Louvain communities (resolution 0.5) of a 15-nearest-neighbour graph of the expression principal components (BANKSY-style features with the spatial-neighbour mean at weight 0, chosen on a development split with Critic's gate in the objective; Online Methods, Supplementary Note 9); *Louvain on expression* — Scanpy's default neighbour graph and Louvain; *k-means, k = 4*; *k-means, silhouette k* — k chosen by mean silhouette; *previous NEXUS* — k-means with silhouette k on the NEXUS features, which at weight 0 is the same method as k-means with silhouette k; and two oracle methods given the true number of regions. Scores: adjusted Rand index (ARI) and normalized mutual information (NMI) against the published label; ARI against a coarsened label; and coherence gain, the share of a cell's spatial neighbours in its own niche minus the same share after shuffling coordinates.

**Experiment B — cell typing against published labels.** Published labels are mapped to the marker database's types (`TYPE_LABEL_MAPS`, or Allen subclass rules in `allen_types`); cells whose label has no counterpart are not scorable. Methods: *NEXUS* — cluster-level marker scoring with a score floor (0.2 s.d.), a margin over other lineages (0.1) and significant-marker support; *per-cell argmax* — each cell takes its highest marker score; *agent-style* — Louvain clusters named by the overlap of their top-10 markers with each type's markers, which is what a code-writing agent typically produces. Scores: coverage (share of scorable cells given a name), precision among named cells, and correct of all (share of all scorable cells named correctly). Per-class recall is in Supplementary Table 8.

**Calibration.** For each named cell, its confidence is compared with whether its type matches the published label. Confidences are binned into 10 equal-width bins; expected calibration error (ECE) is the bin-size-weighted mean |mean confidence − accuracy|. Selective accuracy sorts claims by confidence and reports the accuracy of the claims kept at each threshold. "Before" is the cluster's bootstrap stability; "now" is per-cell neighbourhood agreement (share of the cell's 15 expression neighbours whose own top type equals the call). `scripts/plot_calibration.py`, 3 seeds × 2,000 cells.

**Experiment C — enrichment false positives.** From each dataset's measured genes, 50 random 30-gene lists are drawn; each is tested for over-representation (hypergeometric, Benjamini–Hochberg) in a species-matched KEGG library, under (i) NEXUS's background, the measured genes annotated by the library, (ii) all measured genes, and (iii) a whole-genome background. The false-positive rate (FPR) is the share of lists with any term at FDR < 0.05; with no real signal, a sound test should be near or below 5%.

**Experiment D — end to end.** The complete agent graph (Coordinator, QC, Analyst, Spatial, Biology, Critic, report) runs on each dataset with Postgres, object storage and network, with spatial and enrichment analysis enabled and the language-model layer off. Recorded: Critic verdict, QC verdict, each agent's confidence, niches, share of cells named, pathways, ligand–receptor pairs, Critic's plausibility flags and wall-clock time. With `--null`, the same run is repeated on two nulls built after subsampling (`make_null`: coordinates permuted across cells, or each gene permuted across cells independently, published labels removed), and every Critic decision, veto and withheld producer is recorded (Supplementary Table 20).

**Experiment E — targeted panel vs whole transcriptome.** The 10x Targeted Visium breast panel (1,056 genes) and its parent whole-transcriptome library are the same spots sequenced two ways; on 3,000 shared spots, niches and cell types from each library are compared.

**Experiment F — image QC.** Each dataset's own tissue image (Space Ranger high-resolution H&E, or the post-Xenium H&E) is scored for focus (variance of the Laplacian on a ≤2,000-pixel preview) and tissue coverage (Otsu threshold, background side taken from the image border).

**Scaling.** End-to-end runs on the largest datasets, either subsampled (10k, 30k cells) or at full size, each wrapped in `/usr/bin/time -v` for wall-clock time and peak resident memory, and in a cgroup limited to 120 GB (60 GB for the 372k rerun). CPU only; shared 128-core server with 251 GB of memory.

## Supplementary Note 3 — How to read the comparisons

- **Higher is better** for ARI, NMI, coverage, precision, correct-of-all and recall; **lower is better** for ECE and FPR.
- **ARI vs NMI.** ARI penalizes splitting a region into many pieces more than NMI does; a method with many niches can have high NMI and low ARI.
- **Published labels are not always regions.** On MERFISH, Slide-seqV2 and Allen, the labels used are cell classes; methods without spatial smoothing are favoured there, which partly explains why expression clustering beats NEXUS niches on several of them.
- **Correct of all** is the most demanding cell-typing score: a method that names few cells but names them right scores low, as does one that names everything but wrongly.
- **Calibration is not accuracy.** A well-calibrated system can be inaccurate as long as it says so; the useful property is that its confidence can be used to choose which claims to trust (selective accuracy).
- **Seeds.** At 2,000 cells the three seeds differ in the subsample and the clustering; at full size only the clustering seed differs and results were identical, so full-size standard deviations are zero.
- **Unlabelled datasets** (most 10x datasets) contribute to C, D, E, F and scaling but not to accuracy; for them, plausibility (e.g. kidney anatomy) is reported, not accuracy.

## Supplementary Note 4 — Provenance, caveats and known inconsistencies

- Every result that depends on the niche settings — niches, end-to-end runs with and without the image, nulls and full-size runs — was rerun on 17 December 2026 with the settings described in Online Methods (niche spatial weight 0 and calibrated niche confidence, Supplementary Note 9; annotation minimum score 0.1). The files these tables replaced are kept in `examples_out/pre_rerun_20261217/` (weight 0.2, uncalibrated confidence), and those from before the 16 December rerun in `examples_out/pre_rerun_20261216/`. Cell typing, cell-type calibration, enrichment, C2S-Scale, reference-based typing and image QC do not read the niche settings and come from the 16 December run. Supplementary Table 20a's "before the fix" column and Fig. 2e's first-Critic panel come from `comparison_null_before_fix.json`, which was produced with the first Critic and the previous niche weight and cannot be regenerated.
- `comparison_final.json` provides the 2,000-cell niche and cell-typing tables (4, 6) and the targeted-panel comparison (12); its end-to-end records predate the final Critic and are not used. `comparison_10x.json` and the image-QC files (Table 13) do not depend on the changed settings and were not rerun.
- Enrichment false positives (Supplementary Tables 10 and 23, Fig. 2a) come from one run over all 50 datasets (`comparison_enrichment.json`), which adds the all-measured-genes background; the earlier per-batch files are not used.
- The full-size runs (Fig. 4a, b; Supplementary Table 14b) were rerun with the final Critic and current settings. The subsampled ladder and the evidence-batching comparison (Fig. 4c; Table 14a, `bigdata_scaling/`) were not rerun: they measure database round trips, which the setting changes do not touch. The 705,000-cell Xenium Prime lymph node never completed a full-size run and is absent from Supplementary Table 14.
- The webapp upload of a complete Xenium Prime mouse brain section quoted in the main text was made before the niche setting changed and was not repeated.

---

## Supplementary Table 1 | Datasets

All 66 datasets: the 28 of the main benchmark, then the 22 CELLxGENE Discover datasets and the 16 sections from STORM's benchmark (Supplementary Note 7). Cells/spots and genes from `data/anndata/*.h5ad` (after removing undetected genes and cells with fewer than 10 counts for the added sets); species from the end-to-end runs; image kind from Experiment F, which was run on the first 28 only. "cell_type" labels of the CELLxGENE sets are Cell Ontology terms, scored through the mapping in Supplementary Note 7.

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

## Supplementary Table 10 | Enrichment false positives on random gene lists (all 28 datasets)

`examples_out/comparison_enrichment.json` (Experiment C on all 50 datasets in one run). Fifty random 30-gene lists per dataset, drawn from the measured genes the library annotates; a list counts as a false positive if any term reaches FDR < 0.05. Three backgrounds: the measured genes the library annotates (NEXUS-Agent's), all measured genes, and every gene the library or the panel knows (genome).

{enrichment_table()}

## Supplementary Table 11 | End-to-end runs (all 28 datasets; up to 3,000 cells, seed 0)

`examples_out/comparison_e2e_gated.json`: every dataset rerun with the final Critic (every producer gated, failed null controls withhold claims; Supplementary Table 20). Reports are saved under `examples_out/reports/<dataset>/`. "Critic verdicts" lists each Critic decision in order. Xenium and MERSCOPE exports are also read natively from their output files (`data/xenium.py`, `data/merscope.py`), as are CosMx flat files (`data/cosmx.py`); a full Xenium Prime mouse brain section (63,173 cells × 5,006 genes) uploaded as its two native files through the web application completed with a Critic pass (before the Critic change).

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

`examples_out/bigdata_full/` (rerun 17 December 2026). Graph time is the pipeline itself; wall clock and peak memory are the whole process, which also loads the data, saves the report and deletes the run's database rows (32 of the 76 minutes on the lymph node, whose report is 426 MB and evidence 744,593 rows). The machine was shared with other users' jobs throughout, so times are upper bounds; the lymph node's graph time was 34 minutes in the 16 December run of the same code path.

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

Baselines: the previous marker-based method; agent-style top-marker overlap; kNN (15 neighbours, 50 principal components of the reference); NNLS on the reference's mean profiles; and, from scvi-tools 1.5, scANVI (scVI 50 epochs then scANVI 20 epochs on reference and query with dataset as batch, reference capped at 20,000 cells) and Stereoscope (100 + 1,000 epochs). scvi-tools models need integer counts, so Moffitt's volume-normalized values were rounded for them. scvi-tools models were trained on one NVIDIA RTX PRO 6000 GPU; every other method ran on CPU, so the *seconds* columns favour scvi-tools.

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

## Supplementary Table 19 | Zero-shot cell typing with a cell language model (C2S-Scale, experiment B)

`examples_out/comparison_c2s.json`. Experiment B (2,000 cells, seeds 0–2) with C2S-Scale-Gemma-2-2B (Cell2Sentence; Rizvi et al. 2025) added. Each cell's expressed genes, highest first (at most 1,000), form a "cell sentence" in the model card's cell-type prompt with the detected species (*Mus musculus* or *Homo sapiens*); generation is greedy with 20 new tokens. The free-text answer is mapped to the marker database's classes by keyword (`src/nexus_agent/benchmark/c2s.py::map_label`); an answer naming no scored class ("neuron", "neural stem cell") counts as unnamed. Gene symbols are upper-cased for every species: on a 300-cell pilot on Moffitt MERFISH (seed 0), mouse symbols in their own case made the model call 75% of cells "thymocyte" (0.12 correct of all) against 0.50 upper-cased, so this choice was made on benchmark data. C2S-Scale ran on one GPU partition; the other methods on CPU. The model is not used by the agents. Marker-method rows repeat experiment B on the same subsamples.

### 19a | Scores (mean ± s.d. over 3 seeds)

{c2s_scores}

### 19b | C2S-Scale's most frequent answers

{c2s_answers}

## Supplementary Note 6 — Related systems

Basis for Table 1 of the main text. Each system's properties were taken from its publication, preprint or repository as available in December 2026, and bibliographic records were checked against Crossref, bioRxiv and arXiv; several full texts could not be read and rest on abstracts or repositories (marked "abstract"). "–" means not described in what we could read, not that a property is absent. Properties: **a** calibrated per-claim confidence; **b** null controls or false-positive rates; **c** a verifier independent of the analysing model; **d** per-claim provenance; **e** human correction; **f** run-time governance (permissions, kill switch, audit); **g** quantitative benchmark; **h** reproducibility.

| System | Scope | Architecture | a | b | c | d | e | f | g | h |
|---|---|---|---|---|---|---|---|---|---|---|
| SpatialAgent (Wang et al. 2025) | spatial | single LLM agent, plan–act–conclude, writes code; 72 tools | – | – | "verification modules" in v2 abstract; not detailed | notebooks | co-pilot mode | – | vs computational baselines and human experts | MIT code |
| STAgent (Lin et al. 2025) | spatial, one case study | multimodal LLM, code, visual reasoning, literature RAG | – | – | – | literature-grounded report | – | – | case study only | abstract |
| CellAgent (Xiao et al. 2024/2026) | single-cell, spatial | planner, executor, evaluator LLM roles | – | – | evaluator is an LLM | notebook | – | – | task completion; vs scVI, Slingshot | – |
| CellVoyager (Alber et al. 2026) | single-cell | LLM in a notebook | – | – | – | notebook | interactive | – | CellBench, 483 analyses | MIT code |
| ChatSpatial (Yang et al. 2026) | spatial, 4 platforms | LLM selects from schema-validated tools (MCP) | – | – | schema checks parameters, not results | – | conversational | – | 28 scenarios | tool-constrained |
| STAT (Chen et al. 2026) | spatial; benchmark on 3 platforms | multi-agent; staged, skill-aware pipeline; persistent session; shared tissue viewer (abstract) | – | – | – (full text not read) | – | interactive | – | 11 task categories | – |
| NicheAgent (Dip & Zhang 2025) | spatial domains | prototypes; LLM reviews low-confidence cells | threshold gating, no calibration | – | LLM reviewer | reasoning traces | – | – | vs SpaGCN, BayesSpace, STAGATE | – |
| CASSIA (Xie et al. 2025) | single-cell annotation | five core LLM agents (annotation, validation, formatting, quality scoring, reporting) plus optional ones | 0–100 quality score; calibration not found | – | LLM validator | reasoning report | – | – | >970 populations | package |
| GeneAgent (Wang et al. 2025) | gene sets | GPT-4 with database self-verification | categorical (supported/refuted) | – | database check by the same LLM | per-claim report | – | – | 1,106 gene sets | release |
| Biomni (Huang et al. 2026) | general biomedical | code-as-action agent, ~150 tools | – | – | – | – | – | – | LAB-Bench, BioML-bench | open code |
| Kosmos (Mitchener et al. 2025) | general discovery | long-running multi-agent with world model | – | – | post hoc expert audit | every statement cited | – | – | 79% of 102 audited statements | commercial |
| Paper2Agent (Miao et al. 2026) | tools from papers | MCP agents with tools validated, then locked | via wrapped tools (e.g. TISSUE) | – | tool validation | – | – | – | – | locked tools |
| **NEXUS-Agent** | spatial, 11 technologies | fixed graph; deterministic routing; LLM optional and off the claim path | ECE per confidence (Table 9) | random lists, shuffled coordinates, null runs (Tables 10, 20) | statistical Critic, not an LLM | stored bundle per claim | review queue, gated retraining | permissions, kill switch, audit | 66 datasets vs baselines | deterministic without LLM |

**Agent benchmarks.** SpatialBench (Workman et al. 2025): 146 problems with deterministic graders on five platforms; base harness 20–38% across frontier models, Claude Code harness 48%, best agent 62%. SpatialBench-Long: best 8 of 72 runs. scBench: 29–53% across eight models on 394 single-cell problems. BixBench: about 17–21% on open-answer bioinformatics questions. These grade recovery of known answers; none measures false discoveries on null data or calibration. NEXUS-Agent has not been evaluated on them: its fixed graph does not answer free-form questions, and the full SpatialBench set is withheld.

## Supplementary Table 20 | Does Critic stop runs on data with nothing in it?

`examples_out/comparison_null_before_fix.json` and `examples_out/comparison_null.json`. Experiment D (3,000 cells, seed 0) on six datasets as measured and under two nulls built after subsampling (`benchmark/comparison.py::make_null`): *shuffled coordinates* permutes cell positions, so expression and cell types are intact but spatial structure is gone; *permuted genes* permutes each gene's values across cells independently, so per-gene distributions are intact but co-expression, cell types and niches are gone. Published labels are dropped from the null data. "Critic verdicts" lists every Critic decision in the run in order; a veto returns the work to the producing agent, which recomputes it. *Before fix*: Critic thresholded only the confidence of the last claim producer and treated the spatial-structure test as advisory. *After fix*: Critic gates every producer's confidence, and a failed null test withholds the claims it governs (no expression structure: all expression-derived claims; no spatial structure: niches and signalling, with pathways tested on expression clusters instead); a run with every producer withheld is escalated. "Cell types reported" and "niches reported" count runs that passed with those claims in the report.

### 20a | Summary by condition

{null_summary}

### 20b | Every run, after the fix

{null_runs}
---

## Supplementary Note 7 — 38 further datasets, and image with expression at spot level

**Datasets.** To test whether the results above hold beyond the 28 datasets they were developed on, we added 38 datasets that were not used to develop the controls, the Critic or its thresholds (Supplementary Table 1). Seventeen of their 30 labelled sections were later in the development split used to choose the niche spatial weight and annotation score floor and to fit the niche confidence (Online Methods, Supplementary Note 9); the main text reports the 13 held-out sections separately.

- *22 CELLxGENE Discover datasets* (`scripts/fetch_platform_datasets.py`, pinned asset identifiers in `CELLXGENE`): Slide-seqV2 human lymph node with melanoma, liver metastasis, kidney and aorta, mouse ovary and mouse embryo; MERFISH mouse brain ageing (slice 2) and motor cortex (mouse 1, slice 153); and 14 Visium sections (human breast TNBC and IDC, colorectal cancer, thymus, fetal lung, skeletal muscle, spleen, infarcted heart, skin, decidua and bronchus; mouse liver, colon and thymus). Counts were taken from `raw.X` where present, genes renamed to symbols, and Visium spots restricted to tissue. Fourteen are labelled. For Slide-seq and MERFISH the label is the authors' cell type in Cell Ontology terms, mapped to the marker database's classes by whole-word rules (`comparison.py::ontology_types`; "malignant cell" must not match "T cell") and kept only where the tissue's candidate types can name the class (`label_map_for`). For Visium the label is the authors' region annotation; a Visium spot's `cell_type` in CELLxGENE is a deconvolution result, so it is not used as truth.
- *16 sections from the STORM benchmark* (Xiang et al. 2026, arXiv 2604.03630): the eight Zurich tertiary lymphoid structure (TLS) Visium FFPE sections, three kidney (KC1–3) and five lung (LC1–5) cancer, with pathologist annotations (Zenodo 14620362); and the eight annotated HER2-positive breast tumour sections A1–H1 profiled with the original Spatial Transcriptomics arrays (Andersson et al. 2021, Zenodo 3957257; TLS data: Dawo, Nonchev & Silina 2025). STORM's own weights and code are not public, so we use its data, not its model.

Spots without an annotation ("unassigned", "undetermined", empty) are excluded from scoring in Experiment A (`MISSING_LABELS`) but kept in the analysis; previously such spots counted as a class.

**Spot-level Vision.** Public Visium-family data come with the tissue image and Space Ranger's scale factors, which place each spot in the image. When an expression file carries them and a spot is at least 8 pixels across in the supplied image, Vision does not segment: it takes the largest of full-resolution, high- or low-resolution scale at which the spots fit the image (`vision/spots.py`), crops a square patch circumscribing each spot (edge-padded at borders) and embeds it with OmiCLIP. The record's id is the spot barcode, and Analyst aligns morphology and expression by barcode rather than by row order. The spot's confidence is the share of the patch that is tissue under an Otsu mask whose background side is taken from the image border. The HER2+ ST sections have no Space Ranger output; their scale factors were built from the published pixel coordinates (spot diameter half the median spot spacing). Vision now reads the expression file to find the spots, a widening of its data permissions recorded in the agent register.

**Registration check.** Before using an image, the benchmark compares the tissue fraction under the spots with that of the whole image and of the spot pattern shifted at random (5 shifts); a section counts as registered if the spots' fraction exceeds the larger of the two by 0.1. All 25 sections used here passed; one further 10x section (CytAssist fresh-frozen mouse brain) was excluded because no scale fitted its image.

**Experiment M — image niches** (`comparison.py::image_niches`, `run_comparison.py --experiments M`). Per section: the 50 leading expression principal components; the OmiCLIP embedding of each spot's patch, reduced to 50 principal components; and both, each block z-scored. Each feature set is clustered by the NEXUS niche method (Louvain, spatial weight 0) and by k-means given the true number of regions, and scored by ARI against the published regions on annotated spots. Visium sets: up to 2,000 spots; STORM sections: all spots; 3 seeds each (at full size only the clustering seed differs). Embeddings are cached per dataset.

**End to end with the image.** Experiment D with `--image` puts the tissue image beside the expression file, so Vision runs in spot mode and Analyst fuses the two with the untrained fixed-seed fusion network (claims provisional). Recorded additionally: Vision's confidence, the agreement of the two modalities' neighbourhoods, and the ARI of Analyst's fused spatial domains and Spatial's niches against the published regions. Each image run is paired with an expression-only run on the same spots (same dataset, same subsample seed), so the two columns of Supplementary Table 26 compare two full runs. Up to 3,000 spots, CPU. The pipeline is deterministic given its input: two HER2+ sections run a second time gave identical verdicts, confidences, niches and ARIs (Supplementary Table 26b). Sections with at most 3,000 spots were therefore run once; the six TLS sections with more (KC1, KC3, LC1–LC4) were subsampled with seeds 0, 1 and 2.

**A gap the image runs exposed.** With an image, Analyst's expression-structure test (main text) was not run, because the fused path bypassed the code that ran it; a permuted-gene sample with an image would not have been withheld. The fused path now runs the same test, on the raw counts, before normalization (`tests/test_analyst.py::test_fused_path_runs_the_expression_null_control`). The image results below were produced after the fix.

**Caveats.**
- STORM reports ARI 0.40 (kidney) and 0.60 (lung) for its embedding and 0.32 and 0.49 for OmiCLIP, k-means against the annotations; we do not know whether unannotated spots were scored, so the comparison with Supplementary Table 25 is indicative only.
- On the fluorescence Visium section the Otsu mask finds nuclei rather than tissue (6% of the image), so Vision's tissue-fraction confidence is 0.19 although the image is registered; this is a limitation of the confidence, not of the alignment.
- Skeletal muscle failed QC on every run (median mitochondrial fraction 36%; 90% of spots above the 20% cutoff), and the infarcted heart was flagged (median 26.5%). A fixed mitochondrial cutoff is wrong for these tissues.

## Supplementary Table 21 | Niches vs published labels on the added datasets (mean ± s.d.)

`examples_out/comparison_cellxgene.json` (14 labelled CELLxGENE datasets; 2,000 cells × 3 seeds) and `examples_out/comparison_storm_sets.json` (16 STORM sections; all spots, 3 seeds). Unannotated spots are not scored.

### 21a | CELLxGENE

{niche_table("comparison_cellxgene.json")}

### 21b | STORM benchmark sections

{niche_table("comparison_storm_sets.json")}

## Supplementary Table 22 | Cell typing on the added CELLxGENE datasets (2,000 cells, mean over seeds)

`examples_out/comparison_cellxgene.json`. Seven datasets whose labels map to classes the tissue's marker list can name (Supplementary Note 7).

{cell_typing_table("comparison_cellxgene.json")}

## Supplementary Table 23 | Enrichment false positives on the added CELLxGENE datasets

`examples_out/comparison_enrichment.json`; as Supplementary Table 10.

{table(ENRICHMENT_HEADER, enrichment_rows(cellxgene=True))}

## Supplementary Table 24 | End to end with nulls on the 22 CELLxGENE datasets (final Critic)

`examples_out/comparison_cellxgene_e2e_0.json` … `_5.json` (one file per worker). Experiment D, 3,000 cells, seed 0, as measured and under both nulls; definitions as in Supplementary Table 20.

### 24a | Summary by condition

{ext_null_summary}

### 24b | Every run

{ext_null_runs}

## Supplementary Table 25 | Niches from expression, image and both (ARI against published regions)

`examples_out/comparison_image_niches.json` (9 labelled Visium sets; 2,000 spots × 3 seeds) and `examples_out/comparison_storm_sets.json` (16 STORM sections; all spots × 3 seeds). Image features are OmiCLIP embeddings of the patch under each spot. "Tissue" gives the registration check: tissue fraction under the spots, in the whole image and under randomly shifted spots.

### 25a | Means by cohort

{img_summary}

### 25b | Every section (mean ± s.d. over 3 seeds)

At full size the seed changes only the clustering. Expression clustering gave the same result for every seed on the STORM sections; clustering on image features did not on some (tls_kidney_kc1: s.d. 0.13 on image features alone, tls_lung_lc3: 0.19 combined with expression, both with NEXUS niches). The nine Visium sections are subsampled to 2,000 spots per seed, so their s.d. also reflects the subsample.

{img_rows}

## Supplementary Table 26 | End to end with the tissue image beside the expression-only run

### 26a | Image run and expression-only run on the same spots

Image runs: `examples_out/e2e_image_visium.json`, `e2e_image_storm.json` (seed 0), `e2e_image_storm_seeds12.json` (seeds 1–2). Expression-only runs: `e2e_expr_visium.json`, `e2e_expr_storm.json`, `e2e_expr_storm_seeds12.json`. Up to 3,000 spots; mean ± s.d. over seeds for the six subsampled TLS sections, one run otherwise (Supplementary Table 26b). Each image run is paired with the expression-only run of the same seed. Expression-only runs have no fused domains, so their region output is Spatial's niches; Spatial uses expression only, and its niches and their ARI were identical in the two runs of every pair. Fused claims come from the untrained fusion network and are provisional.

{image_e2e_table()}

### 26b | Determinism: the same input run twice

`examples_out/e2e_determinism_check.json` against the seed-0 runs of Table 26a. Image runs, all spots (fewer than 3,000).

{determinism_table()}

## Supplementary Note 8 — Training the fusion network on HEST-1k

**Why.** Every fused result above comes from the fixed-seed, untrained fusion network, which mixes morphology and expression through random weights. We asked whether training it would make fused spatial domains better than expression alone, and whether its confidence would then deserve to pass claims.

**Data** (`scripts/prepare_hest.py`, selection and reasons in `data/hest_pretrain/manifest.csv`). HEST-1k (Jaume et al. 2024) pairs 1,276 whole-slide H&E images with spatial expression. We kept capture-spot samples only (Visium and Spatial Transcriptomics; 122 Xenium and Visium HD samples are cells or bins and need per-cell handling); excluded every study and 10x sample that our benchmark scores on, or may be a relative of (91 samples: the HER2-positive ST study, the source of the CELLxGENE colorectal set, the likely source of the bronchus set, and 10x samples matching the Squidpy and 10x benchmark sections); and capped each study at 24 samples, two very large studies (an ALS spinal-cord atlas and a mouse brain atlas) at 24 whatever the cap. This gave 734 samples, 731 after skipping three targeted panels (under 5,000 genes): 91 studies, 24 organs, 502 human and 229 mouse samples, 544 Visium and 187 ST. One kept study is related to a test cohort and is flagged in the manifest: a renal-cell-cancer TLS study, a different cohort from the Zurich TLS kidney sections but the same kind of structure. The patch under each spot is embedded twice with OmiCLIP (full resolution, and shrunk to the spot's size in a 2,000-pixel hires image, which is what Vision meets in the benchmark); the slides (1.1 TB) are not kept. A first run used 607 samples (24 per study); raising the cap to 1,000 for all but the two large studies added 124 samples, mostly breast, skin, bowel, heart and lung.

**What failed first, and why.** The first network reached a held-out error of 2.04 against 0.82 for the neighbour average: it learned less than averaging a spot's neighbours. Three causes, each found by a check rather than by tuning:

- *Sections dominated the targets.* Most of the variance in a spot's features was the section it came from (batch, preservation, scanner). Each section's mean features are now subtracted before the network and added back to its outputs, the section mean becomes a baseline, and Critic's SHAP passes the section mean to a network that centres.
- *Image features were nearly constant within a section.* Within-section standard deviations of the OmiCLIP features were about 0.01, against 0.4–1.95 for the expression components, so the network could ignore the image. Inputs are now scaled per feature by their within-section standard deviation (stored with the network), and a hidden modality is replaced by a learned marker rather than zeros, which after centring is indistinguishable from an average spot.
- *A scale bug.* The per-feature target scale was reduced to a single number, so features with small variance contributed almost nothing to the loss. Fixed and covered by a test; the first two networks are discarded.

**Results** (Supplementary Tables 27 and 28). After the fixes, the network beats both baselines on held-out studies, but by 1.3% (v3) and 0.2% (v4) over the neighbour average. The contrastive variant (v5) learned to match image and expression in the training studies but not in held-out ones and failed the baseline check. On the 25 labelled image sections, Analyst-style domains from the trained networks matched expression alone on average; they helped on TLS sections, where the kidney gain may reflect the related training cohort, and lowered ARI on the other Visium sections. Their confidence tracked accuracy less well than expression's. No trained network is deployed: the default remains the fixed-seed network, fused claims are provisional whichever network is configured, and expression-only analysis is the recommended path.

**Caveats.** One seed per run; 25 sections, eight of them small ST sections; domains are scored from Analyst's clustering on at most 3,000 spots per section, not from full end-to-end runs; the network's architecture and size were fixed by the design specification and not searched.

## Supplementary Table 27 | Fusion pretraining runs against their baselines

`examples_out/fusion_hest_v3.json`, `fusion_hest_v4.json`, `fusion_hest_v5_contrastive.json` (logs alongside). Held-out error: mean squared error of the hidden features, each standardized per feature, on 11 studies held out whole; the two baselines are computed on the same masked spots. A run passes only if it is below both. The best epoch is the lowest held-out error (v5: lowest error + contrastive loss). Retrieval: the share of held-out spots whose image-only embedding is closest to their own expression-only embedding among 361 spots. Training on one 48 GB partition of an NVIDIA RTX PRO 6000 GPU.

{fusion_training_table()}

## Supplementary Table 28 | Spatial domains from expression, the untrained and the trained fusion networks

`examples_out/fusion_domains_eval_v3.json`, `fusion_domains_eval_v4.json`, `fusion_domains_eval_v5.json`, from `scripts/eval_fusion_domains.py`. The 25 labelled image sections of Supplementary Table 25, at most 3,000 spots (seed 0), unannotated spots excluded from scoring. Each representation of the same spots is clustered as Analyst does (Louvain over BANKSY-style features on the spatial graph, `analyst/domains.py`) and, for comparison, by the k-means with silhouette-chosen *k* it replaced. "Expression" is the spots' principal components; "untrained fusion" is the fixed-seed network used in Supplementary Table 26.

### 28a | Mean ARI by cohort

{fusion_cohorts}

### 28b | Does confidence track accuracy? (Louvain, across the 25 sections)

{fusion_confidence}

### 28c | Every section: ARI (number of domains), Louvain

{fusion_sections}

## Supplementary Note 9 — Calibrating niche confidence, and choosing the niche weight with the gate in the objective

**Why.** After the niche spatial weight was set to 0.2 (Online Methods), niches agreed better with published labels, but Spatial's confidence — the share of a cell's six spatial neighbours in its niche — fell, and Critic escalated real MERFISH runs whose niches were 75–96% pure (confidence 0.35–0.39 against the 0.4 veto line). That confidence had never been checked against accuracy. Two questions followed: what is a niche call's chance of being right, and which weight should be used when "runs not sent to review" is part of the goal?

**Definitions** (`scripts/calibrate_niches.py`). A cell's niche call is *right* when its published label is the majority label of its niche (niche purity, the per-cell reading of a clustering). Three label-free measures may predict it: neighbour agreement (Laplace-smoothed, (same + 1)/(neighbours + 2)); the cell's centroid margin, (d_other − d_own)/(d_other + d_own) between its niche's centroid and the nearest other one in feature space; and its niche's bootstrap stability. The calibrated confidence is a logistic model of the three, each dataset weighted equally. A run *passes the gate* when it is spatially structured (coherence beats shuffled coordinates by the required margin) and its mean confidence is at least 0.4; a shuffled-coordinate copy of every run, compared with a second shuffle, tests whether the structure test is fooled.

**Selection rule** (recorded in `examples_out/tuning_choices.json` before any run): a weight is admissible when no shuffled-coordinate run is called structured and at least 90% of real runs pass the gate with the calibrated confidence; among admissible weights, the highest mean ARI wins. On the development split each dataset's gate uses a model fitted without its cohort (leave one cohort out, LOCO). Candidates: 0, 0.1, 0.2, 0.3, 0.5, 0.8; 3,000 cells × 3 seeds.

**Result.** Only weight 0 was admissible (Table 29a): every other weight let a shuffled section pass the structure test at least once (at 0.2: 5 of 63 runs; two HER2 sections, the Slide-seqV2 aorta and a TLS kidney section). Its mean ARI (0.303) was within 0.002 of 0.2's. The held-out split was then scored once at 0 and 0.2 (Table 29b): ARI 0.373 against 0.382, no shuffled run called structured at 0 against 3 of 48 at 0.2, and per-cell ECE fell from 0.23 to 0.12 with the calibrated confidence. Weight 0 was deployed: niches are clustered on expression alone, and only the structure test, which compares niche coherence with shuffled coordinates, makes them spatial. Analyst's fused domains keep weight 0.2.

**What the calibration does not do.** The model's coefficients are small (Table 29d), so the calibrated confidence spans about 0.56–0.73 whatever the data, and real-run means were 0.65–0.68 where niche purity ranged 0.31–0.96. It corrects the level of the confidence, not its ordering: within a dataset it ranks right and wrong calls only modestly better than chance (AUC about 0.6; Table 29d), and across runs it does not track purity — the deployed model's run means had Spearman correlation 0.18 with purity on the development split and 0.09 on the held-out split, no better than raw agreement (0.15 and −0.18). The leave-one-cohort-out models behind the development gate were even anti-correlated with purity (−0.83, Table 29a), because a model fitted without a cohort misplaces that cohort's level; this affects only the gate estimate on the development split, not the deployed model. Its floor is above Critic's veto line, so Spatial can no longer be vetoed on confidence; unstructured niches are withheld by the structure test instead. A run-level accuracy signal for niches is still missing.

**Caveats.** This was the third use of the held-out split for niche settings (after the weight and resolution choice and its confirmation), so it is no longer untouched. Real Moffitt MERFISH sits at the structure test's margin: at 3,000 cells it failed the test in all three calibration runs at both weights, but passed it in the end-to-end run (Supplementary Table 11), whose cells pass QC first.

## Supplementary Table 29 | Niche confidence calibration and the choice of niche weight

`examples_out/niche_calib_fit.json` (development split, 21 labelled datasets) and `examples_out/niche_calib_eval.json` (held-out split, 16 labelled datasets; 29 unlabelled datasets, gate only), from `scripts/calibrate_niches.py`; per-cell arrays in `niche_calib_*.npz`. 3,000 cells × 3 seeds. "Gate pass": structured and mean confidence ≥ 0.4. Run-level error: mean over runs of |mean confidence − niche purity|.

### 29a | Development split, every candidate weight

{calib_dev}

### 29b | Held-out and unlabelled datasets, scored once after the choice

{calib_later}

### 29c | Per dataset at the chosen weight

{calib_per}

### 29d | The deployed model (`analysis/spatial_domains.py::NICHE_CALIBRATION`)

{calib_model}

---

## Supplementary Note 10 — Depth-only nulls, matched gene lists and literature support: three corrections

Tables 10, 11, 20, 23, 24 and 26 were produced before the corrections described here. They are kept as the record of what the earlier tests showed. Tables 30–34 describe the current system.

**Depth-only nulls.** Every cell is a Poisson draw from one pooled profile at its own sequencing depth and position, so there is one population and only depth varies. Permuting genes also destroys depth, and shuffling coordinates destroys everything spatial, so neither earlier null could show this failure. On 14 datasets, 7 depth-only runs passed Critic: 5 reported niches and signalling, and 2 reported 303 and 94 pathways. Of the 7 escalated, only 1 was stopped by the expression-structure test; 6 were stopped by a placeholder confidence Biology returned when it had no markers. Both structure tests now compare with depth-matched controls (Online Methods).

**How the settings were chosen.** The first settings, chosen on the development split, stopped every depth-only run there and on the held-out split, but let 3 of 29 runs on the unlabelled datasets through (mouse colon, kidney and thymus Visium, where near-empty spots put very different depths in one stratum). The revision (strata of 20 cells, depth-normalized values, ratio at least 1.27) was made after every split had been seen. Table 30 therefore reports random draws (seeds 10 and 11) not used for either choice; the datasets themselves are not new.

**Matched gene lists.** The earlier experiment drew random lists from the annotated measured genes, which is NEXUS-Agent's own background, so its test could not fail by construction. Real markers are well-detected genes. Lists of random genes matched to the detection of each dataset's real markers were called enriched about 30% of the time by the unweighted test (Table 31). The weighted test was designed after seeing this on the development split, and its rule was not recorded beforehand.

**The gate.** In 188 saved runs, 10 had been vetoed and none recovered, because a retry repeated the same calculation. A vetoed Analyst now retries with broad cell classes, a vetoed Spatial with coarser niches, and a retry that changes nothing escalates at once. Cell-type calls below 0.4 are withheld one by one but still count towards the run's confidence, and unnamed cells no longer do. No Spatial or Biology output fell below the veto line on any of the 66 real datasets, so in practice the confidence veto still acts on Analyst alone; the other two are governed by the structure tests.

**Literature.** Until this correction the literature index was empty, and no exported claim carried a citation. The index now holds {load("literature_support.json")["n_passages"]:,} PubMed abstracts drawn from {literature_read()} in an evenly spaced sample of the 2026 baseline, selected for naming a marker gene or a pathway and never for naming a gene and a cell type together. Each real claim (a cell type with three of its own markers; a pathway with five of its own genes) was paired with a mismatched one, with genes from elsewhere. The rule then specified, cosine similarity of at least 0.75, cited every mismatched claim. A citation now also needs one sentence naming the call and one of the genes it rests on, with a similarity threshold calibrated on half the subjects and scored on the other half (Table 34). This is co-mention, not entailment: one in ten mismatched cell-type claims still gets a citation, and a sentence saying that a gene is absent from a cell type would qualify.

---

## Supplementary Table 30 | Structure tests on real data and three nulls (66 datasets, two unused seeds)

`examples_out/null_tests_validation_*.json`.

{structure_validation_table()}

## Supplementary Table 31 | Enrichment on function-free gene lists, by how the lists were drawn (66 datasets)

`examples_out/enrichment_null_*.json`. Share of lists with any KEGG term at FDR < 0.05, mean over datasets.

{design_enrichment_table()}

## Supplementary Table 32 | Whole runs on real data and three nulls (66 datasets)

`examples_out/gate_validation.json`. At most 3,000 cells, seed 0, expression only.

{gate_summary}

## Supplementary Table 33 | Every real-data run in Table 32

{gate_runs}

## Supplementary Table 34 | Which citation rule separates real from mismatched claims

`examples_out/literature_support.json`, test half of subjects.

{literature_table()}
"""
    (Path(__file__).parent / "supplementary_information.md").write_text(doc)
    print("wrote paper/supplementary_information.md")


if __name__ == "__main__":
    main()
