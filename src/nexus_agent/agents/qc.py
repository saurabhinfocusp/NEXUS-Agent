"""QC Agent (Constitution Art. III §4: specialist agents beyond the
original four may be added without amending the Constitution, provided
they respect §§1-3).

Raw-data quality gate that runs before Vision/Analyst, not a biological-
claim producer -- so unlike Spatial/Biology it does **not** route through
Critic (mirrors Coordinator, which also isn't Critic-reviewed). Computes:

- Expression-side QC via Scanpy `sc.pp.calculate_qc_metrics` (total_counts,
  n_genes_by_counts, pct_counts_mt) -- this is what a real FASTQ->counts
  pipeline's own QC (STARsolo/Cell Ranger metrics) would normally feed;
  this repo never ingests raw FASTQ, only count matrices/.h5ad (see
  CLAUDE.md's tooling-scope note), so Scanpy's own QC metrics are the
  practical equivalent here.
- Image-side QC via scikit-image (already a dependency): Laplacian-variance
  focus/blur score plus an Otsu-threshold tissue-coverage fraction, as the
  practical equivalent of "QC visualization" for a histology tile.

When neither `image_uri` nor `expression_uri` is set, this falls back to
the Phase 0/1 stub convention shared by every other node: a fixed default
verdict, confidence resolved via `resolve_stub_confidence` so tests can
still exercise the fail/flag/pass routing without real data.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from pydantic import BaseModel

from nexus_agent.agents.common import build_envelope, resolve_stub_confidence
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName
from nexus_agent.shared.versioning import stamp

logger = logging.getLogger(__name__)

# New Phase-N engineering values (Article XII does not name QC thresholds),
# same disclosure convention as agents/critic.py's VETO/ESCALATE thresholds.
# Expression QC scores the *share of cells that pass* per-cell filters, not
# a sample mean: mean mitochondrial % ~16 is ordinary for brain Visium (the
# old `1 - mean_mt/20` score rejected the 10x mouse-brain showcase), and a
# fixed 200-count minimum rejects imaging panels and Slide-seq beads, whose
# cells carry tens to hundreds of transcripts. A cell fails if its
# mitochondrial share exceeds QC_MAX_MT_PCT, if it has fewer than
# QC_MIN_COUNTS_PER_CELL counts (10x Xenium's own floor), or if its log
# counts are more than QC_COUNT_MADS median absolute deviations below the
# sample median (the sc-best-practices outlier rule) -- relative, so it
# adapts to the platform. Measured on 12 public samples across MERFISH,
# seqFISH, Slide-seqV2, Xenium, Visium and Targeted Visium: 84-100% of cells
# pass; a copy of a Visium sample with counts divided by 300 passes 0.7%.
QC_MIN_COUNTS_PER_CELL = 10.0
QC_COUNT_MADS = 5.0
QC_MAX_MT_PCT = 20.0
QC_MIN_FOCUS_SCORE = 1e-3

QC_FAIL_CONFIDENCE_THRESHOLD = 0.3
QC_FLAG_CONFIDENCE_THRESHOLD = 0.6


class QCReport(BaseModel):
    """QC agent's output contract: raw metrics plus the bucketed verdict
    the new `_qc_router` (graph/build.py) reads.
    """

    total_counts_mean: float | None = None
    n_genes_by_counts_mean: float | None = None
    pct_counts_mt_mean: float | None = None
    cells_passing_fraction: float | None = None
    image_focus_score: float | None = None
    image_tissue_coverage_fraction: float | None = None
    qc_plot_uri: str | None = None
    qc_verdict: Literal["pass", "flag", "fail"]


def _verdict_for(confidence: float) -> Literal["pass", "flag", "fail"]:
    if confidence < QC_FAIL_CONFIDENCE_THRESHOLD:
        return "fail"
    if confidence < QC_FLAG_CONFIDENCE_THRESHOLD:
        return "flag"
    return "pass"


def _render_qc_plot(adata) -> bytes:
    """A matplotlib violin/histogram QC plot -- the practical equivalent of
    "QC visualization" -- pushed to object storage the same way Critic
    pushes Grad-CAM++ heatmaps (`xai/claims_evidence.py`), so it's a
    first-class artifact rather than a log line.
    """
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].hist(adata.obs["total_counts"], bins=20)
    axes[0].set_title("total_counts")
    axes[1].hist(adata.obs["pct_counts_mt"], bins=20)
    axes[1].set_title("pct_counts_mt")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def _expression_qc(expression_uri: str):
    """Real expression-side QC via Scanpy. Returns (metrics dict, quality
    score in [0, 1], the QC-annotated AnnData for plotting).
    """
    from nexus_agent.data.object_store import get_anndata

    adata = get_anndata(expression_uri)
    metrics, passing = expression_qc_metrics(adata)
    return metrics, float(passing.mean()) if len(passing) else 0.0, adata


def expression_qc_metrics(adata):
    """Scanpy QC metrics on `adata` (in place) plus each cell's pass/fail
    under the per-cell filters above. Returns (metrics dict, bool array)."""
    import scanpy as sc

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    counts = adata.obs["total_counts"].to_numpy(dtype=float)
    log_counts = np.log1p(counts)
    median = float(np.median(log_counts)) if len(counts) else 0.0
    mad = float(np.median(np.abs(log_counts - median))) if len(counts) else 0.0
    passing = (
        (counts >= QC_MIN_COUNTS_PER_CELL)
        & (log_counts >= median - QC_COUNT_MADS * mad)
        & (adata.obs["pct_counts_mt"].to_numpy(dtype=float) <= QC_MAX_MT_PCT)
    )
    metrics = {
        "total_counts_mean": float(counts.mean()) if len(counts) else 0.0,
        "n_genes_by_counts_mean": float(adata.obs["n_genes_by_counts"].mean()),
        "pct_counts_mt_mean": float(adata.obs["pct_counts_mt"].mean()),
        "cells_passing_fraction": float(passing.mean()) if len(passing) else 0.0,
    }
    return metrics, passing


def _image_qc(image_uri: str):
    """Real image-side QC via scikit-image. Returns (metrics dict, quality
    score in [0, 1]).
    """
    from nexus_agent.data.object_store import get_array

    return image_qc_metrics(get_array(image_uri))


def image_qc_metrics(image):
    """Laplacian-variance focus score and Otsu tissue coverage of an image
    array (grey or RGB). Returns (metrics dict, quality score in [0, 1])."""
    from skimage.color import rgb2gray
    from skimage.filters import laplace, threshold_otsu

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]
    gray = rgb2gray(image) if image.ndim == 3 else image.astype(float)
    focus_score = float(laplace(gray).var())
    try:
        threshold = threshold_otsu(gray)
        # Fluorescence: tissue is the bright side. Brightfield (H&E): the
        # slide background is bright and tissue dark. The image border is
        # mostly background either way, so it decides which side is tissue.
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        tissue = gray < threshold if np.median(border) > threshold else gray > threshold
        coverage = float(tissue.mean())
    except ValueError:
        # Otsu needs at least two distinct intensities; a flat/blank image
        # has zero tissue coverage by construction.
        coverage = 0.0

    score = 1.0 if focus_score >= QC_MIN_FOCUS_SCORE else focus_score / QC_MIN_FOCUS_SCORE
    score = max(0.0, min(1.0, score))

    metrics = {"image_focus_score": focus_score, "image_tissue_coverage_fraction": coverage}
    return metrics, score


def qc_node(state: RunState) -> dict:
    plan = state["subtask_plan"]
    next_specialist = (
        AgentName.VISION if AgentName.VISION in plan else (AgentName.ANALYST if AgentName.ANALYST in plan else AgentName.CRITIC)
    )

    image_uri = state.get("image_uri")
    expression_uri = state.get("expression_uri")

    report_kwargs: dict = {}
    scores: list[float] = []
    reasoning: list[str] = []
    qc_plot_uri: str | None = None

    if expression_uri:
        expr_metrics, expr_score, adata = _expression_qc(expression_uri)
        report_kwargs.update(expr_metrics)
        scores.append(expr_score)
        reasoning.append(
            f"expression QC via Scanpy calculate_qc_metrics on {expression_uri}: {expr_score:.0%} of cells pass "
            f"(>= {QC_MIN_COUNTS_PER_CELL:g} counts, log counts within {QC_COUNT_MADS:g} MADs below the median, "
            f"<= {QC_MAX_MT_PCT:g}% mitochondrial) -> score={expr_score:.2f}"
        )
        try:
            from nexus_agent.data.object_store import put_bytes

            qc_plot_uri = put_bytes(
                f"qc/{state['run_id']}/{state['task_id']}/qc_plot.png", _render_qc_plot(adata)
            )
        except Exception:
            logger.warning("could not render/upload the QC plot for run %s", state["run_id"], exc_info=True)
            qc_plot_uri = None  # best-effort artifact; never blocks the QC verdict

    if image_uri:
        image_metrics, image_score = _image_qc(image_uri)
        report_kwargs.update(image_metrics)
        scores.append(image_score)
        reasoning.append(
            f"image QC via Laplacian-variance focus + Otsu tissue coverage on {image_uri} -> score={image_score:.2f}"
        )

    if scores:
        confidence = min(scores)
    else:
        confidence, stub_reasoning = resolve_stub_confidence(state, AgentName.QC, default=0.9, retry_confidence=0.9)
        reasoning.extend(stub_reasoning)

    verdict = _verdict_for(confidence)
    report = QCReport(qc_verdict=verdict, qc_plot_uri=qc_plot_uri, **report_kwargs)
    # `fail` escalates straight to human_review (Art. III §2 doesn't bind QC
    # -- it's a raw-data gate, not a biological claim), matching what
    # `_qc_router` (graph/build.py) actually does with this verdict.
    to_agent = AgentName.HUMAN_REVIEW if verdict == "fail" else next_specialist

    envelope = build_envelope(
        state,
        from_agent=AgentName.QC,
        to_agent=to_agent,
        payload={
            "component_version": stamp(AgentName.QC).model_dump(mode="json"),
            "qc_report": report.model_dump(mode="json"),
            "reasoning": reasoning,
        },
        confidence=confidence,
    )
    return {"history": [envelope], "qc_verdict": verdict}
