"""Spatial Transcriptomics Agent (Constitution Art. III §4, Art. V §1).

Runs after Analyst, on an opt-in basis (`AnalyticalGoal.run_spatial_analysis`).
Reuses `analyst/ingestion.py::spatial_knn_graph` -- the same k-NN graph
Analyst builds, one graph per tissue section (`analysis/sections.py`) -- and
on it:

- finds spatial domains ("niches") from expression plus neighbourhood
  expression, with the count chosen by silhouette, bootstrap stability per
  niche and a shuffled-coordinate control (`analysis/spatial_domains.py`);
- characterizes each niche: Squidpy `nhood_enrichment` (self-enrichment and
  which niches border which), `co_occurrence` (single-section samples),
  Wilcoxon marker genes with bootstrap stability (`analysis/markers.py`),
  a marker-based identity (`analysis/annotation.py`) and its composition of
  Analyst's cell types;
- ranks spatially variable genes by Moran's I (`spatial_autocorr`);
- tests ligand-receptor signalling between adjacent niches
  (`analysis/communication.py`, network-dependent, best effort);
- renders a niche/gene map to the object store (best effort).

Per-cell claims (niche label, confidence = the calibrated chance that the
niche call is right, from neighbour agreement, margin and niche stability:
`analysis/spatial_domains.py::niche_confidence`) stay the evidence unit; the niche-level results go in
`payload["analysis"]`, which `report/findings.py` builds the report around.

Unlike QC, Spatial *is* a biological-claim producer (Art. III §2: a new
specialist may never bypass Critic with a final biological claim), so its
output routes through Critic exactly like Vision/Analyst claims do today.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nexus_agent.agents.common import build_envelope, is_retry_after_veto, resolve_stub_confidence
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName
from nexus_agent.shared.versioning import stamp

logger = logging.getLogger(__name__)


class SpatialClaim(BaseModel):
    """Spatial agent's per-cell output contract: which niche/domain a cell
    was assigned to, plus the Squidpy statistic(s) supporting that
    assignment.
    """

    cell_id: str
    niche_label: str
    supporting_stat: dict
    confidence: float = Field(ge=0.0, le=1.0)


def _stub_claim() -> SpatialClaim:
    return SpatialClaim(
        cell_id="stub-cell-0",
        niche_label="stub-niche-0",
        supporting_stat={"stub": True},
        confidence=0.5,
    )


def _last_message_from(state: RunState, agent: AgentName):
    return next((m for m in reversed(state["history"]) if m.from_agent == agent), None)


def _prepare_adata(state: RunState, expression_uri: str):
    """Fetch + normalize + spatial-graph the same way Analyst's real path
    does (Art. V §1), so Spatial's niche/domain stats are computed over the
    identical graph, not a second divergent one.
    """
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
    from nexus_agent.data.object_store import get_anndata

    adata = get_anndata(expression_uri)
    normalize(adata)

    if "spatial" not in adata.obsm:
        vision_message = _last_message_from(state, AgentName.VISION)
        if vision_message is not None:
            cells = vision_message.payload.get("cells", [])
            if cells and len(cells) == adata.n_obs:
                adata.obsm["spatial"] = np.array([cell["centroid_xy"] for cell in cells])
            elif cells:
                # Same real-world mismatch agents/analyst.py guards against: Vision's
                # segmented cell count and the expression matrix's own spot/cell count
                # come from independent modalities and essentially never coincide
                # without real cross-modal registration (Art. XII §1) -- fail with an
                # actionable message instead of crashing inside AnnData's own
                # dimension check on the obsm assignment below.
                raise ValueError(
                    f"expression data at {expression_uri!r} has no obsm['spatial'] and its "
                    f"{adata.n_obs} cell(s)/spot(s) don't match Vision's {len(cells)} "
                    "segmented cell(s), so per-cell spatial coordinates can't be inferred "
                    "from Vision's centroids. Use a spatially-resolved expression file "
                    "that already carries its own obsm['spatial'] (Visium/MERFISH/Xenium), "
                    "or an image/expression pair with a matching cell count."
                )

    if "spatial" not in adata.obsm:
        # Expression-only and no coordinates of its own (a dissociated
        # scRNA-seq matrix): there is no tissue geometry to compute niches,
        # co-occurrence or Moran's I over, so a spatial analysis was asked of
        # data that can't support one.
        raise ValueError(
            f"spatial analysis was requested but expression data at {expression_uri!r} has no "
            "obsm['spatial'] coordinates and no image was segmented to take them from. Use a "
            "spatially-resolved expression file (Visium/MERFISH/Xenium), add the matching image, "
            "or run without run_spatial_analysis."
        )

    spatial_knn_graph(adata)
    return adata


# Moran's I is computed for every gene detected in at least this share of
# observations -- genes seen in a handful of spots have no spatial pattern to
# measure -- and the strongest are reported. Analytic p-values (no
# permutations) keep this to seconds even over thousands of genes. New
# engineering values, not Article XII numbers.
MORAN_MIN_EXPRESSED_FRACTION = 0.10
N_TOP_MORAN_GENES = 10


def _moran_candidate_genes(adata) -> list[str]:
    detected = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    genes = list(adata.var_names[detected >= MORAN_MIN_EXPRESSED_FRACTION * adata.n_obs])
    return genes or list(adata.var_names)


def _neighbor_agreement(adata, cluster_labels: np.ndarray) -> np.ndarray:
    """The share of each cell's spatial k-NN neighbours assigned the same
    niche, Laplace-smoothed (`analysis/spatial_domains.py::
    neighbour_agreement`). It was the per-cell confidence until it was
    measured against published labels: it understated accuracy (Moffitt and
    motor-cortex MERFISH niches 90%+ pure at 0.35-0.39). It is now one input
    of the calibrated confidence."""
    from nexus_agent.analysis.spatial_domains import neighbour_agreement

    return neighbour_agreement(cluster_labels, adata.obsp["spatial_connectivities"])


# Co-occurrence compares every pair of cells by distance; past this many
# cells it is skipped (memory), and it is skipped for multi-section samples,
# whose coordinates are not one shared frame.
CO_OCCURRENCE_MAX_CELLS = 20000
N_REPORTED_MARKERS = 10
N_MAPPED_GENES = 3
MAX_MAPPED_SECTIONS = 4


def _subsampled_from(adata) -> int | None:
    info = adata.uns.get("nexus_subsample")
    try:
        return int(info["from"]) if info is not None else None
    except (KeyError, TypeError, ValueError):
        return None


MINOR_TYPES = "Other (minor types)"


def _cell_types_by_cell(state: RunState) -> dict[str, dict[str, float]]:
    """Analyst's cell-type make-up per cell id, for domain composition: a
    deconvolved spot's proportions, or `{type: 1.0}` for a cell called by
    annotation, label transfer or a promoted classifier."""
    from nexus_agent.agents.common import latest_message_from

    message = latest_message_from(state, AgentName.ANALYST)
    if message is None:
        return {}
    out = {}
    for c in message.payload.get("claims", []):
        if c.get("composition"):
            out[c["cell_id"]] = c["composition"]
        elif c.get("cell_type"):
            out[c["cell_id"]] = {c["cell_type"]: 1.0}
    return out


def _render_maps(adata, labels: np.ndarray, genes: list[str], section: str | None) -> bytes:
    """Domains (one panel per section, up to MAX_MAPPED_SECTIONS) and the
    most spatially autocorrelated genes (first section), as one PNG."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = np.asarray(adata.obsm["spatial"])
    if section is not None:
        sections = adata.obs[section].astype(str).to_numpy()
        names = list(pd.Series(sections).value_counts().index[:MAX_MAPPED_SECTIONS])
    else:
        sections, names = np.full(adata.n_obs, "all"), ["all"]
    genes = [g for g in genes if g in adata.var_names][:N_MAPPED_GENES]
    panels = len(names) + len(genes)
    ncols = min(4, panels)
    nrows = -(-panels // ncols)
    fig, grid = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows), squeeze=False)
    flat = list(grid.ravel())
    for ax in flat[panels:]:
        ax.axis("off")
    axes = [flat[:panels]]
    cmap = plt.get_cmap("tab20")
    domains = sorted(set(labels.tolist()))
    for ax, name in zip(axes[0], names):
        idx = sections == name
        for d in domains:
            sel = idx & (labels == d)
            ax.scatter(coords[sel, 0], coords[sel, 1], s=6, color=cmap(d % 20), label=f"niche_{d}")
        ax.set_title("spatial domains" + ("" if name == "all" else f" -- section {name}"), fontsize=9)
    axes[0][0].legend(fontsize=6, markerscale=2, loc="best")
    first = sections == names[0]
    for ax, gene in zip(axes[0][len(names):], genes):
        values = adata[:, gene].X
        values = np.asarray(values.toarray() if hasattr(values, "toarray") else values).ravel()
        ax.scatter(coords[first, 0], coords[first, 1], c=values[first], s=6, cmap="viridis")
        ax.set_title(f"{gene} (spatially variable)", fontsize=9)
    for ax in axes[0]:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.invert_yaxis()
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    return buffer.getvalue()


def _domain_summaries(
    adata,
    labels: np.ndarray,
    domains,
    agreement_by_cell: np.ndarray,
    confidences: np.ndarray,
    zscore: np.ndarray | None,
    markers: dict[str, list[dict]],
    annotation: dict[str, dict],
    cell_types: dict[str, dict[str, float]],
) -> list[dict]:
    categories = [f"niche_{d}" for d in sorted(set(labels.tolist()))]
    summaries = []
    for i, name in enumerate(categories):
        d = int(name.split("_")[1])
        in_domain = labels == d
        composition: dict[str, float] = {}
        if cell_types:
            # Unnamed cells count too: a niche of 10% oligodendrocytes and
            # 90% unassigned is not "100% oligodendrocyte". A deconvolved
            # spot adds its proportions; the share of the types too small
            # to list in its claim (< 5% each) is "Other (minor types)".
            totals: dict[str, float] = {}
            members = adata.obs_names[in_domain]
            for cell in members:
                makeup = cell_types.get(str(cell)) or {}
                for t, share in makeup.items():
                    totals[t] = totals.get(t, 0.0) + share
                rest = 1.0 - sum(makeup.values())
                if rest > 1e-9:
                    key = MINOR_TYPES if makeup else "Unassigned"
                    totals[key] = totals.get(key, 0.0) + rest
            shares = pd.Series(totals, dtype=float) / max(len(members), 1)
            composition = {str(k): float(v) for k, v in shares.sort_values(ascending=False).head(5).items()}
        neighbours = []
        if zscore is not None:
            neighbours = [
                {"niche": other, "zscore": float(zscore[i, j])}
                for j, other in enumerate(categories)
                if j != i and np.isfinite(zscore[i, j]) and zscore[i, j] > 0
            ]
            neighbours.sort(key=lambda n: -n["zscore"])
        stability = domains.domain_stability.get(d)
        agreement = float(agreement_by_cell[in_domain].mean())
        calibrated = float(confidences[in_domain].mean())
        summaries.append(
            {
                "niche": name,
                "n_cells": int(in_domain.sum()),
                "fraction": float(in_domain.mean()),
                "stability": stability,
                "neighbor_agreement": agreement,
                "self_enrichment_zscore": float(zscore[i, i]) if zscore is not None else None,
                "markers": markers.get(name, []),
                "annotation": annotation.get(name),
                "composition": composition,
                "adjacent_niches": neighbours,
                # A niche-level finding is as strong as the weaker of its two
                # measured properties: reproducible (stability) and its cells'
                # calibrated chance of a right call.
                "confidence": float(min(calibrated, stability)) if stability is not None else calibrated,
            }
        )
    return summaries


def _run_spatial_stats(state: RunState, expression_uri: str) -> tuple[list[SpatialClaim], float, list[str], dict]:
    import squidpy as sq

    from nexus_agent.analysis.annotation import annotate_groups
    from nexus_agent.analysis.markers import marker_stability, rank_markers
    from nexus_agent.analysis.sections import section_key
    from nexus_agent.analysis.spatial_domains import detect_domains
    from nexus_agent.analysis.species import resolve_species
    from nexus_agent.shared.schemas import goal_context

    reasoning: list[str] = []
    adata = _prepare_adata(state, expression_uri)
    tissue, species_override = goal_context(state)
    species = resolve_species(adata.var_names, species_override)
    section = section_key(adata)
    if section is not None:
        reasoning.append(
            f"{adata.obs[section].nunique()} tissue sections (obs['{section}']): spatial graph built per section"
        )

    from nexus_agent.analysis.spatial_domains import (
        COARSE_DOMAIN_RESOLUTION,
        DOMAIN_RESOLUTION,
        NICHE_CALIBRATION,
        niche_confidence,
    )

    # Vetoed for niches that don't reproduce: claim fewer, larger ones.
    coarse = is_retry_after_veto(state, AgentName.SPATIAL)
    if coarse:
        reasoning.append("retry after Critic's veto: niches recomputed at a coarser resolution")
    domains = detect_domains(adata, resolution=COARSE_DOMAIN_RESOLUTION if coarse else DOMAIN_RESOLUTION)

    cluster_labels = domains.labels
    reasoning.extend(domains.reasoning)
    adata.obs["niche"] = pd.Categorical([f"niche_{label}" for label in cluster_labels])
    categories = list(adata.obs["niche"].cat.categories)

    zscore: np.ndarray | None = None
    nhood_zscore_by_niche: dict[str, float] = {}
    try:
        sq.gr.nhood_enrichment(adata, cluster_key="niche", seed=0, show_progress_bar=False)
        zscore = np.asarray(adata.uns["niche_nhood_enrichment"]["zscore"], dtype=np.float64)
        nhood_zscore_by_niche = {cat: float(zscore[i, i]) for i, cat in enumerate(categories)}
        reasoning.append("squidpy.gr.nhood_enrichment computed niche self-enrichment z-scores")
    except Exception as exc:  # noqa: BLE001
        reasoning.append(f"squidpy.gr.nhood_enrichment not applicable/failed ({exc}); niche z-score omitted")

    co_occurrence_computed = False
    if section is not None or adata.n_obs > CO_OCCURRENCE_MAX_CELLS:
        reasoning.append(
            "squidpy.gr.co_occurrence skipped: "
            + ("sections do not share one coordinate frame" if section is not None else f"> {CO_OCCURRENCE_MAX_CELLS} cells")
        )
    else:
        try:
            sq.gr.co_occurrence(adata, cluster_key="niche")
            co_occurrence_computed = "niche_co_occurrence" in adata.uns
            reasoning.append("squidpy.gr.co_occurrence computed niche spatial co-occurrence")
        except Exception as exc:  # noqa: BLE001
            reasoning.append(f"squidpy.gr.co_occurrence not applicable/failed ({exc}); co-occurrence omitted")

    moran_top_gene: dict | None = None
    moran_top_genes: list[dict] = []
    try:
        genes = _moran_candidate_genes(adata)
        sq.gr.spatial_autocorr(adata, mode="moran", genes=genes, n_perms=None)
        moran_df = adata.uns["moranI"]
        moran_top_genes = [
            {"gene": str(gene), "moran_i": float(row["I"]), "pval_norm_fdr_bh": float(row["pval_norm_fdr_bh"])}
            for gene, row in moran_df.head(N_TOP_MORAN_GENES).iterrows()
        ]
        if moran_top_genes:
            moran_top_gene = {"gene": moran_top_genes[0]["gene"], "moran_i": moran_top_genes[0]["moran_i"]}
        reasoning.append(
            f"squidpy.gr.spatial_autocorr (Moran's I) over the {len(genes)} gene(s) expressed in >= "
            f"{MORAN_MIN_EXPRESSED_FRACTION:.0%} of observations; most spatially autocorrelated: "
            + ", ".join(f"{g['gene']} (I={g['moran_i']:.2f})" for g in moran_top_genes)
        )
    except Exception as exc:  # noqa: BLE001
        reasoning.append(f"squidpy.gr.spatial_autocorr not applicable/failed ({exc}); Moran's I omitted")

    # Markers per niche, with bootstrap stability, and each niche's identity
    # from its markers.
    markers: dict[str, list[dict]] = {}
    annotation: dict[str, dict] = {}
    try:
        raw_markers = rank_markers(adata, "niche")
        stability = marker_stability(adata, "niche", raw_markers)
        markers = {
            g: [{**m, "stability": stability.get(g, {}).get(m["gene"], 0.0)} for m in ms]
            for g, ms in raw_markers.items()
        }
        stable = {g: [m for m in ms if m["stability"] >= 0.6] for g, ms in markers.items()}
        annotation = annotate_groups(adata, "niche", stable, tissue)
        reasoning.append(
            "niche markers (Wilcoxon, BH FDR < 0.05, log2FC > 0.25; stability over 5 resamples): "
            + "; ".join(f"{g}: {sum(m['stability'] >= 0.6 for m in ms)} stable" for g, ms in sorted(markers.items()))
        )
    except Exception as exc:  # noqa: BLE001
        reasoning.append(f"niche marker analysis failed ({exc}); niches carry no markers")

    communication: list[dict] = []
    if len(categories) > 1:
        try:
            from nexus_agent.analysis.communication import spatial_ligand_receptor

            communication = spatial_ligand_receptor(adata, "niche", species, zscore)
            reasoning.append(
                f"ligand-receptor (CellPhoneDB via OmniPath, squidpy.gr.ligrec, BH FDR < 0.05) between adjacent "
                f"niches: {len(communication)} significant interaction(s) kept"
            )
        except Exception as exc:  # noqa: BLE001 -- network-dependent, best effort
            logger.warning("ligand-receptor analysis failed", exc_info=True)
            reasoning.append(f"ligand-receptor analysis unavailable ({exc}); omitted")

    agreement = _neighbor_agreement(adata, cluster_labels)
    confidences = niche_confidence(
        agreement, domains.margins, cluster_labels, domains.domain_stability, NICHE_CALIBRATION
    )
    if confidences is agreement:
        reasoning.append(
            "per-claim confidence = Laplace-smoothed share of a cell's spatial neighbours in the same niche: "
            f"mean {confidences.mean():.2f}, min {confidences.min():.2f}"
        )
    else:
        reasoning.append(
            "per-claim confidence = calibrated chance the niche call is right (logistic model of neighbour "
            "agreement, centroid margin and niche stability, fitted against published labels on the "
            f"development split): mean {confidences.mean():.2f}, min {confidences.min():.2f}; neighbour "
            f"agreement alone mean {agreement.mean():.2f}. It varies little between samples, so whether the "
            "niches are spatial at all is decided by the shuffled-coordinate control, not by this confidence"
        )

    summaries = _domain_summaries(
        adata, cluster_labels, domains, agreement, confidences, zscore, markers, annotation,
        _cell_types_by_cell(state),
    )

    map_uri = None
    try:
        from nexus_agent.data.object_store import put_bytes

        png = _render_maps(adata, cluster_labels, [g["gene"] for g in moran_top_genes], section)
        map_uri = put_bytes(f"spatial/{state['run_id']}/{state['task_id']}/domains.png", png)
    except Exception:
        logger.warning("could not render/upload the spatial map for run %s", state.get("run_id"), exc_info=True)

    analysis = {
        "species": species,
        "tissue": tissue,
        "section_key": section,
        "n_sections": int(adata.obs[section].nunique()) if section is not None else 1,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        # Set by a caller that subsampled the sample before upload
        # (scripts/run_example.py), so the report can say so.
        "subsampled_from": _subsampled_from(adata),
        "n_niches": int(domains.n_domains),
        "silhouette_by_k": {str(k): v for k, v in domains.silhouette_by_k.items()},
        "stability_ari": domains.stability_ari,
        "coherence": domains.coherence,
        "shuffled_coherence": domains.shuffled_coherence,
        "depth_matched_coherence": domains.depth_matched_coherence,
        "spatially_structured": domains.spatially_structured,
        "niches": summaries,
        "spatially_variable_genes": moran_top_genes,
        "communication": communication,
        "map_uri": map_uri,
    }

    claims = []
    margins = domains.margins if domains.margins is not None else np.full(adata.n_obs, np.nan)
    for cell_name, niche, cell_confidence, cell_agreement, cell_margin in zip(
        adata.obs_names, adata.obs["niche"], confidences, agreement, margins
    ):
        supporting_stat: dict = {
            "neighbor_agreement": float(cell_agreement),
            "centroid_margin": None if np.isnan(cell_margin) else float(cell_margin),
            "nhood_enrichment_zscore": nhood_zscore_by_niche.get(str(niche)),
            "co_occurrence_computed": co_occurrence_computed,
        }
        if moran_top_gene is not None:
            supporting_stat["moran_i_top_gene"] = moran_top_gene
            supporting_stat["moran_i_top_genes"] = moran_top_genes
        claims.append(
            SpatialClaim(
                cell_id=str(cell_name),
                niche_label=str(niche),
                supporting_stat=supporting_stat,
                confidence=float(cell_confidence),
            )
        )

    # What Critic gates. The calibrated per-cell confidence hardly varies and
    # can't reach the veto line, so on its own it gates nothing; a niche is no
    # surer than it is reproducible, as in each niche's own confidence.
    stability = np.array([domains.domain_stability.get(int(d), 1.0) for d in cluster_labels])
    confidence = float(np.minimum(confidences, stability).mean())
    reasoning.append(
        f"run confidence {confidence:.2f} = mean over cells of min(calibrated confidence, their niche's bootstrap stability)"
    )
    return claims, confidence, reasoning, analysis


def spatial_node(state: RunState) -> dict:
    to_agent = AgentName.BIOLOGY if AgentName.BIOLOGY in state["subtask_plan"] else AgentName.CRITIC
    expression_uri = state.get("expression_uri")

    analysis: dict | None = None
    if expression_uri:
        claims, confidence, reasoning, analysis = _run_spatial_stats(state, expression_uri)
    else:
        claims = [_stub_claim()]
        confidence, reasoning = resolve_stub_confidence(state, AgentName.SPATIAL, default=0.5, retry_confidence=0.6)

    payload = {
        "component_version": stamp(AgentName.SPATIAL).model_dump(mode="json"),
        "claims": [claim.model_dump(mode="json") for claim in claims],
        "reasoning": reasoning,
    }
    if analysis is not None:
        # Niche-level findings (markers, identity, stability, neighbours,
        # signalling, maps) -- what the report is built around; the
        # per-cell claims stay for evidence and the export table.
        payload["analysis"] = analysis

    envelope = build_envelope(
        state,
        from_agent=AgentName.SPATIAL,
        to_agent=to_agent,
        payload=payload,
        confidence=confidence,
    )
    return {"history": [envelope]}
