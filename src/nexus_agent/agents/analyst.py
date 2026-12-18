"""Analyst Agent (Constitution Art. III §1, Art. V §1).

Owns spatial-omics reasoning: ingestion, statistical analysis, cell-type
and spatial-domain assignment on the fused representation, and biological
interpretation. When `state["expression_uri"]` is set, this runs the real
Phase 3 ingestion (`analyst/ingestion.py`, Scanpy/Squidpy) and, if Vision
also ran, real fusion (`analyst/fusion.py`) -- otherwise it falls back to
the Phase 0/1 single-synthetic-claim stub, so fast/unit tests stay Docker-
and model-free.

Per Art. V §1, a claim computed without Vision's evidence (single-modality)
is provisional. Real cell typing/domain assignment itself remains a
placeholder either way -- Article XII names a model stack for segmentation,
embedding, and fusion, but not for typing (see ROADMAP.md's Phase 3 scope
notes); what's real now is that claims are built from an actual fused
representation rather than a hardcoded confidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from pydantic import BaseModel, Field

from nexus_agent.agents.common import (
    CLAIM_CONFIDENCE_FLOOR,
    build_envelope,
    is_retry_after_veto,
    resolve_stub_confidence,
)
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName, MessageEnvelope
from nexus_agent.shared.versioning import stamp

# Phase 5 (Art. XII §6) needs the SAME cell's fused embedding to be
# reproducible across separate pipeline runs -- otherwise a correction
# trained against one run's fused_embedding can never generalize to a later
# run's prediction for "the same" cell, since `fuse()`'s default
# `GraphFusionTransformer()` is freshly random-initialized on every call
# (Phase 3 disclosed this: "weights are randomly initialized... proves the
# architecture is implemented correctly, not that fusion quality has been
# validated"). Seeding the base deterministically doesn't change that
# disclosure -- it's still an untrained baseline -- it just makes the
# baseline a fixed (if arbitrary) function of its input instead of a new
# random one each call, which is what Phase 5's fine-tune loop needs to be
# coherent at all. A real *trained* fusion checkpoint (not just this fixed
# seed) remains future work, same as Phase 3 disclosed.
_FUSION_BASE_SEED = 20260827

logger = logging.getLogger(__name__)


def _fixed_seed_fusion_model():
    from nexus_agent.analyst.fusion import GraphFusionTransformer
    from nexus_agent.vision.embedding import EMBEDDING_DIM

    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(_FUSION_BASE_SEED)
        return GraphFusionTransformer(morphology_dim=EMBEDDING_DIM, expression_pca_dim=50)
    finally:
        torch.random.set_rng_state(rng_state)


@lru_cache(maxsize=2)
def _load_pretrained_base(uri: str):
    from nexus_agent.analyst.pretrain import load_fusion_base
    from nexus_agent.data.object_store import get_bytes

    return load_fusion_base(get_bytes(uri))


@dataclass(frozen=True)
class ActiveFusion:
    model: torch.nn.Module
    projector: object | None  # analyst/pretrain.py::ExpressionProjector
    base_id: str
    space_id: str

    @property
    def trained(self) -> bool:
        """False for the fixed-seed base: its weights were never trained, so
        what it outputs is a random projection of the two modalities, not a
        learned fusion of them."""
        from nexus_agent.analyst.pretrain import FIXED_SEED_BASE_ID

        return self.base_id != FIXED_SEED_BASE_ID


def active_fusion_base(morphology_model_version: str) -> ActiveFusion:
    """The fusion base this deployment runs, for embeddings from the Vision
    encoder `morphology_model_version`: the pretrained base at
    `settings.fusion_checkpoint_uri` when one is configured, else the
    fixed-seed untrained base (no projector -- `fuse()` falls back to its
    per-sample PCA). Analyst's predictions, Critic's SHAP explanations and
    the fine-tune loop must all go through here; `space_id`
    (`analyst/pretrain.py::fusion_space_id`) is how they check they agree.

    Raises `ValueError` if the pretrained base was trained on a different
    encoder's embeddings -- a deployment misconfiguration, not something to
    carry on through.
    """
    from nexus_agent.analyst.pretrain import FIXED_SEED_BASE_ID, fusion_space_id
    from nexus_agent.shared.config import settings

    if settings.fusion_checkpoint_uri:
        base = _load_pretrained_base(settings.fusion_checkpoint_uri)
        if base.morphology_model_version not in (None, morphology_model_version):
            raise ValueError(
                f"the fusion base at {settings.fusion_checkpoint_uri} was trained on "
                f"{base.morphology_model_version} embeddings, but Vision produced "
                f"{morphology_model_version}; set VISION_EMBEDDER to match the base or train a base "
                "for this encoder"
            )
        return ActiveFusion(
            base.model, base.projector, base.base_id, fusion_space_id(base.base_id, morphology_model_version)
        )
    return ActiveFusion(
        _fixed_seed_fusion_model(),
        None,
        FIXED_SEED_BASE_ID,
        fusion_space_id(FIXED_SEED_BASE_ID, morphology_model_version),
    )


class AnalystClaim(BaseModel):
    cell_id: str
    cell_type: str | None = None
    spatial_domain: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    provisional: bool
    # How well this cell's image picks out its own expression profile among
    # the sample's cells (analyst/agreement.py); 0.5 = chance. Evidence
    # reported beside the claim, not part of `confidence`. None unless
    # Vision used OmiCLIP.
    modality_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    # Spot-based data with a reference (analysis/reference.py::deconvolve):
    # the types making up >= 5% of the spot, largest first. `cell_type` is
    # then the spot's dominant type, not the identity of one cell.
    composition: dict[str, float] | None = None
    # A call this cell's neighbours did not support well enough to report
    # (below agents/common.py::CLAIM_CONFIDENCE_FLOOR), with its confidence.
    # `cell_type` is then None: the cell is reported as unnamed.
    withheld_call: str | None = None
    withheld_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


def _stub_claim(*, provisional: bool) -> AnalystClaim:
    return AnalystClaim(
        cell_id="stub-cell-0",
        cell_type=None,
        spatial_domain=None,
        confidence=0.5,
        provisional=provisional,
    )


def _last_vision_message(state: RunState) -> MessageEnvelope:
    for message in reversed(state["history"]):
        if message.from_agent == AgentName.VISION:
            return message
    raise LookupError("expected a Vision message in history but found none")


def _type_summary(cell_types, confidences, proportions=None, types=None) -> list[dict]:
    """Per called type: how many cells/spots carry it, their mean claim
    confidence and, for deconvolution, its mean proportion across spots."""
    summary = []
    called = np.array([t or "" for t in cell_types])
    names = types if types is not None else sorted({t for t in called if t})
    for k, t in enumerate(names):
        mask = called == t
        entry = {
            "cell_type": t,
            "n_cells": int(mask.sum()),
            "confidence": float(np.mean(confidences[mask])) if mask.any() else None,
        }
        if proportions is not None:
            entry["mean_proportion"] = float(np.nanmean(proportions[:, k]))
        summary.append(entry)
    key = (lambda e: -e["mean_proportion"]) if proportions is not None else (lambda e: -e["n_cells"])
    return sorted(summary, key=key)


def _annotate_with_reference(adata, reference_uri: str, label_key: str, spot_based: bool):
    """Reference-based typing (`analysis/reference.py`): deconvolution for
    spot data, label transfer otherwise. Returns `(claims, reasoning,
    annotation fields)`; raises on an unusable reference."""
    from nexus_agent.analysis.reference import deconvolve, top_composition, transfer_labels
    from nexus_agent.data.object_store import get_anndata

    reference = get_anndata(reference_uri)
    info = {"uri": reference_uri, "label_key": label_key, "n_cells": int(reference.n_obs)}
    if spot_based:
        result = deconvolve(adata, reference, label_key)
        claims = [
            AnalystClaim(
                cell_id=str(name),
                cell_type=dominant,
                confidence=float(conf),
                provisional=True,
                composition=top_composition(row, result.types) or None,
            )
            for name, dominant, conf, row in zip(adata.obs_names, result.dominant, result.confidences, result.proportions)
        ]
        info.update(
            n_types=len(result.types),
            informative_genes=len(result.genes),
            dropped_types=result.dropped_types,
        )
        fields = {
            "method": "reference deconvolution",
            "types": _type_summary(result.dominant, result.confidences, result.proportions, result.types),
        }
    else:
        result = transfer_labels(adata, reference, label_key)
        claims = [
            AnalystClaim(cell_id=str(name), cell_type=cell_type, confidence=float(conf), provisional=True)
            for name, cell_type, conf in zip(adata.obs_names, result.cell_types, result.confidences)
        ]
        info.update(
            n_types=len(result.types),
            shared_genes=len(result.shared_genes),
            temperature=result.temperature,
            holdout_accuracy=result.holdout_accuracy,
            dropped_types=result.dropped_types,
            named_fraction=float(np.mean([t is not None for t in result.cell_types])) if claims else None,
        )
        fields = {"method": "reference label transfer", "types": _type_summary(result.cell_types, result.confidences)}
    return claims, result.reasoning, {**fields, "reference": info}


def _test_expression_structure(adata) -> None:
    """Null control for every expression-derived claim
    (`analysis/structure.py`), run on the counts before normalization and
    kept in `adata.uns` for `_annotate_expression_only`. Critic withholds
    the claims when it fails; if it cannot run, nothing is withheld."""
    try:
        from nexus_agent.analysis.structure import expression_structure

        adata.uns["nexus_expression_structure"] = expression_structure(adata)
    except Exception:  # noqa: BLE001 -- a guard, not a step the run depends on
        logger.warning("expression-structure test failed", exc_info=True)


def _annotate_expression_only(state: RunState, adata, expression_uri: str):
    """Expression-only cell typing: from a labelled reference when the goal
    gives one (`_annotate_with_reference`), else from canonical markers
    (`analysis/annotation.py::annotate_cells`). Single-modality, so every
    claim is provisional (Art. V §1). A cell left unnamed keeps
    `cell_type=None` at the unassessed confidence. Returns `(claims,
    confidence, reasoning, annotation payload)`."""
    from nexus_agent.analysis.annotation import annotate_cells
    from nexus_agent.analysis.reference import UNASSESSED_CONFIDENCE, is_spot_based
    from nexus_agent.analysis.species import resolve_species
    from nexus_agent.shared.schemas import goal_context, goal_reference

    tissue, species_override = goal_context(state)
    reference_uri, label_key, resolution = goal_reference(state)
    spot_based = resolution == "spot" if resolution else is_spot_based(adata)
    reasoning = [f"ingested expression-only data ({expression_uri}); no Vision evidence -> provisional (Art. V §1)"]
    base = {
        "tissue": tissue,
        "species": resolve_species(adata.var_names, species_override),
        "resolution": "spot" if spot_based else "cell",
    }
    structure = adata.uns.get("nexus_expression_structure")
    if structure is not None:
        base["expression_structure"] = structure
        if structure.get("structured") is False:
            reasoning.append(
                "no expression structure: leading principal component "
                f"{structure['eigenvalue_ratio']:.2f}x the largest under per-gene permutation "
                f"(p = {structure['p_value']:.2f}); expression-derived claims will be withheld"
            )
    if reference_uri:
        try:
            claims, reference_reasoning, fields = _annotate_with_reference(adata, reference_uri, label_key, spot_based)
            reasoning.extend(reference_reasoning)
            confidence = float(np.mean([c.confidence for c in claims])) if claims else UNASSESSED_CONFIDENCE
            return claims, confidence, reasoning, {**base, **fields, "clusters": []}
        except Exception as exc:  # noqa: BLE001 -- an unusable reference falls back to markers, said in the report
            logger.warning("reference-based annotation with %s failed", reference_uri, exc_info=True)
            reasoning.append(f"reference-based annotation failed ({exc}); fell back to canonical markers")
            base["reference_error"] = str(exc)
    # Vetoed for unsupported calls: claim less, rather than the same again.
    broad = is_retry_after_veto(state, AgentName.ANALYST)
    if broad:
        reasoning.append("retry after Critic's veto: cell types backed off to broad classes")
    try:
        cell_types, confidences, clusters, annotation_reasoning = annotate_cells(adata, tissue, broad=broad)
        reasoning.extend(annotation_reasoning)
    except Exception as exc:  # noqa: BLE001 -- annotation is an addition; its failure leaves the old placeholder
        logger.warning("expression-only annotation failed", exc_info=True)
        reasoning.append(f"marker-based annotation failed ({exc}); cells left untyped")
        cell_types, confidences, clusters = [None] * adata.n_obs, np.full(adata.n_obs, 0.5), []

    claims = []
    for name, cell_type, conf in zip(adata.obs_names, cell_types, confidences):
        if cell_type is not None and conf < CLAIM_CONFIDENCE_FLOOR:
            claims.append(
                AnalystClaim(cell_id=str(name), confidence=UNASSESSED_CONFIDENCE, provisional=True,
                             withheld_call=cell_type, withheld_confidence=float(conf))
            )
        else:
            claims.append(AnalystClaim(cell_id=str(name), cell_type=cell_type, confidence=float(conf), provisional=True))
    called = np.array([t is not None for t in cell_types], dtype=bool)
    n_withheld = sum(c.withheld_call is not None for c in claims)
    # What Critic gates: the mean over every call made, withheld ones
    # included. Unnamed cells are not calls; averaging in their placeholder
    # 0.5 hid runs whose calls were mostly unsupported.
    confidence = float(np.mean(np.asarray(confidences)[called])) if called.any() else UNASSESSED_CONFIDENCE
    if called.any():
        reasoning.append(
            f"{n_withheld}/{int(called.sum())} call(s) below confidence {CLAIM_CONFIDENCE_FLOOR} withheld and reported "
            f"as unnamed; mean confidence of all calls {confidence:.2f}"
        )
    by_cluster = {c["cluster"]: c for c in clusters}
    for c in clusters:
        c["n_reported"] = 0
    if clusters:
        for cluster, claim in zip(adata.obs["nexus_annotation_cluster"], claims):
            by_cluster[cluster]["n_reported"] += claim.cell_type is not None
    annotation = {
        **base,
        "method": "marker over-representation on expression clusters",
        "type_level": "broad class" if broad else "cell type",
        "n_calls": int(called.sum()),
        "n_calls_withheld": int(n_withheld),
        "clusters": clusters,
    }
    return claims, confidence, reasoning, annotation


def _ingest_and_fuse(state: RunState, expression_uri: str, vision_ran: bool):
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
    from nexus_agent.data.object_store import get_anndata

    adata = get_anndata(expression_uri)
    if vision_ran:
        # The fused path's claims are expression-derived too: the same null
        # control, on counts before normalization.
        _test_expression_structure(adata)
    normalize(adata)

    if not vision_ran:
        claims, confidence, reasoning, _annotation = _annotate_expression_only(state, adata, expression_uri)
        return claims, confidence, reasoning, [], None

    vision_payload = _last_vision_message(state).payload
    vision_cells = vision_payload["cells"]  # list[dict], VisionCellRecord.model_dump()
    spot_level = (vision_payload.get("resolution") or {}).get("mode") == "spots"
    if spot_level:
        # Spot-level Vision keyed each record by its spot's obs name
        # (vision/spots.py): align on that, not on row order.
        by_id = {cell["cell_id"]: cell for cell in vision_cells}
        missing = [name for name in adata.obs_names if name not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} spot(s) in {expression_uri!r} have no Vision patch (e.g. {missing[0]!r})")
        vision_cells = [by_id[name] for name in adata.obs_names]

    if "spatial" not in adata.obsm:
        if len(vision_cells) != adata.n_obs:
            # `fuse()` (analyst/fusion.py) requires vision_cells and adata.obs to be
            # 1:1 row-aligned and already raises a clear ValueError for this -- but
            # only once it's reached. Assigning a mismatched-length array straight
            # into `adata.obsm["spatial"]` fails first, inside AnnData's own
            # dimension check, with a message that doesn't explain *why* the counts
            # differ or what to do about it. Two real modalities segmented/measured
            # independently (CellPose's cell count vs. an expression matrix's
            # spot/cell count) essentially never match by coincidence -- this isn't
            # a corrupt upload, it's missing cross-modal registration (Art. XII §1).
            raise ValueError(
                f"expression data at {expression_uri!r} has no obsm['spatial'] and its "
                f"{adata.n_obs} cell(s)/spot(s) don't match Vision's {len(vision_cells)} "
                "segmented cell(s), so per-cell spatial coordinates can't be inferred "
                "from Vision's centroids. Real multimodal fusion (Art. V §1) needs "
                "either a spatially-resolved expression file that already carries its "
                "own obsm['spatial'] (Visium/MERFISH/Xenium), or an image/expression "
                "pair with a matching cell count and real cross-modal registration "
                "(Art. XII §1) -- this pipeline does not yet perform that registration "
                "itself."
            )
        # Test/demo convenience: derive spatial coords from Vision's centroids
        # when the expression data doesn't already carry its own (e.g. a
        # platform like Visium/MERFISH would already have obsm["spatial"]) --
        # only valid when the two modalities already share a cell count.
        adata.obsm["spatial"] = np.array([cell["centroid_xy"] for cell in vision_cells])

    spatial_knn_graph(adata)

    from nexus_agent.analyst.fusion import fuse

    morphology_version = vision_cells[0]["embedding_model_version"] if vision_cells else "none"
    active = active_fusion_base(morphology_version)
    fusion_model, projector, fusion_space_id = active.model, active.projector, active.space_id
    base_reasoning = [f"fusion base: {active.base_id}; morphology encoder: {morphology_version}"]
    if spot_level:
        base_reasoning.append(f"morphology per Visium spot ({len(vision_cells)} spots), matched to expression by spot barcode")
    expression_features = None
    if projector is not None:
        coverage = projector.gene_coverage(adata.var_names)
        expression_features = projector.transform(adata)
        base_reasoning.append(
            f"{coverage:.0%} of the pretrained base's {len(projector.gene_names)} genes are present in this sample; "
            "missing genes are imputed at their training mean"
        )
    else:
        base_reasoning.append("untrained fixed-seed weights: the fused representation carries no learned biology")
    fusion_status = {"base_id": active.base_id, "space_id": fusion_space_id, "trained": active.trained}
    structure = adata.uns.get("nexus_expression_structure")
    if structure is not None:
        fusion_status["expression_structure"] = structure  # moved to payload["annotation"] by analyst_node
        if structure.get("structured") is False:
            base_reasoning.append(
                "expression-structure test failed: the leading principal component is no larger than after "
                "permuting each gene across cells, so these claims are withheld"
            )
    fused_records = fuse(vision_cells, adata, model=fusion_model, expression_features=expression_features)

    # Phase 5 (Art. XII §6): predict cell_type from the latest *promoted*
    # fine-tune checkpoint, if one exists yet. Falls back to None (today's
    # Phase 3 placeholder behavior) before the first correction-driven
    # fine-tune cycle has been promoted -- there is nothing to predict with.
    from nexus_agent.analyst.domains import assign_domains
    from nexus_agent.learning.celltyping import (
        checkpoint_fusion_space_id,
        latest_promoted_checkpoint_bytes,
        predict_cell_types,
    )
    from nexus_agent.shared.config import settings as _settings

    # Art. V §1 makes a claim final only once both modalities are *fused*,
    # and no fusion base has been validated as one. The fixed-seed base mixes
    # them through random weights. Bases trained on HEST-1k beat the
    # neighbour-average baseline on held-out reconstruction, but their
    # spatial domains matched published labels no better than expression
    # alone. So fused claims stay provisional whichever base is configured,
    # and the fused path is reported as experimental.
    provisional = True
    reasoning = [
        f"fused {len(fused_records)} cell(s) from Vision + expression data ({expression_uri})"
        + (
            " with an untrained fusion base: experimental, so every claim is provisional (Art. V §1)"
            if not active.trained
            else " with a trained fusion base that has not been shown to beat expression alone: "
            "experimental, so every claim is provisional (Art. V §1)"
        ),
        *base_reasoning,
    ]

    fused_matrix = np.array([r.fused_embedding for r in fused_records], dtype=np.float64)
    domains, domain_confidence, domain_reasoning = assign_domains(fused_matrix, adata.obsp["spatial_connectivities"])
    reasoning.extend(domain_reasoning)

    checkpoint_bytes = latest_promoted_checkpoint_bytes(_settings.postgres_dsn)
    if checkpoint_bytes is not None and checkpoint_fusion_space_id(checkpoint_bytes) != fusion_space_id:
        reasoning.append(
            f"the promoted cell-type checkpoint was trained in fusion space "
            f"{checkpoint_fusion_space_id(checkpoint_bytes)}, not the active {fusion_space_id}; it is not "
            "applied, so no cell type is called until a checkpoint is fine-tuned and promoted in this space"
        )
        checkpoint_bytes = None
    cell_types = predict_cell_types(fused_matrix, checkpoint_bytes)
    agreement = _modality_agreement(vision_cells, adata, morphology_version, reasoning)
    if checkpoint_bytes is not None:
        reasoning.append(
            "cell_type predicted from the latest promoted Phase 5 fine-tune checkpoint (Art. XII §6); "
            "its confidence is the classifier's softmax probability for the chosen label (uncalibrated)"
        )

    # A claim asserts everything it carries, so its confidence is that of
    # its weakest part: the domain assignment and, when a cell type was
    # called, that call too.
    claims = [
        AnalystClaim(
            cell_id=r.cell_id,
            cell_type=cell_type,
            spatial_domain=domain,
            confidence=float(min(d_conf, type_conf) if type_conf is not None else d_conf),
            provisional=provisional,
            modality_agreement=None if agreement is None or np.isnan(agreement[i]) else float(agreement[i]),
        )
        for i, (r, domain, d_conf, (cell_type, type_conf)) in enumerate(
            zip(fused_records, domains, domain_confidence, cell_types)
        )
    ]
    confidence = float(np.mean([c.confidence for c in claims]))
    reasoning.append(
        f"per-claim confidence = min(domain, cell-type) confidence; mean {confidence:.2f}, "
        f"min {min(c.confidence for c in claims):.2f} across {len(claims)} claim(s)"
    )
    provenance_records = [
        {
            "claim_id": r.cell_id,
            "source_image_region": r.source_image_region,
            # The base id travels with the embedding: the fine-tune loop
            # may only train on embeddings from the base it will be used with.
            "source_expression_profile": {**r.source_expression_profile, "fusion_space_id": fusion_space_id},
            "fused_embedding": r.fused_embedding,
        }
        for r in fused_records
    ]
    return claims, confidence, reasoning, provenance_records, fusion_status


def _modality_agreement(vision_cells: list[dict], adata, morphology_version: str, reasoning: list[str]):
    """Per-cell image-expression agreement (`analyst/agreement.py`) when
    Vision embedded with OmiCLIP, else None. Best-effort: a failure leaves
    the claims without it and says so in `reasoning`.
    """
    from nexus_agent.vision.omiclip import is_omiclip_version

    if not is_omiclip_version(morphology_version):
        return None
    try:
        from nexus_agent.analyst.agreement import retrieval_agreement
        from nexus_agent.vision.omiclip import gene_sentences, get_omiclip_embedder, image_latent_from_embedding

        expression = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        text_latents = get_omiclip_embedder().text_latents(gene_sentences(adata.var_names, expression))
        image_latents = np.stack([image_latent_from_embedding(c["embedding_vector"]) for c in vision_cells])
        agreement = retrieval_agreement(image_latents, text_latents)
    except Exception as exc:  # noqa: BLE001
        logger.warning("image-expression agreement failed", exc_info=True)
        reasoning.append(f"image-expression agreement not computed ({exc})")
        return None
    if np.isnan(agreement).all():
        reasoning.append("image-expression agreement needs at least 2 cells; not computed")
        return agreement
    reasoning.append(
        f"OmiCLIP image-expression agreement (0.5 = chance): mean {np.nanmean(agreement):.2f}, "
        f"{np.nanmean(agreement < 0.5):.0%} of cells below chance; OmiCLIP was trained on Visium spots, "
        "so for single-cell crops this is unvalidated evidence, not part of confidence"
    )
    return agreement


def _record_provenance(state: RunState, provenance_records: list[dict]) -> None:
    from nexus_agent.data.provenance import record_provenance
    from nexus_agent.shared.config import settings
    from nexus_agent.shared.versioning import stamp as _stamp

    version = _stamp(AgentName.ANALYST).version
    for record in provenance_records:
        record_provenance(
            settings.postgres_dsn,
            run_id=state["run_id"],
            task_id=state["task_id"],
            claim_id=record["claim_id"],
            source_image_region=record["source_image_region"],
            source_expression_profile=record["source_expression_profile"],
            component=AgentName.ANALYST.value,
            component_version=version,
            fused_embedding=record.get("fused_embedding"),
        )


def analyst_node(state: RunState) -> dict:
    vision_ran = AgentName.VISION in state["subtask_plan"]
    expression_uri = state.get("expression_uri")

    annotation = None
    fusion_status = None
    if expression_uri and not vision_ran:
        from nexus_agent.analyst.ingestion import normalize
        from nexus_agent.data.object_store import get_anndata

        adata = get_anndata(expression_uri)
        _test_expression_structure(adata)  # on counts, before normalization
        normalize(adata)
        claims, confidence, reasoning, annotation = _annotate_expression_only(state, adata, expression_uri)
        provenance_records = []
    elif expression_uri:
        claims, confidence, reasoning, provenance_records, fusion_status = _ingest_and_fuse(
            state, expression_uri, vision_ran
        )
        if fusion_status and "expression_structure" in fusion_status:
            # Where Critic and the report read it (agents/common.py::structure_withheld).
            annotation = {"expression_structure": fusion_status.pop("expression_structure")}
    else:
        claims = [_stub_claim(provisional=not vision_ran)]
        confidence, reasoning = resolve_stub_confidence(state, AgentName.ANALYST, default=0.5, retry_confidence=0.6)
        provenance_records = []

    if provenance_records:
        _record_provenance(state, provenance_records)

    payload = {
        "component_version": stamp(AgentName.ANALYST).model_dump(mode="json"),
        "claims": [claim.model_dump(mode="json") for claim in claims],
        "reasoning": reasoning,
    }
    if annotation is not None:
        payload["annotation"] = annotation
    if fusion_status is not None:
        payload["fusion"] = fusion_status

    envelope = build_envelope(
        state,
        from_agent=AgentName.ANALYST,
        to_agent=AgentName.CRITIC,
        payload=payload,
        confidence=confidence,
    )
    return {"history": [envelope]}
