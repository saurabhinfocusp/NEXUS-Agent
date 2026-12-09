"""Critic/XAI Agent (Constitution Art. III §1, Art. IV §3, Art. VI).

"Reviews outputs from Vision and Analyst for internal consistency and
confidence, triggers error-recovery re-routing when a step fails or is
implausible... and generates the attribution evidence (Grad-CAM++, SHAP)
attached to every claim before it reaches the report" (Art. III §1).

These thresholds are new Phase 1 engineering values -- Article XII does not
name them, so tuning them later is not a Constitutional amendment.

Phase 4 XAI artifact generation (`_generate_evidence_bundles` below) is
gated to the real pipeline (`state["expression_uri"]` set, i.e. real Analyst
claims exist) -- the Phase 0/1 stub path (no image_uri/expression_uri, used
by the fast unit tests in tests/test_critic.py and tests/test_graph_smoke.py)
is completely unaffected, exactly as before this phase.
"""

from __future__ import annotations

import logging

import numpy as np

from nexus_agent.agents.common import build_envelope, evidence_claim_id, latest_message_from
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName, Verdict
from nexus_agent.shared.versioning import stamp

VETO_CONFIDENCE_THRESHOLD = 0.4
ESCALATE_CONFIDENCE_THRESHOLD = 0.15

# How many times Critic will veto the same agent within one run before
# escalating to human review instead (Art. IV §3: re-routing is error
# *recovery*, not an unbounded loop). Real-path specialists recompute a
# deterministic result on retry, so without this cap a veto-band confidence
# would bounce Critic <-> agent until LangGraph's recursion limit kills the
# run with an opaque error. New engineering value, not an Article XII number.
MAX_VETOES_PER_AGENT = 2

# Agents whose output is a list of biological claims Critic must attach
# evidence to (Art. VI §1) and the report must render (Art. VI §2).
CLAIM_PRODUCERS = (AgentName.ANALYST, AgentName.SPATIAL, AgentName.BIOLOGY)

logger = logging.getLogger(__name__)

# Phase 4 (Art. XII §5): new engineering value, not an Article XII number.
CRITIC_XAI_VERSION = "0.1.0"
# Evidence rows written per insert batch (one per claim; ~60k for a 30k-cell run).
EVIDENCE_BATCH_SIZE = 5000


def _default_verdict(confidence: float) -> Verdict:
    if confidence < ESCALATE_CONFIDENCE_THRESHOLD:
        return Verdict.ESCALATE
    if confidence < VETO_CONFIDENCE_THRESHOLD:
        return Verdict.VETO
    return Verdict.PASS


def _claim_type_for(claim: dict) -> str:
    if claim.get("niche_label"):
        return "niche_enrichment"
    if claim.get("source_db"):
        return "pathway_enrichment"
    if claim.get("cell_type"):
        return "cell_type_call"
    if claim.get("spatial_domain"):
        return "spatial_domain_definition"
    return "biomarker_association"


def _shap_inputs(adata, projector, vision_cells: list[dict]):
    """What SHAP needs for every cell, built once per run rather than per
    claim: the dense expression matrix, the expression -> fusion-input
    transform, and each cell's row. Per claim, the matrix copy, a linear
    scan for the row and (without a pretrained projector) a PCA refit made
    evidence quadratic in the number of cells."""
    from sklearn.decomposition import PCA

    expression_matrix = np.asarray(adata.X, dtype=np.float64)
    index_by_cell = {c["cell_id"]: i for i, c in enumerate(vision_cells)}
    if projector is not None:
        var_names = list(adata.var_names)

        def transform(x):
            return projector.transform_matrix(x, var_names)

    else:
        n_comps = max(1, min(50, adata.n_obs - 1, adata.n_vars - 1))
        pca = PCA(n_components=n_comps).fit(expression_matrix)

        def transform(x):
            out = pca.transform(x)
            if out.shape[1] < 50:
                out = np.concatenate([out, np.zeros((out.shape[0], 50 - out.shape[1]))], axis=1)
            return out

    return expression_matrix, transform, index_by_cell


def _generate_evidence_bundles(state: RunState) -> None:
    """Real Art. VI §1 artifact generation: a Grad-CAM++ heatmap (when real
    Vision evidence exists for the cell), a SHAP gene-importance ranking
    (when real expression data AND a Phase 5 promoted classifier both
    exist -- there is no real decision to explain before that), and a RAG
    literature citation (always attempted; Art. VI §1(3)'s "no supporting
    literature retrieved" flag is itself a valid artifact, not a failure).

    Persists one `ClaimEvidenceBundle` per claim via
    `xai/claims_evidence.py::store_evidence_bundle` so it's independently
    retrievable (Art. VI §3) before `_report_node` (graph/build.py) reads it
    back. Every artifact is generated best-effort inside its own try/except
    -- a failure leaves that artifact absent (and `artifacts_expected` vs.
    `artifacts_present` honestly reflects the gap via
    `xai/coverage.py::explainability_coverage`), it never crashes the run,
    but it is logged so the gap is diagnosable.

    Covers the *latest* claims of every claim-producing agent that ran
    (Analyst, Spatial, Biology), not just the one message Critic happened
    to review last -- with Spatial/Biology in the plan, the last reviewed
    message is theirs, and Analyst's claims would otherwise reach the report
    with no evidence at all. Heatmap/SHAP only apply to Analyst's per-cell
    claims (the ones that actually used imaging/omics model evidence);
    Spatial/Biology claims get the literature artifact. Their bundle ids are
    namespaced (`agents/common.py::evidence_claim_id`) because Spatial's
    per-cell ids can collide with Analyst's.
    """
    expression_uri = state.get("expression_uri")
    if not expression_uri:
        return  # stub path: no real Analyst evidence to explain at all

    from nexus_agent.shared.config import settings
    from nexus_agent.xai.claims_evidence import ClaimEvidenceBundle, store_evidence_bundles, with_heatmap
    from nexus_agent.xai.literature_rag import HashingLiteratureEmbedder, retrieve_citations

    produced: list[tuple[AgentName, dict]] = []
    for agent in CLAIM_PRODUCERS:
        message = latest_message_from(state, agent)
        if message is not None:
            produced.extend((agent, claim) for claim in message.payload.get("claims", []))
    if not produced:
        return

    image_uri = state.get("image_uri")
    vision_cells: list[dict] = []
    if image_uri and AgentName.VISION in state["subtask_plan"]:
        vision_message = latest_message_from(state, AgentName.VISION)
        if vision_message is not None:
            vision_cells = vision_message.payload.get("cells", [])
    vision_cells_by_id = {c["cell_id"]: c for c in vision_cells}

    adata = None
    try:
        from nexus_agent.data.object_store import get_anndata

        adata = get_anndata(expression_uri)
    except Exception:
        logger.warning("could not load expression data %s for SHAP evidence", expression_uri, exc_info=True)
        adata = None

    # The one fusion base Analyst predicted with (weights *and* expression
    # projection). SHAP must explain the classifier through that same base,
    # and only a classifier trained on it -- any other pairing yields
    # attributions for a model that was never run.
    from nexus_agent.agents.analyst import active_fusion_base

    from nexus_agent.vision.embedding import configured_embedder_version
    from nexus_agent.vision.omiclip import is_omiclip_version

    morphology_version = (
        vision_cells[0]["embedding_model_version"] if vision_cells else configured_embedder_version()
    )
    active = active_fusion_base(morphology_version)
    fusion_model, projector, fusion_space_id = active.model, active.projector, active.space_id
    if projector is not None and adata is not None:
        from nexus_agent.analyst.ingestion import normalize

        normalize(adata)  # the projector was fitted on log-normalized expression

    classifier_head = None
    try:
        from nexus_agent.learning.celltyping import (
            checkpoint_fusion_space_id,
            latest_promoted_checkpoint_bytes,
            load_checkpoint,
        )

        checkpoint_bytes = latest_promoted_checkpoint_bytes(settings.postgres_dsn)
        if checkpoint_bytes is not None and checkpoint_fusion_space_id(checkpoint_bytes) == fusion_space_id:
            import torch

            clf, refiner, _label_map = load_checkpoint(checkpoint_bytes)
            classifier_head = torch.nn.Sequential(refiner, clf) if refiner is not None else clf
    except Exception:
        logger.warning("could not load the promoted classifier for SHAP evidence", exc_info=True)
        classifier_head = None

    literature_embedder = HashingLiteratureEmbedder()
    # Per-cell claims share a handful of subjects (one per cell type or
    # niche), so each distinct query is retrieved once, not once per cell.
    citations_by_query: dict[str, object] = {}
    bundles: list[ClaimEvidenceBundle] = []

    # Heatmaps explain the encoder that actually embedded the cells. For
    # OmiCLIP, each cell's map targets its own gene-sentence latent, so it
    # shows the image regions supporting the image-expression match.
    image = None
    explain_embedder = None
    text_latent_by_cell: dict[str, np.ndarray] = {}
    if vision_cells:
        try:
            from nexus_agent.data.object_store import get_array

            image = get_array(image_uri)
            if is_omiclip_version(morphology_version):
                from nexus_agent.vision.omiclip import gene_sentences, get_omiclip_embedder

                explain_embedder = get_omiclip_embedder()
                if adata is not None and adata.n_obs == len(vision_cells):
                    expression = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
                    latents = explain_embedder.text_latents(gene_sentences(adata.var_names, expression))
                    text_latent_by_cell = {c["cell_id"]: latents[i] for i, c in enumerate(vision_cells)}
            else:
                from nexus_agent.vision.embedding import get_vgg16_embedder

                explain_embedder = get_vgg16_embedder()
        except Exception:
            logger.warning("could not prepare heatmap inputs for run %s", state["run_id"], exc_info=True)

    shap_inputs = None  # built on the first claim that needs SHAP, then reused
    for agent, claim in produced:
        raw_id = claim["cell_id"]
        claim_id = evidence_claim_id(agent, raw_id)
        artifacts_expected: list[str] = []
        artifacts_present: list[str] = []
        heatmap_uri = None
        heatmap_array = None
        shap_top_genes = None
        citations = None
        no_literature_retrieved = False

        cell = vision_cells_by_id.get(raw_id) if agent == AgentName.ANALYST else None

        # 1. Grad-CAM++ heatmap -- only applicable when real Vision evidence
        # exists for this specific cell (Art. VI §1(1): "where imaging
        # evidence was used").
        if cell is not None:
            artifacts_expected.append("heatmap")
            try:
                from nexus_agent.vision.segmentation import crop_patch
                from nexus_agent.xai.gradcam import grad_cam_plusplus, grad_cam_plusplus_vit

                if image is None or explain_embedder is None:
                    raise RuntimeError("heatmap inputs unavailable (see the earlier warning)")
                xs = [p[0] for p in cell["mask_polygon"]]
                ys = [p[1] for p in cell["mask_polygon"]]
                bbox = (int(min(ys)), int(min(xs)), int(max(ys)) + 1, int(max(xs)) + 1)
                patch = crop_patch(image, bbox)
                if is_omiclip_version(morphology_version):
                    heatmap_array = grad_cam_plusplus_vit(
                        explain_embedder, patch, text_latent_by_cell.get(raw_id)
                    )
                else:
                    heatmap_array = grad_cam_plusplus(explain_embedder, patch)
                artifacts_present.append("heatmap")
            except Exception:
                logger.warning("Grad-CAM++ heatmap failed for claim %s", claim_id, exc_info=True)
                heatmap_array = None  # absent, honestly reflected in coverage

        # 2. SHAP gene importance -- only applicable when real expression
        # data AND a promoted classifier both exist (Art. VI §1(2): "where
        # omics evidence was used" -- and there's a real decision to explain).
        if adata is not None and classifier_head is not None and cell is not None:
            artifacts_expected.append("shap")
            try:
                from nexus_agent.xai.shap_explain import shap_gene_importance

                if shap_inputs is None:
                    shap_inputs = _shap_inputs(adata, projector, vision_cells)
                expression_matrix, _pca_transform, index_by_cell = shap_inputs
                target_expression = expression_matrix[index_by_cell[raw_id]]

                shap_top_genes = shap_gene_importance(
                    fusion_model,
                    classifier_head,
                    np.asarray(cell["embedding_vector"], dtype=np.float64),
                    expression_matrix,
                    target_expression,
                    list(adata.var_names),
                    _pca_transform,
                )
                artifacts_present.append("shap")
            except Exception:
                logger.warning("SHAP gene importance failed for claim %s", claim_id, exc_info=True)
                shap_top_genes = None  # absent, honestly reflected in coverage

        # 3. RAG literature citation -- always attempted; the "no supporting
        # literature retrieved" flag (Art. VI §1(3)) is itself a valid,
        # present artifact, not a failure -- only a hard error (e.g.
        # Postgres unreachable) leaves this artifact genuinely absent.
        artifacts_expected.append("citation")
        try:
            claim_type = _claim_type_for(claim)
            subject = (
                claim.get("cell_type")
                or claim.get("spatial_domain")
                or claim.get("pathway")
                or claim.get("niche_label")
                or claim_type
            )
            query_text = f"{subject} in spatial biology"
            result = citations_by_query.get(query_text)
            if result is None:
                result = retrieve_citations(settings.postgres_dsn, query_text, literature_embedder)
                citations_by_query[query_text] = result
            citations = [c.model_dump(mode="json") for c in result.citations] or None
            no_literature_retrieved = result.no_supporting_literature_retrieved
            artifacts_present.append("citation")
        except Exception:
            logger.warning("literature retrieval failed for claim %s", claim_id, exc_info=True)
            no_literature_retrieved = True  # honest fallback, but not counted as "present"

        bundle = ClaimEvidenceBundle(
            claim_id=claim_id,
            claim_type=_claim_type_for(claim),
            shap_top_genes=shap_top_genes,
            citations=citations,
            no_literature_retrieved=no_literature_retrieved,
            confidence=claim.get("confidence", 0.0),
            artifacts_expected=artifacts_expected,
            artifacts_present=artifacts_present,
            component_version=CRITIC_XAI_VERSION,
        )
        try:
            bundle = with_heatmap(state["run_id"], bundle, heatmap_array)
        except Exception:
            # best-effort: the bundle is still stored, without its heatmap
            logger.warning("could not store the heatmap for claim %s", claim_id, exc_info=True)
        bundles.append(bundle)

    # One connection for the whole run, in chunks so one bad chunk doesn't
    # lose every claim's evidence (best-effort persistence, see CLAUDE.md).
    for start in range(0, len(bundles), EVIDENCE_BATCH_SIZE):
        chunk = bundles[start : start + EVIDENCE_BATCH_SIZE]
        try:
            store_evidence_bundles(settings.postgres_dsn, state["run_id"], state["task_id"], chunk)
        except Exception:
            logger.warning(
                "could not store evidence bundles %s..%s", chunk[0].claim_id, chunk[-1].claim_id, exc_info=True
            )


def _plausibility_review(state: RunState) -> dict | None:
    """Advisory plausibility/consistency flags over every claim producer's
    latest output (`analysis/plausibility.py`). Real path only; a failure is
    logged and leaves the report without flags, never fails the run."""
    if not state.get("expression_uri"):
        return None
    try:
        from nexus_agent.analysis.plausibility import review
        from nexus_agent.shared.schemas import goal_context

        def _payload(agent):
            message = latest_message_from(state, agent)
            return message.payload if message is not None else None

        tissue, _species = goal_context(state)
        return review(
            analyst_payload=_payload(AgentName.ANALYST),
            spatial_payload=_payload(AgentName.SPATIAL),
            biology_payload=_payload(AgentName.BIOLOGY),
            tissue=tissue,
            image_used=bool(state.get("image_uri")) and AgentName.VISION in state.get("subtask_plan", []),
        )
    except Exception:
        logger.warning("plausibility review failed for run %s", state.get("run_id"), exc_info=True)
        return None



def critic_node(state: RunState) -> dict:
    reviewed = state["history"][-1]  # the agent output under review
    forced = state.get("force_verdict")
    verdict = forced or _default_verdict(reviewed.confidence)

    prior_vetoes = sum(
        1
        for m in state["history"][:-1]
        if m.from_agent == AgentName.CRITIC
        and m.to_agent == reviewed.from_agent
        and m.payload.get("verdict") == Verdict.VETO.value
    )
    veto_cap_hit = not forced and verdict == Verdict.VETO and prior_vetoes >= MAX_VETOES_PER_AGENT
    if veto_cap_hit:
        verdict = Verdict.ESCALATE

    to_agent = {
        Verdict.PASS: AgentName.REPORT,
        Verdict.VETO: reviewed.from_agent,
        Verdict.ESCALATE: AgentName.HUMAN_REVIEW,
    }[verdict]

    # Retained structured reasoning (Art. IV §2) -- persisted as part of the
    # checkpointed MessageEnvelope, not just logged for debugging.
    if forced:
        reasoning = [f"verdict forced to {verdict.value} for testing (force_verdict override)"]
    else:
        reasoning = [
            f"reviewed confidence {reviewed.confidence:.2f} vs. thresholds "
            f"(escalate < {ESCALATE_CONFIDENCE_THRESHOLD}, veto < {VETO_CONFIDENCE_THRESHOLD}) -> {verdict.value}"
        ]
        if veto_cap_hit:
            reasoning.append(
                f"{reviewed.from_agent.value} was already vetoed {prior_vetoes} time(s) this run "
                f"(cap: {MAX_VETOES_PER_AGENT}) and is still in the veto band; escalating to human "
                "review instead of re-routing again (Art. IV §3)"
            )

    payload = {
        "component_version": stamp(AgentName.CRITIC).model_dump(mode="json"),
        "verdict": verdict.value,
        "reviewed_confidence": reviewed.confidence,
        "reasoning": reasoning,
    }
    if verdict == Verdict.VETO:
        payload["objection"] = (
            "stub: forced veto for testing the re-route path (Art. IV §3)"
            if forced
            else f"confidence {reviewed.confidence:.2f} below veto threshold {VETO_CONFIDENCE_THRESHOLD}"
        )

    if verdict == Verdict.PASS and reviewed.from_agent in CLAIM_PRODUCERS:
        _generate_evidence_bundles(state)
        plausibility = _plausibility_review(state)
        if plausibility is not None:
            payload["plausibility"] = plausibility
            if plausibility["flags"]:
                reasoning.append(
                    f"{len(plausibility['flags'])} plausibility flag(s) recorded for the report (advisory)"
                )

    envelope = build_envelope(
        state,
        from_agent=AgentName.CRITIC,
        to_agent=to_agent,
        payload=payload,
        confidence=0.9,
    )
    # Clear the test hook after one use so a forced veto/escalate doesn't loop forever.
    return {"history": [envelope], "verdict": verdict, "force_verdict": None}
