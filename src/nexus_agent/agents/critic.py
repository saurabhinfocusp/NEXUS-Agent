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

from nexus_agent.agents.common import (
    CLAIM_CONFIDENCE_FLOOR,
    build_envelope,
    evidence_claim_id,
    latest_message_from,
    makes_claims,
    structure_withheld,
)
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName, Verdict
from nexus_agent.shared.versioning import stamp

VETO_CONFIDENCE_THRESHOLD = CLAIM_CONFIDENCE_FLOOR
ESCALATE_CONFIDENCE_THRESHOLD = 0.15

# How many times Critic will veto the same agent within one run before
# escalating to human review instead (Art. IV §3: re-routing is error
# *recovery*, not an unbounded loop). On the real path a vetoed agent retries
# with a more cautious method (Analyst: broader cell classes; Spatial: coarser
# niches), and a retry that changes nothing escalates at once
# (`_retry_changed_nothing`). New engineering value, not an Article XII number.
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

    # A section-centred base (`GraphFusionTransformer.centre_per_section`)
    # needs the whole section's mean input, since SHAP runs it per cell.
    morphology = np.asarray([c["embedding_vector"] for c in vision_cells], dtype=np.float64)
    section_mean = np.concatenate([morphology.mean(axis=0), transform(expression_matrix).mean(axis=0)])
    return expression_matrix, transform, index_by_cell, section_mean


def _cell_patch(image: np.ndarray, cell: dict) -> np.ndarray:
    from nexus_agent.vision.segmentation import crop_patch

    xs = [p[0] for p in cell["mask_polygon"]]
    ys = [p[1] for p in cell["mask_polygon"]]
    return crop_patch(image, (int(min(ys)), int(min(xs)), int(max(ys)) + 1, int(max(xs)) + 1))


def _batched_heatmaps(
    produced, vision_cells_by_id, image, explain_embedder, morphology_version, text_latent_by_cell, run_id
) -> dict[str, np.ndarray]:
    """Grad-CAM++ for every Analyst claim with Vision evidence, in batches
    (`xai/gradcam.py::*_batch` -- the same maps as one pass per cell, in a
    fraction of the passes). A cell missing from the result had no map made;
    the failure is logged, and coverage reports the artifact as absent."""
    from nexus_agent.vision.omiclip import is_omiclip_version

    cell_ids = list(
        dict.fromkeys(
            claim["cell_id"]
            for agent, claim in produced
            if agent == AgentName.ANALYST and claim["cell_id"] in vision_cells_by_id
        )
    )
    if not cell_ids:
        return {}
    if image is None or explain_embedder is None:
        logger.warning("heatmap inputs unavailable for run %s (see the earlier warning)", run_id)
        return {}

    from nexus_agent.xai.gradcam import grad_cam_plusplus_batch, grad_cam_plusplus_vit_batch

    patches, kept = [], []
    for cell_id in cell_ids:
        try:
            patches.append(_cell_patch(image, vision_cells_by_id[cell_id]))
            kept.append(cell_id)
        except Exception:
            logger.warning("could not crop cell %s for its heatmap", cell_id, exc_info=True)
    try:
        if is_omiclip_version(morphology_version):
            maps = grad_cam_plusplus_vit_batch(explain_embedder, patches, [text_latent_by_cell.get(c) for c in kept])
        else:
            maps = grad_cam_plusplus_batch(explain_embedder, patches)
    except Exception:
        logger.warning("batched Grad-CAM++ failed for run %s", run_id, exc_info=True)
        return {}
    return dict(zip(kept, maps))


class _CatalogedCorpus:
    """Which retrieved passages may serve as evidence (Constitution Art. X
    §6): with the data catalog on, only passages in the pinned snapshot of
    the literature corpus -- a passage added to `literature_chunks` after
    the snapshot, or altered since, is dropped rather than cited."""

    def __init__(self, hashes: frozenset[str] | None, snapshot: str | None, note: str | None = None):
        self.hashes, self.snapshot, self.note = hashes, snapshot, note
        self.dropped = 0

    @classmethod
    def load(cls) -> "_CatalogedCorpus":
        from nexus_agent.data import catalog
        from nexus_agent.xai.literature_rag import LITERATURE_CATALOG_NAME

        try:
            manifest = catalog.pinned(catalog.LITERATURE_CORPUS, LITERATURE_CATALOG_NAME)
        except catalog.CatalogMissing as exc:
            return cls(frozenset(), None, str(exc))  # required, and nothing catalogued: cite nothing
        except Exception as exc:
            logger.warning("could not load the catalogued literature corpus", exc_info=True)
            return cls(frozenset(), None, f"corpus catalog unreadable ({type(exc).__name__})")
        if manifest is None:
            return cls(None, None)  # catalog off, or prefer with no snapshot: unchecked
        return cls(frozenset(r["sha256"] for r in manifest), catalog.canonical_sha256(manifest))

    def admits(self, text: str) -> bool:
        if self.hashes is None:
            return True
        from nexus_agent.xai.literature_rag import passage_hash

        return passage_hash(text) in self.hashes

    def summary(self) -> dict | None:
        if self.hashes is None:
            return None
        return {
            "literature_corpus_snapshot": self.snapshot,
            "uncatalogued_citations_dropped": self.dropped,
            **({"note": self.note} if self.note else {}),
        }


class _Literature:
    """Citations for one run's claims. Each distinct subject is looked up
    once: per-cell claims share a handful of cell types and niches."""

    def __init__(self, state: RunState):
        from nexus_agent.shared.config import settings
        from nexus_agent.xai.literature_rag import corpus_embedder

        self.dsn = settings.postgres_dsn
        self.corpus = _CatalogedCorpus.load()
        self.embedder, self.n_passages, self.note = None, 0, None
        self.results: dict = {}  # ClaimSubject -> list of citation dicts
        self.failed = 0
        try:
            self.embedder, self.n_passages = corpus_embedder(self.dsn)
            if self.embedder is None:
                self.note = "The literature corpus is empty: no claim was checked against literature."
        except Exception:
            logger.warning("literature corpus unavailable", exc_info=True)
            self.note = "The literature corpus could not be read: no claim was checked against literature."
        # What each claim asks about, with the genes it rests on.
        analyst = latest_message_from(state, AgentName.ANALYST)
        self.genes_by_type: dict[str, set[str]] = {}
        for c in ((analyst.payload.get("annotation") or {}).get("clusters") or []) if analyst else []:
            self.genes_by_type.setdefault(c["cell_type"], set()).update(c.get("evidence_genes") or [])
        spatial = latest_message_from(state, AgentName.SPATIAL)
        niches = ((spatial.payload.get("analysis") or {}).get("niches") or []) if spatial else []
        self.identity_by_niche = {n["niche"]: n.get("annotation") or {} for n in niches}

    def subject(self, agent: AgentName, claim: dict):
        """None when a claim names nothing the literature could be asked
        about (an unnamed cell, a niche with no marker-based identity) or
        rests on no genes (a label from a reference)."""
        from nexus_agent.xai.literature_rag import ClaimSubject

        if agent == AgentName.BIOLOGY:
            kind, name, genes = "pathway", claim.get("pathway"), claim.get("gene_set") or []
        elif agent == AgentName.SPATIAL:
            identity = self.identity_by_niche.get(claim.get("niche_label"), {})
            name = identity.get("cell_type")
            kind, name, genes = "cell_type", None if name == "Unassigned" else name, identity.get("evidence_genes") or []
        else:
            name = claim.get("cell_type")
            kind, genes = "cell_type", self.genes_by_type.get(name) or []
        return ClaimSubject(kind=kind, name=name, genes=tuple(sorted(genes))) if name and genes else None

    def for_claim(self, agent: AgentName, claim: dict) -> tuple[list[dict] | None, bool]:
        """`(citations, whether the corpus was searched for this claim)`."""
        if self.embedder is None:
            return None, False
        subject = self.subject(agent, claim)
        if subject is None:
            return None, True
        if subject not in self.results:
            from nexus_agent.xai.literature_rag import retrieve_support

            try:
                found = retrieve_support(self.dsn, subject, self.embedder).citations
            except Exception:
                logger.warning("literature retrieval failed for %s", subject.name, exc_info=True)
                self.failed += 1
                self.results[subject] = None
            else:
                kept = [c for c in found if self.corpus.admits(c.text)]
                self.corpus.dropped += len(found) - len(kept)
                # The quote stands in for the passage: the same abstract would
                # otherwise be stored with every cell of a type.
                self.results[subject] = [c.model_dump(mode="json", exclude={"text"}) for c in kept]
        found = self.results[subject]
        # Each claim keeps its best citation; the message keeps them all.
        return found[:1] if found else None, found is not None

    def summary(self) -> dict:
        subjects = [
            {"kind": s.kind, "name": s.name, "genes": list(s.genes), "citations": found}
            for s, found in self.results.items() if found is not None
        ]
        if self.failed:
            self.note = f"Literature retrieval failed for {self.failed} subject(s)."
        return {
            "catalog": self.corpus.summary(),
            "literature": {
                "n_passages": self.n_passages,
                "embedding_model": self.embedder.model_version if self.embedder else None,
                "subjects": subjects,
                "note": self.note,
            },
        }


def _generate_evidence_bundles(state: RunState, withheld: dict[str, str] | None = None) -> dict | None:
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

    produced: list[tuple[AgentName, dict]] = []
    for agent in CLAIM_PRODUCERS:
        if withheld and agent.value in withheld:
            continue  # withheld claims never reach the report, so get no evidence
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

    literature = _Literature(state)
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

    heatmaps_by_cell = _batched_heatmaps(
        produced, vision_cells_by_id, image, explain_embedder, morphology_version, text_latent_by_cell, state["run_id"]
    )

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
            heatmap_array = heatmaps_by_cell.get(raw_id)  # computed in batches above
            if heatmap_array is not None:
                artifacts_present.append("heatmap")
            # else: absent (failure logged by _batched_heatmaps), honestly reflected in coverage

        # 2. SHAP gene importance -- only applicable when real expression
        # data AND a promoted classifier both exist (Art. VI §1(2): "where
        # omics evidence was used" -- and there's a real decision to explain).
        if adata is not None and classifier_head is not None and cell is not None:
            artifacts_expected.append("shap")
            try:
                from nexus_agent.xai.shap_explain import shap_gene_importance

                if shap_inputs is None:
                    shap_inputs = _shap_inputs(adata, projector, vision_cells)
                expression_matrix, _pca_transform, index_by_cell, section_mean = shap_inputs
                target_expression = expression_matrix[index_by_cell[raw_id]]

                shap_top_genes = shap_gene_importance(
                    fusion_model,
                    classifier_head,
                    np.asarray(cell["embedding_vector"], dtype=np.float64),
                    expression_matrix,
                    target_expression,
                    list(adata.var_names),
                    _pca_transform,
                    section_mean=section_mean if getattr(fusion_model, "centre_per_section", False) else None,
                )
                artifacts_present.append("shap")
            except Exception:
                logger.warning("SHAP gene importance failed for claim %s", claim_id, exc_info=True)
                shap_top_genes = None  # absent, honestly reflected in coverage

        # 3. Literature. "No supporting literature retrieved" (Art. VI
        # §1(3)) is a valid, present artifact -- but only when there was a
        # corpus to search; an empty or unreachable one leaves it absent.
        artifacts_expected.append("citation")
        citations, searched = literature.for_claim(agent, claim)
        no_literature_retrieved = not citations
        if searched:
            artifacts_present.append("citation")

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
    return literature.summary()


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



def _review(state: RunState) -> tuple[Verdict, "object", list[str], dict, dict[str, str]]:
    """`(verdict, reviewed message, reasoning, gated confidences, withheld)`.

    Every claim producer that ran is gated on its own latest confidence, not
    only the one that handed the run to Critic: with Spatial and Biology in
    the plan the last message is Biology's, and gating only that let a
    Spatial confidence of 0.22 through (whole-run null experiments,
    `benchmark/comparison.py::make_null`). Producers whose claims a failed
    null test withholds (`agents/common.py::structure_withheld`) are not
    gated -- their claims are not reported -- and if every producer is
    withheld there is nothing supported to report, so the run escalates.
    Nor is a producer that claimed nothing (no cell named, no significant
    pathway): a negative result is not a doubtful one. If no producer claimed
    anything the run escalates too. The first producer in pipeline order that
    falls in the veto band is the one vetoed, so everything downstream of it
    is recomputed too.
    """
    producers = [(a, m) for a in CLAIM_PRODUCERS if (m := latest_message_from(state, a)) is not None]
    withheld = structure_withheld(state)
    reasoning = [f"withheld {agent}: {why}" for agent, why in withheld.items()]
    forced = state.get("force_verdict")
    if forced:
        return forced, state["history"][-1], [f"verdict forced to {forced.value} for testing (force_verdict override)"], {}, withheld
    if not producers:  # e.g. a Vision-only plan: review the message that reached Critic
        reviewed = state["history"][-1]
        verdict = _default_verdict(reviewed.confidence)
        return verdict, reviewed, [
            f"reviewed {reviewed.from_agent.value} confidence {reviewed.confidence:.2f} vs. thresholds "
            f"(escalate < {ESCALATE_CONFIDENCE_THRESHOLD}, veto < {VETO_CONFIDENCE_THRESHOLD}) -> {verdict.value}"
        ], {}, withheld
    gated = [(a, m) for a, m in producers if a.value not in withheld]
    if not gated:
        reasoning.append("every claim producer's output is withheld by a failed null test; nothing to report")
        return Verdict.ESCALATE, producers[0][1], reasoning, {}, withheld
    if state.get("expression_uri"):
        silent = [a.value for a, m in gated if not makes_claims(m)]
        if silent:
            reasoning.append(f"not gated, no claims made: {', '.join(silent)}")
        if len(silent) == len(gated):
            reasoning.append("no claim producer found anything it could claim; nothing to report")
            return Verdict.ESCALATE, gated[0][1], reasoning, {}, withheld
        gated = [(a, m) for a, m in gated if a.value not in silent]
    confidences = {a.value: round(float(m.confidence), 4) for a, m in gated}
    verdicts = [(a, m, _default_verdict(m.confidence)) for a, m in gated]
    for wanted in (Verdict.ESCALATE, Verdict.VETO):
        hit = next(((a, m) for a, m, v in verdicts if v == wanted), None)
        if hit is not None:
            verdict, reviewed = wanted, hit[1]
            break
    else:
        verdict, reviewed = Verdict.PASS, gated[-1][1]
    reasoning.append(
        "gated each producer's confidence ("
        + ", ".join(f"{a} {c:.2f}" for a, c in confidences.items())
        + f") vs. thresholds (escalate < {ESCALATE_CONFIDENCE_THRESHOLD}, veto < {VETO_CONFIDENCE_THRESHOLD}) "
        f"-> {verdict.value}" + (f" on {reviewed.from_agent.value}" if verdict != Verdict.PASS else "")
    )
    return verdict, reviewed, reasoning, confidences, withheld


def _retry_changed_nothing(state: RunState, reviewed) -> bool:
    """On the real path, whether `reviewed` repeats the confidence its agent
    was last vetoed for: the agent had no other method to fall back on, and
    another retry would recompute the same answer."""
    if not state.get("expression_uri"):
        return False
    vetoed = [
        m for m in state["history"]
        if m.from_agent == AgentName.CRITIC
        and m.payload.get("verdict") == Verdict.VETO.value
        and m.payload.get("reviewed_agent") == reviewed.from_agent.value
    ]
    return bool(vetoed) and abs(vetoed[-1].payload["reviewed_confidence"] - reviewed.confidence) < 1e-9


def critic_node(state: RunState) -> dict:
    forced = state.get("force_verdict")
    verdict, reviewed, reasoning, gated, withheld = _review(state)

    prior_vetoes = sum(
        1
        for m in state["history"]
        if m.from_agent == AgentName.CRITIC
        and m.to_agent == reviewed.from_agent
        and m.payload.get("verdict") == Verdict.VETO.value
    )
    veto_cap_hit = not forced and verdict == Verdict.VETO and prior_vetoes >= MAX_VETOES_PER_AGENT
    if veto_cap_hit:
        verdict = Verdict.ESCALATE
        reasoning.append(
            f"{reviewed.from_agent.value} was already vetoed {prior_vetoes} time(s) this run "
            f"(cap: {MAX_VETOES_PER_AGENT}) and is still in the veto band; escalating to human "
            "review instead of re-routing again (Art. IV §3)"
        )
    elif not forced and verdict == Verdict.VETO and _retry_changed_nothing(state, reviewed):
        verdict = Verdict.ESCALATE
        reasoning.append(
            f"{reviewed.from_agent.value}'s retry gave the same confidence it was vetoed for; another would too, "
            "so escalating to human review"
        )

    to_agent = {
        Verdict.PASS: AgentName.REPORT,
        Verdict.VETO: reviewed.from_agent,
        Verdict.ESCALATE: AgentName.HUMAN_REVIEW,
    }[verdict]

    payload = {
        "component_version": stamp(AgentName.CRITIC).model_dump(mode="json"),
        "verdict": verdict.value,
        "reviewed_agent": reviewed.from_agent.value,
        "reviewed_confidence": reviewed.confidence,
        "gated_confidences": gated,
        "withheld": withheld,
        "reasoning": reasoning,
    }
    if verdict == Verdict.VETO:
        payload["objection"] = (
            "stub: forced veto for testing the re-route path (Art. IV §3)"
            if forced
            else f"confidence {reviewed.confidence:.2f} below veto threshold {VETO_CONFIDENCE_THRESHOLD}"
        )

    if verdict == Verdict.PASS and reviewed.from_agent in CLAIM_PRODUCERS:
        evidence = _generate_evidence_bundles(state, withheld) or {}
        literature = evidence.get("literature")
        if literature is not None:
            payload["literature"] = literature
            cited = sum(bool(s["citations"]) for s in literature["subjects"])
            reasoning.append(
                literature["note"]
                or f"literature: {cited} of {len(literature['subjects'])} distinct claims have a supporting passage"
            )
        catalog_check = evidence.get("catalog")
        if catalog_check is not None:
            payload["data_catalog"] = catalog_check
            if catalog_check["uncatalogued_citations_dropped"]:
                reasoning.append(
                    f"{catalog_check['uncatalogued_citations_dropped']} retrieved citation(s) dropped: "
                    "not in the catalogued literature corpus (Art. X §6)"
                )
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
