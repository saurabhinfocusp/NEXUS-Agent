"""Biology (Enrichment) Agent (Constitution Art. III §4, Art. V §1).

Runs after Spatial (or directly after Analyst if Spatial wasn't requested)
and interprets *groups of cells* -- Spatial's niches when Spatial ran, else
Analyst's expression clusters -- through the genes that mark each group:

- **Input genes**: each group's significant marker genes (Wilcoxon, BH FDR
  < 0.05) that reproduce in >= 60% of bootstrap resamples
  (`analysis/markers.py`), not the whole sample's most variable genes.
  Pathways are then tied to a place in the tissue ("niche 2: GABAergic
  synapse"), not to the sample as a whole.
- **Background**: the genes the sample measured. Testing a targeted panel
  against the whole genome reports the panel's design as biology
  (`analysis/enrichment.py`).
- **Libraries**: species-aware -- Enrichr's KEGG/Reactome/MSigDB Hallmark
  fetched once and tested locally (hypergeometric, BH FDR over all terms),
  plus g:Profiler with the same custom background.
- **Reported terms**: only FDR < 0.05.
- **Confidence**: the mean bootstrap stability of the term's overlapping
  marker genes -- how reliably the evidence reproduces. It is not
  `1 - p`, which reads a non-significant FDR of 0.12 as "88% confident".

STRING's public REST API is queried for protein-interaction network support
-- best-effort, like every network call here. Literature support reuses
`xai/literature_rag.py::retrieve_citations`, folded into `reasoning`, since
Critic's evidence-bundle generation attaches a citation artifact per claim
independently (Art. VI §3).

Like Spatial, Biology *is* a biological-claim producer (Art. III §2), so its
output routes through Critic.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from nexus_agent.agents.common import build_envelope, resolve_stub_confidence
from nexus_agent.graph.state import RunState
from nexus_agent.shared.schemas import AgentName
from nexus_agent.shared.versioning import stamp

from nexus_agent.analysis.enrichment import ENRICHMENT_MAX_FDR, LIBRARIES

# Enrichr libraries for human samples (mouse: analysis/enrichment.py).
# Art. XII does not name these; new engineering values.
ENRICHR_LIBRARIES = LIBRARIES["human"]
STRING_API_URL = "https://string-db.org/api/json/network"
# A group needs at least this many stable markers to be tested at all.
MIN_QUERY_GENES = 3
STABLE_MARKER_FRACTION = 0.6
N_STRING_GENES = 20


class EnrichmentClaim(BaseModel):
    """Biology agent's output contract. `cell_id` is deliberately reused
    (not renamed) to hold the pathway/term identifier -- Critic's
    `_generate_evidence_bundles` reads `claim["cell_id"]` generically as
    the claim's id for every claim-producing agent; an enrichment result
    has no per-cell identity, so this keeps that lookup agent-agnostic
    instead of special-casing Biology there (see agents/critic.py).
    """

    cell_id: str
    pathway: str
    gene_set: list[str]
    p_value: float = Field(ge=0.0, le=1.0)
    fdr: float | None = Field(default=None, ge=0.0, le=1.0)
    source_db: str
    confidence: float = Field(ge=0.0, le=1.0)
    # The niche/cluster whose markers produced this term, and the effect
    # size beside the p-value. Optional so older payloads still validate.
    group: str | None = None
    odds_ratio: float | None = None


def _stub_claim() -> EnrichmentClaim:
    return EnrichmentClaim(
        cell_id="stub-pathway-0",
        pathway="stub-pathway-0",
        gene_set=["STUB1"],
        p_value=0.5,
        fdr=0.5,
        source_db="stub",
        confidence=0.5,
    )


def _marker_groups(state: RunState, adata, tissue: str | None) -> tuple[dict[str, list[dict]], str, list[str]]:
    """`({group: markers with stability}, source, reasoning)`. Spatial's
    niches when Spatial ran (markers already computed there), else
    Analyst's expression clusters, else clusters computed here."""
    from nexus_agent.agents.common import latest_message_from

    spatial = latest_message_from(state, AgentName.SPATIAL)
    reasoning: list[str] = []
    if spatial is not None and spatial.payload.get("analysis", {}).get("niches"):
        if spatial.payload["analysis"].get("spatially_structured") is False:
            # Niches that failed the shuffled-coordinate control are withheld
            # from the report (agents/common.py::structure_withheld); pathways
            # are tested on expression clusters instead, which stay valid.
            reasoning.append("niches failed the spatial-structure test; enrichment tested on expression clusters")
        else:
            niches = spatial.payload["analysis"]["niches"]
            return {n["niche"]: n.get("markers", []) for n in niches}, "spatial niches", []

    analyst = latest_message_from(state, AgentName.ANALYST)
    if analyst is not None and analyst.payload.get("annotation", {}).get("clusters"):
        clusters = analyst.payload["annotation"]["clusters"]
        return {c["cluster"]: c.get("markers", []) for c in clusters}, "expression clusters", reasoning

    from nexus_agent.analysis.annotation import annotate_cells

    _types, _conf, clusters, cluster_reasoning = annotate_cells(adata, tissue)
    return {c["cluster"]: c.get("markers", []) for c in clusters}, "expression clusters", reasoning + cluster_reasoning


def _stable(markers: list[dict]) -> list[dict]:
    return [m for m in markers if m.get("stability", 0.0) >= STABLE_MARKER_FRACTION]


def _term_confidence(overlap: list[str], markers: list[dict]) -> float:
    stability = {m["gene"]: m.get("stability", 0.0) for m in markers}
    values = [stability.get(g, 0.0) for g in overlap]
    return float(sum(values) / len(values)) if values else 0.0


def _run_enrichr_local(
    groups: dict[str, list[dict]], background: list[str], species: str
) -> tuple[list[EnrichmentClaim], list[str], int]:
    """Returns `(claims, reasoning, number of libraries that loaded)`."""
    from nexus_agent.analysis import enrichment
    from nexus_agent.analysis.enrichment import CROSS_SPECIES_LIBRARIES, libraries_for

    claims: list[EnrichmentClaim] = []
    reasoning: list[str] = []
    loaded = 0
    organism = "Mouse" if species == "mouse" else "Human"
    for library in libraries_for(species):
        try:
            gene_sets = enrichment.fetch_library(library, organism)
        except Exception as exc:  # noqa: BLE001 -- network-dependent
            reasoning.append(f"Enrichr library {library} unavailable ({exc}); skipped")
            continue
        loaded += 1
        n_terms = 0
        for group, markers in groups.items():
            query = [m["gene"] for m in markers]
            for row in enrichment.over_representation(query, background, gene_sets):
                if row["fdr"] >= ENRICHMENT_MAX_FDR:
                    continue
                n_terms += 1
                claims.append(
                    EnrichmentClaim(
                        cell_id=f"{group}:{row['term']}",
                        pathway=row["term"],
                        gene_set=row["overlap"],
                        p_value=min(1.0, row["p_value"]),
                        fdr=row["fdr"],
                        source_db=f"Enrichr:{library}",
                        confidence=_term_confidence(row["overlap"], markers),
                        group=group,
                        odds_ratio=row["odds_ratio"],
                    )
                )
        note = " (human gene sets matched by symbol)" if library in CROSS_SPECIES_LIBRARIES.get(species, set()) else ""
        reasoning.append(
            f"{library}{note}: {n_terms} term(s) at FDR < {ENRICHMENT_MAX_FDR} across {len(groups)} group(s), "
            f"background = the measured genes each library annotates (of {len(background)} measured)"
        )
    return claims, reasoning, loaded


# Pathways and processes only. g:Profiler's default also searches TRANSFAC
# motifs, miRTarBase, Human Protein Atlas tissue terms, CORUM and GO
# cellular component; on real samples those came back as "Factor: E2F-4;
# motif ...", "Seminal vesicle; glandular cells" (for breast tissue) and
# "extracellular region" -- not findings about the niche's biology.
GPROFILER_SOURCES = ["GO:BP", "KEGG", "REAC", "WP"]


def _run_gprofiler(
    groups: dict[str, list[dict]], background: list[str], species: str
) -> tuple[list[EnrichmentClaim], list[str], bool]:
    """g:Profiler with the measured genes as a custom background, all groups
    in one multi-query call. Its p-values are already multiple-testing
    corrected (g:SCS). Returns `(claims, reasoning, succeeded)`."""
    from nexus_agent.analysis.species import GPROFILER_ORGANISM

    claims: list[EnrichmentClaim] = []
    if not groups:
        return claims, [], False
    try:
        from gprofiler import GProfiler

        client = GProfiler(return_dataframe=True)
        results = client.profile(
            organism=GPROFILER_ORGANISM.get(species, "hsapiens"),
            query={g: [m["gene"] for m in ms] for g, ms in groups.items()},
            background=list(background),
            domain_scope="custom_annotated",
            sources=GPROFILER_SOURCES,
            user_threshold=ENRICHMENT_MAX_FDR,
            no_evidences=False,
        )
        for _, row in results.iterrows():
            p_value = float(row["p_value"])
            if p_value >= ENRICHMENT_MAX_FDR:
                continue
            group = str(row["query"]) if "query" in row else next(iter(groups))
            markers = groups.get(group, [])
            if "intersections" in row and isinstance(row["intersections"], (list, tuple)):
                overlap = [str(g) for g in row["intersections"]]
            else:
                overlap = [m["gene"] for m in markers]
            claims.append(
                EnrichmentClaim(
                    cell_id=f"{group}:{row['native']}",
                    pathway=str(row["name"]),
                    gene_set=overlap,
                    p_value=p_value,
                    fdr=p_value,
                    source_db=f"g:Profiler:{row['source']}" if "source" in row else "g:Profiler",
                    confidence=_term_confidence(overlap, markers),
                    group=group,
                )
            )
        return claims, [f"g:Profiler (custom background): {len(claims)} term(s) at adjusted p < {ENRICHMENT_MAX_FDR}"], True
    except Exception as exc:  # noqa: BLE001
        return claims, [f"g:Profiler query failed/unavailable ({exc}); skipped"], False


def _string_interaction_support(genes: list[str], species: str = "human") -> tuple[dict | None, str]:
    """Best-effort STRING REST API call -- network-optional by design, same
    try/except convention `agents/critic.py` uses for its own external
    calls. Returns (support dict or None, one reasoning line).
    """
    if not genes:
        return None, "no gene set to query STRING with"

    import requests

    from nexus_agent.analysis.species import NCBI_TAXON

    try:
        response = requests.post(
            STRING_API_URL,
            data={"identifiers": "%0d".join(genes[:N_STRING_GENES]), "species": NCBI_TAXON.get(species, 9606)},
            timeout=5,
        )
        response.raise_for_status()
        interactions = response.json()
        support = {"interaction_count": len(interactions)}
        return support, f"STRING reported {len(interactions)} interaction(s) among the top gene set"
    except Exception as exc:  # noqa: BLE001
        return None, f"STRING REST API unavailable ({exc}); interaction-network support omitted"


def _literature_support(pathways: list[str]) -> str:
    """Reuses `xai/literature_rag.py::retrieve_citations` rather than
    duplicating RAG logic -- folded into reasoning, since Critic's own
    per-claim evidence-bundle generation already attaches a citation
    artifact independently (Art. VI §3).
    """
    if not pathways:
        return "no pathway/term to retrieve literature support for"

    try:
        from nexus_agent.shared.config import settings
        from nexus_agent.xai.literature_rag import HashingLiteratureEmbedder, retrieve_citations

        query_text = f"{pathways[0]} pathway in spatial biology"
        result = retrieve_citations(settings.postgres_dsn, query_text, HashingLiteratureEmbedder())
        if result.no_supporting_literature_retrieved:
            return f"no supporting literature retrieved for {pathways[0]!r}"
        return f"{len(result.citations)} literature citation(s) retrieved for {pathways[0]!r}"
    except Exception as exc:  # noqa: BLE001
        return f"literature retrieval unavailable ({exc})"


def _run_enrichment(state: RunState, expression_uri: str) -> tuple[list[EnrichmentClaim], float, list[str], dict]:
    from nexus_agent.analysis.species import resolve_species
    from nexus_agent.analyst.ingestion import normalize
    from nexus_agent.data.object_store import get_anndata
    from nexus_agent.shared.schemas import goal_context

    adata = get_anndata(expression_uri)
    normalize(adata)
    tissue, species_override = goal_context(state)
    species = resolve_species(adata.var_names, species_override)
    background = [str(g) for g in adata.var_names]

    all_groups, source, reasoning = _marker_groups(state, adata, tissue)
    groups = {g: _stable(ms) for g, ms in all_groups.items()}
    groups = {g: ms for g, ms in groups.items() if len(ms) >= MIN_QUERY_GENES}
    reasoning.append(
        f"species {species}; enrichment input = stable markers of {len(groups)}/{len(all_groups)} {source} "
        f"with >= {MIN_QUERY_GENES} stable marker(s)"
    )
    summary = {"species": species, "source": source, "background_size": len(background), "tested_groups": sorted(groups)}

    if not groups:
        reasoning.append("no group had enough stable marker genes to test; falling back to a placeholder claim")
        return [_stub_claim()], 0.1, reasoning, summary

    enrichr_claims, enrichr_reasoning, libraries_loaded = _run_enrichr_local(groups, background, species)
    gprofiler_claims, gprofiler_reasoning, gprofiler_ok = _run_gprofiler(groups, background, species)
    reasoning.extend(enrichr_reasoning)
    reasoning.extend(gprofiler_reasoning)
    claims = sorted(enrichr_claims + gprofiler_claims, key=lambda c: (c.fdr if c.fdr is not None else c.p_value))

    string_genes = [m["gene"] for ms in groups.values() for m in ms[:5]]
    _string_support, string_reasoning = _string_interaction_support(string_genes, species)
    reasoning.append(string_reasoning)
    reasoning.append(_literature_support([c.pathway for c in claims[:1]]))

    if claims:
        confidence = sum(c.confidence for c in claims) / len(claims)
    elif libraries_loaded or gprofiler_ok:
        # Tested properly and nothing was significant: a negative result,
        # not a failure. No claims; the message's confidence is how robust
        # the tested input was.
        stabilities = [m["stability"] for ms in groups.values() for m in ms]
        confidence = float(sum(stabilities) / len(stabilities))
        reasoning.append(f"no term reached FDR < {ENRICHMENT_MAX_FDR} in any group; no pathway claims")
    else:
        claims = [_stub_claim()]
        # Below Critic's escalate threshold (agents/critic.py's
        # ESCALATE_CONFIDENCE_THRESHOLD = 0.15), not merely its veto
        # threshold -- Biology's real path recomputes this exact same
        # result deterministically on a retry, so a veto-band confidence
        # here would loop forever. Mirrors agents/vision.py's zero-cells
        # fallback (0.05), which escalates to human_review instead.
        confidence = 0.1
        reasoning.append("no enrichment backend was reachable; falling back to a placeholder claim")

    return claims, confidence, reasoning, summary


def biology_node(state: RunState) -> dict:
    expression_uri = state.get("expression_uri")

    summary: dict | None = None
    if expression_uri:
        claims, confidence, reasoning, summary = _run_enrichment(state, expression_uri)
    else:
        claims = [_stub_claim()]
        confidence, reasoning = resolve_stub_confidence(state, AgentName.BIOLOGY, default=0.5, retry_confidence=0.6)

    envelope = build_envelope(
        state,
        from_agent=AgentName.BIOLOGY,
        to_agent=AgentName.CRITIC,
        payload={
            "component_version": stamp(AgentName.BIOLOGY).model_dump(mode="json"),
            "claims": [claim.model_dump(mode="json") for claim in claims],
            "reasoning": reasoning,
            **({"analysis": summary} if summary is not None else {}),
        },
        confidence=confidence,
    )
    return {"history": [envelope]}
