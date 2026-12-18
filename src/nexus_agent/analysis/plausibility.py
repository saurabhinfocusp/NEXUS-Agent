"""Plausibility and consistency review of a run's findings (Critic, Art. III
§1: "reviews outputs ... for internal consistency").

Advisory: flags are recorded on Critic's message and shown in the report;
they do not change the verdict. Every agent's real path is deterministic,
so a veto would only recompute the same result (see
`agents/critic.py::MAX_VETOES_PER_AGENT`); what a reader needs is to see
which findings to distrust and why.

Checks:
- pathway terms named after a disease, drug or infection: these mean the
  term shares genes with the sample's markers, not that the condition is
  present -- the classic misreading of enrichment output;
- cell types outside what the stated tissue can contain;
- niches that are too small or too unstable to report;
- a niche map that is not more spatially coherent than the same procedure
  on shuffled coordinates;
- a niche's marker-based identity disagreeing with its dominant cell type.

Plus limitations that follow from the input (single modality, untrained
image-expression fusion, spot-level data, the reference used for cell
typing, cross-species gene sets, targeted panel, subsampling, no tissue
given).
"""

from __future__ import annotations

import re

# Below this share of confidently transferred cells, the reference is flagged
# as a likely mismatch for the sample (cross-dataset MERFISH named ~50%).
MIN_TRANSFER_NAMED_FRACTION = 0.7

CONTEXT_TERMS = re.compile(
    r"addiction|infection|disease|cancer|carcinoma|leukemia|lymphoma|melanoma|glioma|tumor|"
    r"diabet|cardiomyopathy|hepatitis|influenza|tuberculosis|malaria|covid|sars-cov|measles|"
    r"herpes|toxoplasmosis|leishmaniasis|amoebiasis|shigellosis|salmonella|legionellosis|"
    r"pertussis|yersinia|lupus|arthritis|asthma|alzheimer|parkinson|huntington|prion|sclerosis|"
    r"atherosclerosis|graft-versus-host|rejection|morphine|cocaine|amphetamine|nicotine|alcohol",
    re.IGNORECASE,
)
MIN_REPORTABLE_NICHE_FRACTION = 0.02
MIN_REPORTABLE_NICHE_STABILITY = 0.6
SMALL_PANEL_GENES = 1000
DOMINANT_TYPE_SHARE = 0.5


def _flag(severity: str, subject: str, message: str) -> dict:
    return {"severity": severity, "subject": subject, "message": message}


def review(
    *,
    analyst_payload: dict | None,
    spatial_payload: dict | None,
    biology_payload: dict | None,
    tissue: str | None,
    image_used: bool,
) -> dict:
    from nexus_agent.analysis.annotation import UNASSIGNED, broad_class, expected_types
    from nexus_agent.analysis.enrichment import CROSS_SPECIES_LIBRARIES, libraries_for

    flags: list[dict] = []
    limitations: list[str] = []
    spatial = (spatial_payload or {}).get("analysis") or {}
    biology = (biology_payload or {}).get("analysis") or {}
    annotation = (analyst_payload or {}).get("annotation") or {}

    # Pathways named after a condition.
    context_terms = sorted(
        {
            c["pathway"]
            for c in (biology_payload or {}).get("claims", [])
            if c.get("pathway") and CONTEXT_TERMS.search(c["pathway"])
        }
    )
    if context_terms:
        flags.append(
            _flag(
                "warning",
                "pathways",
                f"{len(context_terms)} enriched term(s) are named after a disease, drug or infection "
                f"({', '.join(context_terms[:5])}{', ...' if len(context_terms) > 5 else ''}). They share genes "
                "with the markers; they are not evidence the condition is present.",
            )
        )

    # Cell types the tissue can't contain. Reference labels are the
    # reference's own vocabulary, which the marker list can't judge.
    expected = None if annotation.get("reference") else expected_types(tissue)
    called_types = {c.get("cell_type") for c in (analyst_payload or {}).get("claims", []) if c.get("cell_type")}
    called_types |= {
        (n.get("annotation") or {}).get("cell_type") for n in spatial.get("niches", []) if n.get("annotation")
    }
    called_types.discard(None)
    called_types.discard(UNASSIGNED)
    if expected is not None:
        unexpected = sorted(called_types - expected - {broad_class(t) for t in expected})
        if unexpected:
            flags.append(
                _flag("warning", "cell types", f"called type(s) not expected in {tissue}: {', '.join(unexpected)}")
            )

    # A reference that doesn't match the sample: most cells can't be placed.
    named_fraction = (annotation.get("reference") or {}).get("named_fraction")
    if named_fraction is not None and named_fraction < MIN_TRANSFER_NAMED_FRACTION:
        flags.append(
            _flag(
                "warning",
                "cell types",
                f"only {named_fraction:.0%} of cells matched a reference type with >= 50% probability: the "
                "reference may lack this sample's cell types (another tissue, region or species).",
            )
        )

    # Niches: size, stability, spatial structure, identity consistency.
    for niche in spatial.get("niches", []):
        name = niche["niche"]
        problems = []
        if niche["fraction"] < MIN_REPORTABLE_NICHE_FRACTION:
            problems.append(f"only {niche['fraction']:.1%} of cells")
        if niche.get("stability") is not None and niche["stability"] < MIN_REPORTABLE_NICHE_STABILITY:
            problems.append(f"stability {niche['stability']:.2f} under resampling")
        if problems:
            flags.append(_flag("warning", name, "not a reportable finding: " + "; ".join(problems)))
        identity = (niche.get("annotation") or {}).get("cell_type")
        composition = niche.get("composition") or {}
        # Only comparable when both use the marker list's names: reference
        # labels ("01 IT-ET Glut") never equal a marker type by name.
        if identity and identity != UNASSIGNED and composition and not annotation.get("reference"):
            dominant, share = max(composition.items(), key=lambda kv: kv[1])
            if share >= DOMINANT_TYPE_SHARE and dominant not in (identity, broad_class(identity)):
                flags.append(
                    _flag(
                        "info",
                        name,
                        f"marker-based identity '{identity}' differs from its dominant cell type "
                        f"'{dominant}' ({share:.0%}); the niche is likely a mixture.",
                    )
                )
    if spatial.get("spatially_structured") is False:
        flags.append(
            _flag(
                "warning",
                "niches",
                f"niche coherence {spatial['coherence']:.2f} is not clearly above the "
                f"{max(spatial['shuffled_coherence'], spatial.get('depth_matched_coherence') or 0.0):.2f} reached with "
                "coordinates shuffled, at random or among cells of similar depth: the niches are "
                "expression groups, not demonstrated spatial domains.",
            )
        )

    # Limitations.
    fusion = (analyst_payload or {}).get("fusion") or {}
    if not image_used:
        limitations.append(
            "No image was fused: every cell-type call is single-modality and provisional (Art. V §1)."
        )
    elif fusion and not fusion.get("trained"):
        limitations.append(
            "Image-expression fusion is experimental: the fusion network is untrained (fixed random "
            "weights), so its spatial domains mix the two modalities through an arbitrary projection, "
            "and every Analyst claim is provisional (Art. V §1). Expression-only runs are the recommended path."
        )
    elif fusion:
        limitations.append(
            "Image-expression fusion is experimental: the fusion network is trained, but has not been shown "
            "to assign spatial domains better than expression alone, so every Analyst claim is provisional "
            "(Art. V §1). Expression-only runs are the recommended path."
        )
    reference = annotation.get("reference") or {}
    if annotation.get("reference_error"):
        limitations.append(
            f"The reference could not be used ({annotation['reference_error']}); cell types are marker-based."
        )
    if annotation.get("method") == "reference deconvolution":
        limitations.append(
            f"Cell types are proportions per spot, deconvolved against {reference.get('n_types')} reference "
            "type(s); a type the reference lacks is absorbed into the most similar reference types."
        )
    elif annotation.get("method") == "reference label transfer":
        limitations.append(
            f"Cell types were transferred from a reference of {reference.get('n_types')} type(s): a type the "
            "reference lacks cannot be called, and confidence was calibrated within the reference, not on "
            "this sample."
        )
    elif annotation.get("resolution") == "spot":
        limitations.append(
            "Spot-based data: a spot holds several cells, so each cell-type call is the spot's dominant marker "
            "signal, not one cell's identity. Supply a labelled reference to deconvolve the spots."
        )
    species = spatial.get("species") or biology.get("species") or annotation.get("species")
    if species == "mouse":
        crossed = CROSS_SPECIES_LIBRARIES["mouse"] & set(libraries_for("mouse"))
        limitations.append(
            "Mouse sample: marker lists, ligand-receptor pairs and the "
            + ", ".join(sorted(crossed))
            + " gene sets are human, matched by gene symbol."
        )
    n_genes = spatial.get("n_genes") or biology.get("background_size")
    if n_genes and n_genes < SMALL_PANEL_GENES:
        limitations.append(
            f"Targeted panel of {n_genes} genes: pathways and cell types are limited to what the panel "
            "measures (the panel itself is the enrichment background)."
        )
    if spatial.get("subsampled_from"):
        limitations.append(
            f"Analysed a random {spatial['n_cells']} of {spatial['subsampled_from']} cells; small niches "
            "may be missed and results vary with the draw."
        )
    if not tissue:
        limitations.append("No tissue was given: cell types were not checked for plausibility.")
    clusters = annotation.get("clusters") or []
    if clusters:
        total = sum(c["n_cells"] for c in clusters)
        unassigned = sum(c["n_cells"] for c in clusters if c["cell_type"] == UNASSIGNED)
        if total and unassigned / total > 0.3:
            limitations.append(
                f"{unassigned / total:.0%} of cells could not be named from canonical markers "
                "(the panel may lack their markers, or they are a type the marker list doesn't cover)."
            )
    return {"flags": flags, "limitations": limitations}
