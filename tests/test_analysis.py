"""Unit tests for the shared statistics in `nexus_agent/analysis/` and the
finding-based report sections. Docker- and network-free."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nexus_agent.analysis.annotation import UNASSIGNED, annotate_groups, expected_types
from nexus_agent.analysis.enrichment import benjamini_hochberg, over_representation
from nexus_agent.analysis.sections import section_key
from nexus_agent.analysis.species import detect_species, resolve_species, to_species_symbol
from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph

# ---------------------------------------------------------------------------
# species
# ---------------------------------------------------------------------------


def test_detect_species_from_symbol_style():
    assert detect_species(["GAD1", "AQP4", "MT-CO1", "SLC17A7"]) == "human"
    assert detect_species(["Gad1", "Aqp4", "mt-Co1", "Slc17a7"]) == "mouse"
    assert detect_species(["ENSG00000128683"]) == "human"
    assert detect_species(["1", "2"]) == "unknown"
    assert resolve_species(["GAD1"], "mouse") == "mouse"


def test_case_mapping_between_species():
    assert to_species_symbol("GAD1", "mouse") == "Gad1"
    assert to_species_symbol("Gad1", "human") == "GAD1"


# ---------------------------------------------------------------------------
# enrichment
# ---------------------------------------------------------------------------


def test_benjamini_hochberg_matches_reference_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Reference: statsmodels multipletests(method="fdr_bh").
    np.testing.assert_allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_over_representation_uses_the_measured_annotated_genes_as_background():
    background = [f"G{i}" for i in range(50)]
    gene_sets = {
        # 3 of its 103 genes were measured: only those 3 count.
        "Mostly unmeasured": tuple(["G0", "G1", "G2"] + [f"X{i}" for i in range(100)]),
        "Unrelated": tuple(f"G{i}" for i in range(30, 40)),
    }
    rows = over_representation(["g0", "G1", "G2", "G3"], background, gene_sets)

    top = rows[0]
    assert top["term"] == "Mostly unmeasured"
    assert top["set_size"] == 3
    # Measured AND in some gene set: G0-G2 and G30-G39. G3 (unannotated)
    # leaves the query as well.
    assert top["background_size"] == 13
    assert top["query_size"] == 3
    assert top["overlap"] == ["G0", "G1", "G2"]  # sample spelling, case-insensitive match
    assert top["fdr"] < 0.05
    assert all(r["term"] != "Unrelated" for r in rows)  # zero overlap is never reported


def test_umbrella_terms_are_not_tested_however_few_of_their_genes_were_measured():
    """A root or parent term ('REACTOME root term', 'Signal Transduction')
    is too generic to describe a niche. On a small panel only a few of its
    genes are measured, so a cap on measured members alone let it through."""
    from nexus_agent.analysis.enrichment import MAX_SET_SIZE_IN_LIBRARY

    background = [f"G{i}" for i in range(50)]
    query = ["G0", "G1", "G2", "G3"]
    umbrella = tuple(["G0", "G1", "G2", "G3"] + [f"X{i}" for i in range(MAX_SET_SIZE_IN_LIBRARY)])
    specific = ("G0", "G1", "G2", "G3", "G4")
    rows = over_representation(query, background, {"REACTOME root term": umbrella, "Specific": specific,
                                                   "Other": tuple(f"G{i}" for i in range(20, 40))})

    assert [r["term"] for r in rows] == ["Specific"]


def test_all_measured_genes_universe_is_available_for_the_benchmark_only():
    background = [f"G{i}" for i in range(50)]
    gene_sets = {
        "Mostly unmeasured": tuple(["G0", "G1", "G2"] + [f"X{i}" for i in range(100)]),
        "Unrelated": tuple(f"G{i}" for i in range(30, 40)),
    }
    query = ["g0", "G1", "G2", "G3"]
    default = over_representation(query, background, gene_sets)[0]
    measured = over_representation(query, background, gene_sets, annotated_universe=False)[0]

    # every measured gene counts, including the 37 no gene set annotates,
    # and the unannotated query gene G3 stays in the query
    assert default["background_size"] == 13
    assert measured["background_size"] == 50
    assert measured["query_size"] == 4
    # a larger universe makes the same overlap look more surprising
    assert measured["p_value"] < default["p_value"]


def test_over_representation_is_calibrated_on_random_gene_lists():
    """Random lists carry no biology: <= 5% may come back significant,
    including when most measured genes are in no gene set at all (the case
    that made a whole-measured-gene background report ~30% here)."""
    rng = np.random.default_rng(0)
    annotated = [f"A{i}" for i in range(300)]
    background = annotated + [f"U{i}" for i in range(1200)]
    gene_sets = {f"T{t}": tuple(rng.choice(annotated, size=25, replace=False)) for t in range(80)}
    hits = sum(
        any(r["fdr"] < 0.05 for r in over_representation(list(rng.choice(annotated, 20, replace=False)), background, gene_sets))
        for _ in range(100)
    )
    assert hits <= 5


# ---------------------------------------------------------------------------
# sections and the spatial graph
# ---------------------------------------------------------------------------


def _two_section_adata(n_per_section: int = 30) -> AnnData:
    rng = np.random.default_rng(0)
    coords = rng.random((n_per_section, 2))
    adata = AnnData(
        X=rng.poisson(5, size=(2 * n_per_section, 10)).astype(np.float32),
        obs=pd.DataFrame(
            {
                "batch": ["a"] * n_per_section + ["b"] * n_per_section,
                "cluster": ["x", "y"] * n_per_section,
            },
            index=[f"c{i}" for i in range(2 * n_per_section)],
        ),
    )
    # Both sections share one coordinate frame, like Squidpy's MERFISH slices.
    adata.obsm["spatial"] = np.vstack([coords, coords + 1e-3])
    return adata


def test_detection_weights_remove_enrichment_that_detection_explains():
    """Markers are well-detected genes. A set of well-detected genes overlaps
    any such list, whatever its function."""
    from nexus_agent.analysis.enrichment import enrich_groups, over_representation

    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(1000)]
    detection = np.linspace(0.001, 1.0, 1000)
    sets = {"common genes": tuple(genes[800:900]), "rest": tuple(genes)}
    groups = {f"n{i}": [genes[j] for j in rng.choice(np.arange(800, 1000), 40, replace=False)] for i in range(6)}
    naive = [over_representation(q, genes, sets)[0]["fdr"] for q in groups.values()]
    assert max(naive) < 0.05
    rows = enrich_groups(groups, genes, {"lib": sets}, detection)
    assert min(r["fdr"] for r in rows) > 0.05


def test_fdr_is_taken_over_every_group_and_library():
    from nexus_agent.analysis.enrichment import enrich_groups

    genes = [f"G{i}" for i in range(200)]
    sets = {"hit": tuple(genes[:10])} | {f"s{i}": tuple(genes[i : i + 10]) for i in range(20, 60)}
    flat = np.full(200, 0.5)
    one = enrich_groups({"a": genes[:6]}, genes, {"l1": sets}, flat)[0]
    other = {f"t{i}": tuple(genes[i : i + 10]) for i in range(40)} | {"annotates": tuple(genes[:100])}
    rows = enrich_groups({"a": genes[:6], "b": genes[60:66]}, genes, {"l1": sets, "l2": other}, flat)
    many = next(r for r in rows if r["term"] == "hit" and r["group"] == "a")
    assert one["p_value"] == many["p_value"] and one["detection_bias"] == pytest.approx(1.0)
    assert {r["library"] for r in rows} == {"l1", "l2"} and {r["group"] for r in rows} == {"a", "b"}
    # One correction: adjusted values rise with p across groups and libraries.
    p, q = np.array([r["p_value"] for r in rows]), np.array([r["fdr"] for r in rows])
    n_tested = 2 * (len(sets) + len(other))
    assert np.allclose(q, benjamini_hochberg(np.concatenate([p, np.ones(n_tested - len(p))]))[: len(p)])


def test_section_key_is_found_by_name_never_from_cluster_labels():
    adata = _two_section_adata()
    assert section_key(adata) == "batch"
    del adata.obs["batch"]
    assert section_key(adata) is None


def test_spatial_graph_never_links_cells_of_different_sections():
    adata = _two_section_adata()
    spatial_knn_graph(adata)
    graph = adata.obsp["spatial_connectivities"].tocoo()
    sections = adata.obs["batch"].astype(str).to_numpy()
    assert graph.nnz > 0
    assert np.all(sections[graph.row] == sections[graph.col])


# ---------------------------------------------------------------------------
# spatial domains
# ---------------------------------------------------------------------------


def _regions_adata(n_regions: int = 3, n_per_region: int = 40, structured: bool = True) -> AnnData:
    """`n_regions` expression programs; structured -> each in its own patch
    of tissue, otherwise scattered at random."""
    rng = np.random.default_rng(1)
    n_genes = 10 * n_regions
    blocks, coords = [], []
    for r in range(n_regions):
        x = rng.poisson(3, size=(n_per_region, n_genes)).astype(np.float32)
        x[:, 10 * r : 10 * r + 10] += 25
        blocks.append(x)
        coords.append(rng.random((n_per_region, 2)) * 10 + np.array([r * 100.0, 0.0]))
    coords = np.vstack(coords)
    if not structured:
        coords = rng.random(coords.shape) * 300
    adata = AnnData(
        X=np.vstack(blocks),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_regions * n_per_region)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords
    normalize(adata)
    spatial_knn_graph(adata)
    return adata


def test_domain_count_is_chosen_from_the_data_not_fixed():
    from nexus_agent.analysis.spatial_domains import detect_domains

    result = detect_domains(_regions_adata(n_regions=3))
    assert result.n_domains == 3
    assert result.stability_ari > 0.9
    assert all(s > 0.9 for s in result.domain_stability.values())
    assert result.spatially_structured is True


def test_scattered_programs_are_not_reported_as_spatial_domains():
    from nexus_agent.analysis.spatial_domains import detect_domains

    result = detect_domains(_regions_adata(n_regions=3, structured=False))
    assert result.spatially_structured is False
    assert any("NOT clearly spatially structured" in line for line in result.reasoning)


# ---------------------------------------------------------------------------
# cell-type annotation
# ---------------------------------------------------------------------------


def _typed_adata() -> AnnData:
    rng = np.random.default_rng(2)
    genes = ["GAD1", "GAD2", "SLC32A1", "AQP4", "GFAP", "SLC1A3"] + [f"FILL{i}" for i in range(14)]
    n = 30
    x = rng.poisson(2, size=(3 * n, len(genes))).astype(np.float32)
    x[:n, 0:3] += 30  # inhibitory neurons
    x[n : 2 * n, 3:6] += 30  # astrocytes
    adata = AnnData(
        X=x,
        obs=pd.DataFrame({"group": ["a"] * n + ["b"] * n + ["c"] * n}, index=[f"c{i}" for i in range(3 * n)]),
        var=pd.DataFrame(index=genes),
    )
    normalize(adata)
    return adata


def test_groups_are_named_from_canonical_marker_scores():
    from nexus_agent.analysis.markers import rank_markers

    adata = _typed_adata()
    calls = annotate_groups(adata, "group", rank_markers(adata, "group"), "brain")

    assert calls["a"]["cell_type"] == "Inhibitory neuron"
    assert set(calls["a"]["evidence_genes"]) <= {"GAD1", "GAD2", "SLC32A1"}
    assert calls["a"]["fdr"] < 0.05
    assert calls["a"]["confidence"] > 0.9
    assert calls["b"]["cell_type"] == "Astrocyte"
    assert calls["c"]["cell_type"] == UNASSIGNED  # no program -> not named


def test_a_call_needs_the_markers_to_be_significant_markers_of_the_group():
    adata = _typed_adata()
    calls = annotate_groups(adata, "group", {"a": [], "b": [], "c": []}, "brain")
    assert all(call["cell_type"] == UNASSIGNED for call in calls.values())


def test_tissue_limits_the_candidate_types():
    assert "Hepatocyte" not in expected_types("brain")
    assert "Hepatocyte" in expected_types("liver")
    assert expected_types(None) is None


def test_kidney_has_its_own_epithelia_not_liver_or_skin_types():
    # Kidney tubule spots used to be called Hepatocyte (APOA1/SERPINA1/TF
    # are also tubular) because kidney had only the generic epithelial set.
    kidney = expected_types("kidney")
    assert {"Proximal tubule", "Loop of Henle", "Collecting duct principal", "Podocyte"} <= kidney
    assert "Hepatocyte" not in kidney and "Basal keratinocyte" not in kidney
    assert "Hepatocyte" not in expected_types("lung")
    assert "Basal keratinocyte" in expected_types("skin")
    assert "Basal keratinocyte" not in expected_types("intestine")


def test_broad_annotation_reports_classes_instead_of_types():
    from nexus_agent.analysis.annotation import BROAD_CLASSES, _MARKERS_PATH, annotate_cells

    assert all(f'"{t}"' in _MARKERS_PATH.read_text() for t in BROAD_CLASSES)
    cell_types, confidences, clusters, reasoning = annotate_cells(_typed_adata(), "brain", broad=True)
    assert set(cell_types[:30]) == {"Neuron"}
    assert set(cell_types[30:60]) == {"Glial cell"}
    assert {"Neuron", "Glial cell"} <= {c["cell_type"] for c in clusters}
    assert any("broad cell classes" in line for line in reasoning)


def test_annotate_cells_names_clusters_and_keeps_unnamed_ones_unassessed():
    from nexus_agent.analysis.annotation import UNASSESSED_CONFIDENCE, annotate_cells

    adata = _typed_adata()
    cell_types, confidences, clusters, reasoning = annotate_cells(adata, "brain")

    assert set(cell_types[:30]) == {"Inhibitory neuron"}
    assert set(cell_types[30:60]) == {"Astrocyte"}
    assert all(t is None for t in cell_types[60:])
    assert np.all(confidences[60:] == UNASSESSED_CONFIDENCE)
    assert sum(c["n_cells"] for c in clusters) == adata.n_obs
    assert "cells named" in reasoning[0]


# ---------------------------------------------------------------------------
# markers
# ---------------------------------------------------------------------------


def test_markers_are_significant_and_stability_is_measured():
    from nexus_agent.analysis.markers import marker_stability, rank_markers

    adata = _typed_adata()
    markers = rank_markers(adata, "group")
    assert {m["gene"] for m in markers["a"][:3]} == {"GAD1", "GAD2", "SLC32A1"}
    assert all(m["padj"] < 0.05 and m["logfc"] > 0.25 for ms in markers.values() for m in ms)
    stability = marker_stability(adata, "group", markers)
    assert all(stability["a"][g] == 1.0 for g in ("GAD1", "GAD2", "SLC32A1"))


# ---------------------------------------------------------------------------
# plausibility review
# ---------------------------------------------------------------------------


def _niche(name, fraction, stability, **extra):
    return {
        "niche": name,
        "n_cells": int(fraction * 1000),
        "fraction": fraction,
        "stability": stability,
        "neighbor_agreement": 0.8,
        "confidence": min(stability, 0.8),
        **extra,
    }


def test_plausibility_flags_condition_terms_implausible_types_and_weak_niches():
    from nexus_agent.analysis.plausibility import review

    result = review(
        analyst_payload={"claims": [{"cell_id": "c1", "cell_type": "Hepatocyte"}], "annotation": {"species": "mouse"}},
        spatial_payload={
            "analysis": {
                "species": "mouse",
                "n_genes": 161,
                "n_cells": 2000,
                "subsampled_from": 70000,
                "coherence": 0.5,
                "shuffled_coherence": 0.48,
                "spatially_structured": False,
                "niches": [
                    _niche("niche_0", 0.9, 0.95),
                    _niche("niche_1", 0.01, 0.95),
                    _niche("niche_2", 0.09, 0.3),
                    _niche(
                        "niche_3",
                        0.2,
                        0.9,
                        annotation={"cell_type": "Astrocyte"},
                        composition={"Oligodendrocyte": 0.7, "Astrocyte": 0.3},
                    ),
                ],
            }
        },
        biology_payload={"claims": [{"pathway": "Cocaine addiction"}, {"pathway": "GABAergic synapse"}]},
        tissue="brain",
        image_used=False,
    )
    messages = " | ".join(f"{f['subject']}: {f['message']}" for f in result["flags"])
    assert "Cocaine addiction" in messages and "GABAergic synapse" not in messages
    assert "Hepatocyte" in messages
    assert "niche_1: not a reportable finding" in messages
    assert "niche_2: not a reportable finding" in messages
    assert "niche_0: not a reportable finding" not in messages
    assert "niche_3: marker-based identity 'Astrocyte'" in messages
    assert "coordinates shuffled" in messages
    limits = " ".join(result["limitations"])
    for expected in ("No image", "Mouse sample", "Targeted panel of 161", "random 2000 of 70000"):
        assert expected in limits


def test_fusion_is_reported_as_experimental_whether_or_not_its_base_is_trained():
    from nexus_agent.analysis.plausibility import review

    def limits(trained):
        result = review(
            analyst_payload={"claims": [], "fusion": {"base_id": "b", "space_id": "b|v", "trained": trained}},
            spatial_payload=None,
            biology_payload=None,
            tissue="brain",
            image_used=True,
        )
        return " ".join(result["limitations"])

    assert "fusion is experimental" in limits(False) and "untrained" in limits(False)
    # a trained base has not been shown to beat expression alone either
    assert "fusion is experimental" in limits(True) and "untrained" not in limits(True)
    assert "Expression-only runs are the recommended path" in limits(True)


# ---------------------------------------------------------------------------
# finding-based report
# ---------------------------------------------------------------------------


def _report_payloads():
    analyst = {
        "claims": [
            {"cell_id": "c1", "cell_type": "Astrocyte", "confidence": 0.9},
            {"cell_id": "c2", "cell_type": None, "confidence": 0.5},
        ],
        "annotation": {
            "species": "mouse",
            "tissue": "brain",
            "clusters": [
                {"cluster": "cluster_0", "n_cells": 1, "cell_type": "Astrocyte", "evidence_genes": ["Aqp4"], "confidence": 0.9,
                 "markers": [{"gene": "Aqp4", "logfc": 2.0, "padj": 1e-5, "stability": 1.0}]},
                {"cluster": "cluster_1", "n_cells": 1, "cell_type": UNASSIGNED, "evidence_genes": [], "confidence": None, "markers": []},
            ],
        },
    }
    marker = {"gene": "Aqp4", "logfc": 2.0, "padj": 1e-5, "stability": 1.0}
    spatial = {
        "claims": [
            {"cell_id": "c1", "niche_label": "niche_0", "confidence": 0.9},
            {"cell_id": "c2", "niche_label": "niche_1", "confidence": 0.2},
        ],
        "analysis": {
            "species": "mouse", "tissue": "brain", "n_cells": 2, "n_genes": 161, "n_sections": 1, "n_niches": 2,
            "stability_ari": 0.9, "coherence": 0.8, "shuffled_coherence": 0.5, "spatially_structured": True,
            "niches": [
                _niche("niche_0", 0.6, 0.95, markers=[marker], annotation={"cell_type": "Astrocyte", "evidence_genes": ["Aqp4"], "fdr": 1e-4},
                       composition={"Astrocyte": 1.0}, adjacent_niches=[{"niche": "niche_1", "zscore": 2.0}]),
                _niche("niche_1", 0.4, 0.2, markers=[], annotation=None, composition={}, adjacent_niches=[]),
            ],
            "spatially_variable_genes": [{"gene": "Aqp4", "moran_i": 0.4, "pval_norm_fdr_bh": 1e-6}],
            "communication": [{"source": "niche_0", "target": "niche_1", "ligand": "Apoe", "receptor": "Lrp1", "mean": 1.2, "fdr": 0.001}],
        },
    }
    biology = {
        "claims": [
            {"cell_id": "niche_0:T", "pathway": "Glutamate uptake", "gene_set": ["Aqp4"], "p_value": 1e-4, "fdr": 1e-3,
             "source_db": "Enrichr:KEGG", "confidence": 0.95, "group": "niche_0", "odds_ratio": 8.0},
        ],
        "analysis": {"species": "mouse", "background_size": 161},
    }
    critic = {"plausibility": {"flags": [{"severity": "warning", "subject": "niche_1",
                                           "message": "not a reportable finding: stability 0.20 under resampling"}],
                               "limitations": ["Targeted panel of 161 genes"]}}
    return analyst, spatial, biology, critic


def test_findings_report_is_built_around_niches_with_tiers_and_exports():
    from nexus_agent.report.build import _TIER_STYLES
    from nexus_agent.report.findings import findings_context, render_findings_html

    analyst, spatial, biology, critic = _report_payloads()
    ctx = findings_context(analyst_payload=analyst, spatial_payload=spatial, biology_payload=biology, critic_payload=critic)
    html = render_findings_html(ctx, map_png=b"\x89PNG fake")

    assert "<h2>Summary</h2>" in html
    assert "niche_0: Astrocyte" in html
    assert "Glutamate uptake" in html
    assert "Apoe&ndash;Lrp1" in html
    assert "data:image/png;base64," in html
    assert 'download="cells.csv"' in html and 'download="pathways.csv"' in html
    assert "Plausibility flags" in html and "Limitations of this run" in html
    # The unstable niche is moved out of the findings, and styled low.
    weak_section = html.split("Niches not reported as findings")[1]
    assert "niche_1" in weak_section
    assert _TIER_STYLES["low"] in weak_section
    assert _TIER_STYLES["high"] in html.split("Niches not reported as findings")[0]


def test_findings_are_empty_without_expression_side_analysis():
    from nexus_agent.report.findings import findings_context, render_findings_html

    ctx = findings_context(analyst_payload={"claims": []}, spatial_payload=None, biology_payload=None, critic_payload=None)
    assert render_findings_html(ctx) == ""


def test_per_claim_entries_collapse_under_findings():
    import uuid

    from nexus_agent.report.build import ReportClaimInput, render_report, render_report_html

    report = render_report(
        uuid.uuid4(), uuid.uuid4(), [ReportClaimInput(claim_id=f"c{i}", niche_label="niche_0", confidence=0.8) for i in range(3)]
    )
    plain = render_report_html(report)
    collapsed = render_report_html(report, findings_html="<section>findings</section>")
    assert "<details>" not in plain
    assert "<details><summary>niche_enrichment: 3 claim(s) -- 3 high" in collapsed
    assert collapsed.index("findings") < collapsed.index("<details>")


@pytest.mark.parametrize("tissue", ["brain", "Hypothalamus", None])
def test_tissue_aliases_resolve(tissue):
    from nexus_agent.analysis.annotation import candidate_types

    types = candidate_types(tissue)
    assert "Astrocyte" in types


def test_a_named_but_unknown_tissue_offers_only_types_common_to_all_tissues():
    # "aorta" used to fall back to every compartment, so brain neurons,
    # hepatocytes and kidney tubule cells competed in an aorta.
    from nexus_agent.analysis.annotation import candidate_compartments, candidate_types

    types = candidate_types("aorta")
    assert {"Smooth muscle", "Endothelial", "Fibroblast", "Macrophage/monocyte"} <= set(types)
    assert not {"Excitatory neuron", "Hepatocyte", "Proximal tubule"} & set(types)
    assert candidate_compartments("aorta") == ["epithelial", "vascular", "stromal", "immune"]
    # No tissue given: nothing can be ruled out.
    assert "Hepatocyte" in candidate_types(None)
    # Neural tissues not literally called "brain" keep their neurons.
    assert "Excitatory neuron" in candidate_types("spinal cord")


def test_leiden_finds_the_same_domains_as_louvain_on_clear_structure():
    from sklearn.metrics import adjusted_rand_score

    from nexus_agent.analysis.spatial_domains import _pcs, augmented_features, leiden, louvain

    adata = _regions_adata(n_regions=3)
    features = augmented_features(_pcs(adata), adata.obsp["spatial_connectivities"])
    a, b = leiden(features), louvain(features)
    assert len(set(a.tolist())) == 3
    assert adjusted_rand_score(a, b) == 1.0
    # Labelled 0..k-1 by decreasing size.
    sizes = [int((a == c).sum()) for c in range(3)]
    assert sizes == sorted(sizes, reverse=True)


def test_benchmark_split_is_fixed_disjoint_and_covers_every_cohort():
    from nexus_agent.benchmark.splits import COHORTS, DEV, HELDOUT, RESOLUTION, _split

    assert (DEV, HELDOUT) == _split()  # depends on the names only
    assert not set(DEV) & set(HELDOUT)
    assert set(DEV) | set(HELDOUT) == set(RESOLUTION)
    for names in COHORTS.values():
        assert set(names) & set(DEV)
        if len(names) > 1:
            assert set(names) & set(HELDOUT)
    # Pinned: moving a dataset after seeing scores would defeat the split.
    assert {"allen_merfish_brain", "merfish", "visium_hne_adata", "her2st_c1"} <= set(HELDOUT)
