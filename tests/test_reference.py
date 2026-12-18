"""Reference-based cell typing (`analysis/reference.py`) and how it reaches
Analyst, Spatial, Critic's limitations and the report. Synthetic data, no
infra: the reference is handed to Analyst through a monkeypatched
`get_anndata`."""

import uuid

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nexus_agent.analysis.reference import (
    check_reference,
    deconvolve,
    is_spot_based,
    shared_genes,
    top_composition,
    transfer_labels,
)

N_GENES_PER_TYPE = 15
TYPES = ["Alpha", "Beta", "Gamma"]


def _profiles(rng) -> np.ndarray:
    """Per-type expression rates: each type has its own block of genes,
    plus a shared low background."""
    n_genes = N_GENES_PER_TYPE * len(TYPES)
    rates = np.full((len(TYPES), n_genes), 0.5)
    for k in range(len(TYPES)):
        rates[k, k * N_GENES_PER_TYPE : (k + 1) * N_GENES_PER_TYPE] = 8.0
    return rates * rng.uniform(0.5, 1.5, size=n_genes)


def _cells(rng, rates, labels, gene_names, capture=None) -> AnnData:
    lam = rates[[TYPES.index(t) for t in labels]]
    if capture is not None:
        lam = lam * capture
    return AnnData(
        X=rng.poisson(lam).astype(np.float32),
        obs=pd.DataFrame({"cell_type": labels}, index=[f"cell_{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=gene_names),
    )


def _reference_and_genes(seed: int = 0, n_per_type: int = 120):
    rng = np.random.default_rng(seed)
    rates = _profiles(rng)
    genes = [f"Gene{i}" for i in range(rates.shape[1])]
    reference = _cells(rng, rates, [t for t in TYPES for _ in range(n_per_type)], genes)
    return rng, rates, genes, reference


def _spots(rng, rates, genes, n_spots=150, cells_per_spot=6, capture=None):
    truth = rng.dirichlet(np.full(len(TYPES), 0.6), size=n_spots)
    counts = np.zeros((n_spots, len(genes)))
    for s in range(n_spots):
        members = rng.choice(len(TYPES), size=cells_per_spot, p=truth[s])
        truth[s] = np.bincount(members, minlength=len(TYPES)) / cells_per_spot
        lam = rates[members].sum(axis=0) * (capture if capture is not None else 1.0)
        counts[s] = rng.poisson(lam)
    spots = AnnData(X=counts.astype(np.float32), var=pd.DataFrame(index=genes),
                    obs=pd.DataFrame(index=[f"spot_{i}" for i in range(n_spots)]))
    return spots, truth


# ---------------------------------------------------------------------------
# analysis/reference.py
# ---------------------------------------------------------------------------


def test_label_transfer_matches_genes_case_insensitively_and_survives_a_platform_shift():
    rng, rates, genes, reference = _reference_and_genes()
    truth = [t for t in TYPES for _ in range(60)]
    # The query measures each gene up to 4x more or less efficiently, and
    # writes symbols upper-case.
    capture = rng.uniform(0.25, 4.0, size=len(genes))
    query = _cells(rng, rates, truth, [g.upper() for g in genes], capture=capture)

    result = transfer_labels(query, reference, "cell_type")

    called = np.array([c or "" for c in result.cell_types])
    assert len(result.shared_genes) == len(genes)
    assert (called == np.array(truth)).mean() > 0.95
    assert result.holdout_accuracy > 0.95
    assert np.all((result.confidences >= 0) & (result.confidences <= 1))
    assert any("temperature-scaled" in line for line in result.reasoning)


def test_label_transfer_refuses_a_reference_without_the_label_column_or_shared_genes():
    _rng, _rates, genes, reference = _reference_and_genes()
    with pytest.raises(ValueError, match="no obs column 'celltype'"):
        transfer_labels(reference, reference, "celltype")
    other = reference.copy()
    other.var_names = [f"Other{i}" for i in range(other.n_vars)]
    with pytest.raises(ValueError, match="share only 0 gene"):
        transfer_labels(other, reference, "cell_type")


def test_check_reference_detects_the_label_column_and_explains_what_is_wrong():
    _rng, _rates, genes, reference = _reference_and_genes()
    query = reference[:50].copy()
    summary = check_reference(query, reference)
    assert summary["label_key"] == "cell_type"
    assert summary["n_types"] == 3 and summary["shared_genes"] == len(genes)

    # Not a default name: the only text column is used, a named one checked.
    renamed = reference.copy()
    renamed.obs = renamed.obs.rename(columns={"cell_type": "subtype_v2"})
    assert check_reference(query, renamed)["label_key"] == "subtype_v2"
    with pytest.raises(ValueError, match="no column 'cell_type'.*candidates: subtype_v2"):
        check_reference(query, renamed, "cell_type")

    # Two candidates and no default: ask which, naming both.
    renamed.obs["region"] = np.where(np.arange(renamed.n_obs) % 2, "left", "right")
    with pytest.raises(ValueError, match="name the reference's cell-type label column.*subtype_v2.*region"):
        check_reference(query, renamed)

    other = query.copy()
    other.var_names = [f"Other{i}" for i in range(other.n_vars)]
    with pytest.raises(ValueError, match="share only 0 gene"):
        check_reference(other, reference)


def test_deconvolution_recovers_spot_composition_far_better_than_one_label_per_spot():
    rng, rates, genes, reference = _reference_and_genes()
    capture = rng.uniform(0.33, 3.0, size=len(genes))
    spots, truth = _spots(rng, rates, genes, capture=capture)

    result = deconvolve(spots, reference, "cell_type", n_bootstrap=10)

    assert result.types == TYPES
    assert np.allclose(result.proportions.sum(axis=1), 1.0)
    rmse = np.sqrt(((result.proportions - truth) ** 2).mean())
    one_label = np.eye(len(TYPES))[truth.argmax(axis=1)]
    assert rmse < 0.08
    assert rmse < 0.5 * np.sqrt(((one_label - truth) ** 2).mean())
    # The platform effect tracks the simulated capture efficiency.
    assert np.corrcoef(np.log(result.platform_effect), np.log(capture))[0, 1] > 0.8
    # Confidence is bootstrap stability, so a spot with a clear majority is
    # more stable than a near-tie.
    margin = np.sort(truth, axis=1)[:, -1] - np.sort(truth, axis=1)[:, -2]
    assert result.confidences[margin >= 0.5].mean() > result.confidences[margin <= 0.17].mean()


def test_spot_platforms_are_detected_from_the_platform_tag_or_spot_scalefactors():
    a = AnnData(X=np.zeros((2, 2)))
    assert not is_spot_based(a)
    a.uns["platform"] = "Visium HD"
    assert is_spot_based(a)
    a.uns["platform"] = "Xenium"
    assert not is_spot_based(a)
    b = AnnData(X=np.zeros((2, 2)))
    b.uns["spatial"] = {"lib": {"scalefactors": {"spot_diameter_fullres": 89.0}}}
    assert is_spot_based(b)


def test_shared_genes_and_top_composition():
    q_idx, r_idx, names = shared_genes(["GAD1", "Snap25", "X"], ["Gad1", "Snap25"])
    assert names == ["GAD1", "Snap25"] and q_idx == [0, 1] and r_idx == [0, 1]
    assert top_composition(np.array([0.02, 0.7, 0.28]), TYPES) == {"Beta": 0.7, "Gamma": 0.28}
    assert top_composition(np.array([np.nan, 0.5, 0.5]), TYPES) == {}


# ---------------------------------------------------------------------------
# Analyst, Spatial, Critic, report
# ---------------------------------------------------------------------------


def _analyst_run(monkeypatch, query, reference, *, label_key="cell_type", resolution=None):
    from nexus_agent.agents.analyst import _annotate_expression_only
    from nexus_agent.analyst.ingestion import normalize
    from nexus_agent.shared.schemas import AnalyticalGoal

    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: reference)
    goal = AnalyticalGoal(
        sample_id="s", modalities=["expression"], tissue="brain",
        reference_uri="s3://refs/reference.h5ad", reference_label_key=label_key, resolution=resolution,
    )
    state = {"run_id": uuid.uuid4(), "goal": goal, "history": []}
    normalize(query)
    return _annotate_expression_only(state, query, "s3://fake/expr.h5ad")


def test_analyst_deconvolves_spot_data_and_claims_the_dominant_type_with_composition(monkeypatch):
    rng, rates, genes, reference = _reference_and_genes()
    spots, truth = _spots(rng, rates, genes, n_spots=60)
    spots.uns["platform"] = "Visium"

    claims, confidence, reasoning, annotation = _analyst_run(monkeypatch, spots, reference)

    assert annotation["method"] == "reference deconvolution"
    assert annotation["resolution"] == "spot"
    assert annotation["reference"]["n_types"] == 3
    assert all(c.provisional for c in claims)  # still single-modality (Art. V §1)
    assert all(c.composition and c.cell_type == max(c.composition, key=c.composition.get) for c in claims)
    assert abs(sum(t["mean_proportion"] for t in annotation["types"]) - 1.0) < 1e-6
    assert any("Poisson mixture" in line for line in reasoning)
    assert 0 <= confidence <= 1


def test_analyst_transfers_labels_for_single_cell_data(monkeypatch):
    rng, rates, genes, reference = _reference_and_genes()
    truth = [t for t in TYPES for _ in range(30)]
    query = _cells(rng, rates, truth, genes)

    claims, _confidence, _reasoning, annotation = _analyst_run(monkeypatch, query, reference)

    assert annotation["method"] == "reference label transfer"
    assert annotation["resolution"] == "cell"
    assert np.mean([c.cell_type == t for c, t in zip(claims, truth)]) > 0.95
    assert all(c.composition is None for c in claims)


def test_an_unusable_reference_falls_back_to_markers_and_says_so(monkeypatch):
    rng, rates, genes, reference = _reference_and_genes()
    query = _cells(rng, rates, [t for t in TYPES for _ in range(30)], genes)

    _claims, _confidence, reasoning, annotation = _analyst_run(monkeypatch, query, reference, label_key="missing")

    assert annotation["method"].startswith("marker")
    assert "no obs column 'missing'" in annotation["reference_error"]
    assert any("fell back to canonical markers" in line for line in reasoning)


def test_spatial_niche_composition_averages_spot_proportions():
    from nexus_agent.agents.spatial import _cell_types_by_cell
    from nexus_agent.shared.schemas import AgentName, MessageEnvelope

    message = MessageEnvelope(
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), trace_id=uuid.uuid4(),
        from_agent=AgentName.ANALYST, to_agent=AgentName.CRITIC, confidence=0.8,
        payload={"claims": [
            {"cell_id": "s1", "cell_type": "Alpha", "composition": {"Alpha": 0.6, "Beta": 0.4}},
            {"cell_id": "c2", "cell_type": "Beta"},
            {"cell_id": "c3", "cell_type": None},
        ]},
    )
    makeup = _cell_types_by_cell({"history": [message]})
    assert makeup == {"s1": {"Alpha": 0.6, "Beta": 0.4}, "c2": {"Beta": 1.0}}


def test_limitations_follow_the_typing_method():
    from nexus_agent.analysis.plausibility import review

    def limits(annotation, claims=()):
        result = review(
            analyst_payload={"claims": list(claims), "annotation": annotation},
            spatial_payload=None, biology_payload=None, tissue="brain", image_used=False,
        )
        return result

    spot = " ".join(limits({"resolution": "spot", "method": "marker over-representation"})["limitations"])
    assert "Supply a labelled reference" in spot
    deconv = " ".join(limits({"resolution": "spot", "method": "reference deconvolution", "reference": {"n_types": 9}})["limitations"])
    assert "deconvolved against 9 reference type(s)" in deconv and "Supply a labelled reference" not in deconv
    # Reference labels are not judged against the marker list's vocabulary.
    transferred = limits(
        {"resolution": "cell", "method": "reference label transfer", "reference": {"n_types": 2}},
        claims=[{"cell_id": "c", "cell_type": "L2/3 IT CTX Glut"}],
    )
    assert not any(f["subject"] == "cell types" for f in transferred["flags"])
    assert "calibrated within the reference" in " ".join(transferred["limitations"])
    mismatched = limits(
        {"resolution": "cell", "method": "reference label transfer", "reference": {"n_types": 2, "named_fraction": 0.4}}
    )
    assert any("may lack this sample's cell types" in f["message"] for f in mismatched["flags"])


def test_report_shows_deconvolved_composition_and_exports_it():
    from nexus_agent.report.findings import export_tables, findings_context, render_findings_html
    from nexus_agent.report.markdown import render_report_markdown

    analyst = {
        "claims": [
            {"cell_id": "spot_0", "cell_type": "Alpha", "confidence": 0.9, "composition": {"Alpha": 0.7, "Beta": 0.3}},
            {"cell_id": "spot_1", "cell_type": "Beta", "confidence": 0.6, "composition": {"Beta": 0.8, "Alpha": 0.2}},
        ],
        "annotation": {
            "method": "reference deconvolution", "resolution": "spot", "species": "mouse", "tissue": "brain",
            "reference": {"n_types": 2, "label_key": "cell_type"}, "clusters": [],
            "types": [
                {"cell_type": "Alpha", "n_cells": 1, "confidence": 0.9, "mean_proportion": 0.45},
                {"cell_type": "Beta", "n_cells": 1, "confidence": 0.6, "mean_proportion": 0.55},
            ],
        },
    }
    ctx = findings_context(analyst_payload=analyst, spatial_payload=None, biology_payload=None, critic_payload=None)

    html = render_findings_html(ctx)
    assert "Cell-type composition (deconvolved, provisional)" in html
    assert "deconvolved from a reference, provisional" in html
    assert "2 spots" in html
    from nexus_agent.report.build import render_report

    md = render_report_markdown(render_report(uuid.uuid4(), uuid.uuid4(), [], {}), ctx)
    assert "## Cell-type composition (deconvolved, provisional)" in md
    header, rows = export_tables(ctx)["composition.csv"]
    assert header == ["spot_id", "cell_type", "proportion"]
    assert ["spot_0", "Alpha", "0.700"] in rows and len(rows) == 4
