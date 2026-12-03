"""Unit-level tests for the Biology (Enrichment) agent (Art. III §4, Art. V
§1) -- calls `biology_node` directly with a hand-built state, mirroring
`test_critic.py`'s style. The real path's external calls (gseapy/Enrichr,
g:Profiler, STRING's REST API, literature RAG) are all network-mocked here
per the plan's test-plan note -- only an explicit integration test should
hit the real services.
"""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
from anndata import AnnData

from nexus_agent.agents.biology import EnrichmentClaim, biology_node
from nexus_agent.shared.schemas import AgentName


def _base_state(**overrides):
    run_id, task_id, trace_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    state = dict(
        run_id=run_id,
        task_id=task_id,
        trace_id=trace_id,
        history=[],
        subtask_plan=[AgentName.ANALYST, AgentName.BIOLOGY],
        verdict=None,
        force_verdict=None,
        stub_confidence_override=None,
        image_uri=None,
        expression_uri=None,
    )
    state.update(overrides)
    return state


def test_stub_path_produces_one_synthetic_claim_and_targets_critic():
    state = _base_state()
    result = biology_node(state)

    envelope = result["history"][0]
    assert envelope.from_agent == AgentName.BIOLOGY
    assert envelope.to_agent == AgentName.CRITIC
    claims = [EnrichmentClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert len(claims) == 1
    assert 0.0 <= envelope.confidence <= 1.0


def test_stub_confidence_override_is_honored():
    state = _base_state(stub_confidence_override={AgentName.BIOLOGY: 0.05})
    result = biology_node(state)
    assert result["history"][0].confidence == 0.05


def _synthetic_adata(n_per_group: int = 20, n_genes: int = 30) -> AnnData:
    """Two populations with their own marker programs (GENE0-5 vs
    GENE10-15), so marker detection has something real to find."""
    rng = np.random.default_rng(0)
    a = rng.poisson(5, size=(n_per_group, n_genes)).astype(np.float32)
    b = rng.poisson(5, size=(n_per_group, n_genes)).astype(np.float32)
    a[:, 0:6] += 60
    b[:, 10:16] += 60
    return AnnData(
        X=np.vstack([a, b]),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(2 * n_per_group)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(n_genes)]),
    )


GENE_SETS = {
    # Overlaps population A's markers: significant against a 30-gene background.
    "Pathway A": tuple(f"GENE{i}" for i in (0, 1, 2, 3, 4, 5, 20)),
    # No overlap with any marker set.
    "Pathway Null": tuple(f"GENE{i}" for i in range(24, 30)),
}


def _patch_network_backends(
    monkeypatch, *, gene_sets=GENE_SETS, gprofiler_terms=None, string_ok=False, libraries_fail=False, gprofiler_fail=False
):
    requested: list[tuple[str, str]] = []

    def fake_fetch_library(name, organism):
        requested.append((name, organism))
        if libraries_fail:
            raise RuntimeError("simulated Enrichr outage")
        return gene_sets

    monkeypatch.setattr("nexus_agent.analysis.enrichment.fetch_library", fake_fetch_library)

    import gprofiler

    class _FakeGProfiler:
        def __init__(self, *args, **kwargs):
            pass

        def profile(self, **kwargs):
            if gprofiler_fail:
                raise RuntimeError("simulated g:Profiler outage")
            assert kwargs["domain_scope"] == "custom_annotated"  # measured, annotated genes as background
            assert set(kwargs["sources"]) == {"GO:BP", "KEGG", "REAC", "WP"}  # no motifs/tissue atlases/GO:CC
            assert kwargs["background"]
            terms = gprofiler_terms or []
            return pd.DataFrame(
                {
                    "query": [t["query"] for t in terms],
                    "native": [t["native"] for t in terms],
                    "name": [t["name"] for t in terms],
                    "p_value": [t["p"] for t in terms],
                    "source": ["GO:BP" for _ in terms],
                    "intersections": [t["genes"] for t in terms],
                }
            )

    monkeypatch.setattr(gprofiler, "GProfiler", _FakeGProfiler)

    import requests

    def fake_post(url, data=None, timeout=None):
        class _FakeResponse:
            def raise_for_status(self):
                if not string_ok:
                    raise RuntimeError("simulated network failure")

            def json(self):
                return [{"a": "GENE0", "b": "GENE1"}]

        return _FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    monkeypatch.setattr(
        "nexus_agent.xai.literature_rag.retrieve_citations",
        lambda dsn, query, embedder: type(
            "R", (), {"citations": [], "no_supporting_literature_retrieved": True}
        )(),
    )
    return requested


def _run(monkeypatch, adata=None, **state_overrides):
    adata = adata if adata is not None else _synthetic_adata()
    monkeypatch.setattr("nexus_agent.data.object_store.get_anndata", lambda uri: adata.copy())
    state = _base_state(expression_uri="s3://fake-bucket/expr.h5ad", **state_overrides)
    return biology_node(state)["history"][0]


def test_real_path_reports_only_significant_terms_tied_to_their_group(monkeypatch):
    _patch_network_backends(
        monkeypatch,
        gprofiler_terms=[
            {"query": "cluster_0", "native": "GO:1", "name": "Pathway B", "p": 0.01, "genes": ["GENE0", "GENE1"]},
            {"query": "cluster_0", "native": "GO:2", "name": "Pathway C", "p": 0.2, "genes": ["GENE2"]},
        ],
        string_ok=True,
    )
    envelope = _run(monkeypatch)

    claims = [EnrichmentClaim.model_validate(c) for c in envelope.payload["claims"]]
    from nexus_agent.agents.biology import ENRICHR_LIBRARIES

    # Pathway A once per Enrichr library + Pathway B; Pathway C (p = 0.2) and
    # Pathway Null (no overlap) are not reported.
    assert {c.pathway for c in claims} == {"Pathway A", "Pathway B"}
    assert sum(c.pathway == "Pathway A" for c in claims) == len(ENRICHR_LIBRARIES)
    assert all(c.fdr is not None and c.fdr < 0.05 for c in claims)
    assert all(c.group is not None and c.group.startswith("cluster_") for c in claims)
    pathway_a = next(c for c in claims if c.pathway == "Pathway A")
    assert set(pathway_a.gene_set) <= {f"GENE{i}" for i in range(6)}
    assert pathway_a.odds_ratio is not None and pathway_a.odds_ratio > 1
    assert any("STRING reported" in line for line in envelope.payload["reasoning"])


def test_confidence_is_marker_stability_not_one_minus_fdr(monkeypatch):
    _patch_network_backends(monkeypatch)
    envelope = _run(monkeypatch)

    claims = [EnrichmentClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert claims
    for claim in claims:
        assert 0.0 <= claim.confidence <= 1.0
        assert claim.confidence != 1.0 - claim.fdr
    assert envelope.confidence == sum(c.confidence for c in claims) / len(claims)


def test_no_significant_term_is_a_negative_result_not_a_failure(monkeypatch):
    _patch_network_backends(monkeypatch, gene_sets={"Pathway Null": GENE_SETS["Pathway Null"]})
    envelope = _run(monkeypatch)

    assert envelope.payload["claims"] == []
    assert envelope.confidence > 0.15  # not pushed into the escalate band
    assert any("no term reached FDR" in line for line in envelope.payload["reasoning"])


def test_falls_back_to_stub_claim_when_no_backend_is_reachable(monkeypatch):
    _patch_network_backends(monkeypatch, libraries_fail=True, gprofiler_fail=True)
    envelope = _run(monkeypatch)

    claims = [EnrichmentClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert len(claims) == 1 and claims[0].source_db == "stub"
    assert envelope.confidence == 0.1
    assert any("no enrichment backend was reachable" in line for line in envelope.payload["reasoning"])


def test_structureless_data_has_nothing_to_test(monkeypatch):
    _patch_network_backends(monkeypatch)
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(5, size=(8, 20)).astype(np.float32),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(8)]),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(20)]),
    )
    envelope = _run(monkeypatch, adata=adata)
    assert envelope.payload["claims"][0]["source_db"] == "stub"
    assert any("enough stable marker genes" in line for line in envelope.payload["reasoning"])


def test_mouse_sample_uses_mouse_libraries(monkeypatch):
    requested = _patch_network_backends(monkeypatch)
    adata = _synthetic_adata()
    adata.var_names = [f"Gene{i}x" for i in range(adata.n_vars)]
    envelope = _run(monkeypatch, adata=adata)

    assert envelope.payload["analysis"]["species"] == "mouse"
    assert ("KEGG_2019_Mouse", "Mouse") in requested


def test_uses_spatial_niche_markers_when_spatial_ran(monkeypatch):
    from nexus_agent.shared.schemas import MessageEnvelope

    _patch_network_backends(monkeypatch)
    run_id, task_id, trace_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    markers = [
        {"gene": f"GENE{i}", "logfc": 2.0, "padj": 1e-6, "score": 5.0, "stability": 0.8} for i in range(6)
    ]
    spatial = MessageEnvelope(
        run_id=run_id,
        task_id=task_id,
        trace_id=trace_id,
        from_agent=AgentName.SPATIAL,
        to_agent=AgentName.BIOLOGY,
        payload={"claims": [], "analysis": {"niches": [{"niche": "niche_3", "markers": markers}]}},
        confidence=0.8,
    )
    envelope = _run(monkeypatch, run_id=run_id, task_id=task_id, trace_id=trace_id, history=[spatial])

    claims = [EnrichmentClaim.model_validate(c) for c in envelope.payload["claims"]]
    assert claims and all(c.group == "niche_3" for c in claims)
    assert all(abs(c.confidence - 0.8) < 1e-9 for c in claims)
    assert envelope.payload["analysis"]["source"] == "spatial niches"


def test_real_path_reasoning_notes_string_failure_gracefully(monkeypatch):
    _patch_network_backends(monkeypatch, string_ok=False)
    envelope = _run(monkeypatch)
    assert any("STRING REST API unavailable" in line for line in envelope.payload["reasoning"])
