"""Scoring helpers of the comparison suite (no datasets needed)."""

from __future__ import annotations

import anndata as ad
import numpy as np

import pandas as pd
import pytest
import scipy.sparse as sp

from nexus_agent.benchmark.comparison import _score, coarse_label, make_null, per_cell_argmax, summarize_niches


def test_coarse_label_drops_numbered_subdivisions():
    assert coarse_label("Cortex_3") == "Cortex"
    assert coarse_label("Fiber_tract") == "Fiber_tract"
    assert coarse_label("Pyramidal_layer_dentate_gyrus") == "Pyramidal_layer_dentate_gyrus"


def test_score_separates_coverage_from_accuracy():
    truth = np.array(["A", "A", "B", "B", "X"])
    called = ["a", None, "wrong", "b", "a"]
    out = _score(truth, called, {"A": {"a"}, "B": {"b"}})
    assert out["n_scorable"] == 4  # X has no mapping
    assert out["coverage"] == 0.75
    assert out["accuracy_named"] == 2 / 3
    assert out["correct_of_all"] == 0.5
    assert out["per_class_recall"]["A"]["recall"] == 0.5


def test_per_cell_argmax_picks_highest_marker_score():
    rng = np.random.default_rng(0)
    genes = ["SLC17A7", "SATB2", "GAD1", "GAD2", "MBP", "PLP1"]
    x = rng.random((30, len(genes)))
    x[:10, 0:2] += 5
    x[10:20, 2:4] += 5
    x[20:, 4:6] += 5
    calls = per_cell_argmax(_adata(x, genes), "brain")
    assert set(calls[:10]) == {"Excitatory neuron"}
    assert set(calls[10:20]) == {"Inhibitory neuron"}


def _adata(x, genes):
    a = ad.AnnData(x)
    a.var_names = genes
    return a


def test_summarize_niches_mean_and_sd():
    run = lambda ari: {  # noqa: E731
        "dataset": "d",
        "methods": {"m": {"k": 2, "ari": ari, "nmi": 0, "ari_coarse": 0, "coherence_gain": 0, "seconds": 0}},
    }
    out = summarize_niches([run(0.2), run(0.4)])
    assert np.isclose(out["d"]["m"]["ari"][0], 0.3)
    assert np.isclose(out["d"]["m"]["ari"][1], 0.1)


def test_reliability_bins_ece_and_selective_curve():
    from nexus_agent.benchmark.comparison import reliability

    # 0.9-confidence claims right 9/10 times, 0.3-confidence right 3/10: calibrated.
    conf = [0.9] * 10 + [0.3] * 10
    ok = [True] * 9 + [False] + [True] * 3 + [False] * 7
    r = reliability(conf, ok)
    assert r["ece"] < 1e-9
    assert [b["n"] for b in r["bins"]] == [10, 10]
    top = next(s for s in r["selective"] if s["threshold"] == 0.9)
    assert top["kept"] == 0.5 and top["accuracy"] == 0.9
    # Always claiming 1.0 while right half the time: ECE 0.5.
    assert np.isclose(reliability([1.0] * 4, [True, False, True, False])["ece"], 0.5)


def test_cell_confidence_is_neighbourhood_agreement_not_cluster_bootstrap():
    """A cell called Astrocyte among cells whose own markers say inhibitory
    neuron gets low confidence, whatever its cluster's call stability."""
    from nexus_agent.analysis.annotation import neighbourhood_agreement

    rng = np.random.default_rng(0)
    genes = ["GAD1", "GAD2", "SLC32A1", "AQP4", "GFAP", "SLC1A3"]
    x = rng.random((40, len(genes)))
    x[:20, 0:3] += 4
    x[20:, 3:6] += 4
    adata = _adata(x, genes)
    calls = ["Inhibitory neuron"] * 20 + ["Astrocyte"] * 20
    good = neighbourhood_agreement(adata, calls, "brain")
    assert good.min() > 0.9
    wrong = neighbourhood_agreement(adata, ["Astrocyte"] * 20 + ["Astrocyte"] * 20, "brain")
    assert wrong[:20].max() < 0.2


def _small_adata():
    rng = np.random.default_rng(1)
    X = sp.csr_matrix(rng.poisson(1.0, size=(50, 6)).astype(np.float32))
    obs = pd.DataFrame({"cell_type": ["a"] * 25 + ["b"] * 25, "section": ["s1"] * 50}, index=[f"c{i}" for i in range(50)])
    adata = ad.AnnData(X=X, obs=obs)
    adata.obsm["spatial"] = rng.normal(size=(50, 2))
    return adata


def test_make_null_shuffle_coords_keeps_expression():
    adata = _small_adata()
    out = make_null(adata, "shuffle_coords", seed=0)
    assert (out.X != adata.X).nnz == 0
    assert not np.array_equal(out.obsm["spatial"], adata.obsm["spatial"])
    assert sorted(map(tuple, out.obsm["spatial"])) == sorted(map(tuple, adata.obsm["spatial"]))
    assert out.uns["nexus_null"] == {"kind": "shuffle_coords", "seed": 0}


def test_make_null_permute_genes_keeps_marginals_and_drops_labels():
    adata = _small_adata()
    out = make_null(adata, "permute_genes", seed=0)
    before, after = adata.X.toarray(), out.X.toarray()
    assert sp.issparse(out.X)
    assert np.array_equal(np.sort(before, axis=0), np.sort(after, axis=0))
    assert not np.array_equal(before, after)
    assert list(out.obs.columns) == ["section"]  # labels gone, section key kept
    assert np.array_equal(out.obsm["spatial"], adata.obsm["spatial"])


def test_make_null_rejects_unknown_kind():
    with pytest.raises(ValueError):
        make_null(_small_adata(), "nothing")


def test_delete_run_rows_touches_only_its_run_and_never_the_audit_table(monkeypatch):
    import psycopg

    from nexus_agent.benchmark import comparison

    executed = []

    class _Result:
        rowcount = 2

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, query, params):
            executed.append((query, params))
            return _Result()

    monkeypatch.setattr(psycopg, "connect", lambda dsn: _Conn())
    deleted = comparison.delete_run_rows("run-1")
    assert set(deleted) == set(comparison.BENCHMARK_RUN_TABLES)
    assert "governance_audit" not in comparison.BENCHMARK_RUN_TABLES
    assert all(params == ("run-1",) and "WHERE run_id = %s" in query for query, params in executed)


def test_ontology_types_matches_whole_words():
    from nexus_agent.benchmark.comparison import ontology_types

    assert ontology_types("malignant cell") is None  # not "t cell"
    assert ontology_types("exhausted T cell") == {"T cell"}
    assert ontology_types("mature NK T cell") == {"T cell", "NK cell"}
    assert ontology_types("oligodendrocyte precursor cell") == {"Oligodendrocyte", "Oligodendrocyte precursor"}
    assert ontology_types("kidney proximal convoluted tubule epithelial cell") == {"Proximal tubule"}
    assert ontology_types("neuron") == {"Excitatory neuron", "Inhibitory neuron"}
    assert ontology_types("leukocyte") is None


def test_ontology_label_map_drops_types_the_tissue_list_cannot_name():
    from nexus_agent.benchmark.comparison import label_map_for

    truth = ["hepatocyte", "neuron", "malignant cell", "T cell"]
    label_map = label_map_for("slideseq_human_liver_metastasis", truth, "liver")
    assert set(label_map) == {"hepatocyte", "T cell"}  # the liver list has no neurons


def test_compare_niches_scores_only_annotated_spots(monkeypatch):
    from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
    from nexus_agent.benchmark import comparison as cmp

    rng = np.random.default_rng(0)
    n = 120
    x = rng.poisson(1.0, size=(n, 30)).astype(np.float32)
    x[:60, :10] += 8
    adata = _adata(x, [f"G{i}" for i in range(30)])
    adata.obsm["spatial"] = np.c_[np.r_[np.zeros(60), np.ones(60) * 50] + rng.normal(size=n), rng.normal(size=n) * 5]
    region = np.array(["A"] * 60 + ["B"] * 60, dtype=object)
    region[::7] = "nan"  # unannotated spots
    adata.obs["region"] = region
    normalize(adata)
    spatial_knn_graph(adata)
    monkeypatch.setattr(cmp, "_prepared", lambda *a, **k: adata)
    monkeypatch.setitem(cmp.PLATFORM_DATASETS, "_toy", {"platform": "Visium", "tissue": None, "label": "region"})
    out = cmp.compare_niches("_toy", None, max_cells=0, seed=0)
    assert out["n_labels"] == 2 and out["n_scored"] == n - len(range(0, n, 7))
    assert out["methods"]["nexus_oracle_k"]["ari"] > 0.8
