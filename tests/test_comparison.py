"""Scoring helpers of the comparison suite (no datasets needed)."""

from __future__ import annotations

import anndata as ad
import numpy as np

from nexus_agent.benchmark.comparison import _score, coarse_label, per_cell_argmax, summarize_niches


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
