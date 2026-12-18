"""C2S-Scale benchmark helpers that need no model (`benchmark/c2s.py`)."""

import anndata as ad
import numpy as np
import scipy.sparse as sp

from nexus_agent.benchmark.c2s import build_prompt, cell_sentences, clean_answer, map_label


def test_cell_sentence_orders_expressed_genes_and_upper_cases():
    adata = ad.AnnData(
        X=sp.csr_matrix(np.array([[0, 5, 2, 5], [1, 0, 0, 0]], dtype=np.float32)),
        var={"gene": ["Gad1", "Snap25", "Olig2", "Aqp4"]},
    )
    adata.var_names = ["Gad1", "Snap25", "Olig2", "Aqp4"]
    # Ties (Snap25, Aqp4 at 5) keep gene order; zeros are left out.
    assert cell_sentences(adata) == ["SNAP25 AQP4 OLIG2", "GAD1"]
    prompt = build_prompt("SNAP25 AQP4 OLIG2", "Mus musculus")
    assert "list of 3 gene names" in prompt and prompt.endswith("these genes is:")


def test_answers_map_to_marker_classes():
    assert clean_answer(" astrocyte.<ctrl100>") == "astrocyte"
    assert map_label("oligodendrocyte precursor cell") == "Oligodendrocyte precursor"
    assert map_label("oligodendrocyte") == "Oligodendrocyte"
    assert map_label("GABAergic neuron") == "Inhibitory neuron"
    assert map_label("plasma cell") == "Plasma cell"
    assert map_label("naive B cell") == "B cell"
    assert map_label("CD8-positive, alpha-beta T cell") == "T cell"
    assert map_label("natural killer cell") == "NK cell"
    assert map_label("neuron") is None and map_label("") is None
