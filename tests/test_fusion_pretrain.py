"""Tests for analyst/pretrain.py: self-supervised fusion pretraining, the
gene-indexed expression projector, and the fusion-base id that keeps
cell-type checkpoints from being applied to embeddings they weren't
trained on. Synthetic tissue with a known structure -- these show the
mechanism works, not that any real tissue has been learned.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData

from nexus_agent.analyst.fusion import FUSED_DIM, GraphFusionTransformer, fuse
from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
from nexus_agent.analyst.pretrain import (
    EXPRESSION_PCA_DIM,
    LEGACY_FUSION_SPACE_ID,
    ExpressionProjector,
    load_fusion_base,
    pretrain_fusion,
    save_fusion_base,
)
from nexus_agent.learning.celltyping import CellTypeClassifier, checkpoint_fusion_space_id, save_checkpoint

MORPHOLOGY_DIM = 16
GENES = [f"GENE{i}" for i in range(30)]


def _tissue(seed: int, n_per_region: int = 15, genes: list[str] = GENES):
    """Two cell populations in two regions. Each has its own expression
    program *and* its own morphology signature, so one modality predicts
    the other -- the structure masked reconstruction can learn.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_region
    population = np.array([0] * n_per_region + [1] * n_per_region)
    counts = rng.poisson(5, size=(n, len(genes))).astype(np.float32)
    counts[population == 0, : len(genes) // 2] += 60
    counts[population == 1, len(genes) // 2 :] += 60
    adata = AnnData(X=counts, obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n)]), var=pd.DataFrame(index=genes))
    adata.obsm["spatial"] = rng.random((n, 2)) * 10 + population[:, None] * 1000
    normalize(adata)
    spatial_knn_graph(adata)
    morphology = rng.normal(0.0, 0.1, size=(n, MORPHOLOGY_DIM))
    morphology[population == 0, 0] += 2.0
    morphology[population == 1, 1] += 2.0
    return morphology, adata, population


@pytest.fixture(scope="module")
def trained():
    samples = [_tissue(seed)[:2] for seed in (0, 1)]
    return pretrain_fusion(samples, epochs=60, lr=3e-3, seed=0)


def test_pretraining_reduces_masked_reconstruction_loss(trained):
    _base, losses = trained

    assert len(losses) == 60
    # Most features in this fixture are independent noise, which no model
    # can reconstruct; only the population signal is learnable, so the loss
    # falls toward that noise floor rather than toward zero.
    assert np.mean(losses[-5:]) < 0.9 * np.mean(losses[:5])


def test_constant_features_do_not_blow_up_the_loss():
    # 30 genes -> 20 zero-padded PCA dimensions; half the morphology vector
    # zero-padded, as VGG16's 512-dim embedding is. Neither carries
    # information, so neither may dominate the (variance-scaled) loss.
    morphology, adata, _population = _tissue(0)
    padded = np.concatenate([morphology, np.zeros_like(morphology)], axis=1)

    _base, losses = pretrain_fusion([(padded, adata)], epochs=30, lr=3e-3, seed=0)

    assert losses[0] < 10  # standardized targets start near 1 per modality
    assert losses[-1] < losses[0]


def test_pretraining_is_deterministic():
    samples = [_tissue(0)[:2]]
    first, first_losses = pretrain_fusion(samples, epochs=3, seed=7)
    second, second_losses = pretrain_fusion(samples, epochs=3, seed=7)

    assert first_losses == second_losses
    assert first.base_id == second.base_id


def test_different_trainings_get_different_base_ids():
    samples = [_tissue(0)[:2]]

    assert pretrain_fusion(samples, epochs=2, seed=1)[0].base_id != pretrain_fusion(samples, epochs=2, seed=2)[0].base_id


def test_pretraining_does_not_disturb_the_global_torch_rng():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    pretrain_fusion([_tissue(0)[:2]], epochs=2, seed=0)

    assert torch.equal(torch.rand(3), expected)


def test_base_records_the_morphology_encoder_it_was_trained_on():
    base, _losses = pretrain_fusion([_tissue(0)[:2]], epochs=1, seed=0, morphology_model_version="omiclip-x")

    assert base.morphology_model_version == "omiclip-x"
    assert load_fusion_base(save_fusion_base(base)).morphology_model_version == "omiclip-x"


def test_fusion_base_round_trips_through_bytes(trained):
    base, _losses = trained
    restored = load_fusion_base(save_fusion_base(base))

    assert restored.base_id == base.base_id
    assert restored.base_id.startswith("pretrained-")
    assert restored.projector.gene_names == base.projector.gene_names
    features = torch.randn(4, MORPHOLOGY_DIM + EXPRESSION_PCA_DIM)
    adjacency = torch.ones(4, 4, dtype=torch.bool)
    with torch.inference_mode():
        assert torch.allclose(restored.model(features, adjacency), base.model(features, adjacency))


def _separation(fused: np.ndarray, population: np.ndarray) -> float:
    """Distance between the two populations' centroids, in units of the
    average within-population spread.
    """
    a, b = fused[population == 0], fused[population == 1]
    spread = (a.std(axis=0).mean() + b.std(axis=0).mean()) / 2
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) / spread)


def _fuse_matrix(morphology, adata, model, expression_features=None) -> np.ndarray:
    cells = [
        {"cell_id": f"cell-{i}", "embedding_vector": row.tolist(), "centroid_xy": (0.0, 0.0)}
        for i, row in enumerate(morphology)
    ]
    records = fuse(cells, adata, model=model, expression_features=expression_features)
    return np.array([r.fused_embedding for r in records])


def test_pretrained_base_separates_populations_in_an_unseen_sample_better_than_random_weights(trained):
    base, _losses = trained
    morphology, adata, population = _tissue(seed=99)  # not in the pretraining set

    pretrained = _fuse_matrix(morphology, adata, base.model, base.projector.transform(adata))
    torch.manual_seed(0)
    untrained_model = GraphFusionTransformer(morphology_dim=MORPHOLOGY_DIM, expression_pca_dim=EXPRESSION_PCA_DIM)
    untrained = _fuse_matrix(morphology, adata.copy(), untrained_model)

    assert pretrained.shape == (30, FUSED_DIM)
    assert _separation(pretrained, population) > _separation(untrained, population)


def test_projector_gives_the_same_features_whatever_the_gene_order(trained):
    base, _losses = trained
    _morphology, adata, _population = _tissue(seed=5)
    shuffled = adata[:, list(reversed(GENES))].copy()

    np.testing.assert_allclose(base.projector.transform(shuffled), base.projector.transform(adata), atol=1e-6)


def test_projector_tolerates_missing_genes_and_reports_coverage(trained):
    base, _losses = trained
    _morphology, adata, _population = _tissue(seed=5)
    partial = adata[:, GENES[:20]].copy()

    features = base.projector.transform(partial)

    assert features.shape == (30, EXPRESSION_PCA_DIM)
    assert np.isfinite(features).all()
    assert base.projector.gene_coverage(partial.var_names) == pytest.approx(20 / 30)
    assert base.projector.gene_coverage(["UNRELATED"]) == 0.0


def test_projector_fit_uses_only_genes_shared_by_every_sample():
    _m, full, _p = _tissue(seed=0)
    _m, fewer, _p = _tissue(seed=1, genes=GENES[:12])

    assert ExpressionProjector.fit([full, fewer]).gene_names == tuple(GENES[:12])


def test_fuse_rejects_expression_features_of_the_wrong_shape():
    morphology, adata, _population = _tissue(seed=0)

    with pytest.raises(ValueError, match="expression_features has shape"):
        _fuse_matrix(morphology, adata, None, np.zeros((30, 7)))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"mask_fraction": 0.0}, "mask_fraction"), ({"mask_fraction": 1.0}, "mask_fraction")],
)
def test_pretrain_rejects_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        pretrain_fusion([_tissue(0)[:2]], epochs=1, **kwargs)


def test_pretrain_rejects_misaligned_morphology():
    morphology, adata, _population = _tissue(0)

    with pytest.raises(ValueError, match="1:1 aligned"):
        pretrain_fusion([(morphology[:-1], adata)], epochs=1)


# --- fusion-base id on cell-type checkpoints ----------------------------------


def test_checkpoint_records_the_fusion_base_it_was_trained_on():
    classifier = CellTypeClassifier(num_classes=2)
    label_map = {0: "T cell", 1: "B cell"}

    assert checkpoint_fusion_space_id(save_checkpoint(classifier, label_map, None)) == LEGACY_FUSION_SPACE_ID
    stamped = save_checkpoint(classifier, label_map, None, fusion_space_id="pretrained-abc|omiclip-x")
    assert checkpoint_fusion_space_id(stamped) == "pretrained-abc|omiclip-x"


def test_checkpoints_written_before_base_ids_existed_count_as_fixed_seed():
    import io

    classifier = CellTypeClassifier(num_classes=1)
    buffer = io.BytesIO()
    torch.save({"label_map": {0: "T cell"}, "classifier_state": classifier.state_dict(), "refiner_state": None}, buffer)

    assert checkpoint_fusion_space_id(buffer.getvalue()) == LEGACY_FUSION_SPACE_ID
    assert LEGACY_FUSION_SPACE_ID == "fixed-seed-20260827|vgg16-conv5_3-zeropad1024-v1"


# --- many-sample training (HEST-scale path) -----------------------------------


def test_projector_matches_genes_case_insensitively_and_can_keep_genes_most_samples_have():
    from nexus_agent.analyst.pretrain import ExpressionProjector

    _m, human, _p = _tissue(seed=0)
    _m, mouse, _p = _tissue(seed=1, genes=[g.capitalize() for g in GENES])
    _m, panel, _p = _tissue(seed=2, genes=GENES[:12])

    assert len(ExpressionProjector.fit([human, mouse]).gene_names) == len(GENES)
    assert len(ExpressionProjector.fit([human, mouse, panel]).gene_names) == 12
    majority = ExpressionProjector.fit([human, mouse, panel], min_sample_fraction=0.6)
    assert len(majority.gene_names) == len(GENES)
    # A gene the panel lacks is imputed at its mean and contributes nothing.
    assert np.isfinite(majority.transform(panel)).all()
    assert majority.gene_coverage(mouse.var_names) == 1.0


def test_train_fusion_crops_mixes_views_and_keeps_the_best_validation_epoch():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    tissues = [_tissue(seed)[:2] for seed in (0, 1, 2)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    # Two views per sample, the second narrower (zero-padded in training).
    prepared = [prepare_sample((m, m[:, : MORPHOLOGY_DIM // 2]), adata, projector) for m, adata in tissues]
    history = []

    base, losses = train_fusion(
        prepared[:2], projector=projector, validation=prepared[2:], epochs=40, lr=3e-3, seed=0, max_nodes=12,
        on_epoch=lambda epoch, train, held_out, baseline: history.append(held_out),
    )

    assert len(losses) == 40 and len(history) == 40 and all(h is not None for h in history)
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    assert min(history) < history[0]
    assert base.model.input_proj.in_features == MORPHOLOGY_DIM + EXPRESSION_PCA_DIM
    again, _ = train_fusion(
        prepared[:2], projector=projector, validation=prepared[2:], epochs=40, lr=3e-3, seed=0, max_nodes=12
    )
    assert again.base_id == base.base_id


def test_prepare_sample_rejects_a_misaligned_view():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample

    morphology, adata, _population = _tissue(0)
    with pytest.raises(ValueError, match="1:1 aligned"):
        prepare_sample((morphology, morphology[:-1]), adata, ExpressionProjector.fit([adata]))


# --- per-section centring -----------------------------------------------------


def test_a_section_centred_model_ignores_a_section_wide_offset_and_needs_the_mean_for_one_node():
    torch.manual_seed(0)
    model = GraphFusionTransformer(morphology_dim=MORPHOLOGY_DIM, expression_pca_dim=EXPRESSION_PCA_DIM, centre_per_section=True)
    model.eval()
    features = torch.randn(12, MORPHOLOGY_DIM + EXPRESSION_PCA_DIM)
    adjacency = torch.ones(12, 12, dtype=torch.bool)
    shift = torch.randn(MORPHOLOGY_DIM + EXPRESSION_PCA_DIM) * 5  # e.g. a darker stain on this slide

    with torch.no_grad():
        assert torch.allclose(model(features, adjacency), model(features + shift, adjacency), atol=1e-5)
        one = model(features[:1], adjacency[:1, :1], features.mean(dim=0))
        assert torch.allclose(one, model(features[:1] + shift, adjacency[:1, :1], features.mean(dim=0) + shift), atol=1e-5)
    with pytest.raises(ValueError, match="section's mean"):
        model(features[:1], adjacency[:1, :1])


def test_centred_training_reports_the_neighbour_baseline_and_the_base_keeps_the_flag():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    tissues = [_tissue(seed)[:2] for seed in (0, 1, 2)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    prepared = [prepare_sample(m, adata, projector) for m, adata in tissues]
    baselines = []

    base, losses = train_fusion(
        prepared[:2], projector=projector, validation=prepared[2:], epochs=20, lr=3e-3, seed=0,
        centre_per_section=True, lr_schedule="cosine", weight_decay=0.01,
        on_epoch=lambda epoch, train, held_out, baseline: baselines.append(baseline),
    )

    # Computed once, on the same draws every epoch.
    assert all(b == baselines[0] for b in baselines) and set(baselines[0]) == {"neighbours", "mean"}
    assert all(v > 0 for v in baselines[0].values())
    assert np.mean(losses[-3:]) < np.mean(losses[:3])
    assert base.model.centre_per_section
    assert load_fusion_base(save_fusion_base(base)).model.centre_per_section
    # Old bases (no flag) load uncentred.
    assert not pretrain_fusion([_tissue(0)[:2]], epochs=1, seed=0)[0].model.centre_per_section


def test_shap_explains_a_centred_base_given_the_section_mean():
    from nexus_agent.xai.shap_explain import shap_gene_importance

    morphology, adata, _population = _tissue(0)
    base, _ = pretrain_fusion([(morphology, adata)], epochs=1, seed=0)
    model = GraphFusionTransformer(morphology_dim=MORPHOLOGY_DIM, expression_pca_dim=EXPRESSION_PCA_DIM, centre_per_section=True)
    model.load_state_dict(base.model.state_dict())
    model.eval()
    head = torch.nn.Linear(FUSED_DIM, 2)
    x = np.asarray(adata.X)
    transform = lambda m: base.projector.transform_matrix(m, adata.var_names)  # noqa: E731
    section_mean = np.concatenate([morphology.mean(axis=0), transform(x).mean(axis=0)])

    top = shap_gene_importance(model, head, morphology[0], x, x[0], list(adata.var_names), transform,
                               top_k=5, n_background=10, section_mean=section_mean)
    assert len(top) == 5


# --- input scaling and the hidden marker --------------------------------------


def test_input_scaling_standardizes_each_feature_and_the_hidden_marker_replaces_hidden_values():
    torch.manual_seed(0)
    model = GraphFusionTransformer(morphology_dim=MORPHOLOGY_DIM, expression_pca_dim=EXPRESSION_PCA_DIM)
    model.eval()
    width = MORPHOLOGY_DIM + EXPRESSION_PCA_DIM
    standard = torch.randn(10, width)
    adjacency = torch.ones(10, 10, dtype=torch.bool)
    with torch.no_grad():
        reference = model(standard, adjacency)
        model.input_mean.copy_(torch.randn(width))
        model.input_scale.copy_(torch.rand(width) * 0.05 + 0.001)  # e.g. OmiCLIP's tiny per-dimension spread
        raw = standard * model.input_scale + model.input_mean
        assert torch.allclose(model(raw, adjacency), reference, atol=1e-4)

        hide = torch.zeros(10, dtype=torch.bool)
        hide[3] = True
        hidden = model(raw, adjacency, None, hide, None)
        changed = raw.clone()
        changed[3, :MORPHOLOGY_DIM] += 100.0  # a hidden value cannot leak through
        assert torch.allclose(model(changed, adjacency, None, hide, None), hidden, atol=1e-4)


def test_a_base_saved_before_scaling_and_markers_still_loads_and_behaves_the_same():
    import io

    base, _ = pretrain_fusion([_tissue(0)[:2]], epochs=1, seed=0)
    data = save_fusion_base(base)
    payload = torch.load(io.BytesIO(data), weights_only=True)
    for key in ("input_mean", "input_scale", "hidden_morphology", "hidden_expression"):
        del payload["model_state"][key]
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    legacy = load_fusion_base(buffer.getvalue())
    features = torch.randn(5, MORPHOLOGY_DIM + EXPRESSION_PCA_DIM)
    adjacency = torch.ones(5, 5, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(legacy.model(features, adjacency), base.model(features, adjacency), atol=1e-6)


def test_training_with_scaling_and_marker_stores_the_scaling_in_the_base():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    tissues = [_tissue(seed)[:2] for seed in (0, 1, 2)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    prepared = [prepare_sample(m, adata, projector) for m, adata in tissues]

    base, losses = train_fusion(
        prepared[:2], projector=projector, validation=prepared[2:], epochs=20, lr=3e-3, seed=0,
        centre_per_section=True, scale_inputs=True, hidden_marker=True,
    )

    assert np.mean(losses[-3:]) < np.mean(losses[:3])
    reloaded = load_fusion_base(save_fusion_base(base)).model
    assert not torch.allclose(reloaded.input_scale, torch.ones_like(reloaded.input_scale))
    assert torch.allclose(reloaded.input_scale, base.model.input_scale)


def test_moments_give_one_scale_per_feature():
    from nexus_agent.analyst.pretrain import ExpressionProjector, _moments, _section_means, prepare_sample

    tissues = [_tissue(seed)[:2] for seed in (0, 1)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    prepared = [prepare_sample(np.concatenate([m, np.zeros_like(m)], axis=1), a, projector) for m, a in tissues]
    m_mean, m_scale, e_mean, e_scale = _moments(prepared, _section_means(prepared, True), 2 * MORPHOLOGY_DIM)

    assert m_mean.shape == m_scale.shape == (2 * MORPHOLOGY_DIM,)
    assert e_mean.shape == e_scale.shape == (EXPRESSION_PCA_DIM,)
    assert torch.all(m_scale[MORPHOLOGY_DIM:] == 1.0)  # zero padding is left unscaled
    # Dimensions 0-1 carry the population signal (s.d. ~1); the rest are noise of s.d. 0.1.
    assert torch.all(m_scale[2:MORPHOLOGY_DIM] < 0.2) and torch.all(m_scale[:2] > 0.5)


# --- contrastive alignment ----------------------------------------------------


def test_contrastive_training_aligns_modalities_above_chance_and_reports_it():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    tissues = [_tissue(seed, n_per_region=30)[:2] for seed in (0, 1, 2)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    prepared = [prepare_sample(m, adata, projector) for m, adata in tissues]
    metrics = []

    base, losses = train_fusion(
        prepared[:2], projector=projector, validation=prepared[2:], epochs=40, lr=3e-3, seed=0,
        centre_per_section=True, scale_inputs=True, hidden_marker=True, contrastive_weight=1.0,
        on_metrics=lambda epoch, m: metrics.append(m),
    )

    assert len(metrics) == 40 and set(metrics[0]) == {"contrastive", "retrieval_top1", "chance"}
    # Training loss (reconstruction + contrastive) falls. Held out, only the
    # population is predictable from the image in this fixture -- the rest
    # is noise -- so spot-level matching cannot generalize; what must hold
    # is retrieval above chance.
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    # Two populations: a spot's image picks out spots of its own population.
    assert max(m["retrieval_top1"] for m in metrics) > metrics[0]["chance"]
    # The projection heads are training-only; the saved base is the plain model.
    assert load_fusion_base(save_fusion_base(base)).model.input_proj.in_features == MORPHOLOGY_DIM + EXPRESSION_PCA_DIM


def test_contrastive_training_needs_the_hidden_marker():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    morphology, adata, _population = _tissue(0)
    projector = ExpressionProjector.fit([adata])
    with pytest.raises(ValueError, match="hidden_marker"):
        train_fusion([prepare_sample(morphology, adata, projector)], projector=projector, epochs=1, contrastive_weight=1.0)


def test_without_the_contrastive_term_training_is_unchanged():
    from nexus_agent.analyst.pretrain import ExpressionProjector, prepare_sample, train_fusion

    tissues = [_tissue(seed)[:2] for seed in (0, 1)]
    projector = ExpressionProjector.fit([adata for _m, adata in tissues])
    prepared = [prepare_sample(m, adata, projector) for m, adata in tissues]
    kwargs = dict(projector=projector, epochs=5, seed=0, centre_per_section=True, scale_inputs=True, hidden_marker=True)

    first, _ = train_fusion(prepared, **kwargs)
    second, _ = train_fusion(prepared, contrastive_weight=0.0, **kwargs)
    assert first.base_id == second.base_id
