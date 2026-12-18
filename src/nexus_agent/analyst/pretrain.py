"""Self-supervised pretraining of the fusion transformer (Constitution
Art. V, Art. XII §3).

`analyst/fusion.py`'s `GraphFusionTransformer` ships with random weights:
its fused output is an arbitrary projection of its inputs. This module
trains it, without labels, the way the xSiGra/SiGra family Art. XII §3
names is trained -- as a graph autoencoder. Each step hides the expression
features of a random subset of cells and the morphology features of
another, and the network must reconstruct both modalities for every cell
from the fused 128-dim representation. Recovering a hidden modality is only
possible from the cell's other modality and its spatial neighbours, which
is exactly the cross-modal, neighbourhood-aware structure fusion is meant
to capture.

A trained base is a `FusionBase`: the transformer weights plus the
`ExpressionProjector` they were trained with. The projector matters as much
as the weights. `fuse()`'s default expression features are a PCA fitted per
sample, so component 3 of one sample has nothing to do with component 3 of
another, and no fixed network -- nor any cell-type head trained on its
output -- can transfer between samples. The projector is one gene-indexed
PCA fitted on the pretraining data and applied to every later sample by
gene name.

`FusionBase.base_id` identifies the coordinate space a fused embedding
lives in. Anything trained on fused embeddings (the Phase 5 cell-type head)
is only valid for the base it was trained on; `learning/celltyping.py`
records the id in each checkpoint and Analyst refuses a mismatched one.

Not done here: no pretrained base ships with the repo, and none has been
trained on real tissue -- that needs paired image + expression data this
repo doesn't include. Until `FUSION_CHECKPOINT_URI` points at one, Analyst
keeps using the fixed-seed untrained base (`FIXED_SEED_BASE_ID`).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from nexus_agent.analyst.fusion import FUSED_DIM, GraphFusionTransformer

EXPRESSION_PCA_DIM = 50
FIXED_SEED_BASE_ID = "fixed-seed-20260827"
# Morphology encoder of every fused embedding written before encoders were
# recorded: VGG16 was the only real-path embedder until OmiCLIP (v1.3).
_LEGACY_MORPHOLOGY_VERSION = "vgg16-conv5_3-zeropad1024-v1"


def fusion_space_id(base_id: str, morphology_model_version: str) -> str:
    """Identifies the coordinate space a fused embedding lives in. It
    depends on both the fusion weights and the morphology encoder that fed
    them: the same base fed VGG16 features and OmiCLIP features produces
    unrelated embeddings. Anything trained on fused embeddings (the Phase 5
    cell-type head) is valid only in the space it was trained in.
    """
    return f"{base_id}|{morphology_model_version}"


# The space of every embedding and checkpoint that predates space ids.
LEGACY_FUSION_SPACE_ID = fusion_space_id(FIXED_SEED_BASE_ID, _LEGACY_MORPHOLOGY_VERSION)
MAX_PRETRAIN_THREADS = 8


def _dense(matrix) -> np.ndarray:
    return np.asarray(matrix.todense() if hasattr(matrix, "todense") else matrix, dtype=np.float64)


def _gene_key(name) -> str:
    """Genes match case-insensitively, so a mouse symbol (`Actb`) meets its
    human ortholog (`ACTB`) -- right for most 1:1 orthologs, which share a
    symbol up to case."""
    return str(name).upper()


def _columns(var_names) -> dict[str, int]:
    """Column of each gene key; an exact-case duplicate keeps the first."""
    out: dict[str, int] = {}
    for i, name in enumerate(var_names):
        out.setdefault(_gene_key(name), i)
    return out


@dataclass(frozen=True)
class ExpressionProjector:
    """A PCA over log-normalized expression, indexed by gene name so it can
    be applied to a sample whose genes differ in order or coverage from the
    data it was fitted on.
    """

    gene_names: tuple[str, ...]
    mean: np.ndarray  # (n_genes,)
    components: np.ndarray  # (EXPRESSION_PCA_DIM, n_genes); zero rows pad a short fit

    @classmethod
    def fit(cls, adatas: list[ad.AnnData], *, min_sample_fraction: float = 1.0) -> ExpressionProjector:
        """Fit on the genes measured in at least `min_sample_fraction` of the
        samples in `adatas` (each already `analyst/ingestion.py::normalize`d),
        matched case-insensitively. A gene a sample lacks is filled with the
        gene's mean over the samples that have it, as `transform` does.
        The default, 1.0, keeps only genes every sample shares.
        """
        from sklearn.decomposition import PCA

        if not 0.0 < min_sample_fraction <= 1.0:
            raise ValueError("min_sample_fraction must be in (0, 1]")
        columns = [_columns(adata.var_names) for adata in adatas]
        present: dict[str, int] = {}
        spelling: dict[str, str] = {}
        for adata in adatas:
            for name in adata.var_names:
                spelling.setdefault(_gene_key(name), str(name))
        for column in columns:
            for key in column:
                present[key] = present.get(key, 0) + 1
        needed = min_sample_fraction * len(adatas) - 1e-9
        # Order: first sample's genes first (so a one-sample fit keeps its
        # order), then first appearance in later samples.
        keys = [k for k in spelling if present[k] >= needed]
        if not keys:
            raise ValueError("the pretraining samples share no genes")
        gene_names = tuple(spelling[k] for k in keys)

        blocks = []
        for adata, column in zip(adatas, columns, strict=True):
            block = np.full((adata.n_obs, len(keys)), np.nan)
            have = [(j, column[k]) for j, k in enumerate(keys) if k in column]
            if have:
                target, source = (list(x) for x in zip(*have, strict=True))
                block[:, target] = _dense(adata.X[:, source])
            blocks.append(block)
        matrix = np.vstack(blocks)
        if np.isnan(matrix).any():
            matrix = np.where(np.isnan(matrix), np.nanmean(matrix, axis=0), matrix)
        n_comps = min(EXPRESSION_PCA_DIM, matrix.shape[0] - 1, matrix.shape[1])
        if n_comps < 1:
            raise ValueError("need at least 2 cells to fit the expression projector")
        pca = PCA(n_components=n_comps, random_state=0).fit(matrix)
        components = np.zeros((EXPRESSION_PCA_DIM, len(gene_names)))
        components[:n_comps] = pca.components_
        return cls(gene_names=gene_names, mean=pca.mean_, components=components)

    def gene_coverage(self, var_names) -> float:
        """Share of the projector's genes present in a sample (matched
        case-insensitively)."""
        present = {_gene_key(name) for name in var_names}
        return sum(_gene_key(g) in present for g in self.gene_names) / len(self.gene_names)

    def transform_matrix(self, matrix, var_names) -> np.ndarray:
        """`matrix`: (n, len(var_names)) log-normalized expression, dense or
        sparse -> (n, EXPRESSION_PCA_DIM). Genes match case-insensitively; a
        projector gene missing from `var_names` is imputed at its training
        mean, i.e. contributes nothing.
        """
        column = _columns(var_names)
        have = [(j, column[_gene_key(g)]) for j, g in enumerate(self.gene_names) if _gene_key(g) in column]
        aligned = np.tile(self.mean, (matrix.shape[0], 1))
        if have:
            target, source = (list(x) for x in zip(*have, strict=True))
            aligned[:, target] = _dense(matrix[:, source])
        return (aligned - self.mean) @ self.components.T

    def transform(self, adata: ad.AnnData) -> np.ndarray:
        return self.transform_matrix(adata.X, adata.var_names)


@dataclass(frozen=True)
class FusionBase:
    model: GraphFusionTransformer
    projector: ExpressionProjector
    base_id: str
    # The Vision encoder whose embeddings the base was trained on; None for
    # a base whose trainer didn't say. A base must only be fed that encoder.
    morphology_model_version: str | None = None


def _adjacency(adata: ad.AnnData) -> torch.Tensor:
    adjacency = torch.tensor(_dense(adata.obsp["spatial_connectivities"]) > 0)
    adjacency.fill_diagonal_(True)
    return adjacency


def _feature_scale(features: torch.Tensor) -> torch.Tensor:
    """Per-feature standard deviation, with constant features left unscaled
    (scale 1). Constant features are routine, not an edge case: VGG16's
    512-dim embedding is zero-padded to 1024, and a PCA fitted on fewer
    than 50 genes/cells is zero-padded too. Dividing their reconstruction
    error by a near-zero deviation would let features that carry no
    information dominate the loss by many orders of magnitude.
    """
    std = features.std(dim=0)
    return torch.where(std > 1e-6, std, torch.ones_like(std))


def _serialize(
    model: GraphFusionTransformer, projector: ExpressionProjector, morphology_model_version: str | None
) -> bytes:
    buffer = io.BytesIO()
    torch.save(
        {
            "morphology_model_version": morphology_model_version,
            "centre_per_section": bool(model.centre_per_section),
            "model_state": model.state_dict(),
            "morphology_dim": model.input_proj.in_features - EXPRESSION_PCA_DIM,
            "gene_names": list(projector.gene_names),
            "mean": torch.tensor(projector.mean),
            "components": torch.tensor(projector.components),
        },
        buffer,
    )
    return buffer.getvalue()


def save_fusion_base(base: FusionBase) -> bytes:
    return _serialize(base.model, base.projector, base.morphology_model_version)


def load_fusion_base(data: bytes) -> FusionBase:
    """Rebuild a `FusionBase` from `save_fusion_base` bytes. `base_id` is
    derived from the bytes themselves, so two different trainings can never
    share an id.
    """
    payload = torch.load(io.BytesIO(data), weights_only=True)
    model = GraphFusionTransformer(
        morphology_dim=payload["morphology_dim"], expression_pca_dim=EXPRESSION_PCA_DIM,
        centre_per_section=bool(payload.get("centre_per_section", False)),
    )
    # Bases saved before input scaling and the hidden markers existed lack
    # those entries; their defaults (identity scaling, unused markers)
    # reproduce how such a base was trained.
    missing, unexpected = model.load_state_dict(payload["model_state"], strict=False)
    optional = {"input_mean", "input_scale", "hidden_morphology", "hidden_expression"}
    if unexpected or set(missing) - optional:
        raise ValueError(f"fusion base state does not match the model: missing {missing}, unexpected {unexpected}")
    model.eval()
    projector = ExpressionProjector(
        gene_names=tuple(payload["gene_names"]),
        mean=payload["mean"].numpy(),
        components=payload["components"].numpy(),
    )
    return FusionBase(
        model=model,
        projector=projector,
        base_id="pretrained-" + hashlib.sha256(data).hexdigest()[:16],
        morphology_model_version=payload.get("morphology_model_version"),
    )


@dataclass(frozen=True)
class TrainingSample:
    """One section ready for `train_fusion`: one or more morphology views
    (e.g. the same spots embedded from full-resolution and from
    hires-scale patches), the projected expression, the spatial k-NN graph
    and the coordinates crops are cut from."""

    views: tuple[np.ndarray, ...]  # each (n, d <= morphology_dim)
    expression: np.ndarray  # (n, EXPRESSION_PCA_DIM), float32
    adjacency: sp.csr_matrix  # (n, n) bool, self-loops included
    coords: np.ndarray  # (n, 2)

    @property
    def n(self) -> int:
        return self.expression.shape[0]


def prepare_sample(morphology, adata: ad.AnnData, projector: ExpressionProjector) -> TrainingSample:
    """`morphology`: one (n, d) array or a sequence of them (views), each
    row-aligned with `adata`, which must already be normalized and carry its
    spatial k-NN graph (`analyst/ingestion.py`)."""
    views = (morphology,) if isinstance(morphology, np.ndarray) else tuple(morphology)
    for view in views:
        if len(view) != adata.n_obs:
            raise ValueError("morphology rows must be 1:1 aligned with adata.obs")
    adjacency = sp.csr_matrix(adata.obsp["spatial_connectivities"] > 0)
    adjacency = (adjacency + sp.identity(adata.n_obs, dtype=bool, format="csr")).astype(bool).tocsr()
    return TrainingSample(
        views=views,
        expression=projector.transform(adata).astype(np.float32),
        adjacency=adjacency,
        coords=np.asarray(adata.obsm["spatial"], dtype=float)[:, :2],
    )


def pretrain_fusion(
    samples: list[tuple[np.ndarray, ad.AnnData]],
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    mask_fraction: float = 0.3,
    seed: int = 0,
    morphology_model_version: str | None = None,
) -> tuple[FusionBase, list[float]]:
    """Train a fusion base on `samples`, each `(morphology, adata)`:
    `morphology` is (n_cells, morphology_dim), row-aligned with `adata`,
    which must already be normalized and carry its spatial k-NN graph
    (`analyst/ingestion.py`). Returns the base and the per-epoch
    reconstruction loss, measured on the hidden features only.

    `morphology_model_version` names the Vision encoder that produced the
    morphology features (e.g. `OmiclipEmbedder.model_version`). Give it:
    Analyst refuses to feed a base embeddings from any other encoder.

    Deterministic for a given `seed`. Full-batch per sample with dense
    (n_cells x n_cells) attention; for many or large samples, fit the
    projector, `prepare_sample` each and call `train_fusion` with
    `max_nodes` (scripts/pretrain_fusion.py --hest does).
    """
    if not samples:
        raise ValueError("need at least one sample to pretrain on")
    if not 0.0 < mask_fraction < 1.0:
        raise ValueError("mask_fraction must be in (0, 1)")
    for morphology, adata in samples:
        if len(morphology) != adata.n_obs:
            raise ValueError("morphology rows must be 1:1 aligned with adata.obs")
    projector = ExpressionProjector.fit([adata for _m, adata in samples])
    prepared = [prepare_sample(np.asarray(m), adata, projector) for m, adata in samples]
    return train_fusion(
        prepared, projector=projector, epochs=epochs, lr=lr, mask_fraction=mask_fraction, seed=seed,
        morphology_model_version=morphology_model_version,
    )


def _crop(sample: TrainingSample, max_nodes: int | None, generator: torch.Generator) -> np.ndarray | None:
    """Indices of a spatially contiguous crop of `max_nodes` spots (the
    nearest to a random centre), or None for the whole sample."""
    if max_nodes is None or sample.n <= max_nodes:
        return None
    centre = sample.coords[int(torch.randint(sample.n, (1,), generator=generator))]
    distance = ((sample.coords - centre) ** 2).sum(axis=1)
    return np.sort(np.argpartition(distance, max_nodes - 1)[:max_nodes])


def _pad(view: np.ndarray, width: int) -> np.ndarray:
    return view if view.shape[1] == width else np.pad(view, ((0, 0), (0, width - view.shape[1])))


def _section_means(samples: Sequence[TrainingSample], centre: bool) -> list[tuple[list[np.ndarray], np.ndarray]]:
    """Per sample: each view's mean and the expression mean (zeros when not
    centring). Whole-section means, not crop means, so training matches
    Analyst running on the whole section."""
    out = []
    for sample in samples:
        if centre:
            views = [np.asarray(v, dtype=np.float64).mean(axis=0).astype(np.float32) for v in sample.views]
            out.append((views, sample.expression.mean(axis=0)))
        else:
            out.append(([np.zeros(v.shape[1], np.float32) for v in sample.views], np.zeros(EXPRESSION_PCA_DIM, np.float32)))
    return out


def _moments(samples: Sequence[TrainingSample], means, width: int) -> tuple[torch.Tensor, ...]:
    """Per-feature mean and scale of morphology (over every view, padded to
    `width`) and of expression, after subtracting `means` (per section),
    accumulated sample by sample."""
    m_sum, m_sq, m_n = np.zeros(width), np.zeros(width), 0
    e_sum, e_sq, e_n = np.zeros(EXPRESSION_PCA_DIM), np.zeros(EXPRESSION_PCA_DIM), 0
    for sample, (view_means, e_mean) in zip(samples, means, strict=True):
        for view, mean in zip(sample.views, view_means, strict=True):
            v = view.astype(np.float64) - mean
            m_sum[: v.shape[1]] += v.sum(axis=0)
            m_sq[: v.shape[1]] += (v**2).sum(axis=0)
            m_n += len(v)
        e = sample.expression.astype(np.float64) - e_mean
        e_sum += e.sum(axis=0)
        e_sq += (e**2).sum(axis=0)
        e_n += len(e)

    def finish(total, squares, n):
        mean = total / n
        std = np.sqrt(np.maximum(squares / n - mean**2, 0.0) * n / max(n - 1, 1))
        std = torch.tensor(std, dtype=torch.float32)
        # As `_feature_scale`, from the deviations already computed here.
        return torch.tensor(mean, dtype=torch.float32), torch.where(std > 1e-6, std, torch.ones_like(std))

    return (*finish(m_sum, m_sq, m_n), *finish(e_sum, e_sq, e_n))


@dataclass(frozen=True)
class _Draw:
    """One training/validation example: the crop, the view and the masks."""

    m: torch.Tensor  # (n, width), section-centred when centring
    e: torch.Tensor  # (n, EXPRESSION_PCA_DIM)
    adjacency: torch.Tensor  # (n, n) bool
    hide_e: torch.Tensor
    hide_m: torch.Tensor


def _draw(sample, means, *, width, max_nodes, mask_fraction, generator, device) -> _Draw:
    idx = _crop(sample, max_nodes, generator)
    k = int(torch.randint(len(sample.views), (1,), generator=generator))
    rows = slice(None) if idx is None else idx
    view_means, e_mean = means
    m = _pad(np.asarray(sample.views[k][rows], dtype=np.float32) - view_means[k], width)
    e = sample.expression[rows] - e_mean
    adjacency = sample.adjacency if idx is None else sample.adjacency[idx][:, idx]
    n = m.shape[0]
    hide_e = torch.rand(n, generator=generator) < mask_fraction
    hide_m = (torch.rand(n, generator=generator) < mask_fraction) & ~hide_e
    if not (hide_e.any() or hide_m.any()):
        hide_e[torch.randint(n, (1,), generator=generator)] = True
    return _Draw(
        torch.tensor(m, device=device), torch.tensor(e, dtype=torch.float32, device=device),
        torch.tensor(adjacency.toarray(), device=device), hide_e.to(device), hide_m.to(device),
    )


def _masked_error(prediction, target, hidden) -> torch.Tensor:
    return ((prediction - target)[hidden] ** 2).mean() if hidden.any() else torch.zeros((), device=target.device)


def _neighbour_average(z: torch.Tensor, adjacency: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """Each spot's mean over its graph neighbours whose value is visible
    (zero, i.e. the mean, where none is)."""
    weights = adjacency.float()
    weights.fill_diagonal_(0)
    weights = weights * (~hidden).float()[None, :]
    total = weights.sum(dim=1, keepdim=True)
    return torch.where(total > 0, weights @ z / total.clamp(min=1), torch.zeros_like(z))


def train_fusion(
    samples: Sequence[TrainingSample],
    *,
    projector: ExpressionProjector,
    validation: Sequence[TrainingSample] = (),
    epochs: int = 200,
    lr: float = 1e-3,
    mask_fraction: float = 0.3,
    seed: int = 0,
    morphology_model_version: str | None = None,
    morphology_dim: int | None = None,
    max_nodes: int | None = None,
    device: str = "cpu",
    centre_per_section: bool = False,
    lr_schedule: str = "constant",
    weight_decay: float = 0.0,
    scale_inputs: bool = False,
    hidden_marker: bool = False,
    contrastive_weight: float = 0.0,
    contrastive_temperature: float = 0.1,
    contrastive_spots: int = 512,
    on_metrics: Callable[[int, dict], None] | None = None,
    on_epoch: Callable[[int, float, float | None, dict | None], None] | None = None,
) -> tuple[FusionBase, list[float]]:
    """Masked-reconstruction training (see the module docstring) over
    prepared samples, in shuffled order each epoch. Each step trains on one
    sample: one of its views at random, and with `max_nodes` a random
    spatial crop of at most that many spots, so attention memory is bounded
    by the crop rather than the section. Views narrower than
    `morphology_dim` (default: the widest view) are zero-padded, as Vision
    pads OmiCLIP's 768-dim latent to 1024.

    `centre_per_section` trains on each spot relative to its section's mean
    (inputs and targets) and records it in the base, so Analyst centres the
    same way (`GraphFusionTransformer.centre_per_section`). Without it the
    loss is dominated by differences between sections -- stain, species,
    batch -- which copying any neighbour already predicts.

    With `validation` samples the masked loss on them is measured after each
    epoch (fixed masks, crops and views), and the returned base holds the
    weights of the epoch where it was lowest. `on_epoch(epoch, train_loss,
    validation_loss, baselines)` gets, as the last argument, the validation
    loss of two predictors that learn nothing, on the same draws:
    `"neighbours"`, each hidden value as the mean of its visible graph
    neighbours, and `"mean"`, the training mean (with centring: the
    section's own mean). A network has to beat both to be using anything
    beyond them. `scale_inputs` stores the training features' per-feature
    mean and scale in the model (`GraphFusionTransformer.input_mean`/
    `input_scale`), so both modalities reach it at comparable size;
    `hidden_marker` feeds a hidden modality as the model's learned marker
    rather than as zeros.

    `contrastive_weight` > 0 adds a cross-modal alignment term (InfoNCE, as
    CLIP): each crop is also run once with every spot's expression hidden
    and once with every spot's morphology hidden, and up to
    `contrastive_spots` spots' two representations (through projection
    heads discarded afterwards) must pick each other out among the crop's
    other spots. It needs `hidden_marker`. The best epoch is then chosen on
    held-out reconstruction + weight x contrastive; `on_epoch` still gets
    the reconstruction part (comparable with the baselines), and
    `on_metrics(epoch, metrics)` gets the held-out contrastive loss and
    image -> expression retrieval accuracy beside its chance level.
    `lr_schedule`:
    "constant" or "cosine" (to zero over all steps). Returns the base and
    the per-epoch training loss. Deterministic for a given `seed` on CPU.
    """
    if not samples:
        raise ValueError("need at least one sample to pretrain on")
    if not 0.0 < mask_fraction < 1.0:
        raise ValueError("mask_fraction must be in (0, 1)")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    if contrastive_weight > 0 and not hidden_marker:
        raise ValueError("contrastive training hides a whole modality, so it needs hidden_marker=True")
    width = morphology_dim or max(view.shape[1] for s in samples for view in s.views)
    draw = dict(width=width, max_nodes=max_nodes, mask_fraction=mask_fraction, device=device)

    rng_state = torch.random.get_rng_state()
    n_threads = torch.get_num_threads()
    try:
        # Per-step tensors here are small; on a many-core host torch's
        # default thread pool spends far longer coordinating than computing.
        torch.set_num_threads(min(n_threads, MAX_PRETRAIN_THREADS))
        torch.manual_seed(seed)
        model = GraphFusionTransformer(
            morphology_dim=width, expression_pca_dim=EXPRESSION_PCA_DIM, centre_per_section=centre_per_section
        )
        # Decoders exist only to give the encoder a training signal; they are
        # discarded afterwards.
        decode_expression = nn.Linear(FUSED_DIM, EXPRESSION_PCA_DIM)
        decode_morphology = nn.Linear(FUSED_DIM, width)
        modules = (model, decode_expression, decode_morphology)
        if contrastive_weight > 0:
            # Created after the decoders, so a run without the contrastive
            # term initializes exactly as before.
            project_image = nn.Linear(FUSED_DIM, FUSED_DIM)
            project_expression = nn.Linear(FUSED_DIM, FUSED_DIM)
            modules = (*modules, project_image, project_expression)
        for module in modules:
            module.to(device)
        train_means = _section_means(samples, centre_per_section)
        val_means = _section_means(validation, centre_per_section)
        # Reconstruction targets are standardized per feature, so neither
        # modality's error dominates the loss merely because its features
        # are larger or sit far from zero.
        m_mean, m_scale, e_mean, e_scale = (t.to(device) for t in _moments(samples, train_means, width))
        if scale_inputs:
            with torch.no_grad():
                model.input_mean.copy_(torch.cat([m_mean, e_mean]))
                model.input_scale.copy_(torch.cat([m_scale, e_scale]))
        # Inputs arrive centred already; the model must not centre again.
        zero_offset = torch.zeros(width + EXPRESSION_PCA_DIM, device=device)

        parameters = [p for module in modules for p in module.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(samples)))
            if lr_schedule == "cosine"
            else None
        )
        generator = torch.Generator().manual_seed(seed)

        def loss_of(d: _Draw) -> torch.Tensor:
            offset = zero_offset if centre_per_section else None
            if hidden_marker:
                fused = model(torch.cat([d.m, d.e], dim=1), d.adjacency, offset, d.hide_m, d.hide_e)
            else:
                features = torch.cat([d.m.masked_fill(d.hide_m[:, None], 0.0), d.e.masked_fill(d.hide_e[:, None], 0.0)], dim=1)
                fused = model(features, d.adjacency, offset)
            return _masked_error(decode_expression(fused), (d.e - e_mean) / e_scale, d.hide_e) + _masked_error(
                decode_morphology(fused), (d.m - m_mean) / m_scale, d.hide_m
            )

        def contrastive(d: _Draw, gen: torch.Generator) -> tuple[torch.Tensor, float, int]:
            """InfoNCE between each spot's image-only and expression-only
            representation; returns (loss, top-1 retrieval, spots used)."""
            offset = zero_offset if centre_per_section else None
            n = d.m.shape[0]
            everyone = torch.ones(n, dtype=torch.bool, device=device)
            features = torch.cat([d.m, d.e], dim=1)
            from_image = model(features, d.adjacency, offset, None, everyone)
            from_expression = model(features, d.adjacency, offset, everyone, None)
            pick = torch.randperm(n, generator=gen)[:contrastive_spots].to(device)
            a = nn.functional.normalize(project_image(from_image[pick]), dim=1)
            b = nn.functional.normalize(project_expression(from_expression[pick]), dim=1)
            logits = a @ b.T / contrastive_temperature
            target = torch.arange(len(pick), device=device)
            loss = (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)) / 2
            return loss, float((logits.argmax(dim=1) == target).float().mean()), len(pick)

        def validation_draws():
            gen = torch.Generator().manual_seed(seed + 1)
            for sample, means in zip(validation, val_means, strict=True):
                yield _draw(sample, means, generator=gen, **draw)

        baseline = None
        if validation:
            values = {"neighbours": [], "mean": []}
            for d in validation_draws():
                ze, zm = (d.e - e_mean) / e_scale, (d.m - m_mean) / m_scale
                values["neighbours"].append(float(
                    _masked_error(_neighbour_average(ze, d.adjacency, d.hide_e), ze, d.hide_e)
                    + _masked_error(_neighbour_average(zm, d.adjacency, d.hide_m), zm, d.hide_m)
                ))
                values["mean"].append(float(
                    _masked_error(torch.zeros_like(ze), ze, d.hide_e) + _masked_error(torch.zeros_like(zm), zm, d.hide_m)
                ))
            baseline = {k: float(np.mean(v)) for k, v in values.items()}

        def validation_loss() -> tuple[float, float]:
            """(reconstruction, selection score): the score adds the
            weighted contrastive term when there is one."""
            for module in modules:
                module.eval()
            reconstruction, metrics = [], {"contrastive": [], "retrieval_top1": [], "chance": []}
            pick_generator = torch.Generator().manual_seed(seed + 2)  # leaves the draws as the baselines saw them
            with torch.no_grad():
                for d in validation_draws():
                    reconstruction.append(float(loss_of(d)))
                    if contrastive_weight > 0:
                        loss, top1, n = contrastive(d, pick_generator)
                        metrics["contrastive"].append(float(loss))
                        metrics["retrieval_top1"].append(top1)
                        metrics["chance"].append(1.0 / n)
            for module in modules:
                module.train()
            value = float(np.mean(reconstruction))
            if contrastive_weight <= 0:
                return value, value
            summary = {k: float(np.mean(v)) for k, v in metrics.items()}
            if on_metrics:
                on_metrics(epoch, summary)
            return value, value + contrastive_weight * summary["contrastive"]

        for module in modules:
            module.train()
        losses: list[float] = []
        best = (float("inf"), None)
        for epoch in range(epochs):
            epoch_loss = 0.0
            for i in torch.randperm(len(samples), generator=generator).tolist():
                d = _draw(samples[i], train_means[i], generator=generator, **draw)
                loss = loss_of(d)
                if contrastive_weight > 0:
                    loss = loss + contrastive_weight * contrastive(d, generator)[0]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                epoch_loss += float(loss.item())
            losses.append(epoch_loss / len(samples))
            held_out, score = validation_loss() if validation else (None, None)
            if score is not None and score < best[0]:
                best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if on_epoch:
                on_epoch(epoch, losses[-1], held_out, baseline)

        # Rebuilt from bytes so the returned base is exactly what a later
        # `load_fusion_base` yields (same id, eval mode, CPU). Inside the
        # guarded block: constructing the model draws from the global RNG.
        model = model.cpu()
        if best[1] is not None:
            model.load_state_dict(best[1])
        model.eval()
        base = load_fusion_base(_serialize(model, projector, morphology_model_version))
    finally:
        torch.random.set_rng_state(rng_state)
        torch.set_num_threads(n_threads)

    return base, losses
