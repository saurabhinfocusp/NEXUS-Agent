"""Visual attribution maps (Constitution Art. VI §1(1), Art. XII §5).

"Grad-CAM++ is hooked at the final convolutional block of the vision
backbone (or computed via attention rollout for a ViT backbone), with the
resulting heatmap upsampled to source-tile resolution by bilinear
interpolation."

`grad_cam_plusplus` targets `Vgg16Embedder` (`vision/embedding.py`)'s final
conv layer (conv5_3). `grad_cam_plusplus_vit` targets OmiCLIP's
(`vision/omiclip.py`) final transformer block, treating its patch tokens as
the feature map (Art. XII §5 as amended in v1.3 -- see that function).
`attention_rollout` targets `Dinov2Embedder`'s transformer blocks. All
return an (H, W) float32 heatmap normalized to [0, 1] at the input patch's
own resolution.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from nexus_agent.vision.embedding import Dinov2Embedder, Vgg16Embedder


def _last_conv2d(module: torch.nn.Module) -> torch.nn.Conv2d:
    convs = [m for m in module.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convs:
        raise RuntimeError(
            "no nn.Conv2d found inside the embedder's backbone -- Grad-CAM++ "
            "needs a convolutional target layer to hook."
        )
    return convs[-1]


def grad_cam_plusplus(
    embedder: "Vgg16Embedder",
    patch: np.ndarray,
    target_scalar_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> np.ndarray:
    """Grad-CAM++ (Chattopadhay et al. 2018) over the last `nn.Conv2d` inside
    `embedder._backbone` -- conv5_3 for `Vgg16Embedder`, matching Art. XII
    §5's "final convolutional block."

    `patch`: (H, W, 3) uint8 RGB, the same shape `crop_patch()` produces.
    `target_scalar_fn(pooled_features) -> scalar` picks what to explain;
    it defaults to `.sum()` of the global-average-pooled conv output --
    the exact scalar reduction `Vgg16Embedder.embed_patch` itself performs
    (before zero-padding to 1024-dim) -- so the default heatmap explains
    "what drove this cell's own embedding," not an arbitrary auxiliary head.

    Returns an (H, W) float32 array normalized to [0, 1]. Runs a real
    forward+backward pass (not `torch.inference_mode()`, unlike
    `embed_patch` -- Grad-CAM++ needs gradients). For many cells use
    `grad_cam_plusplus_batch`, which gives the same maps in far fewer passes.
    """
    return grad_cam_plusplus_batch(embedder, [patch], target_scalar_fn)[0]


def grad_cam_plusplus_batch(
    embedder: "Vgg16Embedder",
    patches: list[np.ndarray],
    target_scalar_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    *,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """`grad_cam_plusplus` for many patches, `batch_size` per forward and
    backward pass. Exact, not an approximation: VGG16 has no batch
    normalization, so no sample's output depends on another's, and the
    gradient of the summed per-sample targets with respect to sample i's
    activations is sample i's own gradient. `target_scalar_fn` is applied
    to each sample's (1, C) pooled features separately.
    """
    target_layer = _last_conv2d(embedder._backbone)
    try:
        device = next(embedder._backbone.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    heatmaps: list[np.ndarray] = []

    for start in range(0, len(patches), max(1, batch_size)):
        chunk = patches[start : start + batch_size]
        activations: dict[str, torch.Tensor] = {}

        def _forward_hook(_module: torch.nn.Module, _input: tuple, output: torch.Tensor) -> torch.Tensor:
            # `retain_grad()` on the conv output itself (a non-leaf tensor), plus
            # handing the *next* layer -- VGG's `nn.ReLU(inplace=True)` -- a clone
            # to mutate instead of this tensor, rather than `register_full_backward_hook`:
            # a full-backward-hook wraps the module's output in an autograd
            # `BackwardHookFunction`, and the very next in-place ReLU mutating that
            # wrapped view raises "view ... modified inplace" -- a known PyTorch
            # gotcha for Grad-CAM on VGG-style backbones with in-place ReLU.
            output.retain_grad()
            activations["value"] = output
            return output.clone()

        handle_fwd = target_layer.register_forward_hook(_forward_hook)
        try:
            tensor = torch.stack(
                [embedder._preprocess(torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1)) for p in chunk]
            ).to(device)
            features = embedder._backbone(tensor)  # (B, C, H', W')
            pooled = features.mean(dim=[2, 3])  # (B, C) -- same reduction embed_patch performs
            if target_scalar_fn is None:
                target = pooled.sum()
            else:
                target = torch.stack([target_scalar_fn(pooled[i : i + 1]) for i in range(len(chunk))]).sum()
            embedder._backbone.zero_grad(set_to_none=True)
            target.backward()
        finally:
            handle_fwd.remove()
            embedder._backbone.zero_grad(set_to_none=True)

        activation = activations["value"].detach().cpu()  # (B, C, H', W')
        grad = activations["value"].grad.detach().cpu()
        heatmaps.extend(
            _gradcam_pp_map(activation[i : i + 1], grad[i : i + 1], p.shape[:2]) for i, p in enumerate(chunk)
        )
    return heatmaps


def _gradcam_pp_map(activation: torch.Tensor, grad: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Grad-CAM++ weighting of a (1, C, H', W') activation map by its
    gradient, ReLU'd, min-max normalized and bilinearly upsampled to `size`.
    """
    grad_sq = grad**2
    grad_cube = grad**3
    alpha_denom = 2 * grad_sq + (activation * grad_cube).sum(dim=(2, 3), keepdim=True)
    alpha = grad_sq / (alpha_denom + 1e-8)
    weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))  # (1, 1, H', W')

    cam_min = cam.amin(dim=(2, 3), keepdim=True)
    cam_max = cam.amax(dim=(2, 3), keepdim=True)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
    return cam.squeeze(0).squeeze(0).detach().numpy().astype(np.float32)


def grad_cam_plusplus_vit(embedder, patch: np.ndarray, target_latent: np.ndarray | None = None) -> np.ndarray:
    """Grad-CAM++ for OmiCLIP's ViT image encoder: the final transformer
    block's patch tokens, reshaped to their 16x16 grid, play the role of a
    conv layer's feature map.

    Why not attention rollout, Art. XII §5's original choice for a ViT:
    OmiCLIP's CoCa encoder pools its tokens with an attentional pooler, not
    through the class token, so the class token's attention -- what rollout
    traces -- is not what produces the embedding. Gradients of the actual
    pooled output are.

    `target_latent` (768-dim, normalized) is what the heatmap explains: the
    cosine similarity between the patch's image latent and it. Pass the
    cell's own gene-sentence latent and the map shows which image regions
    support the match to the cell's expression profile -- the cross-modal
    evidence itself. Without it, the map explains the latent's norm along
    its own direction, i.e. what drove the embedding.

    `patch`: (H, W, 3) uint8 RGB. Returns (H, W) float32 in [0, 1].
    """
    return grad_cam_plusplus_vit_batch(embedder, [patch], [target_latent])[0]


def grad_cam_plusplus_vit_batch(
    embedder,
    patches: list[np.ndarray],
    target_latents: list[np.ndarray | None] | None = None,
    *,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """`grad_cam_plusplus_vit` for many patches, `batch_size` per pass.
    Exact for the same reason as `grad_cam_plusplus_batch`: a ViT's layer
    norms and attention act within one image, so samples don't interact.
    `target_latents[i]` (or None) is patch i's target."""
    model = embedder._model
    target_block = model.visual.transformer.resblocks[-1]
    targets = list(target_latents) if target_latents is not None else [None] * len(patches)
    if len(targets) != len(patches):
        raise ValueError("target_latents must align with patches")
    heatmaps: list[np.ndarray] = []

    for start in range(0, len(patches), max(1, batch_size)):
        chunk = patches[start : start + batch_size]
        chunk_targets = targets[start : start + batch_size]
        n = len(chunk)
        activations: dict[str, torch.Tensor] = {}

        def _forward_hook(_module, _input, output):
            output.retain_grad()
            activations["value"] = output

        handle = target_block.register_forward_hook(_forward_hook)
        try:
            with torch.enable_grad():
                latent = model.encode_image(embedder.image_tensor(chunk))  # (B, 768)
                per_sample = []
                for i, target_latent in enumerate(chunk_targets):
                    row = latent[i : i + 1]
                    if target_latent is not None:
                        target_vec = torch.as_tensor(np.asarray(target_latent), dtype=latent.dtype, device=latent.device)
                        per_sample.append(F.cosine_similarity(row, target_vec.unsqueeze(0)).sum())
                    else:
                        per_sample.append((row * F.normalize(row, dim=-1).detach()).sum())
                model.zero_grad(set_to_none=True)
                torch.stack(per_sample).sum().backward()
        finally:
            handle.remove()
            # The model is a shared, cached inference instance: don't leave
            # parameter gradients (~2.5 GB for OmiCLIP) attached to it.
            model.zero_grad(set_to_none=True)

        tokens = activations["value"]
        grad = tokens.grad
        # open_clip >= 2.x runs its blocks batch-first (B, L, D); older
        # releases were sequence-first (L, B, D).
        if tokens.shape[0] != n and tokens.shape[1] == n:
            tokens, grad = tokens.transpose(0, 1), grad.transpose(0, 1)
        tokens, grad = tokens.detach().cpu(), grad.detach().cpu()
        n_tokens = tokens.shape[1]
        grid = int(math.isqrt(n_tokens))
        if grid * grid != n_tokens:  # a leading class token
            tokens, grad = tokens[:, 1:], grad[:, 1:]
            grid = int(math.isqrt(n_tokens - 1))
            if grid * grid != n_tokens - 1:
                raise RuntimeError(f"cannot arrange {n_tokens} ViT tokens into a square patch grid")

        def _as_map(x: torch.Tensor) -> torch.Tensor:  # (1, grid*grid, D) -> (1, D, grid, grid)
            return x.transpose(1, 2).reshape(1, x.shape[2], grid, grid)

        heatmaps.extend(
            _gradcam_pp_map(_as_map(tokens[i : i + 1]), _as_map(grad[i : i + 1]), p.shape[:2])
            for i, p in enumerate(chunk)
        )
    return heatmaps


def attention_rollout(embedder: "Dinov2Embedder", patch: np.ndarray) -> np.ndarray:
    """Attention rollout (Abnar & Zuidema 2020) over `Dinov2Embedder`'s
    `torch.hub` ViT-L/14 blocks, Art. XII §5's named alternative to
    Grad-CAM++ for a ViT backbone.

    Registers a forward hook on each block's `attn.attn_drop`, assuming it's
    an `nn.Dropout` submodule that receives the post-softmax attention-
    probability tensor as its *input*, immediately after the softmax and
    before any further projection -- true of many eager-mode ViT/timm
    implementations. If a given checkpoint's implementation doesn't expose
    that as a hookable `nn.Module`, this raises `RuntimeError` naming the
    assumption rather than silently rolling out a tensor that isn't actually
    an attention map.

    DISCLOSURE: the real `facebookresearch/dinov2` `torch.hub` checkpoint
    this repo actually loads (`Dinov2Embedder`) does NOT satisfy this
    assumption. Its `Attention.forward` (see the hub-cached
    `dinov2/layers/attention.py`) calls the fused
    `torch.nn.functional.scaled_dot_product_attention` kernel directly and
    never materializes a separate post-softmax attention-probability tensor;
    `attn_drop` there is a plain `float` dropout-rate attribute, not an
    `nn.Dropout` module, so there is nothing to hook. Calling this function
    against a real `Dinov2Embedder` therefore always raises `RuntimeError`
    below, as designed -- this is disclosed rather than silently rolling out
    nonsense. Making rollout actually work against that checkpoint would
    require monkey-patching its attention forward pass to compute
    `softmax(q @ k^T)` eagerly instead of via the fused kernel, which is out
    of scope here.

    For each layer: average the captured (1, num_heads, N, N) tensor over
    heads, mix in the identity (`0.5*A + 0.5*I`) to account for the residual
    connection, row-normalize, then chain-multiply across layers in order
    (`A_hat_1 @ A_hat_2 @ ... @ A_hat_L`). The CLS row over patch tokens
    (`rollout[0, 1:]`) is reshaped to the square patch grid, upsampled by
    bilinear interpolation to `patch.shape[:2]`, and min-max normalized to
    [0, 1].
    """
    captured: list[torch.Tensor] = []

    def _hook(_module: torch.nn.Module, hook_input: tuple, _output: torch.Tensor) -> None:
        captured.append(hook_input[0].detach())

    blocks = embedder._model.blocks
    handles = []
    for block in blocks:
        attn_drop = getattr(getattr(block, "attn", None), "attn_drop", None)
        if not isinstance(attn_drop, torch.nn.Module):
            for h in handles:
                h.remove()
            raise RuntimeError(
                "attention_rollout assumes every DINOv2 transformer block exposes "
                "`.attn.attn_drop` as a hookable `nn.Module` (the post-softmax "
                "attention-probability dropout) -- this checkpoint's implementation "
                f"has `attn_drop = {attn_drop!r}` instead (likely a fused "
                "scaled_dot_product_attention implementation that never materializes "
                "post-softmax attention weights), so rollout can't be computed without "
                "risking a silently-wrong heatmap."
            )
        handles.append(attn_drop.register_forward_hook(_hook))

    try:
        tensor = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float() / 255.0
        tensor = F.interpolate(tensor.unsqueeze(0), size=(224, 224), mode="bilinear")
        mean = torch.tensor(embedder._MEAN).view(1, 3, 1, 1)
        std = torch.tensor(embedder._STD).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            embedder._model(tensor)
    finally:
        for h in handles:
            h.remove()

    num_tokens = captured[0].shape[-1]
    identity = torch.eye(num_tokens)
    attn_hats = []
    for attn in captured:
        attn_avg = attn.mean(dim=1).squeeze(0)  # (num_heads, N, N) -> (N, N)
        attn_hat = 0.5 * attn_avg + 0.5 * identity
        attn_hat = attn_hat / attn_hat.sum(dim=-1, keepdim=True)
        attn_hats.append(attn_hat)

    rollout = attn_hats[0]
    for attn_hat in attn_hats[1:]:
        rollout = rollout @ attn_hat

    cls_row = rollout[0, 1:]  # CLS attention over patch tokens
    num_patch_tokens = cls_row.shape[0]
    grid_size = int(math.sqrt(num_patch_tokens))
    grid = cls_row.reshape(1, 1, grid_size, grid_size)
    upsampled = F.interpolate(grid, size=patch.shape[:2], mode="bilinear", align_corners=False)
    upsampled = upsampled.squeeze(0).squeeze(0)

    cam_min = upsampled.min()
    cam_max = upsampled.max()
    normalized = (upsampled - cam_min) / (cam_max - cam_min + 1e-8)
    return normalized.detach().numpy().astype(np.float32)
