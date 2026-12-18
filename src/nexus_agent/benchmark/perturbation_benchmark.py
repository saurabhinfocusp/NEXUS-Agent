"""Does CellGemma predict perturbation responses from a spatial gene panel?

Benchmark-only (no agent calls this); needs a GPU and the
`google/cellgemma-e4b` weights (~15.5 GB). CellGemma reads a baseline's
top 1,000 expressed genes, a dataset-wide mean-shift prediction and a
perturbation, and writes the residual differentially expressed genes as a
ranked `+GENE`/`-GENE` list, which an ExpressionDecoder turns into
expression. Prompt, sampling and decoder follow the model card
(https://huggingface.co/google/cellgemma-e4b, Apache 2.0); the decoder
class below is copied from it.

Held-out data: Papalexi et al. 2021 (ECCITE-seq; THP-1 monocytic cells
stimulated with IFN-gamma; CRISPR knockouts of 25 genes in the PD-L1
pathway), which is not among CellGemma's listed training sets. Truth for a
target is its cells' pseudobulk minus the non-targeting controls'; its
differentially expressed genes are a Wilcoxon test against the controls.

The question for a spatial sample is what CellGemma can do when it sees
only a panel: the baseline's genes are restricted to a real panel (Xenium
lymph node, Xenium Prime 5K, CosMx 6K) or left whole. Baselines:
- `mean_shift_k562`: the decoder's dataset-wide mean shift alone, the
  model card's "Mean Shift Baseline" (CellGemma's prompt also contains it).
- `mean_shift_loo`: the mean response of the other 24 targets in this
  screen. CellGemma never sees those; this baseline uses in-dataset
  information and is the usual hard-to-beat one.

Caveats: knockouts in this screen are leaky (Papalexi report many escaping
cells), so most targets have few differentially expressed genes; the
decoder was trained on K562 CRISPRi, not THP-1 CRISPR knockout; scores
are reported separately for targets with a clear response.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp

MODEL_ID = "google/cellgemma-e4b"
DECODER = "k562"
TARGET_SUM = 1e4
N_TOP = 1000
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
# Renamed since the screen was published (HGNC).
ALIASES = {"MARCH8": "MARCHF8"}
CLEAR_RESPONSE_DEGS = 20
TOP_K = (20, 50)


@lru_cache(maxsize=1)
def snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID))


def _json(name: str):
    return json.loads((snapshot() / name).read_text())


# --- ExpressionDecoder, from the model card ---------------------------------


def _decoder_class():
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ExpressionDecoder


@lru_cache(maxsize=2)
def load_decoder(name: str = DECODER):
    import safetensors.torch

    cfg = _json(f"decoders/{name}/config.json")
    decoder = _decoder_class()(cfg["input_dim"], cfg["hidden_dims"])
    decoder.load_state_dict(safetensors.torch.load_file(snapshot() / f"decoders/{name}/model.safetensors"))
    mean_deltas = {k.upper(): float(v) for k, v in _json(f"decoders/{name}/mean_delta_global.json").items()}
    return decoder.eval(), mean_deltas


# --- prompt and output ------------------------------------------------------


def top_genes(v: np.ndarray, genes: list[str], k: int = N_TOP) -> str:
    ranked = [genes[i] for i in np.argsort(v, kind="stable")[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], control: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(control, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def knockdown_text(gene: str, kg: dict) -> str:
    return f"Gene knockdown: {kg[ALIASES.get(gene, gene)].strip()}"


def parse_genes(text: str, gene_index: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return [g for g in up if g in gene_index], [g for g in down if g in gene_index]


def reconstruct(text: str, genes: list[str], baseline: np.ndarray, decoder) -> np.ndarray:
    """Predicted expression: the mean-shift baseline plus the decoded
    residuals of the genes CellGemma named."""
    import torch

    index = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, index)
    residual = np.zeros_like(baseline)
    if up or down:
        task = [0.0] * 7 + [1.0]  # the "mean_global residual" task
        feats, ctrl, idx = [], [], []
        for is_up, names in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(names):
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task)
                ctrl.append(baseline[index[g]])
                idx.append(index[g])
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl, dtype=torch.float32))
        residual[idx] = deltas.cpu().numpy().ravel()
    return baseline + residual


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="cuda", dtype=torch.bfloat16).eval()
    return tokenizer, model


def generate(prompts: list[str], *, seed: int, max_new_tokens: int = 8192, temperature: float = 0.7) -> list[str]:
    """One sampled answer per prompt, batched; settings from the model card."""
    import torch

    tokenizer, model = _model()
    torch.manual_seed(seed)
    wrapped = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
    batch = tokenizer(wrapped, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    eot = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        out = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot],
        )
    return [t.strip() for t in tokenizer.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)]


# --- data and truth ---------------------------------------------------------


@dataclass
class Screen:
    genes: list[str]  # upper-case symbols, in the decoder's vocabulary
    control: np.ndarray  # log1p pseudobulk of non-targeting cells
    truth_delta: dict[str, np.ndarray]  # target -> pseudobulk delta
    degs: dict[str, dict[str, int]]  # target -> {gene: +1/-1}, FDR < 0.05
    n_cells: dict[str, int]


def _pseudobulk(counts) -> np.ndarray:
    total = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
    return np.log1p(total / max(total.sum(), 1.0) * TARGET_SUM).astype(np.float32)


def load_screen(path: Path, vocabulary: set[str]) -> Screen:
    import anndata as ad
    import scanpy as sc

    adata = ad.read_h5ad(path)
    adata.X = sp.csr_matrix(adata.X)
    adata.var_names = [g.upper() for g in adata.var_names]
    adata.var_names_make_unique()
    adata = adata[:, [g for g in adata.var_names if g in vocabulary]].copy()
    target = adata.obs["perturbation"].astype(str).map(lambda p: "control" if p == "control" else re.sub(r"g\d+$", "", p))
    adata.obs["target"] = target.astype("category")
    control_cells = (adata.obs["target"] == "control").to_numpy()
    control = _pseudobulk(adata.X[control_cells])
    truth, n_cells = {}, {}
    for t in sorted(set(target) - {"control"}):
        cells = (adata.obs["target"] == t).to_numpy()
        truth[t] = _pseudobulk(adata.X[cells]) - control
        n_cells[t] = int(cells.sum())

    work = adata.copy()
    sc.pp.normalize_total(work, target_sum=TARGET_SUM)
    sc.pp.log1p(work)
    sc.tl.rank_genes_groups(work, "target", reference="control", method="wilcoxon")
    result = work.uns["rank_genes_groups"]
    degs = {}
    for t in truth:
        names = np.asarray(result["names"][t])
        fdr = np.asarray(result["pvals_adj"][t])
        lfc = np.asarray(result["logfoldchanges"][t])
        keep = (fdr < 0.05) & (np.abs(lfc) > 0.25)
        degs[t] = {g: int(np.sign(l)) for g, l in zip(names[keep], lfc[keep])}
    return Screen(list(adata.var_names), control, truth, degs, n_cells)


# --- scoring ----------------------------------------------------------------


def score(pred_delta: np.ndarray, truth: np.ndarray, degs: dict[str, int], genes: list[str], mask: np.ndarray) -> dict:
    """Pearson of predicted vs measured change over `mask`'s genes, on all
    of them and on the measured DEGs; signed precision of the k genes with
    the largest predicted change."""
    index = {g: i for i, g in enumerate(genes)}
    deg_idx = np.array([index[g] for g in degs if mask[index[g]]], dtype=int)

    def pearson(idx):
        if idx.size < 3 or np.std(pred_delta[idx]) == 0 or np.std(truth[idx]) == 0:
            return None
        return float(np.corrcoef(pred_delta[idx], truth[idx])[0, 1])

    out = {"pearson_delta": pearson(np.flatnonzero(mask)), "pearson_delta_degs": pearson(deg_idx), "n_degs": int(deg_idx.size)}
    candidates = np.flatnonzero(mask)
    order = candidates[np.argsort(-np.abs(pred_delta[candidates]), kind="stable")]
    for k in TOP_K:
        top = order[:k]
        hits = sum(1 for i in top if degs.get(genes[i]) == int(np.sign(pred_delta[i])))
        out[f"precision_at_{k}"] = hits / k
    return out


def panel_mask(genes: list[str], panel: set[str] | None) -> np.ndarray:
    return np.ones(len(genes), bool) if panel is None else np.array([g in panel for g in genes])


def run(
    screen_path: Path,
    panels: dict[str, set[str] | None],
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    targets: list[str] | None = None,
    max_new_tokens: int = 8192,
    batch_size: int = 25,
    log=print,
) -> dict:
    decoder, mean_deltas = load_decoder()
    screen = load_screen(screen_path, set(mean_deltas))
    kg = _json("kg_sentences.json")
    genes = screen.genes
    targets = [t for t in (targets or sorted(screen.truth_delta)) if ALIASES.get(t, t) in kg]
    md = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    expressed = screen.control > 0
    rows: list[dict] = []
    outputs: list[dict] = []

    for panel_name, panel in panels.items():
        mask = panel_mask(genes, panel)
        # What CellGemma is shown: only the panel's genes.
        control = np.where(mask, screen.control, 0.0).astype(np.float32)
        baseline = np.maximum(0.0, control + np.where(mask, md, 0.0)).astype(np.float32)
        full_baseline = np.maximum(0.0, screen.control + md)
        shown = int((control > 0).sum())
        for t in targets:
            truth, degs = screen.truth_delta[t], screen.degs[t]
            others = [screen.truth_delta[o] for o in screen.truth_delta if o != t]
            for scope, scope_mask in (("all_genes", expressed), ("panel_genes", expressed & mask)):
                common = {"panel": panel_name, "target": t, "scope": scope, "n_cells": screen.n_cells[t],
                          "n_degs_total": len(degs), "genes_shown": shown}
                rows.append({**common, "method": "mean_shift_k562",
                             **score(full_baseline - screen.control, truth, degs, genes, scope_mask)})
                rows.append({**common, "method": "mean_shift_loo",
                             **score(np.mean(others, axis=0), truth, degs, genes, scope_mask)})
        for seed in seeds:
            for start in range(0, len(targets), batch_size):
                chunk = targets[start : start + batch_size]
                prompts = [build_prompt(knockdown_text(t, kg), genes, control, baseline) for t in chunk]
                began = time.perf_counter()
                texts = generate(prompts, seed=seed, max_new_tokens=max_new_tokens)
                seconds = time.perf_counter() - began
                log(f"  {panel_name} seed={seed} targets {start}-{start + len(chunk)}: {seconds:.0f} s")
                for t, text in zip(chunk, texts):
                    up, down = parse_genes(text, {g: i for i, g in enumerate(genes)})
                    # Unnamed genes keep the full-transcriptome mean shift, as
                    # in the card's reconstruction; named ones get decoded.
                    predicted = reconstruct(text, genes, np.where(mask, baseline, full_baseline), decoder)
                    outputs.append({"panel": panel_name, "target": t, "seed": seed, "n_up": len(up),
                                    "n_down": len(down), "named_on_panel": sum(g in (panel or set(genes)) for g in up + down),
                                    "seconds_batch": seconds, "text": text[:4000]})
                    for scope, scope_mask in (("all_genes", expressed), ("panel_genes", expressed & mask)):
                        rows.append({"panel": panel_name, "target": t, "scope": scope, "method": "cellgemma",
                                     "seed": seed, "n_cells": screen.n_cells[t], "n_degs_total": len(screen.degs[t]),
                                     "genes_shown": shown,
                                     **score(predicted - screen.control, screen.truth_delta[t], screen.degs[t], genes, scope_mask)})
    return {"rows": rows, "outputs": outputs, "targets": targets,
            "degs_per_target": {t: len(screen.degs[t]) for t in targets},
            "clear_response_targets": [t for t in targets if len(screen.degs[t]) >= CLEAR_RESPONSE_DEGS]}


def summarize(result: dict) -> list[dict]:
    """Mean per (panel, scope, method) over targets (and seeds), for all
    targets and for those with a clear response."""
    import pandas as pd

    frame = pd.DataFrame(result["rows"])
    clear = set(result["clear_response_targets"])
    summary = []
    for subset, data in (("all targets", frame), ("clear-response targets", frame[frame["target"].isin(clear)])):
        per_target = data.groupby(["panel", "scope", "method", "target"]).mean(numeric_only=True).reset_index()
        agg = per_target.groupby(["panel", "scope", "method"]).mean(numeric_only=True).reset_index()
        for record in agg.to_dict("records"):
            summary.append({"targets": subset, "n_targets": int(per_target["target"].nunique()), **record})
    return summary
