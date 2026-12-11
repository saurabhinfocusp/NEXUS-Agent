"""C2S-Scale (Cell2Sentence, Gemma-2 2B) as a zero-shot cell-typing
baseline for experiment B (`comparison.py::compare_cell_typing`).

Benchmark-only: no agent calls this, and it needs a GPU-backed torch and
the `vandijklab/C2S-Scale-Gemma-2-2B` weights (~6 GB, downloaded on first
use). C2S-Scale reads a "cell sentence" -- the cell's genes ordered by
descending expression -- and answers with a free-text cell type, which is
mapped onto the marker database's classes by keyword (`map_label`) so it
is scored exactly like the other methods. An answer naming no class this
benchmark scores (e.g. "neuron", "erythrocyte") counts as unnamed.

Prompt and generation follow the model card
(https://huggingface.co/vandijklab/C2S-Scale-Gemma-2-2B): greedy, 20 new
tokens, up to 1,000 genes. Gene names are upper-cased for every species:
on a 300-cell pilot (Moffitt MERFISH, seed 0) mouse symbols in their own
case ("Gad1") made it call 75% of brain cells "thymocyte" (0.12 correct),
upper-cased 0.50. That choice was made on benchmark data.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

MODEL_ID = "vandijklab/C2S-Scale-Gemma-2-2B"
N_GENES = 1000
ORGANISMS = {"human": "Homo sapiens", "mouse": "Mus musculus"}
PROMPT = (
    "The following is a list of {num_genes} gene names ordered by descending expression level in a {organism} cell. "
    "Your task is to give the cell type which this cell belongs to based on its gene expression.\n"
    "Cell sentence: {cell_sentence}.\n"
    "The cell type corresponding to these genes is:"
)
ANSWER_MARKER = "The cell type corresponding to these genes is:"

# Most specific first: "oligodendrocyte precursor" before "oligodendrocyte",
# "plasma cell" before "b cell", "natural killer t" is a T cell.
_RULES: tuple[tuple[str, str], ...] = (
    (r"oligodendrocyte precursor|\bopcs?\b|polydendrocyte", "Oligodendrocyte precursor"),
    (r"oligodendrocyte", "Oligodendrocyte"),
    (r"astrocyte|bergmann", "Astrocyte"),
    (r"microglia", "Microglia"),
    (r"macrophage|monocyte|kupffer", "Macrophage/monocyte"),
    (r"ependymal|tanycyte", "Ependymal"),
    (r"choroid plexus", "Choroid plexus"),
    (r"pericyte", "Pericyte"),
    (r"smooth muscle", "Smooth muscle"),
    (r"endothelial", "Endothelial"),
    (r"fibroblast", "Fibroblast"),
    (r"purkinje|inhibitory|gaba|interneuron|medium spiny", "Inhibitory neuron"),
    (r"excitatory|glutamatergic|pyramidal|granule cell|cerebellar granule", "Excitatory neuron"),
    (r"plasma ?cell|plasmablast", "Plasma cell"),
    (r"natural killer t|\bnkt\b", "T cell"),
    (r"natural killer|\bnk cell", "NK cell"),
    (r"\bb cell|b-cell|b lymphocyte|germinal center b", "B cell"),
    (r"\bt cell|t-cell|t lymphocyte|thymocyte|\bt helper|regulatory t", "T cell"),
    (r"dendritic", "Dendritic cell"),
    (r"mast cell", "Mast cell"),
    (r"neutrophil", "Neutrophil"),
    (r"adipocyte", "Adipocyte"),
)
_COMPILED = tuple((re.compile(pattern), label) for pattern, label in _RULES)


def map_label(text: str | None) -> str | None:
    """Free-text answer -> marker class, or None if it names none."""
    if not text:
        return None
    lowered = text.lower()
    for pattern, label in _COMPILED:
        if pattern.search(lowered):
            return label
    return None


def cell_sentences(adata, n_genes: int = N_GENES) -> list[str]:
    """Each cell's expressed genes (> 0), highest first, at most `n_genes`,
    upper-cased. Ties keep the dataset's gene order."""
    matrix = sp.csr_matrix(adata.X)
    names = np.asarray([g.upper() for g in adata.var_names])
    out = []
    for i in range(matrix.shape[0]):
        start, end = matrix.indptr[i], matrix.indptr[i + 1]
        cols, values = matrix.indices[start:end], matrix.data[start:end]
        keep = values > 0
        cols, values = cols[keep], values[keep]
        order = np.lexsort((cols, -values))[:n_genes]
        out.append(" ".join(names[cols[order]]))
    return out


def build_prompt(sentence: str, organism: str) -> str:
    return PROMPT.format(num_genes=len(sentence.split()), organism=organism, cell_sentence=sentence)


def clean_answer(text: str) -> str:
    """"astrocyte.<ctrl100>" -> "astrocyte": the first line, up to the
    first special token, without the trailing full stop."""
    text = text.split(ANSWER_MARKER, 1)[-1].strip().split("\n")[0]
    return re.split(r"<[^>]*>", text, maxsplit=1)[0].strip().rstrip(".").strip()


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    return tokenizer, model


def predict(prompts: list[str], *, max_batch_tokens: int = 65_536, max_batch: int = 256) -> list[str]:
    """Raw free-text answers, greedy, 20 new tokens. Prompts are batched by
    length, so a batch holds at most `max_batch_tokens` prompt tokens: a
    whole-transcriptome cell's 1,000-gene sentence is ~20x a 50-gene one."""
    import torch

    tokenizer, model = _model()
    lengths = [len(ids) for ids in tokenizer(prompts)["input_ids"]]
    order = np.argsort(lengths, kind="stable")
    answers: list[str | None] = [None] * len(prompts)
    start = 0
    while start < len(order):
        size = max(1, min(max_batch, max_batch_tokens // max(lengths[order[start]], 1)))
        # Longest prompt in the batch sets the padding; shrink until it fits.
        while size > 1 and size * lengths[order[min(start + size, len(order)) - 1]] > max_batch_tokens:
            size //= 2
        idx = order[start : start + size]
        batch = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            answers[i] = clean_answer(text)
        start += size
    return answers


def c2s_cell_types(adata, species: str) -> tuple[list[str | None], list[str]]:
    """`(marker class per cell or None, raw answer per cell)`."""
    organism = ORGANISMS.get(species, ORGANISMS["human"])
    answers = predict([build_prompt(s, organism) for s in cell_sentences(adata)])
    return [map_label(a) for a in answers], answers
