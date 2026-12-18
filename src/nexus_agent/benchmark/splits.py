"""A fixed development / held-out split of the labelled benchmark datasets.

Anything tuned against published labels (niche settings, annotation
thresholds) is chosen on `DEV` only and reported on `HELDOUT`, so the
benchmark keeps measuring what the method does on data it was not tuned
on. The split is made per cohort -- datasets that share a platform and a
source -- by sorting the cohort's names on their SHA-256 and alternating,
so it depends on nothing but the names and was fixed before any tuning
result was seen. Do not edit it to move a dataset after seeing scores.

`RESOLUTION` says what a dataset's label describes and at which scale the
data were measured: `cell` data (one observation per cell or 10 µm bead)
labelled with cell types, `spot` data (55-100 µm capture spots, several
cells each) labelled with tissue regions.
"""

from __future__ import annotations

import hashlib

COHORTS: dict[str, tuple[str, ...]] = {
    "squidpy_cell": ("merfish", "seqfish", "slideseqv2"),
    "squidpy_visium": ("visium_hne_adata", "visium_fluo_adata"),
    "single_cell_other": ("allen_merfish_brain", "cosmx_human_lymph_node"),
    "cellxgene_slideseq": (
        "slideseq_human_lymph_node_melanoma", "slideseq_human_liver_metastasis", "slideseq_human_kidney",
        "slideseq_human_aorta", "slideseq_mouse_ovary",
    ),
    "cellxgene_merfish": ("merfish_mouse_brain_aging", "merfish_mouse_motor_cortex"),
    "cellxgene_visium": (
        "visium_human_breast_tnbc", "visium_human_breast_idc", "visium_human_colorectal", "visium_human_thymus",
        "visium_human_fetal_lung", "visium_human_muscle", "visium_mouse_liver",
    ),
    "tls_kidney": tuple(f"tls_kidney_kc{i}" for i in (1, 2, 3)),
    "tls_lung": tuple(f"tls_lung_lc{i}" for i in (1, 2, 3, 4, 5)),
    "her2st": tuple(f"her2st_{s}" for s in ("a1", "b1", "c1", "d1", "e1", "f1", "g2", "h1")),
}

_SPOT_COHORTS = {"squidpy_visium", "cellxgene_visium", "tls_kidney", "tls_lung", "her2st"}


def _split() -> tuple[tuple[str, ...], tuple[str, ...]]:
    dev: list[str] = []
    held: list[str] = []
    for names in COHORTS.values():
        ordered = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
        for i, name in enumerate(ordered):
            (dev if i % 2 == 0 else held).append(name)
    return tuple(dev), tuple(held)


DEV, HELDOUT = _split()
RESOLUTION: dict[str, str] = {
    name: ("spot" if cohort in _SPOT_COHORTS else "cell") for cohort, names in COHORTS.items() for name in names
}


def cohort_of(name: str) -> str:
    return next(c for c, names in COHORTS.items() if name in names)
