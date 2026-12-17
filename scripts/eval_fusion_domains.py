"""Score a pretrained fusion base's spatial domains against published regions.

    python scripts/eval_fusion_domains.py examples_out/fusion_hest_v4.pt \
        --output examples_out/fusion_domains_eval_v4.json

On each labelled image section (default: the 25 of Supplementary Table 25,
which need `scripts/fetch_platform_datasets.py` and the cached OmiCLIP spot
embeddings under data/external/), cluster Analyst-style domains from three
representations of the same spots -- expression principal components, the
fixed-seed untrained fusion and the given base -- and record ARI against
the published labels (unlabelled spots excluded), the number of domains and
the mean confidence. "analyst" is Analyst's assignment (Louvain over the
spatial graph, `analyst/domains.py`); "kmeans" is the silhouette-k KMeans
it replaced. Sections above 3,000 spots are subsampled with seed 0.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from nexus_agent.agents.analyst import _fixed_seed_fusion_model
from nexus_agent.analysis.spatial_domains import _pcs
from nexus_agent.analyst.domains import assign_domains
from nexus_agent.analyst.fusion import fuse
from nexus_agent.analyst.ingestion import normalize, spatial_knn_graph
from nexus_agent.analyst.pretrain import load_fusion_base
from nexus_agent.benchmark.comparison import MISSING_LABELS, spec_for, spot_embeddings, spot_image
from nexus_agent.benchmark.spatial_benchmark import _load

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    "visium_hne_adata,visium_fluo_adata,visium_human_breast_tnbc,visium_human_breast_idc,"
    "visium_human_colorectal,visium_human_thymus,visium_human_fetal_lung,visium_human_muscle,"
    "visium_mouse_liver,tls_kidney_kc1,tls_kidney_kc2,tls_kidney_kc3,tls_lung_lc1,tls_lung_lc2,"
    "tls_lung_lc3,tls_lung_lc4,tls_lung_lc5,her2st_a1,her2st_b1,her2st_c1,her2st_d1,her2st_e1,"
    "her2st_f1,her2st_g2,her2st_h1"
)
MAX_SPOTS = 3000


def evaluate(base, name: str) -> dict | None:
    spec = spec_for(name)
    full = _load(name, ROOT / "data" / "anndata", 0, 0)
    image = spot_image(full, ROOT)
    if image is None:
        print(name, "no image")
        return None
    morph_all = spot_embeddings(name, full, image, ROOT / "data" / "external")
    keep = np.arange(full.n_obs)
    if full.n_obs > MAX_SPOTS:
        keep = np.sort(np.random.default_rng(0).choice(full.n_obs, size=MAX_SPOTS, replace=False))
    adata = full[keep].copy()
    morph = morph_all[keep]
    normalize(adata)
    spatial_knn_graph(adata)
    truth = adata.obs[spec["label"]].astype(str).to_numpy()
    scored = np.array([x.strip().lower() not in MISSING_LABELS for x in truth])
    cells = [{"cell_id": str(o), "embedding_vector": m, "centroid_xy": [0.0, 0.0]} for o, m in zip(adata.obs_names, morph)]

    def fused(model, features):
        return np.array([r.fused_embedding for r in fuse(cells, adata, model=model, expression_features=features)])

    feats = {
        "expression": _pcs(adata),
        "fused_untrained": fused(_fixed_seed_fusion_model(), None),
        "fused_trained": fused(base.model, base.projector.transform(adata)),
    }
    row = {"dataset": name, "n": int(adata.n_obs), "coverage": base.projector.gene_coverage(adata.var_names)}
    for key, x in feats.items():
        row[key] = {}
        for how, graph in (("analyst", adata.obsp["spatial_connectivities"]), ("kmeans", None)):
            labels, conf, _ = assign_domains(x, graph)
            labels = np.array([lab if lab is not None else "none" for lab in labels])
            row[key][how] = {
                "ari": float(adjusted_rand_score(truth[scored], labels[scored])),
                "k": int(len(set(labels))),
                "confidence": float(np.nanmean(np.asarray(conf, dtype=float))),
            }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="a fusion base written by scripts/pretrain_fusion.py")
    parser.add_argument("--sections", default=SECTIONS, help="comma-separated dataset names")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = load_fusion_base(args.base.read_bytes())
    out = []
    for name in args.sections.split(","):
        t = time.time()
        row = evaluate(base, name)
        if row is None:
            continue
        out.append(row)
        summary = {k: round(row[k]["analyst"]["ari"], 2) for k in ("expression", "fused_untrained", "fused_trained")}
        print(name, summary, f"{time.time() - t:.0f}s", flush=True)
    args.output.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
