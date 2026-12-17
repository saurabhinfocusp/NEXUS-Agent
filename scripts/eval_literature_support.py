#!/usr/bin/env python3
"""Is a claim cited because the literature supports it, or because any
biology text is close to any other?

Each real claim (a cell type with genes from its own marker list; a pathway
with genes from its own gene set) is paired with a mismatched one: the same
name with genes that belong to another type or are not in the set. A useful
citation rule cites the first and not the second.

Subjects are split in half by name hash. The similarity threshold is the lowest
on the grid that cites at most 5% of mismatched claims on the first half, for
each embedding model; rates are then reported on the second half. Compared
with similarity alone (no supporting sentence required), the rule before.

    python scripts/eval_literature_support.py --output examples_out/literature_support.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

GRID = [round(0.70 + 0.01 * i, 2) for i in range(29)]
MAX_DECOY_RATE = 0.05
N_GENES = {"cell_type": 3, "pathway": 5}


def claims(rng, per_subject: int):
    from nexus_agent.analysis import annotation
    from nexus_agent.analysis.enrichment import fetch_live_library
    from nexus_agent.xai.literature_rag import ClaimSubject

    raw = json.loads(annotation._MARKERS_PATH.read_text())["compartments"]
    markers: dict[str, set[str]] = {}
    for types in raw.values():
        for key, genes in types.items():
            markers.setdefault(key.split("|")[0], set()).update(genes)
    names = {"cell_type": markers, "pathway": {}}
    for term, genes in {
        **fetch_live_library("KEGG_2021_Human", "Human"), **fetch_live_library("MSigDB_Hallmark_2020", "Human")
    }.items():
        names["pathway"][term] = set(genes)
    for kind, sets in names.items():
        everything = sorted({g for s in sets.values() for g in s})
        for name, own in sorted(sets.items()):
            related = set(own)
            if kind == "cell_type":
                for other, genes in sets.items():
                    if annotation.broad_class(other) == annotation.broad_class(name):
                        related |= genes
            pools = (sorted(own), [g for g in everything if g not in related])
            for _ in range(per_subject if kind == "cell_type" else 1):
                for real, pool in zip((True, False), pools):
                    genes = rng.choice(pool, size=min(N_GENES[kind], len(pool)), replace=False)
                    yield real, ClaimSubject(kind=kind, name=name, genes=tuple(sorted(map(str, genes))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-type", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("examples_out/literature_support.json"))
    args = parser.parse_args()

    from nexus_agent.shared.config import settings
    from nexus_agent.xai.literature_rag import corpus_embedder, retrieve_citations, retrieve_support

    dsn = settings.postgres_dsn
    embedder, n_passages = corpus_embedder(dsn)
    if embedder is None:
        raise SystemExit("literature_chunks is empty; run scripts/build_literature_corpus.py first")

    rows = []
    for real, subject in claims(np.random.default_rng(args.seed), args.per_type):
        support = retrieve_support(dsn, subject, embedder, top_k=1, similarity_threshold=0.0).citations
        nearest = retrieve_citations(dsn, subject.query, embedder, top_k=1, similarity_threshold=0.0).citations
        rows.append({
            "real": real, "kind": subject.kind, "name": subject.name, "genes": subject.genes,
            "half": "tune" if int(hashlib.sha256(subject.name.encode()).hexdigest(), 16) % 2 else "test",
            "support": support[0].similarity if support else 0.0,
            "similarity_only": nearest[0].similarity if nearest else 0.0,
            "quote": support[0].quote if support else None,
        })

    def rate(rule, threshold, **where):
        picked = [r[rule] >= max(threshold, 1e-9) for r in rows if all(r[k] == v for k, v in where.items())]
        return float(np.mean(picked)) if picked else None

    def chosen(rule):
        return next((t for t in GRID if rate(rule, t, half="tune", real=False) <= MAX_DECOY_RATE), None)

    result = {"n_passages": n_passages, "embedding_model": embedder.model_version, "rules": {}}
    for rule in ("support", "similarity_only"):
        for label, t in (("constitution_0.75", 0.75), ("calibrated", chosen(rule))):
            result["rules"][f"{rule}/{label}"] = {"threshold": t} | ({} if t is None else {
                f"{kind}_{'real' if real else 'mismatched'}": rate(rule, t, half="test", kind=kind, real=real)
                for kind in ("cell_type", "pathway") for real in (True, False)
            })
    print(json.dumps(result, indent=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**result, "claims": rows}, indent=1))


if __name__ == "__main__":
    main()
