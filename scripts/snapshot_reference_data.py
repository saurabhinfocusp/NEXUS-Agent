"""Snapshot the external reference data agents use into the data catalog
(`src/nexus_agent/data/catalog.py`), so runs read pinned, checksummed copies
instead of fetching live:

- every Enrichr gene-set library in `analysis/enrichment.py::LIBRARIES`
  (human and mouse), used by the Biology agent;
- OmniPath's CellPhoneDB ligand-receptor pairs, used by the Spatial agent;
- the canonical marker database (`analysis/cell_markers.json`), used by
  Analyst's annotation and Critic's plausibility review;
- a manifest of the literature RAG corpus (`literature_chunks`: each
  passage's text hash and citation), against which Critic admits citations.

Needs Postgres and the object store (`docker compose up -d`); Enrichr and
OmniPath also need network access.
Re-running stores a new snapshot only when the content changed. Then set
`DATA_CATALOG_MODE=prefer` (or `required`) for runs to use them.

    python scripts/snapshot_reference_data.py [--only enrichr|omnipath|markers|literature]
"""

from __future__ import annotations

import argparse
import getpass
import json
from datetime import date

from nexus_agent.analysis import annotation, communication, enrichment
from nexus_agent.data import catalog
from nexus_agent.shared.config import settings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["enrichr", "omnipath", "markers", "literature"])
    args = parser.parse_args()
    actor = f"script:{getpass.getuser()}"
    version = date.today().isoformat()
    entries = []

    if args.only in (None, "enrichr"):
        for species, libraries in enrichment.LIBRARIES.items():
            organism = "Mouse" if species == "mouse" else "Human"
            for name in libraries:
                content = enrichment.fetch_live_library(name, organism)
                entries.append(
                    catalog.snapshot(
                        settings.postgres_dsn, catalog.GENE_SET_LIBRARY, enrichment.catalog_name(name, organism),
                        content, version=f"{name} (fetched {version})", source="Enrichr via gseapy", created_by=actor,
                    )
                )

    if args.only in (None, "omnipath"):
        pairs = sorted(communication.fetch_live_cellphonedb_pairs())
        entries.append(
            catalog.snapshot(
                settings.postgres_dsn, catalog.LIGAND_RECEPTOR, communication.LIGAND_RECEPTOR_CATALOG_NAME,
                [list(p) for p in pairs], version=f"fetched {version}", source="OmniPath intercell (CellPhoneDB)",
                created_by=actor,
            )
        )

    if args.only in (None, "markers"):
        entries.append(
            catalog.snapshot(
                settings.postgres_dsn, catalog.MARKER_SET, annotation.MARKER_CATALOG_NAME,
                annotation.builtin_marker_database(), version=f"cell_markers.json ({version})",
                source="nexus_agent/analysis/cell_markers.json", created_by=actor,
            )
        )

    if args.only in (None, "literature"):
        from nexus_agent.xai.literature_rag import LITERATURE_CATALOG_NAME, corpus_manifest

        entries.append(
            catalog.snapshot(
                settings.postgres_dsn, catalog.LITERATURE_CORPUS, LITERATURE_CATALOG_NAME,
                corpus_manifest(settings.postgres_dsn), version=f"literature_chunks ({version})",
                source="Postgres literature_chunks", created_by=actor,
            )
        )

    print(json.dumps([e.as_dict() for e in entries], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
