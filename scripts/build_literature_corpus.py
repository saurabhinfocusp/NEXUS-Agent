#!/usr/bin/env python3
"""Build the literature corpus Critic cites from, and load it into Postgres.

Reads an evenly spaced sample of NLM's annual PubMed baseline (bulk XML files
of ~30,000 records each, oldest to newest) and keeps the English abstracts
that name a marker gene in analysis/cell_markers.json or a pathway in the
chosen gene-set libraries, at most --per-gene / --per-pathway each, drawn at
random. Selection never looks at whether a gene and a cell type appear
together, so that is the literature's doing, and
scripts/eval_literature_support.py can test that mismatched claims are not
cited.

Each baseline file is checked against NLM's md5, read, and deleted. Abstracts
may be the publishers' copyright: the corpus stays under data/ (git-ignored)
and is not redistributed.

    python scripts/build_literature_corpus.py --device cuda          # fetch + load
    python scripts/build_literature_corpus.py --fetch-only
    python scripts/snapshot_reference_data.py                        # then pin it
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

BASELINE = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
LIBRARIES = (("KEGG_2021_Human", "Human"), ("KEGG_2019_Mouse", "Mouse"), ("MSigDB_Hallmark_2020", "Human"))
OUT = Path("data/literature/corpus.jsonl")
MIN_ABSTRACT_CHARS = 200
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")


def marker_genes() -> list[str]:
    from nexus_agent.analysis import annotation

    compartments = json.loads(annotation._MARKERS_PATH.read_text())["compartments"]
    genes = {g for types in compartments.values() for markers in types.values() for g in markers}
    return sorted(g for g in genes if len(g) >= 3)


def pathway_names() -> list[str]:
    from nexus_agent.analysis.enrichment import fetch_live_library
    from nexus_agent.xai.literature_rag import clean_term

    names = {clean_term(t).lower() for lib, organism in LIBRARIES for t in fetch_live_library(lib, organism)}
    return sorted(names)


def _get(url: str) -> bytes:
    import requests

    for attempt in range(5):
        try:
            response = requests.get(url, headers={"User-Agent": "literature-corpus-builder"}, timeout=(20, 120))
            response.raise_for_status()
            return response.content
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * 2**attempt)
    raise AssertionError


def baseline_files(n: int) -> list[str]:
    names = sorted(set(re.findall(r"pubmed\d+n\d+\.xml\.gz(?=<)", _get(BASELINE).decode())))
    step = max(1, len(names) // n)
    return names[step // 2 :: step][:n]


def _text(node) -> str:
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip() if node is not None else ""


def _entry(article) -> dict | None:
    record = article.find("MedlineCitation")
    body = record.find("Article")
    if body is None or body.findtext("Language") != "eng":
        return None
    title = _text(body.find("ArticleTitle")).strip("[]").rstrip(".")
    abstract = " ".join(_text(a) for a in body.findall("Abstract/AbstractText"))
    if not title or len(abstract) < MIN_ABSTRACT_CHARS:
        return None
    pmid = record.findtext("PMID")
    author = body.find("AuthorList/Author")
    first = (author.findtext("LastName") or author.findtext("CollectiveName")) if author is not None else None
    date = body.find("Journal/JournalIssue/PubDate")
    year = (date.findtext("Year") or (date.findtext("MedlineDate") or "")[:4]) if date is not None else ""
    journal = body.findtext("Journal/ISOAbbreviation") or body.findtext("Journal/Title") or ""
    byline = f"{first} et al. " if first else ""
    return {"pmid": pmid, "text": f"{title}. {abstract}", "citation": f"{byline}{title}. {journal} ({year}). PMID:{pmid}"}


def read_file(job: tuple[str, list[str], list[str]]) -> tuple[str, int, list[tuple[dict, list[str]]]]:
    """`(file, English abstracts in it, [(entry, the genes and pathways it names)])`."""
    name, genes, pathways = job
    data = _get(BASELINE + name)
    expected = _get(BASELINE + name + ".md5").decode().split()[-1]
    if hashlib.md5(data).hexdigest() != expected:
        raise ValueError(f"{name}: checksum mismatch")
    # Human (GFAP) and mouse (Gfap) spellings; not "cat" or "alb".
    spelled = {s: g for g in genes for s in (g, g.capitalize())}
    kept, total = [], 0
    with tempfile.TemporaryFile() as fh:
        fh.write(data)
        fh.seek(0)
        for _, article in ElementTree.iterparse(gzip.open(fh)):
            if article.tag != "PubmedArticle":
                continue
            entry = _entry(article)
            article.clear()
            if entry is None:
                continue
            total += 1
            lower = entry["text"].lower()
            named = {f"gene:{spelled[t]}" for t in _TOKEN.findall(entry["text"]) if t in spelled}
            named |= {f"pathway:{p}" for p in pathways if p in lower}
            if named:
                kept.append((entry, sorted(named)))
    return name, total, kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=int, default=130, help="baseline files to sample, of ~1,300")
    parser.add_argument("--per-gene", type=int, default=200)
    parser.add_argument("--per-pathway", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4, help="parallel downloads; keep it low")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default=None, help="torch device for embedding (default NEXUS_DEVICE)")
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--load-only", action="store_true", help="load an already built --output")
    args = parser.parse_args()

    if not args.load_only:
        genes, pathways = marker_genes(), pathway_names()
        jobs = [(name, genes, pathways) for name in baseline_files(args.files)]
        matches: list[tuple[dict, list[str]]] = []
        read = 0
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (name, total, kept) in enumerate(pool.map(read_file, jobs), 1):
                read += total
                matches += kept
                print(f"{i}/{len(jobs)} {name}: {read:,} abstracts read, {len(matches):,} name a gene or pathway", flush=True)
        # Random but reproducible: PubMed ids in hash order, up to each quota.
        taken: dict[str, int] = {}
        chosen: dict[str, dict] = {}
        for entry, named in sorted(matches, key=lambda m: hashlib.sha256(m[0]["pmid"].encode()).hexdigest()):
            open_quota = [
                n for n in named if taken.get(n, 0) < (args.per_gene if n.startswith("gene:") else args.per_pathway)
            ]
            if open_quota and entry["pmid"] not in chosen:
                chosen[entry["pmid"]] = entry
                for n in named:
                    taken[n] = taken.get(n, 0) + 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            f.writelines(json.dumps(e) + "\n" for e in sorted(chosen.values(), key=lambda e: int(e["pmid"])))
        about = {
            "source": "PubMed annual baseline (NLM)", "files": [j[0] for j in jobs], "abstracts_read": read,
            "abstracts_naming_a_gene_or_pathway": len(matches), "passages": len(chosen),
            "genes_found": sum(n.startswith("gene:") for n in taken), "genes_searched": len(genes),
            "pathways_found": sum(n.startswith("pathway:") for n in taken), "pathways_searched": len(pathways),
        }
        args.output.with_suffix(".about.json").write_text(json.dumps(about, indent=1))
        print({k: v for k, v in about.items() if k != "files"})
    if args.fetch_only:
        return

    from nexus_agent.shared.config import settings
    from nexus_agent.shared.migrations import ensure_schema
    from nexus_agent.xai.literature_rag import BioSentenceTransformerEmbedder, ingest_corpus

    ensure_schema(settings.postgres_dsn)
    entries = [json.loads(line) for line in args.output.read_text().splitlines()]
    added = ingest_corpus(settings.postgres_dsn, BioSentenceTransformerEmbedder(args.device), entries)
    print(f"loaded {added} new passage(s) into literature_chunks ({len(entries)} in the corpus)")


if __name__ == "__main__":
    main()
