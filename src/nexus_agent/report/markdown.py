"""The report as Markdown, for reading a run locally (an editor's preview,
GitHub, a notebook) instead of a multi-megabyte HTML file.

Same content as the HTML report (`report/build.py` + `report/findings.py`):
summary, Critic's flags and the run's limitations, the spatial map, one
section per niche, cell types, spatially variable genes, and the
per-claim evidence. Two differences, both because Markdown has no
collapsible sections or data URIs:

- the map and the tables are separate files beside the `.md`
  (`report/export.py::save_report` writes them); the Markdown links them;
- per-claim evidence is summarized by claim type and confidence tier, and
  listed claim by claim only up to `MAX_CLAIMS_LISTED` claims. Every
  claim's evidence is in `evidence.csv`.

Art. VI §2 holds here too, enforced by `_tiered` rather than by callers:
high-confidence text is bold, medium plain, low italic with its "interpret
with caution" label, so a low-confidence finding never reads with the same
weight as a high-confidence one.
"""

from __future__ import annotations

from collections import Counter

from nexus_agent.report.build import _TIER_LABELS, Report, _tier_for
from nexus_agent.report.findings import (
    N_INTERACTIONS_SHOWN,
    MARKER_FDR_NOTE,
    N_MARKERS_SHOWN,
    N_PATHWAYS_SHOWN,
    LITERATURE_ABOUT,
    _reportable,
    cell_type_summary,
    cited_subjects,
    literature_summary,
    reported_cells,
    spatial_control_verdict,
    withheld_calls_note,
    reference_type_table,
)

MAX_CLAIMS_LISTED = 200
TIERS = ("high", "medium", "low")


def _md(value) -> str:
    """Text safe inside a Markdown table cell or emphasis."""
    return str(value).replace("|", "\\|").replace("*", "\\*").replace("_", "\\_").replace("\n", " ")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _sci(x: float | None) -> str:
    if x is None:
        return "n/a"
    return "< 1e-300" if x == 0 else f"{x:.1e}"


def _tiered(text: str, confidence: float | None) -> str:
    """Art. VI §2 in Markdown: the weight follows the confidence tier."""
    tier = _tier_for(confidence) if confidence is not None else "low"
    if tier == "high":
        return f"**{text}**"
    if tier == "low":
        return f"*{text}* ({_TIER_LABELS['low']})"
    return text


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _summary(ctx: dict) -> list[str]:
    spatial, annotation = ctx["spatial"], ctx["annotation"]
    out = ["## Summary", ""]
    n_cells = spatial.get("n_cells") or len(ctx["analyst_claims"])
    unit = "spots" if ctx["annotation"].get("resolution") == "spot" else "cells"
    sample = f"{n_cells} {unit}"
    n_genes = spatial.get("n_genes") or ctx["biology"].get("background_size")
    if n_genes:
        sample += f" x {n_genes} genes"
    species = spatial.get("species") or annotation.get("species") or ctx["biology"].get("species")
    if species:
        sample += f", {species}"
    sample += f", tissue: {spatial.get('tissue') or annotation.get('tissue') or 'not given'}"
    if spatial.get("n_sections", 1) > 1:
        sample += f", {spatial['n_sections']} tissue sections"
    if spatial.get("subsampled_from"):
        sample += f" (random subsample of {spatial['subsampled_from']})"
    out.append(f"- **Sample:** {_md(sample)}")

    method, named, unassigned = cell_type_summary(ctx)
    if named:
        top = ", ".join(f"{_md(t)} {share:.0%}" for t, share in named[:6])
        out.append(
            f"- **Cell types** ({_md(method)}): {top}" + (f"; {unassigned:.0%} unassigned" if unassigned else "")
        )

    if spatial.get("niches"):
        verdict = spatial_control_verdict(spatial.get("spatially_structured"))
        out.append(
            f"- **Spatial niches:** {spatial['n_niches']} niches, bootstrap stability ARI "
            f"{_num(spatial.get('stability_ari'))}, neighbour coherence {_num(spatial.get('coherence'))} vs "
            f"{_num(spatial.get('shuffled_coherence'))} shuffled: {verdict}"
        )
        strongest = sorted(
            (n for n in spatial["niches"] if _reportable(n, ctx["flagged_niches"])), key=lambda n: -n["confidence"]
        )[:3]
        for n in strongest:
            identity = (n.get("annotation") or {}).get("cell_type") or "Unassigned"
            markers = ", ".join(m["gene"] for m in n.get("markers", [])[:4]) or "none"
            pathways = ctx["pathways_by_group"].get(n["niche"], [])
            pathway_text = f"; top pathway: {pathways[0]['pathway']}" if pathways else ""
            text = f"{n['niche']} ({n['fraction']:.0%} of cells): {identity}; markers {markers}{pathway_text}"
            out.append(f"  - {_tiered(_md(text), n['confidence'])}")
    if ctx["biology_ran"]:
        n_pathways = sum(len(v) for v in ctx["pathways_by_group"].values())
        out.append(
            f"- **Pathways:** {n_pathways} term(s) at FDR < 0.05 against the measured genes"
            + ("" if n_pathways else " -- no significant enrichment")
        )
    if spatial.get("communication"):
        top = "; ".join(
            f"{_md(c['source'])} → {_md(c['target'])}: {_md(c['ligand'])}–{_md(c['receptor'])}"
            for c in spatial["communication"][:3]
        )
        out.append(f"- **Signalling between adjacent niches:** {top}")
    flags = ctx["plausibility"].get("flags", [])
    if flags:
        out.append(f"- **Caution:** {len(flags)} plausibility flag(s), listed below")
    return out + [""]


def _withheld(ctx: dict) -> list[str]:
    from nexus_agent.report.findings import _WITHHELD_WHAT

    withheld = ctx.get("withheld") or {}
    if not withheld:
        return []
    out = ["## Withheld by Critic: failed a null control", "",
           "These results were computed but are not reported, because the data gave no evidence for them.", ""]
    out += [f"- **{_md(_WITHHELD_WHAT.get(a, a))}** ({_md(a)}): {_md(why)}" for a, why in withheld.items()]
    return out + [""]


def _flags_and_limits(plausibility: dict) -> list[str]:
    out: list[str] = []
    flags = plausibility.get("flags", [])
    if flags:
        out += ["## Plausibility flags (Critic)", ""]
        out += [f"- **[{_md(f['severity'])}] {_md(f['subject'])}:** {_md(f['message'])}" for f in flags]
        out.append("")
    limits = plausibility.get("limitations", [])
    if limits:
        out += ["## Limitations of this run", ""] + [f"- {_md(x)}" for x in limits] + [""]
    return out


def _literature(literature: dict | None) -> list[str]:
    if not literature:
        return []
    out = ["## Literature", "", _md(literature_summary(literature)), ""]
    cited = cited_subjects(literature)
    if cited:
        out += [LITERATURE_ABOUT, ""]
        for s in cited:
            first = s["citations"][0]
            out.append(f"- **{_md(s['name'])}**: \"{_md(first['quote'])}\" ({_md(first['citation'])})")
        out.append("")
    return out


def _niche_section(niche: dict, ctx: dict) -> list[str]:
    tier = _tier_for(niche["confidence"])
    annotation = niche.get("annotation") or {}
    identity = annotation.get("cell_type") or "Unassigned"
    out = [f"### {_md(niche['niche'])}: {_md(identity)}", ""]
    if annotation.get("evidence_genes"):
        out.append(f"Identity markers {_md(', '.join(annotation['evidence_genes']))} (FDR {_sci(annotation.get('fdr'))}).")
    out.append(
        _tiered(
            f"[{_TIER_LABELS[tier]}] confidence {_pct(niche['confidence'])} = min(stability "
            f"{_pct(niche.get('stability'))}, neighbour agreement {_pct(niche['neighbor_agreement'])}); "
            f"{niche['n_cells']} cells ({niche['fraction']:.1%}); self-enrichment z "
            f"{_num(niche.get('self_enrichment_zscore'), 1)}",
            niche["confidence"],
        )
    )
    composition = ", ".join(f"{_md(k)} {v:.0%}" for k, v in (niche.get("composition") or {}).items()) or "n/a"
    adjacent = ", ".join(f"{_md(a['niche'])} (z={a['zscore']:.1f})" for a in niche.get("adjacent_niches", [])[:4]) or "none"
    out += ["", f"**Composition:** {composition}. **Adjacent to:** {adjacent}", ""]

    markers = niche.get("markers", [])[:N_MARKERS_SHOWN]
    if markers:
        out += [
            _table(
                ["marker", "log2FC", "ranking FDR", "stability"],
                [[_md(m["gene"]), f"{m['logfc']:.2f}", _sci(m["padj"]), _pct(m.get("stability"))] for m in markers],
            ),
            "",
        ]
    else:
        out += ["No significant markers.", ""]

    pathways = ctx["pathways_by_group"].get(niche["niche"], [])[:N_PATHWAYS_SHOWN]
    if pathways:
        out += [
            _table(
                ["pathway", "library", "FDR", "odds ratio", "genes", "confidence"],
                [
                    [_tiered(_md(p["pathway"]), p["confidence"]), _md(p["source_db"]), _sci(p.get("fdr")),
                     _num(p.get("odds_ratio"), 1), _md(", ".join(p["gene_set"][:8])), _pct(p["confidence"])]
                    for p in pathways
                ],
            ),
            "",
        ]
    elif ctx["biology_ran"]:
        out += ["No pathway at FDR < 0.05.", ""]

    signals = [c for c in ctx["spatial"].get("communication", []) if c["source"] == niche["niche"]][:N_INTERACTIONS_SHOWN]
    if signals:
        out += [
            "**Signals sent:** "
            + "; ".join(f"{_md(c['ligand'])}–{_md(c['receptor'])} → {_md(c['target'])} (FDR {c['fdr']:.3f})" for c in signals),
            "",
        ]
    return out


def _niches(ctx: dict) -> list[str]:
    niches = ctx["spatial"].get("niches") or []
    if not niches:
        return []
    reportable = sorted((n for n in niches if _reportable(n, ctx["flagged_niches"])), key=lambda n: -n["confidence"])
    weak = [n for n in niches if not _reportable(n, ctx["flagged_niches"])]
    out = ["## Niches", "", f"*{_md(MARKER_FDR_NOTE)}*", ""]
    for n in reportable:
        out += _niche_section(n, ctx)
    if weak:
        out += ["## Niches not reported as findings (too small or unstable)", ""]
        for n in weak:
            out += _niche_section(n, ctx)
    return out


def _cell_types(annotation: dict) -> list[str]:
    table = reference_type_table(annotation)
    if table is not None:
        title, explanation, header, rows = table
        body = [[_tiered(_md(cells[0]), conf), *[_md(v) for v in cells[1:]], _pct(conf)] for cells, conf in rows]
        return [f"## {title}", "", f"*{_md(explanation)}*", "", _table(header, body), ""]
    clusters = annotation.get("clusters") or []
    if not clusters:
        return []
    by_type: dict[str, list[dict]] = {}
    for c in clusters:
        by_type.setdefault(c["cell_type"], []).append(c)
    rows = []
    for cell_type, cs in sorted(by_type.items(), key=lambda kv: -sum(reported_cells(c) for c in kv[1])):
        genes = sorted({g for c in cs for g in c.get("evidence_genes", [])})
        confidences = [c["confidence"] for c in cs if c.get("confidence") is not None]
        confidence = sum(confidences) / len(confidences) if confidences else None
        rows.append(
            [_tiered(_md(cell_type), confidence), str(sum(reported_cells(c) for c in cs)), str(len(cs)),
             _md(", ".join(genes[:10])), _pct(confidence)]
        )
    return [
        "## Cell types (expression-only, provisional)",
        "",
        *([f"*{_md(note)}*", ""] if (note := withheld_calls_note(annotation)) else []),
        _table(["cell type", "cells", "clusters", "evidence genes", "confidence"], rows),
        "",
    ]


def _spatially_variable_genes(spatial: dict) -> list[str]:
    genes = spatial.get("spatially_variable_genes") or []
    if not genes:
        return []
    return [
        "## Spatially variable genes (Moran's I)",
        "",
        _table(["gene", "Moran's I", "FDR"], [[_md(g["gene"]), f"{g['moran_i']:.2f}", _sci(g.get("pval_norm_fdr_bh"))] for g in genes]),
        "",
    ]


def _claim_evidence(report: Report) -> list[str]:
    if not report.entries:
        return []
    out = ["## Per-claim evidence", ""]
    counts = Counter((e.claim_type, e.weight_tier) for e in report.entries)
    types = sorted({e.claim_type for e in report.entries})
    out.append(
        _table(
            ["claim type", "claims", "high", "medium", "low", "with citation", "with heatmap", "with SHAP"],
            [
                [
                    t,
                    str(sum(counts[(t, tier)] for tier in TIERS)),
                    *(str(counts[(t, tier)]) for tier in TIERS),
                    str(sum(1 for e in report.entries if e.claim_type == t and e.citations)),
                    str(sum(1 for e in report.entries if e.claim_type == t and e.heatmap_uri)),
                    str(sum(1 for e in report.entries if e.claim_type == t and e.shap_top_genes)),
                ]
                for t in types
            ],
        )
    )
    out.append("")
    if len(report.entries) > MAX_CLAIMS_LISTED:
        out += [f"{len(report.entries)} claims: every claim's evidence is in [evidence.csv](evidence.csv).", ""]
        return out
    for e in report.entries:
        value = _md(e.value) if e.value is not None else "(unspecified)"
        line = f"{e.claim_type} `{e.claim_id}`: {value}, confidence {e.confidence:.1%}"
        details = []
        if e.modality_agreement is not None:
            details.append(f"image-expression agreement {e.modality_agreement:.2f}")
        if e.shap_top_genes:
            details.append("top genes " + ", ".join(_md(g.get("gene", g)) for g in e.shap_top_genes[:5]))
        if e.citations:
            details.append(f"{len(e.citations)} citation(s)")
        elif e.no_literature_retrieved:
            details.append("no supporting literature retrieved")
        out.append(f"- {_tiered(line, e.confidence)}" + (f" -- {'; '.join(details)}" if details else ""))
    return out + [""]


def render_report_markdown(
    report: Report,
    ctx: dict | None,
    *,
    map_filename: str | None = None,
    tables: list[str] | None = None,
) -> str:
    """The report as Markdown. `ctx` is `report/findings.py::findings_context`
    (None when there are only per-claim results); `map_filename` and
    `tables` name the files written beside the `.md` that it links."""
    out = ["# NEXUS-Agent report", "", f"Run `{report.run_id}` · Task `{report.task_id}`", ""]
    if ctx:
        out += _withheld(ctx)
    if ctx and (ctx["spatial"] or ctx["annotation"] or ctx["biology_ran"]):
        out += _summary(ctx)
        out += _flags_and_limits(ctx["plausibility"])
        if map_filename:
            out += ["## Spatial map", "", f"![spatial niches]({map_filename})", ""]
        out += _niches(ctx)
        if not ctx["spatial"].get("niches") and ctx["pathways_by_group"]:
            rows = [
                [_md(group), _tiered(_md(p["pathway"]), p["confidence"]), _sci(p.get("fdr")),
                 _md(", ".join(p["gene_set"][:8])), _pct(p["confidence"])]
                for group, ps in ctx["pathways_by_group"].items()
                for p in ps[:N_PATHWAYS_SHOWN]
            ]
            out += ["## Pathways by cluster", "", _table(["cluster", "pathway", "FDR", "genes", "confidence"], rows), ""]
        out += _cell_types(ctx["annotation"])
        out += _spatially_variable_genes(ctx["spatial"])
        out += _literature(ctx.get("literature"))
    if tables:
        out += ["## Tables", ""] + [f"- [{name}]({name})" for name in tables] + [""]
    out += _claim_evidence(report)
    return "\n".join(out).rstrip() + "\n"
