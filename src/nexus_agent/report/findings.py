"""Finding-based report sections (Art. VI §2-3).

The per-claim list (`report/build.py`) is one card per cell or term: a
2,000-cell sample with spatial and enrichment analysis renders 4,000+
cards, and the biology is nowhere in particular. This module builds what a
reader acts on, from the payloads the claim producers already emitted and
Critic already passed:

1. an executive summary (sample, cell-type composition, niches and whether
   they are spatially real, strongest findings);
2. Critic's plausibility flags and the input's limitations
   (`analysis/plausibility.py`);
3. the spatial map;
4. one finding per niche -- size, identity, composition, markers,
   neighbours, pathways and signalling, styled by the niche's confidence
   tier exactly like a claim (Art. VI §2: low confidence never gets the same
   visual weight);
5. cell types, spatially variable genes;
6. downloadable tables (per-cell calls, markers, pathways, interactions)
   embedded as data URIs, so the HTML file stays self-contained (Art. VI §3:
   inspectable without re-running the pipeline).

Pure functions over plain dicts; `graph/build.py::_report_node` gathers the
payloads and the map bytes.
"""

from __future__ import annotations

import base64
import csv
import html
import io
from collections import defaultdict

from nexus_agent.report.build import _TIER_LABELS, _TIER_STYLES, _tier_for

N_MARKERS_SHOWN = 10
# Markers are tested between groups that were found from the same cells, so
# their FDRs are smaller than a valid test would give
# (scripts/eval_marker_selection.py: count splitting kept 22-73% of
# significant genes on real data). Reports call it what it is.
MARKER_FDR_NOTE = (
    "Marker FDRs rank genes within a niche. The niches were found from the same cells, so these values "
    "are smaller than a valid test would give and are not evidence on their own; stability is the share of "
    "resamples in which a gene stays a marker."
)
N_PATHWAYS_SHOWN = 6
N_INTERACTIONS_SHOWN = 6

_STYLE = """
<style>
.nx-summary{border:1px solid #888;padding:.8em 1em;margin:1em 0;border-radius:6px}
.nx-flags{border-left:4px solid #c77700;padding:.4em 1em;margin:1em 0}
.nx-limits{border-left:4px solid #777;padding:.4em 1em;margin:1em 0}
.nx-niche{border:1px solid #aaa;border-radius:6px;padding:.6em 1em;margin:.8em 0}
.nx-niche table,.nx-table{border-collapse:collapse;font-size:.85em;margin:.3em 0}
.nx-niche td,.nx-niche th,.nx-table td,.nx-table th{border:1px solid #ccc;padding:2px 6px;text-align:left}
.nx-map{max-width:100%}
.nx-muted{opacity:.7;font-size:.9em}
</style>
"""


def _e(value) -> str:
    return html.escape(str(value))


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _sci(x: float | None) -> str:
    if x is None:
        return "n/a"
    if x == 0:
        # Below what the test can resolve (float underflow, or the
        # permutation floor of ligand-receptor p-values), not literally 0.
        return "&lt; 1e-300"
    return f"{x:.1e}"


def _perm_fdr(x: float) -> str:
    """Ligand-receptor FDRs come from a permutation test, which cannot go
    below one over the number of permutations."""
    from nexus_agent.analysis.communication import LIGREC_PERMUTATIONS

    floor = 1.0 / LIGREC_PERMUTATIONS
    return f"&lt; {floor:.3f}" if x < floor else f"{x:.3f}"


def _csv_link(filename: str, header: list[str], rows: list[list]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    data = base64.b64encode(buffer.getvalue().encode()).decode()
    return f'<li><a download="{_e(filename)}" href="data:text/csv;base64,{data}">{_e(filename)}</a> ({len(rows)} rows)</li>'


def _cell_type_composition(analyst_claims: list[dict]) -> list[tuple[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    for c in analyst_claims:
        counts[c.get("cell_type") or "Unassigned"] += 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


_TYPING_METHOD_LABELS = {
    "reference label transfer": "reference label transfer",
    "reference deconvolution": "deconvolved from a reference",
}


def reported_cells(cluster: dict) -> int:
    """Cells of an annotation cluster whose call is reported (calls below the
    claim floor are withheld one by one); all of them when it has no call."""
    if cluster["cell_type"] == "Unassigned":
        return cluster["n_cells"]
    return cluster.get("n_reported", cluster["n_cells"])


def withheld_calls_note(annotation: dict) -> str:
    n, total = annotation.get("n_calls_withheld") or 0, annotation.get("n_calls") or 0
    note = f"{n} of {total} calls were too weakly supported to report and count as unassigned." if n else ""
    if annotation.get("type_level") == "broad class":
        note = ("Cell types could not be supported, so broad classes are reported. " + note).strip()
    return note


def spatial_control_verdict(structured: bool | None) -> str:
    return {
        True: "spatially coherent beyond shuffled-coordinate and depth-matched controls",
        False: "NOT more coherent than shuffled coordinates or sequencing depth explain -- treat as expression groups",
        None: "spatial control not available",
    }[structured]


def cell_type_summary(ctx: dict) -> tuple[str, list[tuple[str, float]], float]:
    """`(method label, [(type, share)] for named types, unassigned share)`
    for the executive summary: a deconvolved sample's mean proportions,
    else the share of cells called each type."""
    annotation = ctx["annotation"]
    label = _TYPING_METHOD_LABELS.get(annotation.get("method"), "marker-based") + ", provisional"
    if annotation.get("method") == "reference deconvolution":
        shares = [(t["cell_type"], t["mean_proportion"]) for t in annotation.get("types", [])]
        return label, [(t, v) for t, v in shares if v and v > 0], 0.0
    composition = _cell_type_composition(ctx["analyst_claims"])
    total = sum(n for _, n in composition) or 1
    named = [(t, n / total) for t, n in composition if t != "Unassigned"]
    return label, named, dict(composition).get("Unassigned", 0) / total


def reference_type_table(annotation: dict) -> tuple[str, str, list[str], list[tuple[list[str], float | None]]] | None:
    """`(title, explanation, header, [(cells, confidence)])` for the
    reference-based typing table, or None for marker-based annotation."""
    types = annotation.get("types") or []
    reference = annotation.get("reference") or {}
    if not types or not reference:
        return None
    source = f"reference of {reference.get('n_types')} types ('{reference.get('label_key')}')"
    if annotation.get("method") == "reference deconvolution":
        return (
            "Cell-type composition (deconvolved, provisional)",
            f"Each spot's counts fitted as a mixture of the {source}'s expression profiles. Mean proportion is "
            "across all spots; spots dominated = spots where the type has the largest share; confidence = share "
            "of gene-bootstrap refits keeping that type dominant.",
            ["cell type", "mean proportion", "spots dominated", "confidence"],
            [([t["cell_type"], _pct(t.get("mean_proportion")), str(t["n_cells"])], t.get("confidence")) for t in types],
        )
    return (
        "Cell types (reference label transfer, provisional)",
        f"Each cell labelled by a classifier trained on the {source}; confidence = its probability, calibrated "
        "on held-out reference cells. Cells below 50% are left unassigned.",
        ["cell type", "cells", "confidence"],
        [([t["cell_type"], str(t["n_cells"])], t.get("confidence")) for t in types],
    )


def _reportable(niche: dict, flagged: set[str]) -> bool:
    return niche["niche"] not in flagged


def _executive_summary(ctx: dict) -> str:
    spatial, annotation = ctx["spatial"], ctx["annotation"]
    lines: list[str] = []
    n_cells = spatial.get("n_cells") or len(ctx["analyst_claims"])
    unit = "spots" if ctx["annotation"].get("resolution") == "spot" else "cells"
    sample = f"{n_cells} {unit}"
    if spatial.get("n_genes") or ctx["biology"].get("background_size"):
        sample += f" x {spatial.get('n_genes') or ctx['biology'].get('background_size')} genes"
    species = spatial.get("species") or annotation.get("species") or ctx["biology"].get("species")
    if species:
        sample += f", {species}"
    tissue = spatial.get("tissue") or annotation.get("tissue")
    sample += f", tissue: {tissue or 'not given'}"
    if spatial.get("n_sections", 1) > 1:
        sample += f", {spatial['n_sections']} tissue sections"
    if spatial.get("subsampled_from"):
        sample += f" (random subsample of {spatial['subsampled_from']})"
    lines.append(f"<li><b>Sample:</b> {_e(sample)}</li>")

    method, named, unassigned = cell_type_summary(ctx)
    if named:
        top = ", ".join(f"{_e(t)} {share:.0%}" for t, share in named[:6])
        lines.append(
            f"<li><b>Cell types</b> ({_e(method)}): {top}"
            + (f"; {unassigned:.0%} unassigned" if unassigned else "")
            + "</li>"
        )

    if spatial.get("niches"):
        structured = spatial.get("spatially_structured")
        verdict = spatial_control_verdict(structured)
        lines.append(
            f"<li><b>Spatial niches:</b> {spatial['n_niches']} niches, "
            f"bootstrap stability ARI {_num(spatial.get('stability_ari'))}, neighbour coherence "
            f"{_num(spatial.get('coherence'))} vs {_num(spatial.get('shuffled_coherence'))} shuffled: {_e(verdict)}</li>"
        )
        strongest = sorted(
            (n for n in spatial["niches"] if _reportable(n, ctx["flagged_niches"])),
            key=lambda n: -n["confidence"],
        )[:3]
        for n in strongest:
            identity = (n.get("annotation") or {}).get("cell_type") or "Unassigned"
            markers = ", ".join(m["gene"] for m in n.get("markers", [])[:4])
            pathways = ctx["pathways_by_group"].get(n["niche"], [])
            pathway_text = f"; top pathway: {_e(pathways[0]['pathway'])}" if pathways else ""
            lines.append(
                f'<li style="{_TIER_STYLES[_tier_for(n["confidence"])]}"><b>{_e(n["niche"])}</b> '
                f"({n['fraction']:.0%} of cells): {_e(identity)}; markers {_e(markers) or 'none'}"
                f"{pathway_text}</li>"
            )
    n_pathways = sum(len(v) for v in ctx["pathways_by_group"].values())
    if ctx["biology_ran"]:
        lines.append(
            f"<li><b>Pathways:</b> {n_pathways} term(s) at FDR &lt; 0.05 against the measured genes"
            + ("" if n_pathways else " -- no significant enrichment")
            + "</li>"
        )
    if spatial.get("communication"):
        top = spatial["communication"][:3]
        lines.append(
            "<li><b>Signalling between adjacent niches:</b> "
            + "; ".join(f"{_e(c['source'])} &rarr; {_e(c['target'])}: {_e(c['ligand'])}&ndash;{_e(c['receptor'])}" for c in top)
            + "</li>"
        )
    flags = ctx["plausibility"].get("flags", [])
    if flags:
        lines.append(f"<li><b>Caution:</b> {len(flags)} plausibility flag(s), listed below</li>")
    return f'<section class="nx-summary"><h2>Summary</h2><ul>{"".join(lines)}</ul></section>'


_WITHHELD_WHAT = {"analyst": "Cell types", "spatial": "Niches and cell-cell signalling", "biology": "Pathways"}


def _withheld(ctx: dict) -> str:
    items = "".join(
        f"<li><b>{_e(_WITHHELD_WHAT.get(agent, agent))}</b> ({_e(agent)}): {_e(why)}</li>"
        for agent, why in (ctx.get("withheld") or {}).items()
    )
    return (
        '<section class="nx-flags"><h3>Withheld by Critic: failed a null control</h3>'
        f"<p>These results were computed but are not reported, because the data gave no evidence for them.</p><ul>{items}</ul></section>"
        if items
        else ""
    )


def _flags_and_limits(plausibility: dict) -> str:
    out = ""
    flags = plausibility.get("flags", [])
    if flags:
        items = "".join(
            f"<li><b>[{_e(f['severity'])}] {_e(f['subject'])}:</b> {_e(f['message'])}</li>" for f in flags
        )
        out += f'<section class="nx-flags"><h3>Plausibility flags (Critic)</h3><ul>{items}</ul></section>'
    limits = plausibility.get("limitations", [])
    if limits:
        items = "".join(f"<li>{_e(x)}</li>" for x in limits)
        out += f'<section class="nx-limits"><h3>Limitations of this run</h3><ul>{items}</ul></section>'
    return out


LITERATURE_ABOUT = (
    "A passage is cited when one of its sentences names the call and one of the genes the call rests on. "
    "That shows the two are discussed together, not that the passage confirms the call in this sample."
)
N_CITED_SUBJECTS_SHOWN = 25


def literature_summary(literature: dict) -> str:
    """One line on how far literature backs the run, including when it
    couldn't be checked."""
    if literature.get("note") and not literature["subjects"]:
        return literature["note"]
    cited = {"cell_type": [0, 0], "pathway": [0, 0]}
    for s in literature["subjects"]:
        cited[s["kind"]][0] += bool(s["citations"])
        cited[s["kind"]][1] += 1
    parts = [
        f"{n} of {total} {label} calls" for (n, total), label in zip(cited.values(), ("cell-type", "pathway")) if total
    ]
    found = " and ".join(parts) + " have a supporting passage" if parts else "No call could be looked up"
    note = f" {literature['note']}" if literature.get("note") else ""
    return f"{found} in a corpus of {literature['n_passages']:,} passages.{note}"


def cited_subjects(literature: dict) -> list[dict]:
    """Subjects with a citation, cell types first, each once."""
    best: dict[tuple[str, str], dict] = {}
    for s in literature["subjects"]:
        if s["citations"]:
            best.setdefault((s["kind"], s["name"]), s)
    return sorted(best.values(), key=lambda s: (s["kind"], -s["citations"][0]["similarity"]))[:N_CITED_SUBJECTS_SHOWN]


def _literature(literature: dict | None) -> str:
    if not literature:
        return ""
    items = "".join(
        f"<li><b>{_e(s['name'])}</b>: <q>{_e(s['citations'][0]['quote'])}</q> "
        f'<span class="nx-muted">{_e(s["citations"][0]["citation"])}</span></li>'
        for s in cited_subjects(literature)
    )
    about = f"<p>{_e(LITERATURE_ABOUT)}</p><ul>{items}</ul>" if items else ""
    return f"<section><h2>Literature</h2><p>{_e(literature_summary(literature))}</p>{about}</section>"


def _niche_card(niche: dict, ctx: dict) -> str:
    tier = _tier_for(niche["confidence"])
    annotation = niche.get("annotation") or {}
    identity = annotation.get("cell_type") or "Unassigned"
    identity_text = _e(identity)
    if annotation.get("evidence_genes"):
        identity_text += (
            f' <span class="nx-muted">(markers {_e(", ".join(annotation["evidence_genes"]))}; '
            f"ranking FDR {_sci(annotation.get('fdr'))})</span>"
        )
    composition = niche.get("composition") or {}
    composition_text = ", ".join(f"{_e(k)} {v:.0%}" for k, v in composition.items()) or "n/a"
    adjacent = ", ".join(f"{_e(a['niche'])} (z={a['zscore']:.1f})" for a in niche.get("adjacent_niches", [])[:4]) or "none"

    marker_rows = "".join(
        f"<tr><td>{_e(m['gene'])}</td><td>{m['logfc']:.2f}</td><td>{_sci(m['padj'])}</td><td>{_pct(m.get('stability'))}</td></tr>"
        for m in niche.get("markers", [])[:N_MARKERS_SHOWN]
    )
    markers_html = (
        f"<table><tr><th>marker</th><th>log2FC</th><th>ranking FDR</th><th>stability</th></tr>{marker_rows}</table>"
        if marker_rows
        else "<p>no significant markers</p>"
    )
    pathways = ctx["pathways_by_group"].get(niche["niche"], [])[:N_PATHWAYS_SHOWN]
    pathway_rows = "".join(
        f'<tr style="{_TIER_STYLES[_tier_for(p["confidence"])]}"><td>{_e(p["pathway"])}</td><td>{_e(p["source_db"])}</td>'
        f"<td>{_sci(p.get('fdr'))}</td><td>{_num(p.get('odds_ratio'), 1)}</td><td>{_e(', '.join(p['gene_set'][:8]))}</td>"
        f"<td>{_pct(p['confidence'])}</td></tr>"
        for p in pathways
    )
    pathways_html = (
        "<table><tr><th>pathway</th><th>library</th><th>FDR</th><th>odds ratio</th><th>genes</th><th>confidence</th></tr>"
        f"{pathway_rows}</table>"
        if pathway_rows
        else ("<p>no pathway at FDR &lt; 0.05</p>" if ctx["biology_ran"] else "")
    )
    signals = [c for c in ctx["spatial"].get("communication", []) if c["source"] == niche["niche"]][:N_INTERACTIONS_SHOWN]
    signals_html = ""
    if signals:
        signals_html = "<p><b>Signals sent:</b> " + "; ".join(
            f"{_e(c['ligand'])}&ndash;{_e(c['receptor'])} &rarr; {_e(c['target'])} (FDR {_perm_fdr(c['fdr'])})" for c in signals
        ) + "</p>"

    return f"""<div class="nx-niche tier-{tier}" style="{_TIER_STYLES[tier]}">
  <h3>{_e(niche['niche'])}: {identity_text}</h3>
  <p>[{_e(_TIER_LABELS[tier])}] confidence {_pct(niche['confidence'])} = min(stability {_pct(niche.get('stability'))},
  neighbour agreement {_pct(niche['neighbor_agreement'])}); {niche['n_cells']} cells ({niche['fraction']:.1%});
  self-enrichment z {_num(niche.get('self_enrichment_zscore'), 1)}</p>
  <p><b>Composition:</b> {composition_text}. <b>Adjacent to:</b> {adjacent}</p>
  {markers_html}
  {pathways_html}
  {signals_html}
</div>"""


def _cell_type_table(annotation: dict) -> str:
    table = reference_type_table(annotation)
    if table is not None:
        title, explanation, header, rows = table
        body = "".join(
            f'<tr style="{_TIER_STYLES[_tier_for(conf)] if conf is not None else _TIER_STYLES["low"]}">'
            + "".join(f"<td>{_e(v)}</td>" for v in cells)
            + f"<td>{_pct(conf)}</td></tr>"
            for cells, conf in rows
        )
        head = "".join(f"<th>{_e(h)}</th>" for h in header)
        return (
            f'<section><h2>{_e(title)}</h2><p class="nx-muted">{_e(explanation)}</p>'
            f'<table class="nx-table"><tr>{head}</tr>{body}</table></section>'
        )
    clusters = annotation.get("clusters") or []
    if not clusters:
        return ""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in clusters:
        by_type[c["cell_type"]].append(c)
    rows = []
    for cell_type, cs in sorted(by_type.items(), key=lambda kv: -sum(reported_cells(c) for c in kv[1])):
        genes = sorted({g for c in cs for g in c.get("evidence_genes", [])})
        confidences = [c["confidence"] for c in cs if c.get("confidence") is not None]
        confidence = sum(confidences) / len(confidences) if confidences else None
        style = _TIER_STYLES[_tier_for(confidence)] if confidence is not None else _TIER_STYLES["low"]
        rows.append(
            f'<tr style="{style}"><td>{_e(cell_type)}</td><td>{sum(reported_cells(c) for c in cs)}</td><td>{len(cs)}</td>'
            f"<td>{_e(', '.join(genes[:10]))}</td><td>{_pct(confidence)}</td></tr>"
        )
    return (
        "<section><h2>Cell types (expression-only, provisional)</h2>"
        '<p class="nx-muted">Expression clusters named after the canonical-marker score that clearly beats every other '
        "type and is backed by significant markers of the cluster; confidence = share of bootstrap resamples of the "
        f"cluster's cells that give the same call. {_e(withheld_calls_note(annotation))}</p>"
        '<table class="nx-table"><tr><th>cell type</th><th>cells</th><th>clusters</th><th>evidence genes</th><th>confidence</th></tr>'
        + "".join(rows)
        + "</table></section>"
    )


def _svg_table(spatial: dict) -> str:
    genes = spatial.get("spatially_variable_genes") or []
    if not genes:
        return ""
    rows = "".join(
        f"<tr><td>{_e(g['gene'])}</td><td>{g['moran_i']:.2f}</td><td>{_sci(g.get('pval_norm_fdr_bh'))}</td></tr>" for g in genes
    )
    return (
        "<section><h2>Spatially variable genes (Moran's I)</h2>"
        f'<table class="nx-table"><tr><th>gene</th><th>Moran\'s I</th><th>FDR</th></tr>{rows}</table></section>'
    )


def export_tables(ctx: dict) -> dict[str, tuple[list[str], list[list]]]:
    """`{filename: (header, rows)}` for the per-cell calls, markers, pathways
    and interactions -- embedded as CSV links in the HTML report and written
    as files beside the Markdown one (`report/export.py`)."""
    niche_by_cell = {c["cell_id"]: c for c in ctx["spatial_claims"]}
    cell_rows = []
    for c in ctx["analyst_claims"]:
        n = niche_by_cell.get(c["cell_id"], {})
        cell_rows.append(
            [c["cell_id"], c.get("cell_type") or "", f"{c['confidence']:.3f}", n.get("niche_label", ""),
             f"{n['confidence']:.3f}" if n else ""]
        )
    if not cell_rows:
        cell_rows = [[c["cell_id"], "", "", c["niche_label"], f"{c['confidence']:.3f}"] for c in ctx["spatial_claims"]]
    marker_rows = [
        [n["niche"], m["gene"], f"{m['logfc']:.3f}", f"{m['padj']:.3g}", f"{m.get('stability', 0):.2f}"]
        for n in ctx["spatial"].get("niches", [])
        for m in n.get("markers", [])
    ]
    marker_rows += [
        [c["cluster"], m["gene"], f"{m['logfc']:.3f}", f"{m['padj']:.3g}", f"{m.get('stability', 0):.2f}"]
        for c in ctx["annotation"].get("clusters", [])
        for m in c.get("markers", [])
    ]
    pathway_rows = [
        [p.get("group") or "", p["pathway"], p["source_db"], f"{p['p_value']:.3g}",
         f"{p['fdr']:.3g}" if p.get("fdr") is not None else "", f"{p['odds_ratio']:.2f}" if p.get("odds_ratio") else "",
         ";".join(p["gene_set"]), f"{p['confidence']:.2f}"]
        for ps in ctx["pathways_by_group"].values()
        for p in ps
    ]
    interaction_rows = [
        [c["source"], c["target"], c["ligand"], c["receptor"], f"{c['mean']:.3f}", f"{c['fdr']:.3g}"]
        for c in ctx["spatial"].get("communication", [])
    ]
    composition_rows = [
        [c["cell_id"], t, f"{share:.3f}"] for c in ctx["analyst_claims"] for t, share in (c.get("composition") or {}).items()
    ]
    tables = {
        "cells.csv": (["cell_id", "cell_type", "cell_type_confidence", "niche", "niche_confidence"], cell_rows),
        # "ranking_fdr": computed on the groups it describes (MARKER_FDR_NOTE).
        "markers.csv": (["group", "gene", "log2fc", "ranking_fdr", "stability"], marker_rows),
        "pathways.csv": (["group", "pathway", "library", "p_value", "fdr", "odds_ratio", "genes", "confidence"], pathway_rows),
        "interactions.csv": (["source_niche", "target_niche", "ligand", "receptor", "mean", "fdr"], interaction_rows),
    }
    if composition_rows:
        tables["composition.csv"] = (["spot_id", "cell_type", "proportion"], composition_rows)
    return tables


def _exports(ctx: dict) -> str:
    links = "".join(_csv_link(name, header, rows) for name, (header, rows) in export_tables(ctx).items())
    return f"<section><h2>Download tables</h2><ul>{links}</ul></section>" if links else ""


def findings_context(
    *,
    analyst_payload: dict | None,
    spatial_payload: dict | None,
    biology_payload: dict | None,
    critic_payload: dict | None,
    withheld: dict[str, str] | None = None,
) -> dict:
    biology_claims = [
        c for c in (biology_payload or {}).get("claims", []) if c.get("source_db") and c.get("source_db") != "stub"
    ]
    pathways_by_group: dict[str, list[dict]] = defaultdict(list)
    for c in sorted(biology_claims, key=lambda c: c.get("fdr") if c.get("fdr") is not None else c["p_value"]):
        pathways_by_group[c.get("group") or "sample"].append(c)
    plausibility = (critic_payload or {}).get("plausibility") or {}
    flagged = {
        f["subject"] for f in plausibility.get("flags", []) if f["message"].startswith("not a reportable finding")
    }
    return {
        "analyst_claims": (analyst_payload or {}).get("claims", []),
        "annotation": (analyst_payload or {}).get("annotation") or {},
        "spatial": (spatial_payload or {}).get("analysis") or {},
        "spatial_claims": (spatial_payload or {}).get("claims", []),
        "biology": (biology_payload or {}).get("analysis") or {},
        "biology_ran": biology_payload is not None and "analysis" in biology_payload,
        "pathways_by_group": dict(pathways_by_group),
        "plausibility": plausibility,
        "literature": (critic_payload or {}).get("literature"),
        "flagged_niches": flagged,
        # {agent: reason}: claims a failed null test kept out of the report
        # (agents/common.py::structure_withheld); their payloads arrive as None.
        "withheld": dict(withheld or {}),
    }


def render_findings_html(ctx: dict, *, map_png: bytes | None = None) -> str:
    """Everything above the per-claim details; "" when there is nothing
    beyond per-claim output to show (e.g. the image-fusion path today)."""
    if not (ctx["spatial"] or ctx["annotation"] or ctx["biology_ran"]):
        return f"{_STYLE}{_withheld(ctx)}" if ctx.get("withheld") else ""
    parts = [_STYLE, _executive_summary(ctx), _withheld(ctx), _flags_and_limits(ctx["plausibility"])]
    if map_png:
        data = base64.b64encode(map_png).decode()
        parts.append(f'<section><h2>Spatial map</h2><img class="nx-map" alt="spatial domains" src="data:image/png;base64,{data}"></section>')
    niches = ctx["spatial"].get("niches") or []
    if niches:
        reportable = [n for n in niches if _reportable(n, ctx["flagged_niches"])]
        weak = [n for n in niches if not _reportable(n, ctx["flagged_niches"])]
        parts.append(f"<section><h2>Niches</h2><p class=\"nx-muted\">{_e(MARKER_FDR_NOTE)}</p>" + "".join(_niche_card(n, ctx) for n in sorted(reportable, key=lambda n: -n["confidence"])))
        if weak:
            parts.append(
                "<details><summary>Niches not reported as findings (too small or unstable)</summary>"
                + "".join(_niche_card(n, ctx) for n in weak)
                + "</details>"
            )
        parts.append("</section>")
    elif ctx["pathways_by_group"]:
        rows = "".join(
            f'<tr style="{_TIER_STYLES[_tier_for(p["confidence"])]}"><td>{_e(group)}</td><td>{_e(p["pathway"])}</td>'
            f"<td>{_sci(p.get('fdr'))}</td><td>{_e(', '.join(p['gene_set'][:8]))}</td><td>{_pct(p['confidence'])}</td></tr>"
            for group, ps in ctx["pathways_by_group"].items()
            for p in ps[:N_PATHWAYS_SHOWN]
        )
        parts.append(
            '<section><h2>Pathways by cluster</h2><table class="nx-table"><tr><th>cluster</th><th>pathway</th><th>FDR</th>'
            f"<th>genes</th><th>confidence</th></tr>{rows}</table></section>"
        )
    parts.append(_cell_type_table(ctx["annotation"]))
    parts.append(_svg_table(ctx["spatial"]))
    parts.append(_literature(ctx.get("literature")))
    parts.append(_exports(ctx))
    return "\n".join(p for p in parts if p)
