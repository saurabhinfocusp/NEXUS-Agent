"""Save a finished run's report to a local folder.

    from nexus_agent.report.export import save_report
    result = graph.invoke(initial_state, config=...)
    save_report(result, "examples_out/reports/my-sample")

writes, into that folder:

- `report.md` -- the report as Markdown (`report/markdown.py`), linking
- `map.png` -- Spatial's niche map, when Spatial ran;
- `cells.csv`, `markers.csv`, `pathways.csv`, `interactions.csv` -- the
  same tables the HTML report embeds as downloads;
- `evidence.csv` -- every claim with its confidence tier and evidence;
- `report.html` -- the HTML report from the run, when it produced one.

A run that ended in human review (Critic escalated, or QC failed the
sample) has no report; `report.md` then says why, from the message that
sent it there. Needs Postgres for the evidence (and the object store for
the map) like the report node itself; the stub path writes only the
verdict.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _evidence_rows(report) -> list[list]:
    rows = []
    for e in report.entries:
        genes = ";".join(str(g.get("gene", g)) for g in (e.shap_top_genes or []))
        citations = ";".join(str(c.get("citation") or c.get("title") or c.get("source") or c) for c in (e.citations or []))
        rows.append(
            [e.claim_id, e.claim_type, e.value or "", f"{e.confidence:.3f}", e.weight_tier, e.heatmap_uri or "", genes,
             citations, e.no_literature_retrieved,
             "" if e.modality_agreement is None else f"{e.modality_agreement:.3f}"]
        )
    return rows


def _no_report_markdown(result) -> str:
    from nexus_agent.graph.build import escalated_message

    verdict = result.get("verdict")
    verdict_text = verdict.value if verdict is not None else ("qc_fail" if result.get("qc_verdict") == "fail" else "none")
    out = ["# NEXUS-Agent report", "", f"Run `{result['run_id']}` · Task `{result['task_id']}`", "",
           f"No report: the run ended with verdict **{verdict_text}**."]
    if result.get("history"):
        message = escalated_message(result)
        reasoning = message.payload.get("reasoning") or []
        if isinstance(reasoning, str):
            reasoning = [reasoning]
        out += ["", f"Sent to human review by **{message.from_agent.value}** "
                f"(confidence {message.confidence:.2f}):", ""] + [f"- {line}" for line in reasoning]
    return "\n".join(out) + "\n"


def save_report(result: dict, folder: str | Path) -> Path:
    """Write the run's report files into `folder` (created if needed) and
    return the path of `report.md`."""
    from nexus_agent.graph.build import assemble_report, findings_context_for, spatial_map_png
    from nexus_agent.report.findings import export_tables
    from nexus_agent.report.markdown import render_report_markdown

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    md_path = folder / "report.md"

    real_run = bool(result.get("image_uri") or result.get("expression_uri"))
    report = assemble_report(result) if real_run and result.get("report_html") else None
    if report is None:
        md_path.write_text(_no_report_markdown(result))
        return md_path

    ctx = findings_context_for(result)
    map_filename = None
    png = spatial_map_png(ctx)
    if png:
        (folder / "map.png").write_bytes(png)
        map_filename = "map.png"

    tables = []
    for name, (header, rows) in export_tables(ctx).items():
        if rows:
            _write_csv(folder / name, header, rows)
            tables.append(name)
    _write_csv(
        folder / "evidence.csv",
        ["claim_id", "claim_type", "value", "confidence", "tier", "heatmap_uri", "shap_top_genes", "citations",
         "no_literature_retrieved", "modality_agreement"],
        _evidence_rows(report),
    )
    tables.append("evidence.csv")

    (folder / "report.html").write_text(result["report_html"])
    md_path.write_text(render_report_markdown(report, ctx, map_filename=map_filename, tables=tables))
    (folder / "run.json").write_text(
        json.dumps(
            {
                "run_id": str(result["run_id"]),
                "task_id": str(result["task_id"]),
                "verdict": result["verdict"].value if result.get("verdict") is not None else None,
                "qc_verdict": result.get("qc_verdict"),
                "agent_path": [m.from_agent.value for m in result.get("history", [])],
            },
            indent=2,
        )
    )
    return md_path
