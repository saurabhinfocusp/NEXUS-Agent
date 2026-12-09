"""The Markdown report (`report/markdown.py`) and the local export
(`report/export.py`). No infra: the stub path writes only the verdict."""

import uuid

from nexus_agent.report.build import ReportClaimInput, render_report
from nexus_agent.report.findings import findings_context
from nexus_agent.report.markdown import MAX_CLAIMS_LISTED, render_report_markdown
from tests.test_analysis import _report_payloads


def _report(n_claims: int = 2):
    claims = [ReportClaimInput(claim_id=f"c{i}", cell_type="Astrocyte", confidence=0.9) for i in range(n_claims - 1)]
    claims.append(ReportClaimInput(claim_id="weak", cell_type="Microglia", confidence=0.2))
    evidence = {"c0": {"citations": [{"citation": "PMID:1"}], "no_literature_retrieved": False}}
    return render_report(uuid.uuid4(), uuid.uuid4(), claims, evidence)


def test_markdown_report_has_the_findings_links_and_tiers():
    analyst, spatial, biology, critic = _report_payloads()
    ctx = findings_context(analyst_payload=analyst, spatial_payload=spatial, biology_payload=biology, critic_payload=critic)

    md = render_report_markdown(_report(), ctx, map_filename="map.png", tables=["cells.csv", "evidence.csv"])

    for expected in ("## Summary", "## Plausibility flags (Critic)", "## Limitations of this run", "### niche\\_0: Astrocyte",
                     "Glutamate uptake", "Apoe–Lrp1", "## Cell types", "## Spatially variable genes",
                     "![spatial niches](map.png)", "[cells.csv](cells.csv)", "## Per-claim evidence"):
        assert expected in md, expected
    # Art. VI §2: weight follows confidence -- the unstable niche and the
    # weak claim read as low confidence, the strong claim in bold.
    weak_niches = md.split("Niches not reported as findings")[1]
    assert "*[Low confidence -- interpret with caution]" in weak_niches
    assert "- *cell_type_call `weak`" in md and "interpret with caution" in md.split("`weak`")[1].splitlines()[0]
    assert "- **cell_type_call `c0`" in md


def test_markdown_lists_claims_only_up_to_the_cap():
    md = render_report_markdown(_report(MAX_CLAIMS_LISTED + 5), None)
    assert "evidence.csv" in md
    assert "`c0`" not in md
    assert "| cell_type_call | 205 |" in md


def test_save_report_on_the_stub_path_writes_only_the_verdict(tmp_path):
    from nexus_agent.graph.build import compile_with_memory
    from nexus_agent.report.export import save_report
    from nexus_agent.shared.schemas import AnalyticalGoal

    run_id = uuid.uuid4()
    result = compile_with_memory().invoke(
        {
            "run_id": run_id, "task_id": uuid.uuid4(), "trace_id": uuid.uuid4(),
            "goal": AnalyticalGoal(sample_id="s", modalities=["expression"]),
            "history": [], "verdict": None, "force_verdict": None,
        },
        config={"configurable": {"thread_id": str(run_id)}},
    )

    path = save_report(result, tmp_path / "run")

    assert path == tmp_path / "run" / "report.md"
    text = path.read_text()
    assert "No report" in text and str(run_id) in text
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["report.md"]
