"""Figure 1 of the paper: the NEXUS-Agent architecture.

    python paper/figures/make_fig1_architecture.py

Writes fig1_architecture.{pdf,svg,png} beside this script. Drawn from the
routing in src/nexus_agent/graph/build.py and the thresholds in
src/nexus_agent/agents/critic.py; update both together.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

# Neutral inks for text and structure; two categorical hues for the roles
# that matter (claim producers, the reviewing Critic).
INK = "#191919"
INK_2 = "#666666"
LINE = "#8a8a8a"
NEUTRAL_FILL = "#f1f1f1"
PRODUCER = "#257de0"
PRODUCER_FILL = "#e3efff"
CRITIC = "#f47230"
CRITIC_FILL = "#fde9de"
TERMINAL_FILL = "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK})


def box(ax, x, y, w, h, title, sub=None, *, edge=LINE, fill=NEUTRAL_FILL, dashed=False, bold=True, size=7.2):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
            linewidth=1.1, edgecolor=edge, facecolor=fill, linestyle=(0, (3, 2)) if dashed else "-", zorder=2,
        )
    )
    if sub:
        ax.text(x, y + h * 0.17, title, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", zorder=3)
        ax.text(x, y - h * 0.2, sub, ha="center", va="center", fontsize=5.6, color=INK_2, linespacing=1.15, zorder=3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", zorder=3)


def arrow(ax, p, q, *, color=LINE, style="-|>", rad=0.0, dashed=False, lw=1.0, label=None, label_xy=None, label_color=INK_2):
    ax.add_patch(
        FancyArrowPatch(
            p, q, arrowstyle=style, mutation_scale=7, color=color, linewidth=lw,
            connectionstyle=f"arc3,rad={rad}", linestyle=(0, (3, 2)) if dashed else "-", zorder=1,
            shrinkA=0, shrinkB=0,
        )
    )
    if label:
        lx, ly = label_xy
        ax.text(lx, ly, label, ha="center", va="center", fontsize=5.8, color=label_color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=4)


def panel_a(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")
    ax.text(0, 41.5, "a", fontsize=10, fontweight="bold", va="top")
    ax.text(3.5, 41.1, "Agent graph: deterministic routing; Critic gates every claim producer", fontsize=7.5, va="top", color=INK_2)

    y, w, h = 24, 9.2, 8.5
    xs = {"sample": 5.5, "coord": 16.5, "qc": 27.5, "vision": 38.5, "analyst": 49.5, "spatial": 60.5,
          "biology": 71.5, "critic": 83, "report": 95}
    box(ax, xs["sample"], y, w, h, "Sample", "expression\n± H&E image")
    box(ax, xs["coord"], y, w, h, "Coordinator", "plan from goal", size=6.4)
    box(ax, xs["qc"], y, w, h, "QC", "per-cell filters,\nimage focus")
    box(ax, xs["vision"], y, w, h, "Vision", "Cellpose +\nOmiCLIP", dashed=True)
    box(ax, xs["analyst"], y, w, h, "Analyst", "fusion, cell\ntypes", edge=PRODUCER, fill=PRODUCER_FILL)
    box(ax, xs["spatial"], y, w, h, "Spatial", "niches, L-R,\nMoran's I", edge=PRODUCER, fill=PRODUCER_FILL, dashed=True)
    box(ax, xs["biology"], y, w, h, "Biology", "pathway\nenrichment", edge=PRODUCER, fill=PRODUCER_FILL, dashed=True)
    box(ax, xs["critic"], y, w + 1, h + 1, "Critic", "gates each\nproducer;\nnull controls", edge=CRITIC, fill=CRITIC_FILL)
    box(ax, xs["report"], y, w - 1, h, "Report", "HTML +\nMarkdown", fill=TERMINAL_FILL)
    box(ax, 55, 5.5, 13, 6, "Human review", "queue, corrections", fill=TERMINAL_FILL)

    order = ["sample", "coord", "qc", "vision", "analyst", "spatial", "biology", "critic", "report"]
    for a, b in zip(order, order[1:]):
        right = xs[a] + w / 2 + (0.5 if a == "critic" else 0)
        left = xs[b] - w / 2 - (0.5 if b == "critic" else 0) + (0.5 if b == "report" else 0)
        color = CRITIC if a == "critic" else LINE
        arrow(ax, (right + 0.3, y), (left - 0.3, y), color=color)
    ax.text((xs["critic"] + xs["report"]) / 2 + 0.6, y + h / 2 + 1.6, "pass", fontsize=5.8, color=CRITIC, ha="center")

    # Claim producers bracket.
    x0, x1 = xs["analyst"] - w / 2 - 0.6, xs["biology"] + w / 2 + 0.6
    ax.plot([x0, x0, x1, x1], [y - 6.2, y - 7.0, y - 7.0, y - 6.2], color=PRODUCER, lw=0.9)
    ax.text((x0 + x1) / 2, y - 8.6, "claim producers (Critic gates each one's confidence)", fontsize=5.8, color=PRODUCER, ha="center")

    # Vetoes return to the producing agent, at most twice per agent.
    for agent, rad in (("analyst", 0.42), ("spatial", 0.42), ("biology", 0.5)):
        arrow(ax, (xs["critic"] - 1.5, y + h / 2 + 0.6), (xs[agent], y + h / 2 + 0.4), color=CRITIC, rad=rad, lw=0.9)
    ax.text(68, y + h / 2 + 8.6, "veto (any producer < 0.4): back to the first such producer, downstream recomputed; at most 2×",
            fontsize=5.8, color=CRITIC, ha="center")

    # Escalation and QC failure both end in human review.
    arrow(ax, (xs["critic"], y - h / 2 - 0.6), (61.6, 7.5), color=CRITIC, rad=-0.15,
          label="escalate (< 0.15, after 2 vetoes,\nor every claim withheld)", label_xy=(77, 10.2), label_color=CRITIC)
    arrow(ax, (xs["qc"], y - h / 2 - 0.3), (48.4, 5.5), color=LINE, rad=0.25,
          label="QC fail: no claims made", label_xy=(33.5, 9.6))
    # Expression-only runs skip Vision.
    arrow(ax, (xs["qc"] + 1.5, y + h / 2 + 0.3), (xs["analyst"] - 1.5, y + h / 2 + 0.3), color=LINE, rad=-0.35,
          dashed=True, label="expression only", label_xy=(xs["vision"], y + h / 2 + 4.7))
    ax.text(100, 17.2, "failed null control →\nclaims withheld from report:\nno spatial structure: niches\nno expression structure: all",
            fontsize=5.4, color=CRITIC, ha="right", va="top", linespacing=1.2)
    ax.text(100, 1.0, "dashed box = runs when its input or opt-in flag is present", fontsize=5.6, color=INK_2, ha="right")


def panel_b(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 42)
    ax.axis("off")
    ax.text(0, 41.5, "b", fontsize=10, fontweight="bold", va="top")
    ax.text(3.5, 41.1, "Governance, evidence and learning loop", fontsize=7.5, va="top", color=INK_2)

    # The specification governs everything below it.
    ax.add_patch(FancyBboxPatch((2, 30.5), 96, 5.2, boxstyle="round,pad=0.2,rounding_size=1.0",
                                linewidth=1.0, edgecolor=INK_2, facecolor="white", zorder=2))
    ax.text(50, 33.1, "Constitution (versioned design specification): permitted claims · confidence thresholds · "
            "evidence requirements · validation duties · ratified amendments", ha="center", va="center", fontsize=5.9)

    box(ax, 10, 19, 13, 8, "Critic (pass)", "for every\nreported claim", edge=CRITIC, fill=CRITIC_FILL)
    box(ax, 32, 19, 20, 11, "Evidence bundle",
        "Grad-CAM++ map (image used)\nSHAP genes (classifier used)\nliterature ≥ 0.75 similarity,\nor explicit 'none retrieved'",
        size=6.8)
    box(ax, 55, 19, 15, 8, "Postgres + S3", "evidence, messages,\nprovenance, maps", fill=TERMINAL_FILL)
    box(ax, 77, 19, 17, 8, "Report", "findings + per-claim evidence;\nweight follows confidence tier",
        fill=TERMINAL_FILL)
    arrow(ax, (16.9, 19), (21.6, 19), color=CRITIC)
    arrow(ax, (42.4, 19), (47.2, 19))
    arrow(ax, (62.8, 19), (68.2, 19), label="audit without re-running", label_xy=(65.5, 23.6))

    # Human review closes the loop back to Analyst's classifier.
    box(ax, 14, 5, 18, 6.5, "Human review", "attributed corrections", fill=TERMINAL_FILL)
    box(ax, 40, 5, 20, 6.5, "Gated fine-tuning", "promoted only if it beats\nthe current classifier")
    box(ax, 66, 5, 16, 6.5, "Analyst", "cell-type classifier", edge=PRODUCER, fill=PRODUCER_FILL)
    arrow(ax, (23.3, 5), (29.7, 5))
    arrow(ax, (50.3, 5), (57.7, 5))

    box(ax, 90, 5, 15, 8.5, "Optional LLM", "parses the request;\nnarrates passed\nclaims only", dashed=True, size=6.8)
    ax.text(90, -1.2, "cannot create or alter claims", fontsize=5.6, color=CRITIC, ha="center")
    arrow(ax, (90, 9.6), (85.5, 14.6), dashed=True)


def main() -> None:
    fig = plt.figure(figsize=(7.2, 6.2))
    ax_a = fig.add_axes((0.01, 0.43, 0.98, 0.56))
    ax_b = fig.add_axes((0.01, 0.01, 0.98, 0.42))
    panel_a(ax_a)
    panel_b(ax_b)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig1_architecture.{ext}", dpi=300, facecolor="white")
    print(f"wrote {OUT}/fig1_architecture.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
