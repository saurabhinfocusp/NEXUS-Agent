# The NEXUS-Agent Constitution

**Next-Generation Explainable Unified Spatial-Agent**
Infocusp · Lead: Saurabh Gupta · Ratified 2026

---

## Preamble

Spatial biology today forces researchers to manually stitch together disconnected
tools — segmentation, transcriptomics, phenotyping, statistics — each demanding
specialist expertise, none of them talking to each other, and none of them able to
explain themselves. Existing agentic systems that attempt to automate this
(SpatialAgent, CellWhisperer, CellForge) close only part of the gap: they reason
shallowly, treat image and genomic evidence as separate worlds, produce
unexplainable outputs, and cannot be corrected by the experts who depend on them.

NEXUS-Agent exists to close that gap fully. This Constitution is the founding
charter of the framework: it defines what NEXUS-Agent is for, how its agents are
organized and constrained, what standard of evidence every output must meet, and
how the system is allowed to change itself over time. Every component built under
this project — every agent, every pipeline, every model — is bound by the Articles
below. Where an implementation decision conflicts with this Constitution, the
Constitution governs, and the implementation must be revised.

---

## Article I — Mission and Scope

**Section 1. Mission.** NEXUS-Agent shall be a unified, explainable, multi-agent
AI system that autonomously executes the complete spatial biology analysis
pipeline — from raw histology/multiplex images and spatial sequencing data to an
evidence-backed, human-verifiable biological report.

**Section 2. Scope of authority.** NEXUS-Agent may autonomously execute
analytical, computational, and reporting tasks within the spatial-omics pipeline
(segmentation, feature extraction, multimodal fusion, phenotyping, statistical
inference, explanation generation, literature grounding). It shall not issue
autonomous clinical, diagnostic, or regulatory determinations; such outputs are
always advisory and subject to Article VII (Human-in-the-Loop) sign-off.

**Section 3. Guiding failure modes to eliminate.** This Constitution is written
in direct response to five named weaknesses of prior art, and every Article below
traces back to one of them:

| # | Weakness in prior art | Constitutional answer |
|---|---|---|
| 1 | Shallow biological understanding | Art. III (specialist Analyst agent), Art. VI (literature-grounded reasoning) |
| 2 | Weak spatial context / isolated modalities | Art. V (mandatory multimodal fusion) |
| 3 | Black-box outputs | Art. VI (Explainability & Evidentiary Standards) |
| 4 | Limited human-in-the-loop | Art. VII (Evolutionary Learning Loop) |
| 5 | Poor cross-platform generalizability | Art. VIII (Validation & Robustness) |

---

## Article II — Core Principles

These principles are non-negotiable design constraints. Any agent, model, or
pipeline component that violates one is out of compliance with this Constitution
regardless of how well it performs on benchmarks.

1. **Explainability is a first-class output, not an afterthought.** No prediction
   (cell type, spatial domain, biomarker call) may be surfaced to a user without
   an attached, traceable rationale (Article VI).
2. **Spatial and molecular evidence are fused, never siloed.** Image morphology
   and gene-expression signal must inform the same decision jointly (Article V).
3. **A human expert always outranks the system.** Every agent decision is
   correctable, and corrections are durable — they change future behavior, not
   just the current session (Article VII).
4. **The system must know what it doesn't know.** Low-confidence or
   out-of-distribution cases must be flagged for review rather than silently
   reported as fact.
5. **Generalization is validated, not assumed.** A capability is not considered
   real until demonstrated across platforms with different noise and batch
   characteristics (Article VIII).
6. **Every claim is traceable to evidence.** Biological interpretations
   surfaced in a report must cite the specific data (image region, gene set,
   literature source) that produced them.

---

## Article III — The Multi-Agent Architecture

**Section 1. Composition.** NEXUS-Agent is organized as a Multi-Agent System
(MAS) orchestrated via LangGraph, composed at minimum of four specialized agents:

- **Coordinator Agent** — owns the overall task graph. Receives the user's
  analytical goal, decomposes it into subtasks, routes work to the appropriate
  specialist agent, and assembles the final report. Holds no domain-specific
  model weights itself; its authority is procedural, not scientific.
- **Vision Specialist Agent** — owns all image-derived evidence: segmentation
  (CellPose/StarDist), morphological feature extraction, and image encoding
  (DINOv2/VGG16). Produces per-cell visual embeddings and hands them to fusion.
- **Analyst Agent** — owns spatial-omics reasoning: ingestion via
  Scanpy/Squidpy, statistical analysis, cell-type and spatial-domain assignment
  on the fused representation, and biological interpretation grounded in
  domain knowledge and literature retrieval (Article VI, RAG). Without an
  image or a labelled reference it labels cells from canonical marker scores, restricted to types
  plausible for the stated tissue; those calls are provisional (Article V,
  Section 1), and each carries as confidence the share of the cell's
  expression neighbours whose own best-scoring type matches the call.
- **Critic / XAI Agent** — owns quality control and explainability. Reviews
  outputs from Vision and Analyst for internal consistency and confidence,
  triggers error-recovery re-routing when a step fails or is implausible, and
  generates the attribution evidence (Grad-CAM++, SHAP) attached to every
  claim before it reaches the report. Withholds results whose null test
  fails: expression-derived claims need structure beyond genes permuted
  among cells of similar sequencing depth, and niche and signalling claims
  need coherence beyond coordinates shuffled both freely and among cells of
  similar sequencing depth. The report states what was withheld and why.
  It also records plausibility flags, which are advisory.

Three additional specialist agents have been added under Section 4's
extensibility clause below, extending the roster beyond this minimum of
four:

- **QC Agent** — owns raw-data quality gating, ahead of Vision/Analyst.
  Computes expression-side QC metrics (total counts, genes-per-cell,
  mitochondrial fraction) and image-side QC (focus/blur, tissue-coverage
  fraction) and produces a pass/flag/fail verdict. The expression score is
  the share of cells passing per-cell filters (count floor, low-count
  outliers, mitochondrial share), not a sample mean. Because it gates whether
  analysis proceeds at all rather than delivering a biological claim, its
  fail verdict may escalate directly to human review without first passing
  through the Critic/XAI Agent — this does not conflict with Section 2
  below, which governs *biological claims*, not upstream data-quality gates.
- **Spatial Transcriptomics Agent** — owns spatial-neighborhood biology
  beyond the k-NN graph Analyst builds purely for fusion-attention masking:
  neighborhood enrichment, co-occurrence, spatial autocorrelation
  (Moran's I) and ligand-receptor signalling between adjacent domains,
  producing niche/domain claims. Domains are graph communities of expression
  alone; whether they are spatial is decided by the Critic's structure test,
  not by their features. Spatial graphs are built per tissue section. A niche
  claim's confidence is a probability of being right, calibrated against
  published labels on a development split, and each domain's bootstrap
  stability is reported.
  Runs after Analyst; its output is a biological claim and is therefore
  reviewed by the Critic/XAI Agent like any other, per Section 2.
- **Biology (Enrichment) Agent** — owns gene-set and pathway-level
  interpretation of Analyst's/the Spatial Agent's cell-type and marker
  findings: gene-set enrichment against curated pathway/ontology databases,
  protein-interaction network support, and literature grounding (Article
  VI, RAG). It tests each domain's stable marker genes against the measured
  genes the gene-set library annotates, reports only terms at FDR < 0.05, and
  states confidence as the bootstrap stability of a term's genes, never as a
  transform of its p-value. Runs after the Spatial Transcriptomics Agent (or directly after
  Analyst, if spatial analysis was not requested); its output is a
  biological claim and is therefore reviewed by the Critic/XAI Agent, per
  Section 2.

**Section 2. Separation of authority.** No agent may bypass the Critic/XAI
agent to deliver a final biological claim directly to the user. No agent may
silently discard a low-confidence result; it must be surfaced, flagged, or
escalated per Article VII.

**Section 3. Communication schema.** Inter-agent messages shall be structured,
typed, and logged — carrying at minimum: originating agent, task ID, input
references, output payload, and a confidence/uncertainty field. Free-text
inter-agent chatter without a structured payload is not permitted for
decisions that affect the final report.

**Section 4. Extensibility.** Additional specialist agents (e.g., a Statistics
agent, a Reporting agent) may be added without amending this Constitution, so
long as they respect Sections 1–3 and the Core Principles of Article II. The
QC, Spatial Transcriptomics, and Biology (Enrichment) Agents described in
Section 1 above are the first exercise of this clause.

---

## Article IV — The Logic Engine and Error Recovery

**Section 1. Statefulness.** The orchestration layer shall be implemented as a
stateful graph (LangGraph), such that the full history of a task — inputs,
intermediate agent outputs, and decisions — is inspectable at any point, not
only the final result.

**Section 2. Reasoning transparency.** Agents shall employ Chain-of-Thought
(or equivalent structured intermediate reasoning) for non-trivial decisions,
and this reasoning trace is a retained artifact, not discarded after use.

**Section 3. Right of re-route.** The Critic Agent has standing authority to
detect a failed, inconsistent, or implausible step from any other agent and
re-route the task — back to the originating agent with feedback, to a
different agent, or to human escalation (Article VII) — rather than allowing
a bad intermediate result to propagate silently into the final report.
An agent re-run after a veto shall use a more cautious method than the one
vetoed (for example, broad cell classes instead of cell types, or coarser
niches), not repeat the same calculation; a retry that leaves the confidence
unchanged is escalated to human review. A marker-based cell-type call whose
own confidence is below the veto threshold (0.4) is withheld individually and
the cell reported as unnamed. Consistent with Article III, Section 2, it is
not discarded: the report states how many calls were withheld, and they still
count towards the confidence the Critic gates.

---

## Article V — Multimodal Data Fusion

**Section 1. Mandatory fusion.** Morphological image features and spatial
gene-expression profiles must be fused into a unified per-cell representation
(e.g., via a Graph Transformer such as xSiGra) before any cell-type or
spatial-domain assignment is finalized. A conclusion derived from only one
modality, when both are available, is provisional and must be labeled as such.

**Section 2. Provenance.** Every fused representation must retain a pointer
back to its source image region and source expression profile, so that any
downstream explanation (Article VI) can be traced to both original modalities.

**Section 3. Ingestion standards.** Spatial omics data shall be ingested and
processed through standard, auditable tooling (e.g., Scanpy, Squidpy) rather
than bespoke undocumented preprocessing, so that the Critic Agent and human
reviewers can reproduce any intermediate step.

---

## Article VI — Explainability and Evidentiary Standards

**Section 1. No unexplained claim.** Every cell-type call, spatial-domain
definition, or biomarker association in a NEXUS-Agent report must carry:

1. A **visual attribution map** (e.g., Grad-CAM++) showing which image regions
   drove the decision, where imaging evidence was used;
2. A **feature/gene-importance score** (e.g., SHAP) showing which
   transcriptomic features drove the decision, where omics evidence was used;
3. A **literature or knowledge-base citation** (via Retrieval-Augmented
   Generation) connecting the finding to existing biological knowledge, where
   the claim invokes domain interpretation beyond raw statistics.

**Section 2. Confidence disclosure.** Every claim carries an explicit
confidence or uncertainty measure. The report format may not present a
low-confidence finding with the same visual/textual weight as a high-confidence
one.

**Section 3. Auditability.** The explainability artifacts (heatmaps,
importance scores, citations, confidence) are stored alongside the report as
first-class outputs, retrievable independently of the narrative text, so a
domain expert or auditor can verify a claim without re-running the pipeline.

---

## Article VII — Human-in-the-Loop and Evolutionary Learning

**Section 1. Standing right of correction.** A qualified expert reviewer may
correct any NEXUS-Agent output — a cell-type label, a spatial-domain boundary,
a biological interpretation — at any point, through a dedicated feedback
interface.

**Section 2. Corrections must persist.** Expert corrections are not merely
logged for reference; they are fed into a near-real-time fine-tuning loop
(Parameter-Efficient Fine-Tuning) so that the corrected behavior is reflected
in future predictions, not only the corrected instance.

**Section 3. Escalation path.** When the Critic Agent (Article IV, Section 3)
cannot resolve a low-confidence or contradictory result through re-routing
alone, the task shall be escalated to human review rather than resolved by
the system unilaterally.

**Section 4. Benchmarking the loop itself.** The improvement in accuracy
attributable to expert feedback shall be measured and reported per tissue
type, so the value of human input is itself evidence-backed, not assumed.

---

## Article VIII — Validation and Cross-Platform Robustness

**Section 1. Multi-platform validation is required.** No capability of
NEXUS-Agent is considered production-ready until validated across
representative platforms spanning at least: H&E histology, Multiplex-IF, Imaging
Mass Cytometry (IMC), and spot/molecular-resolution spatial transcriptomics
(Visium/MERFISH).

**Section 2. Batch-effect disclosure.** Where accuracy degrades across
platforms or batches, this degradation must be measured and disclosed in
validation reporting — not smoothed over by selective benchmarking.

**Section 3. Generalization over specialization.** When a design choice
trades platform-specific accuracy for cross-platform robustness, the
cross-platform choice is preferred by default, consistent with Article II,
Principle 5.

---

## Article IX — Governance and Amendment

**Section 1. Stewardship.** This Constitution is stewarded by the Project
Lead (Saurabh Gupta) on behalf of Infocusp. The Lead is responsible for
ensuring implementation work stays in compliance with the Articles above.

**Section 2. Amendment procedure.** This Constitution may be amended as the
project's understanding of the problem evolves. An amendment must:

1. State which Article/Section is being changed and why;
2. Identify which of the five founding weaknesses (Article I, Section 3) or
   Core Principles (Article II) the change affects, if any;
3. Be recorded with a version increment and date in the Ratification Log below.

**Section 3. Non-conforming implementations.** Any agent, model, or pipeline
component found to violate this Constitution shall be flagged by the Critic
Agent's compliance checks (where automatable) or by human review, and brought
into compliance or formally exempted via amendment — silent, undocumented
exceptions are not permitted.

---

## Article X — Ethical and Operational Commitments

**Section 1. No autonomous clinical authority.** Consistent with Article I,
Section 2, NEXUS-Agent outputs inform — but never replace — the judgment of a
qualified pathologist, biologist, or clinician.

**Section 2. Data stewardship.** Patient- or subject-derived spatial omics and
imaging data are handled under applicable data protection and research-ethics
requirements of the deploying institution; NEXUS-Agent's own architecture
does not override institutional data governance.

**Section 3. Trust through traceability, not assertion.** NEXUS-Agent earns
regulatory and clinical trust by making its evidence inspectable (Article VI),
not by claims of accuracy alone.

**Section 4. Kill switch.** An authorized operator must be able to stop the
system's agents at any time: every run (global scope), one agent wherever it
would run (agent scope), or a single run (run scope). The switch is checked
before and after every agent step, so a halted run takes no further step and
output produced while the switch was engaged is discarded rather than
merged. Where the switch's state cannot be read, the run halts (fail
closed). Engaging and releasing the switch are recorded with who did it and
why; a halted run keeps its state as of the last completed step for
inspection.

**Section 5. Governance and security in every agent.** No agent runs
outside the governance layer. Each agent is an identity with an explicit,
least-privilege policy stating which agents it may address, which run-state
fields it may write, and whether it may make biological claims; only the
Critic may set a verdict, and only the claim producers named in Article
III, Section 2 may make claims. An output exceeding its agent's policy, a
message signed as another agent or addressed to another run, or a data
reference outside the permitted object store stops the run and is audited.
Each agent's access to data is likewise least-privilege: it reads only the
run inputs and stores its register entry names, writes only its own run's
artifacts, and, where per-agent database roles are enabled, connects as a
role holding only the grants the register lists.
Administrative actions are authenticated and disabled unless explicitly
configured. People are identities too: outside local development every
request is made by a named principal holding a role (submitter, reviewer,
admin), and a correction is attributed to the reviewer who is logged in,
not to a name typed into a form.

**Section 6. One source of reference data.** The reference data a claim
rests on (gene-set libraries, ligand-receptor pairs, marker sets, labelled
references) is drawn from versioned, checksummed snapshots in the data
catalog, not fetched live at analysis time; a snapshot whose content does
not match its checksum is refused. Each run records which snapshots its
agents used, and the report lists them. The Critic admits a retrieved
literature passage as a citation only if it belongs to the catalogued
corpus. Where a deployment still allows a
live fetch, that is logged as unpinned.

---

## Article XI — Roadmap Alignment

The five phases of the current plan of work map directly onto this
Constitution and shall be executed in accordance with it:

| Phase | Component | Constitutional grounding |
|---|---|---|
| 1 | Architecture & Agents | Article III |
| 2 | Logic Engine | Article IV |
| 3 | Multimodal Integration | Article V |
| 4 | Explainability (XAI) | Article VI |
| 5 | Evolutionary Loop | Article VII |

Cross-platform validation (Article VIII) is not a discrete phase but a
standing requirement threaded through Phases 3–5.

---

## Article XII — Technical Reference Specification

This Article translates Articles III–VIII into concrete, implementable
parameters. Engineering teams execute against these defaults during Phases
1–3; the *existence* of a control (e.g., "fusion is mandatory," "a batching
rule exists") is constitutional, but the specific numeric value attached to
it may be tuned during development. Any change to a threshold in Sections 6
or 7 below is nonetheless an amendment under Article IX, Section 2, because
it redefines what "production-ready" means.

**Section 1. Data Standards and Interchange.**
Whole-slide and multiplex images shall be stored as OME-TIFF or OME-NGFF
(Zarr), pyramidal, with a base tile size of 512×512 px and a minimum of four
pyramid levels. Spatial transcriptomics data shall use AnnData (`.h5ad`) as
the canonical per-sample object, composed into a `SpatialData` container that
binds image, segmentation mask, and expression matrix under one coordinate
reference frame (CRS). Cross-modal registration error must be under one cell
diameter (≈10–15 µm); a sample exceeding this is marked unregistered and any
resulting claim is provisional under Article V, Section 1.

**Section 2. Vision Specialist — Model Stack.**
Segmentation defaults to CellPose (`cyto3`), with StarDist as the
platform-conditioned fallback for densely packed nuclei (H&E, IMC). Per-cell
morphology is encoded via the OmiCLIP image encoder (CoCa ViT-L/14, a
visual-omics model trained on paired histology and spatial transcriptomics;
768-dim, zero-padded to the 1024-dim contract), from a pinned revision of
its published weights, with VGG16 `conv5_3` (512-dim) retained as a
lighter-weight fallback for low-compute deployments and DINOv2 ViT-L/14
(1024-dim) as a supported alternative. Because OmiCLIP embeds images and
expression profiles in one space, each cell's image may also be scored
against its own expression profile; that score is reported as evidence
beside a claim and is not part of its confidence until validated under
Article VIII. Output contract per cell:
`{cell_id, centroid_xy, mask_polygon, embedding_vector[1024], embedding_model_version}`.

**Section 3. Analyst — Fusion and Reasoning Stack.**
Ingestion runs through Scanpy (total-count normalization, `log1p`) and
Squidpy (spatial neighbor graph, k-NN with k = 6–15, platform-dependent
density). Fusion is performed by an xSiGra graph transformer: nodes are
cells; node features are `concat(morphology_embedding, expression_pca[50])`;
edges are the spatial k-NN graph; the network runs 2 transformer layers with
4 attention heads and emits a 128-dim fused per-cell representation. Cell
typing and domain assignment consume only this fused representation — any
claim computed from a single modality is written to `claims[]` with
`provisional: true`, per Article V, Section 1.

**Section 4. Inter-Agent Transport.**
Agent services communicate over an asynchronous message bus (e.g., Redis
Streams or equivalent), with LangGraph's `StateGraph` as the orchestration
layer and a Postgres-backed checkpointer persisting `run_state` (Article IV,
Section 1). Every message is a JSON-Schema-validated envelope:
`{run_id, task_id, from_agent, to_agent, payload, confidence: float[0,1], trace_id, timestamp}`.
A message failing schema validation is rejected at the bus, not forwarded —
this is the enforcement mechanism behind Article III, Section 3. The
Critic's verdict is implemented as a conditional graph edge: `pass` routes to
the Reporting node, `veto` routes back to the originating agent's node with
the objection appended to `payload`, `escalate` routes to the human-review
queue node (Article VII, Section 3).

**Section 5. Explainability Implementation.**
Grad-CAM++ is hooked at the final convolutional block of the vision backbone
(or, for a ViT backbone, at its final transformer block with the patch
tokens treated as the feature map -- or via attention rollout where the
class token carries the embedding), with the resulting heatmap upsampled to
source-tile resolution by bilinear interpolation. For OmiCLIP the heatmap
explains the similarity between the cell's image and its own expression
profile where expression is available. SHAP
uses a `KernelExplainer` over the fusion layer's output (model-agnostic,
since the graph transformer is not tree-based), with a background set of 100
randomly sampled cells per tissue sample and the top 15 genes retained per
claim. The RAG layer embeds the literature corpus with a biomedical sentence
embedding model into a vector index (e.g., `pgvector`) and retrieves at most
5 passages per claim. A passage qualifies as a citation only if (a) one of its
sentences names both the claim's subject (the cell type or pathway, or a
listed synonym) and one of the genes the claim rests on, and (b) its cosine
similarity to the claim reaches a threshold calibrated for the embedding
model and corpus on deliberately mismatched claims: 0.91 for
S-PubMedBert-MS-MARCO, and 0.75 for a model not yet calibrated. The
qualifying sentence is quoted with the citation. Otherwise the claim is
flagged "no supporting literature retrieved" per Article VI, Section 1(3),
not silently uncited; when there is no corpus to search, the report says that
claims were not checked, which is not the same finding.

**Section 6. Fine-Tuning Parameters (Evolutionary Loop).**
Corrections are absorbed via LoRA (rank 8–16, targeting the attention
projection layers of the fusion transformer and/or the vision encoder head)
through a standard PEFT library; full-weight fine-tuning is out of scope by
default on cost and stability grounds. A fine-tuning run fires on
`N ≥ 50` accumulated corrections OR 7 elapsed days, whichever comes first —
the batching rule itself is required by Article VII, Section 2; these two
numbers are the tunable default. A new checkpoint must match or exceed the
prior checkpoint's Article VIII benchmark score on every previously-validated
platform, with no more than 1 percentage point of absolute regression
tolerated on any single platform, before it may be promoted to production.

**Section 7. Validation Metrics and Production Thresholds.**

| Capability | Metric | Minimum for "production" |
|---|---|---|
| Segmentation | Aggregated Jaccard Index (AJI) | ≥ 0.60 |
| Cell typing | Macro-F1 vs. annotated reference | ≥ 0.80 |
| Spatial domain assignment | Adjusted Rand Index (ARI) vs. expert annotation | ≥ 0.70 |
| Cross-platform stability | Max metric drop, best- vs. worst-performing validated platform (Art. VIII §2) | ≤ 10 pts |
| Explainability coverage | Share of surfaced claims carrying full Art. VI §1 artifacts, measured not sampled | 100% |

**Section 8. Infrastructure and Deployment.**
Compute is Kubernetes-orchestrated: a GPU node pool serves Vision and
Analyst inference, a CPU pool serves Coordinator and Critic, and cohort-scale
(multi-slide) runs are scheduled as batch jobs rather than always-on
per-sample services. Object storage (S3-compatible) holds images, masks,
embeddings, and heatmaps; Postgres holds `run_state`, the provenance log, and
the correction log (Article VII). Every agent emits structured logs and
metrics — latency, confidence distribution, veto rate — to a standard
metrics stack; veto rate and correction-rate trend are first-class
dashboards, not log-mining exercises, because Article VII, Section 4 requires
them to be measured, not estimated.

**Section 10. Extension Specialist Stacks (QC, Spatial Transcriptomics,
Biology/Enrichment).**
These three agents (Article III, Section 1) are Python-native by design —
they do not shell out to external CLI pipelines or an R runtime, consistent
with the project's ingestion standards (Article V, Section 3). Tools named
in early planning that require a FASTQ→counts execution pipeline (FastQC,
STARsolo, Cell Ranger) or an R/Bioconductor runtime (Seurat, Giotto) are
deliberately out of scope: this project never ingests raw FASTQ, and
`.rds` objects are already rejected at upload for the same no-R-interop
reason. Where a named tool's *function* is still required, it is met with
an equivalent Python-native library: Scanpy (`calculate_qc_metrics`) and
scikit-image (focus/blur, tissue-coverage) for QC; Squidpy
(`nhood_enrichment`, `co_occurrence`, `spatial_autocorr`) and SpatialData
(already Article XII, Section 1's canonical container) for spatial
transcriptomics; `gseapy` (covering Enrichr, KEGG, Reactome, and MSigDB
Hallmark gene-set libraries) and STRING's REST API for
enrichment, alongside the same RAG literature layer used elsewhere in
Article VI rather than a duplicate implementation. Enrichment tests weight
each gene by how often genes detected at its rate are selected as markers,
and apply one multiple-testing correction across every group, library and
term of a run; a service that cannot be weighted this way is not used.

**Section 11. Extension Specialist Output Contracts.**
QC Agent output per sample: `{qc_verdict: pass|flag|fail, expression_metrics,
image_metrics, qc_plot_uri}`, with `cells_passing_fraction` among the
expression metrics. A `fail` verdict routes directly to human
review (Article VII, Section 3) without a Critic/XAI review, per Article
III's QC Agent description. Spatial Transcriptomics Agent output per claim:
`{cell_id, niche_label, supporting_statistic, confidence}` — reviewed by
Critic/XAI like any Analyst claim. Biology (Enrichment) Agent output per
claim: `{term_id, gene_set, source_db, p_value or FDR, confidence}` —
likewise reviewed by Critic/XAI; its evidence bundle substitutes the
literature-citation artifact of Article VI, Section 1(3) for the
image/gene-attribution artifacts of Section 1(1)–(2), which do not apply to
a pathway-level claim.

**Section 12. Versioning.**
Every model, prompt template, and threshold named in this Article carries an
independent semantic version, recorded in each run's provenance entry
(Article III, Section 3) as `{component, version}`. A change to any
threshold in Sections 6 or 7 requires a new Ratification Log entry under
Article IX, Section 2 — it redefines "production-ready," not just an
implementation detail.

---

## Ratification Log

| Version | Date | Change | Ratified by |
|---|---|---|---|
| 1.0 | 2026-08-24 | Initial constitution drafted from the NEXUS-Agent One-Pager | Saurabh Gupta, Infocusp |
| 1.1 | 2026-08-24 | Added Article XII (Technical Reference Specification), giving Articles III–VIII concrete data formats, model parameters, message schemas, XAI implementation, fine-tuning rules, and validation thresholds. Affects Core Principles 1, 2, 5, 6 (Article II). | Saurabh Gupta, Infocusp |
| 1.2 | 2026-09-16 | Recorded the first exercise of Article III, Section 4's extensibility clause: added the QC, Spatial Transcriptomics, and Biology (Enrichment) Agents to Article III, Section 1, and their technical stacks/output contracts as Article XII, Sections 10–11. Not itself an amendment to Sections 1–3 or Article II (Section 4 pre-authorizes this), but recorded here for traceability since it changes the documented agent roster. Affects Core Principles 1 and 6 (Article II) — new claim types (niche/pathway) now require the same evidence/traceability standard as existing claims. | Saurabh Gupta, Infocusp |
| 1.3 | 2026-11-17 | Article XII, Sections 2 and 5: made the OmiCLIP image encoder (Chen et al., Nature Methods 2025; Loki release, BSD-3-Clause, pinned revision `8e08d3a`) the default morphology encoder in place of DINOv2, kept VGG16 as the low-compute fallback and DINOv2 as an alternative, and added image-expression agreement as reported (not confidence-bearing) evidence. Section 5 now allows Grad-CAM++ over a ViT's final-block patch tokens, since OmiCLIP pools through an attentional pooler rather than its class token, which attention rollout would trace. Reason: a visual-omics encoder trained on paired H&E and transcriptomics is closer to Article V's fusion goal than a natural-image encoder, and its shared space gives a cross-modal consistency signal. Affects Core Principles 2, 4 and 5 (Article II): OmiCLIP was trained on Visium spot patches, so its use on single-cell crops is unvalidated until measured under Article VIII. | Saurabh Gupta, Infocusp |
| 1.4 | 2026-11-27 | Article III, Section 1 (Spatial Transcriptomics, Biology and Critic duties as exercised under Section 4): the Spatial Agent now defines spatial domains from expression plus neighbourhood expression with a data-chosen count, reports per-domain bootstrap stability and a shuffled-coordinate control, builds its graph per tissue section, and tests ligand-receptor signalling between adjacent domains; the Biology Agent tests each domain's stable marker genes against the measured genes as background, reports only FDR < 0.05, and states confidence as the bootstrap stability of a term's genes rather than a transform of its p-value; the Analyst labels expression-only cells from canonical marker scores (still provisional under Article V, Section 1); the Critic records advisory plausibility flags. Reason: enrichment against the whole genome reported a targeted panel's design as biology with high stated confidence, fixed-count expression-only "niches" were not spatial claims, and a multi-section sample linked cells across slices. Affects Core Principles 1 and 4 (Article II) and founding weakness 5 (Article I, Section 3); measured on five public platforms per Article VIII (`scripts/run_benchmark.py`). | Saurabh Gupta, Infocusp (ratified 2026-12-17) |
| 1.5 | 2026-12-03 | Article III, Section 1 duties and Article VI, Section 2, as revised after benchmarking against simpler baselines on 13 public datasets (MERFISH ×2, seqFISH, Slide-seqV2, Xenium, Visium, Targeted Visium; `scripts/run_comparison.py`). (1) QC Agent: the expression score is the share of cells passing per-cell filters (count floor, 5-MAD low-count outlier rule, mitochondrial share) rather than one minus the mean mitochondrial share, which rejected a normal brain Visium sample; image tissue coverage now treats the bright background of a brightfield (H&E) slide as background. The QC output (Article XII, Section 11) gains `cells_passing_fraction` in its expression metrics. (2) Spatial Transcriptomics Agent: domains are graph communities (Louvain) of the same expression-plus-neighbourhood features, replacing a k chosen by silhouette that picked two domains on both MERFISH brain sets; agreement with published labels rose (e.g. ARI 0.19 → 0.67 on Allen MERFISH). (3) Biology Agent: the enrichment universe is the measured genes that the gene-set library annotates, and g:Profiler is restricted to pathway/process sources; against all measured genes, 16–45% of random gene lists came back significant, now 0–4% on all 13 datasets. (4) Analyst (expression-only labelling): fuller canonical marker lists with per-type subprograms, brain-plausible immune types only, lower score/margin thresholds; and each cell's confidence is now the share of its expression neighbours whose own top-scoring type matches the call, replacing the cluster bootstrap share, which stated ~0.99 on calls right 46% of the time (calibration error on Slide-seqV2 0.39 → 0.06; `scripts/plot_calibration.py`). Reason: Article VI, Section 2's confidence must mean something, and each change was prompted by a measured failure rather than a design preference. No Article XII, Section 6 or 7 threshold changes. Measured against Section 7 the system is not yet production-ready: domain ARI reaches 0.58–0.67 on Allen MERFISH and the two labelled Visium brain sets and 0.35 on Moffitt MERFISH (bar: ≥ 0.70); cell typing is benchmarked as accuracy (75–93% on MERFISH, 26% on Slide-seqV2), not yet as the macro-F1 Section 7 specifies; and a generic expression-only baseline still beats both on most sets. Affects Core Principles 1 and 4 (Article II). | Saurabh Gupta, Infocusp (ratified 2026-12-17) |
| 1.6 | 2026-12-09 | Article X, new Sections 4 (kill switch), 5 (governance and security in every agent, including authenticated people with roles) and 6 (one source of reference data: `data/catalog.py`, `run_data_usage`, the report's Data sources section). Implemented in `src/nexus_agent/governance/`: a kill switch with global, per-agent and per-run scopes (environment variable, in-process store, and a Postgres `kill_switch` table read by `compile_with_postgres` runs and the webapp, failing closed); per-agent policies enforced on every node's output before it enters run state; data-URI validation on every step; a `governance_audit` trail; and admin-token-protected webapp endpoints. Reason: Article III, Section 2's routing and Article VI's evidence rules were enforced only by each agent's own code; nothing stopped a faulty agent from exceeding its role, and nothing let an operator stop the system. No Article XII threshold changes. Affects Core Principle on traceability (Article II) and Article X, Section 3. | Saurabh Gupta, Infocusp (ratified 2026-12-17) |
| 1.7 | 2026-12-17 | Article III, Section 1 (Spatial Transcriptomics duty as amended in 1.4) and Article VI, Section 2: (1) the Spatial Agent's domains are communities of expression alone (neighbourhood weight 0, previously 0.8 and then 0.2); spatial structure is decided by the shuffled-coordinate control, which any neighbourhood weight let pass on shuffled tissue (at 0.2: 5 of 63 development and 3 of 48 held-out runs; at 0: none), at the same agreement with published labels (held-out ARI 0.37 against 0.38). Chosen on a development split by a rule recorded beforehand (`scripts/calibrate_niches.py`, `examples_out/tuning_choices.json`). Analyst's experimental fused domains keep weight 0.2. (2) A niche claim's confidence is a calibrated probability that the call is right (the cell's published label is its niche's majority label): a logistic model of neighbour agreement, centroid margin and niche stability fitted on the development split, replacing neighbour agreement alone, which understated accuracy (MERFISH niches 90%+ pure at 0.35-0.39) and escalated three of four real MERFISH runs. On 16 held-out datasets calibration error fell from 0.23 to 0.12. The calibrated confidence varies little between samples and cannot fall below Critic's veto threshold, so Spatial is no longer vetoed on confidence; Critic's gate on niches is the structure control, which withholds them. No Article XII, Section 6 or 7 threshold changes. Affects Core Principles 1 and 4 (Article II). | Saurabh Gupta, Infocusp (ratified 2026-12-17) |
| 1.8 | 2026-12-17 | Prompted by whole-run nulls in which only sequencing depth varied, 7 of 14 of which passed the Critic. (1) Article III, Section 1 (Critic duties): both structure tests compare with controls matched for sequencing depth; now 0 of 66 such runs pass. (2) Article IV, Section 3: a vetoed agent retries with a more cautious method, and a retry that changes nothing escalates, because retries had repeated the same calculation and never recovered a run (now 10 of 17 do); marker-based cell-type calls below 0.4 are withheld individually and counted in the report. (3) Article XII, Section 10: enrichment is weighted for detection with one correction per run, and g:Profiler, which cannot be weighted this way, is removed; function-free gene lists resembling real markers were called enriched 31% of the time, now 2%. (4) Article XII, Section 5: a citation also needs one sentence naming the claim's subject and one of its evidence genes, with a similarity threshold calibrated per embedding model, because 0.75 alone cited every mismatched claim; 10% of mismatched cell-type claims are still cited. Known limits: the structure-test settings were revised after results from every dataset had been seen, and the confidence gate in practice vetoes only the Analyst. No Article XII, Section 6 or 7 threshold changes. Affects Core Principles 1, 4 and 6 (Article II) and founding weakness 1 (Article I, Section 3). Measurements: ROADMAP.md, Supplementary Note 10. | Saurabh Gupta, Infocusp |

Versions 1.4 to 1.8 were ratified together on 2026-12-17. Where their entries
differ, the later one and the Articles above govern: the spatial features of
1.4 and 1.5 were replaced in 1.7, and the enrichment test, the use of
g:Profiler and the random-list result of 1.5 in 1.8.

---

*This document governs the design and behavior of the NEXUS-Agent framework.
Implementation specifications, agent prompts, and technical architecture
documents are subordinate to it and must be revised if found in conflict.*
