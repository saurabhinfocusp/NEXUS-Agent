# NEXUS-Agent

**Next-Generation Explainable Unified Spatial-Agent**
Infocusp · Lead: Saurabh Gupta

A unified, explainable, multi-agent AI system that executes the complete
spatial biology analysis pipeline — from raw histology/multiplex images and
spatial sequencing data to an evidence-backed, human-verifiable biological
report.

- [CONSTITUTION.md](CONSTITUTION.md) — the project's founding charter:
  mission, agent architecture, evidentiary standards, and the technical
  reference spec every implementation decision is bound by.
- [ROADMAP.md](ROADMAP.md) — the phase-by-phase work plan derived from the
  Constitution, with implementation steps and exit criteria per phase.
  **Current status: Phases 0–5 implemented** (see ROADMAP.md's per-phase
  status notes for what's real vs. disclosed scope reductions).

## Architecture at a glance

A LangGraph `StateGraph` routes work between seven specialist agents —
Coordinator, QC, Vision, Analyst, Spatial Transcriptomics, Biology
(Enrichment), Critic/XAI — communicating via schema-validated messages over
a Redis Streams bus, with every biological claim in the final report
required to carry a visual attribution map, a feature-importance score,
and/or a literature citation (see Constitution Art. III and VI). QC runs
first as a raw-data quality gate (Scanpy/scikit-image metrics), ahead of
Vision/Analyst, and escalates straight to human review on failure rather
than passing a claim through Critic. Spatial Transcriptomics and Biology
are optional specialists that run after Analyst — spatial-neighborhood
biology via Squidpy, and gene-set/pathway enrichment via gseapy (Enrichr) and
STRING — and, like Vision/Analyst, their claims are always reviewed by
Critic before reaching the report. Critic generates that evidence for real
(Grad-CAM++, SHAP, a pgvector-backed RAG literature layer) and persists it
independently of the report; a FastAPI reviewer surface lets an expert
correct a claim, which feeds a real PEFT/LoRA fine-tuning loop gated by a
promotion regression-check before a new checkpoint ever reaches a live
prediction. Full architectural and constitutional detail lives in the two
docs linked above; this README only covers running what's built so far.

## Quickstart

```bash
# 1. Create the conda environment (installs the project in editable mode,
#    including the Phase 3 model stack -- torch/torchvision from the CPU
#    wheel index, cellpose, scanpy, squidpy -- plus the Phase 4/5 XAI and
#    learning-loop stack: shap, sentence-transformers, scikit-learn,
#    pgvector, peft, fastapi, uvicorn. ~3GB total including first-run
#    model weight downloads.)
conda env create -f environment.yml
conda activate nexus-agent
which python   # must point into .../envs/nexus-agent -- a base-env pytest
               # fails at import time (no psycopg/peft)

# 2. Bring up local infra: Postgres (with the pgvector extension, for
#    Phase 4's RAG literature index), Redis, MinIO (S3-compatible storage)
cp .env.example .env   # adjust if needed
docker compose up -d

# 3. Run the tests
pytest tests/ -m "not integration" -q   # fast tests (no Docker, no model weights)
pytest tests/ -m integration            # integration tests: Docker + real
                                         # CellPose/OmiCLIP inference + a one-time
                                         # ~27MB dataset fetch for the AJI
                                         # benchmark (test_aji_benchmark.py
                                         # alone takes ~15-20 min on CPU) +
                                         # Postgres/pgvector-backed XAI
                                         # evidence, correction/fine-tune,
                                         # and dashboard tests.
```

**The morphology encoder's weights.** Vision embeds cells with OmiCLIP by
default, and the first real-path run (an integration test or a webapp
upload) downloads its pinned 7.7 GB checkpoint from Hugging Face. If that
download stalls, or you already have the file, point `.env` at it so it's
never fetched again:

```bash
OMICLIP_CHECKPOINT_PATH=/path/to/omiclip/checkpoint.pt
```

`VISION_EMBEDDER=vgg16` (or `dinov2`) switches to an encoder with a much
smaller download.

**Running the fast suite the way CI does.** CI
(`.github/workflows/tests.yml`) runs only the fast suite, with no Postgres,
MinIO or Redis. A fast test that quietly reaches your running
`docker compose` passes locally and fails there, so check with the
services pointed at a closed port:

```bash
POSTGRES_PORT=1 MINIO_ENDPOINT=http://127.0.0.1:1 REDIS_PORT=1 pytest tests/ -m "not integration" -q
```

A single test runs the usual way, e.g.
`pytest tests/test_critic.py::test_veto_below_threshold -q`.

**Integration tests share your dev database.** They run against the same
Postgres the webapp uses, and leave it as they found it: code that reads
a whole table (dashboards, RAG retrieval, the fine-tune cycle) is tested
against private per-test copies (`tests/_isolated_schema.py`), and tests
that write learning-loop rows delete them afterwards
(`tests/_learning_db.py`). New integration tests should do the same rather
than empty a shared table.

## Example datasets

`scripts/run_example.py` runs the real pipeline on an example dataset,
prints each agent's step and the verdict, and writes the HTML report to
`examples_out/`. Infra must be up (`docker compose up -d`); the first run
also loads OmiCLIP (see Quickstart).

```bash
conda activate nexus-agent

# Synthetic image (4 nuclei) + matching 4-cell expression: the full fused
# path, Vision -> Analyst -> Critic. No download. ~3 min on CPU.
python scripts/run_example.py synthetic

# A real fluorescence-nuclei image from the bundled DSB2018 set (image only:
# CellPose segmentation + OmiCLIP embedding, no claims so no report). ~1.5 min.
python scripts/run_example.py dsb2018 --image-index 0

# A real public spatial dataset, downloaded by Squidpy on first use into
# data/anndata/ (expression only). seqfish is 32 MB; also merfish,
# slideseqv2, visium_hne_adata, visium_fluo_adata.
# --spatial adds niches (spatial domains), their markers, stability,
# neighbours, ligand-receptor signalling, Moran's I and a map;
# --enrichment adds per-niche pathway enrichment (Enrichr libraries,
# STRING: needs network). ~3-4 min.
python scripts/run_example.py squidpy merfish --spatial --enrichment

# --tissue picks the candidate cell types for annotation and turns on the
# cell-type plausibility check (the bundled brain datasets set it
# themselves); --species overrides detection from gene-symbol case.
python scripts/run_example.py squidpy seqfish --spatial --enrichment --tissue intestine

# Any local .h5ad with obsm["spatial"], e.g. a HEST-1k sample's
# expression. HEST is gated: accept its terms on Hugging Face and export
# HUGGING_FACE_HUB_TOKEN first (see the download script's docstring).
python scripts/download_hest_sample.py TENX95
python scripts/run_example.py h5ad hest_data/st/TENX95.h5ad --spatial
```

Expression data is randomly subsampled to `--max-cells` (default 2000;
`0` keeps everything) to keep CPU run time to minutes.

**Expression-only is the recommended path.** Analyst fuses an image with
expression in two cases: Vision's segmented cells *are* the expression
rows, 1:1, or a Visium-family `.h5ad` keeps Space Ranger's scale factors,
so Vision embeds the image patch under each spot (`vision/spots.py`).
Other image+expression pairs stop with a cell-count/alignment error: a
slide has thousands of nuclei against a few thousand spots, and this
pipeline does not register the two (Art. XII §1). Fused claims are
experimental and always provisional: the default fusion network is
untrained, and no pretrained base has been validated for deployment.
Image-only runs (DSB2018) and expression-only runs (Squidpy, HEST
`.h5ad`) both work.

**What an expression-only report contains.** Expression-only runs no
longer stop at per-cell placeholders:

- *Cell types* (Analyst): expression clusters named from canonical marker
  scores (`analysis/annotation.py`, marker list in
  `analysis/cell_markers.json`), provisional because single-modality.
- *Niches* (Spatial): spatial domains from expression plus neighbourhood
  expression, the count chosen from the data, each with markers, bootstrap
  stability, neighbouring niches, composition and signalling, checked
  against a shuffled-coordinate control. Multi-section samples (MERFISH's
  12 slices) get one spatial graph per section.
- *Pathways* (Biology): per niche, from the niche's stable markers, against
  the genes the sample measured (not the whole genome), species-aware, FDR
  < 0.05 only. Confidence is how reliably the evidence genes reproduce, not
  `1 - p`. A targeted panel often has no significant pathway; the report
  says so instead of listing panel-design artefacts.
- *Critic's plausibility flags* (disease/drug-named pathways, cell types
  the tissue can't contain, small or unstable niches, niches no more
  coherent than shuffled ones) and the run's *limitations*.

The report leads with a summary, flags, the map and one card per niche,
with downloadable CSVs; the per-claim evidence is collapsed below.

**Benchmarks.** `scripts/run_benchmark.py` scores the niche and cell-type
analysis on the five Squidpy datasets against their published labels,
beside the previous method (no network or infra needed, ~2 min):

```bash
python scripts/run_benchmark.py --output examples_out/benchmark.json
```

At 2,000 cells per dataset (seed 0): marker annotation names 71% of
MERFISH cells, 87% of them matching Moffitt et al.'s published classes;
niches are stable under resampling (bootstrap ARI 0.81-0.99) and clearly
more coherent than on shuffled coordinates on every dataset (e.g. Visium
H&E 0.85 vs 0.28). Agreement of niches with published region labels stays
modest (ARI 0.20-0.30 on Visium), and annotation coverage is low on
Slide-seqV2 (18%) and seqFISH's embryo (31%, whose cell types the marker
list mostly lacks) -- see ROADMAP.md's known open work.

The segmentation benchmark scores CellPose against
DSB2018's ground-truth masks (aggregated Jaccard index; ~15-20 min on CPU
for 3 images):

```bash
python -c "from nexus_agent.benchmark.aji import run_aji_benchmark; print(run_aji_benchmark('data/benchmark', n_images=3)['mean_aji'])"
```

## Upload-and-view webapp

A small FastAPI + vanilla-JS frontend (`src/nexus_agent/webapp/`) lets you
submit a sample and watch it move through the real pipeline from a
browser, instead of invoking the graph from Python. It composes the
reviewer API (below) under the same origin at `/review/*`.

```bash
# 1. Local infra must be up first (see Quickstart) -- Postgres for run
#    tracking/corrections/escalations, MinIO for the uploaded image and
#    expression file.
docker compose up -d   # falls back to `docker-compose up -d` if your
                        # environment only has the v1 binary

# 2. Launch the app
conda activate nexus-agent
uvicorn nexus_agent.webapp.api:app --reload --host 127.0.0.1 --port 8420
```

Open `http://127.0.0.1:8420` in a browser. Running inside VS Code (locally
or over a remote/SSH/Codespaces connection)? Use its port forwarding
instead of a plain browser tab:

- VS Code usually auto-detects the listening port and offers an "Open in
  Browser" toast — click it, or
- open the **Ports** panel (**PORTS** tab next to Terminal, or
  `Ctrl+Shift+P` → "Ports: Focus on Ports View"), click **Forward a
  Port**, enter `8420`, then click the 🌐 icon on that row to open it.

A run with an image takes several minutes to reach `done` — real CellPose +
OmiCLIP inference on CPU, not a hang; an expression-only run of a few
thousand cells takes seconds to a minute. The page polls in the background
so there's no need to keep it in the foreground. While a real run is in
progress, don't edit `.py` files under `--reload`: the reloader waits for
the run to finish before restarting, and the server answers nothing
(including that run's own status polling) until it does.

Only the expression data is required, and expression-only (no Vision,
no fusion) is the recommended run. An image is used only when its segmented cells match the expression
rows 1:1 (see [Example datasets](#example-datasets) for why); public paired
data such as a HEST-1k sample doesn't, so run those with
`scripts/run_example.py` instead.

Large files are uploaded in 16 MB chunks, four at a time, each verified by
its SHA-256 checksum. An interrupted upload resumes from the chunks still missing
(submit the same files again, also after a reload), and a file the server
already holds (a reference reused across runs) isn't sent again. An `.h5ad`
is stored exactly as uploaded and inspected without loading its matrix.
Partial uploads are kept in `UPLOAD_STAGING_DIR` for
`UPLOAD_STAGING_MAX_AGE_HOURS`; with several webapp replicas, that
directory must be shared. Over plain HTTP on an address other than
localhost the browser has no WebCrypto, so the page falls back to a single
request.

An optional labelled reference (`.h5ad`/`.loom` with a cell-type column)
types cells by label transfer, or deconvolves spot data into cell-type
proportions, instead of using marker lists. Name its label column or leave
it blank to detect it; the server checks the column and the shared genes
before queueing, so a wrong reference fails at upload. A reference applies
only to expression-only runs, and an upload with both is refused.

The expression file isn't limited to `.h5ad`: `.loom`, a 10x Genomics
`.h5` feature-barcode matrix, a zipped/tarred 10x mtx bundle, or
`matrix.mtx` + `barcodes.tsv` + `features.tsv` (each optionally `.gz`)
selected together in the browser with no zipping step (the file picker's
multi-select) are all accepted and converted to the same `AnnData` shape
(`webapp/uploads.py::read_expression_upload`). A Bruker CosMx SMI export
is read from its AtoMx flat files (`*_exprMat_file.csv`,
`*_metadata_file.csv`, `*_fov_positions_file.csv`, gzipped or not),
selected together or zipped (`data/cosmx.py::read_cosmx`): control probes
are dropped from the matrix and kept as per-cell QC counts, and pixel
coordinates are converted to microns. A 10x Genomics Xenium run is read
from its output folder's `cell_feature_matrix.h5` + `cells.csv.gz` (or
`cells.parquet`), and a Vizgen MERSCOPE export from `cell_by_gene.csv` +
`cell_metadata.csv`, likewise selected together or zipped
(`data/native_formats.py`). The matrix alone is refused for these
platforms, since without the cell table its cells have no positions.
Either the image or a
single expression file can also be plain-gzipped on its own (e.g.
`image.tiff.gz`, `expression.h5ad.gz`) -- it's decompressed automatically
before the usual extension-based dispatch. Seurat/SingleCellExperiment
`.rds` objects aren't read directly — R's native serialization needs a
real R+Bioconductor runtime to parse reliably, which this project doesn't
otherwise depend on. Convert on the R side first, e.g.
`SeuratDisk::SaveH5Seurat()` + `Convert(dest = "h5ad")`, or
`sceasy::convertFormat(obj, from = "seurat", to = "anndata")`, then upload
the resulting `.h5ad`. A 10x Genomics Loupe `.cloupe` file can't be read
at all -- unlike `.rds`, its format is proprietary and undocumented with
no reader anywhere outside 10x's own Loupe Browser to build on. Upload
the `*_feature_bc_matrix.h5` or mtx bundle it was generated from instead
(both already supported).

## Reviewer API (Phase 5)

Corrections and the human-escalation queue are served as a FastAPI app —
mounted at `/review/*` under the webapp above, or standalone:

```bash
uvicorn nexus_agent.review.api:app --reload
```

- `GET /escalations` / `POST /escalations/{id}/resolve` — the human-review
  queue Critic escalates low-confidence/contradictory results into.
- `POST /corrections` / `GET /corrections` — an expert correcting a
  cell-type label, spatial-domain call, or interpretation (Art. VII §1);
  these feed `learning/lora_finetune.py`'s fine-tune loop.
- `GET /metrics` — Prometheus exposition of veto rate, correction-rate
  trend, latency, and confidence distribution per agent (Art. XII §8).

Reports carry no citations until a literature corpus is built (the report
says so). This samples NLM's PubMed baseline (about 20 minutes and 5 GB of
downloads, deleted as they are read), embeds ~33,000 abstracts and loads them:

```bash
python scripts/build_literature_corpus.py --device cuda
```

## Running a task

There's no CLI yet — the graph is invoked directly from Python. This runs
the full Coordinator → Vision → Analyst → Critic pipeline in-process, with
no persistence (use `compile_with_postgres` instead of `compile_with_memory`
to persist run state and inspect it afterward via `graph.get_state_history`):

```python
import uuid

from nexus_agent.graph.build import compile_with_memory
from nexus_agent.shared.schemas import AnalyticalGoal

graph = compile_with_memory()

run_id = uuid.uuid4()
initial_state = {
    "run_id": run_id,
    "task_id": uuid.uuid4(),
    "trace_id": uuid.uuid4(),
    # "modalities" drives Coordinator's subtask plan: both -> Vision then
    # Analyst; a single modality skips the agent that has nothing to do.
    "goal": AnalyticalGoal(sample_id="sample-1", modalities=["image", "expression"]),
    "history": [],
    "verdict": None,
    "force_verdict": None,
}

result = graph.invoke(initial_state, config={"configurable": {"thread_id": str(run_id)}})

print(result["verdict"])  # Verdict.PASS, .VETO, or .ESCALATE
for message in result["history"]:
    print(f"{message.from_agent} -> {message.to_agent} (confidence={message.confidence}): {message.payload}")

# Save the report locally: report.md (readable in any Markdown preview),
# map.png, the per-cell/marker/pathway/interaction tables and evidence.csv
# as CSVs, and report.html.
from nexus_agent.report.export import save_report

save_report(result, "examples_out/reports/sample-1")
```

To type cells against a labelled reference instead of the built-in marker
list, upload one (single-cell or single-cell-resolution spatial `AnnData`
with a cell-type column) and name it in the goal. Analyst transfers labels
when one row of the sample is a cell (Xenium, MERFISH) and deconvolves
spot proportions when it is a spot or bin (Visium, Visium HD); see
`analysis/reference.py`. Set `resolution="cell"` or `"spot"` to override
the detection.

```python
from nexus_agent.data.object_store import put_anndata

reference_uri = put_anndata("references/mouse_brain.h5ad", reference_adata)
goal = AnalyticalGoal(
    sample_id="sample-1",
    modalities=["expression"],
    tissue="brain",
    reference_uri=reference_uri,
    reference_label_key="cell_type",  # the reference's obs column
)
```

Every agent's contract is real (schema-validated `MessageEnvelope`s, a
Vision output matching Art. XII §2, Critic applying real confidence
thresholds), and as of Phase 3, Vision/Analyst run *real* model inference
too -- but only if you point the state at real data. Add `image_uri`/
`expression_uri` (object-store references, uploaded via
`nexus_agent.data.object_store.put_array`/`put_anndata`) to `initial_state`
and Vision will actually segment with CellPose and embed with OmiCLIP (or
the encoder `VISION_EMBEDDER` selects), and
Analyst will actually fuse via the graph transformer, instead of emitting
the single-synthetic-cell stub shown above. See
[tests/test_graph_real_pipeline.py](tests/test_graph_real_pipeline.py) for
a complete example.

`AnalyticalGoal` also takes `run_spatial_analysis`/`run_enrichment_analysis`
(both default `False`) to opt into the Spatial Transcriptomics and Biology
(Enrichment) agents; both require `"expression"` in `modalities` and run
after Analyst, before Critic. QC runs automatically whenever `image_uri`/
`expression_uri` is set — no flag needed — and a `qc_verdict` of `"fail"`
routes the run straight to human review, skipping Vision/Analyst/Critic
entirely for that run.

On that real-pipeline path, Critic also generates Art. VI evidence (a
Grad-CAM++ heatmap, a SHAP gene-importance ranking once a Phase 5 checkpoint
has been promoted, and a RAG literature citation or an honest
"no supporting literature retrieved" flag) for every claim, persists it
independently of the report (`nexus_agent.xai.claims_evidence.
fetch_evidence_bundle`), and the graph's `report` node renders a
confidence-weighted HTML report into `result["report_html"]`. Cell typing
itself starts out `None` (Phase 3's placeholder) until at least one Phase 5
correction has gone through a fine-tuning cycle and been promoted — after
that, Analyst predicts from the latest promoted checkpoint automatically.

## Repo layout

```
src/nexus_agent/
├── shared/     # MessageEnvelope + AnalyticalGoal schemas, versioning, env config
├── bus/        # Redis Streams client — validates before publishing
├── data/       # SpatialData container, S3 object store client, provenance writer
├── agents/     # Coordinator, QC, Vision, Analyst, Spatial Transcriptomics,
│               # Biology (Enrichment), Critic — contracts + node logic
│               # (Art. III §1; Spatial/Biology/QC are Art. III §4 extensions)
├── vision/     # CellPose segmentation, OmiCLIP (default)/VGG16/DINOv2
│               # embedding (Art. XII §2)
├── analyst/    # Scanpy/Squidpy ingestion, graph-transformer fusion (Art. XII §3)
├── benchmark/  # Segmentation AJI metric + DSB2018 demo benchmark harness,
│               # governance benchmark (catch rate, false alarms, calibration)
├── xai/        # Grad-CAM++/attention rollout, SHAP, RAG literature layer,
│               # evidence store, explainability coverage metric (Art. VI)
├── report/     # Confidence-weighted report rendering (Art. VI §2)
├── review/     # FastAPI correction + escalation queue API (Art. VII §1, §3)
├── learning/   # Cell-type head, PEFT/LoRA fine-tune loop, promotion gate,
│               # feedback-value reporting (Art. VII §2/§4, Art. XII §6)
├── metrics/    # Veto-rate/latency/confidence dashboards (Art. XII §8)
├── graph/      # LangGraph StateGraph assembly and routing
├── llm/        # Optional, off by default: question intake + a report narrative
│               # whose sentences must cite the findings they name
└── webapp/     # Upload-and-view frontend: FastAPI app + static/ (HTML/CSS/JS,
                # no build step), mounts review/api.py at /review/*
tests/          # pytest; integration tests marked `@pytest.mark.integration`
db/schema.sql   # Postgres init script: provenance_log, correction_log,
                # literature_chunks, xai_evidence, message_log,
                # escalation_queue, finetune_runs, pipeline_runs
docker-compose.yml  # Postgres (pgvector/pgvector:pg16), Redis, MinIO
```

## Status

Phases 0-5 are implemented. Phases 0-3: a working agent graph —
Postgres-backed checkpointing, a validated message bus, real per-agent
contracts and procedural logic, and a real (if CPU-scoped — OmiCLIP
default since Constitution v1.3, StarDist deferred; see
[ROADMAP.md](ROADMAP.md)'s Phase 3 scope notes)
Vision/Analyst model stack producing 128-dim fused per-cell representations
with provenance intact. A real AJI benchmark (0.791 mean, DSB2018 demo
data) proves the validation harness, though full Art. VIII multi-platform
coverage remains open.

Phase 4: real Grad-CAM++, SHAP, and a pgvector-backed RAG literature layer
(PubMed abstracts, built locally; a citation needs one sentence naming the
call and a gene it rests on) generate Art. VI evidence for every claim, stored independently
of a confidence-weighted rendered report; explainability coverage measured
100% on a real end-to-end run. The ViT/attention-rollout path is wired but
not functional against the real DINOv2 checkpoint (disclosed in
[ROADMAP.md](ROADMAP.md) — its fused attention kernel never exposes
softmax weights to hook).

Phase 5: a real PEFT/LoRA fine-tuning loop, gated by a promotion regression
check, was verified end-to-end in this session — a correction submitted
through the reviewer API is genuinely reflected in a subsequent prediction
after a fine-tuning cycle, not just logged. See
[ROADMAP.md](ROADMAP.md)'s Phase 5 status note for a real bug this
verification found and fixed (the fusion transformer's base needed a fixed
seed to be reproducible across runs) and for the disclosed scope of the
LoRA implementation itself.

## Licence

MIT; see [LICENSE](LICENSE). Copyright (c) 2026 Infocusp.
