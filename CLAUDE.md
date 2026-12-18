# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

NEXUS-Agent is a multi-agent spatial biology analysis pipeline (histology
image + spatial expression data in, evidence-backed biological report out).
[CONSTITUTION.md](CONSTITUTION.md) is the binding design spec — when a
choice in this codebase looks unusual, check there before "fixing" it.
[ROADMAP.md](ROADMAP.md) tracks what's real vs. disclosed scope reduction
per phase; Phases 0-5 are implemented, and its "Post-Phase-5 additions"
section covers what landed afterwards (QC/Spatial/Biology agents, the
webapp, CI) plus the list of known open work.

## Commands

```bash
# Environment (installs the project editable + the Phase 3 model stack).
# torch/torchvision are pulled from PyTorch's CPU wheel index FIRST inside
# environment.yml's single `pip:` block -- installing the project without
# that ordering pulls PyPI's default CUDA-bundled torch wheel instead.
conda env create -f environment.yml
conda activate nexus-agent

# Local infra: Postgres+pgvector, Redis, MinIO
cp .env.example .env
docker compose up -d

# Fast tests (no Docker, no model weights)
pytest tests/ -m "not integration" -q

# Integration tests (Docker + real CellPose/VGG16 inference + Postgres/pgvector)
pytest tests/ -m integration

# Single test
pytest tests/test_critic.py::test_veto_below_threshold -q

# Upload-and-view webapp (FastAPI + static frontend, one origin)
uvicorn nexus_agent.webapp.api:app --reload

# Reviewer API standalone (escalations/corrections/metrics; also mounted
# at /review under the webapp above)
uvicorn nexus_agent.review.api:app --reload

# Score niches/cell-type annotation against the Squidpy datasets' published
# labels, beside the previous method (no infra or network needed)
python scripts/run_benchmark.py --output examples_out/benchmark.json

# Download more public datasets (Allen MERFISH, Xenium, Visium, Targeted
# Visium, CosMx, and 22 Slide-seqV2/MERFISH/Visium sets from CELLxGENE
# Discover, 14 of them labelled; no account needed) into data/anndata/, then
# compare the system
# against baselines on all of them (A-C need no infra; --end-to-end needs
# docker compose and takes ~5 min per dataset)
python scripts/fetch_platform_datasets.py
python scripts/run_comparison.py --platforms --end-to-end --output examples_out/comparison.json
# (--end-to-end also saves each run's report.md + map + CSVs + HTML to
# examples_out/reports/<dataset>/ via report/export.py::save_report, then
# deletes that run's rows from the shared Postgres -- message_log,
# xai_evidence, escalation_queue, ... (comparison.py::BENCHMARK_RUN_TABLES;
# never governance_audit) -- unless --keep-db-rows)
# Image + expression on Visium-family sets (spot-level Vision; OmiCLIP on
# NEXUS_DEVICE): --image adds the registered tissue image to D, experiment M
# compares niches from expression, morphology and both. D runs seed 0 only
# unless --e2e-seeds is given; the graph is deterministic, so extra seeds
# change a run only when the dataset is subsampled (> --max-cells)
NEXUS_DEVICE=cuda python scripts/run_comparison.py visium_hne_adata --experiments DM --end-to-end --image

# Reference-based cell typing (label transfer, deconvolution) against
# published labels and pseudo-spots; --scvi adds scANVI and Stereoscope
python scripts/run_reference_benchmark.py --scvi --output examples_out/reference_benchmark.json

# Reliability plot: is a cell-type claim's confidence the chance it's right?
python scripts/plot_calibration.py --output examples_out/calibration.png

# Literature corpus Critic cites from (samples NLM's PubMed baseline; without
# it reports say no claim was checked), then the mismatched-claim test that
# calibrates the citation threshold
python scripts/build_literature_corpus.py --device cuda
python scripts/eval_literature_support.py

# Null ladder for the two structure tests (choose on dev, then the rest)
python scripts/tune_null_tests.py --split dev --output examples_out/null_tests_dev.json

# Pretrain the fusion network on prepared HEST-1k data (scripts/prepare_hest.py
# first; GPU) and score its spatial domains against expression alone on the
# 25 labelled image sections. No trained base is deployed: none has beaten
# expression alone (see "One fusion space" below)
python scripts/pretrain_fusion.py --hest data/hest_pretrain --device cuda --output examples_out/fusion_hest.pt
python scripts/eval_fusion_domains.py examples_out/fusion_hest.pt --output examples_out/fusion_domains_eval.json

# Fetch one real HEST-1k sample (image + .h5ad) to exercise the real
# pipeline path instead of the synthetic stub (needs a HF token, see the
# script's docstring)
python scripts/download_hest_sample.py TENX95
```

There is no CLI (apart from operator commands: `python -m
nexus_agent.governance` for the kill switch, `python -m nexus_agent.iam` for
principals/tokens, `python -m nexus_agent.jobs.worker` for queue workers,
`scripts/snapshot_reference_data.py` for the data catalog) and no
lint/format tooling configured — the graph is
invoked directly from Python (see README.md's "Running a task") or through
the webapp's HTTP surface.

CI (`.github/workflows/tests.yml`) runs only the fast suite, on pushes to
`main` and on pull requests, with no Postgres/MinIO/Redis. A fast test that
quietly reaches a running local `docker compose` passes on your machine and
fails there; check with
`POSTGRES_PORT=1 MINIO_ENDPOINT=http://127.0.0.1:1 REDIS_PORT=1 pytest tests/ -m "not integration" -q`. The integration suite is never run in CI —
run it locally against `docker compose up -d` before trusting a change to
anything Postgres/S3/model-backed.

Integration tests share the dev Postgres, and much of the code under test
reads whole tables (the dashboards, the fine-tune cycle, the
feedback-value report, RAG retrieval, Analyst's "latest promoted
checkpoint"). So a test must neither empty a shared table nor leave rows
behind. Code that aggregates a whole table runs against private copies
(`tests/_isolated_schema.py::isolated_tables`); a test that writes
learning-loop rows registers them with `tests/_learning_db.py
::seeded_learning_rows` so they're deleted afterwards.

`--reload`'s graceful shutdown waits for in-flight `BackgroundTasks`
before restarting -- editing a `.py` file while a real pipeline run is
executing (`webapp/pipeline_runner.py::run_pipeline_job`, real CPU
inference, can take many minutes) leaves the dev server unresponsive to
all requests, including that run's own status polling, until it finishes
or the process is force-killed. Not a bug, just a real trap when iterating
on `webapp/` against a real upload instead of the fast synthetic-stub path.

## Architecture

### The graph is the source of truth for control flow

`graph/build.py::build_graph()` assembles a LangGraph `StateGraph`:
Coordinator → QC (real path only) → Vision and/or Analyst (per
`subtask_plan`) → Spatial and/or Biology (opt-in) → Critic → `report` /
`human_review` / back to the vetoed agent. All six routers
(`_coordinator_router`, `_qc_router`, `_vision_router`, `_analyst_router`,
`_spatial_router`, `_critic_router`) are plain functions reading
`RunState` — read them before touching routing, rather than inferring flow
from agent code alone:

- Coordinator's edge picks `state["subtask_plan"][0]` — QC whenever a real
  data URI is set, else Vision/Analyst. The stub path never plans QC.
- QC is a raw-data gate, not a claim producer, so it never goes through
  Critic: `qc_verdict == "fail"` routes straight to `human_review`,
  anything else continues to Vision/Analyst.
- Vision's edge goes to Analyst only if Analyst is also in the plan, else
  straight to Critic — Vision and Analyst never both dead-end separately.
- Analyst's edge goes to Spatial, else Biology, else Critic, depending on
  `AnalyticalGoal.run_spatial_analysis`/`run_enrichment_analysis` (both
  default off); Spatial's edge goes to Biology or Critic the same way.
- Critic's edge is the only path from a claim producer to a terminal node:
  `pass` → `report`, `escalate` → `human_review`, `veto` → back to
  Critic's envelope's `to_agent` (the producer it vetoed), never to a
  terminal node directly.
- Critic gates *every* claim producer's latest confidence
  (`critic.py::_review`), not just the message that reached it: the first
  producer in pipeline order in the veto band is the one vetoed, so
  everything downstream reruns. Gating only `history[-1]` let a Spatial
  confidence of 0.22 pass behind Biology's.
- Failed null tests withhold claims
  (`agents/common.py::structure_withheld`): no expression structure (`analysis/structure.py`, parallel analysis with genes permuted
  among cells of similar depth, run by Analyst before normalization) withholds Analyst, Spatial and Biology; no spatial
  structure (`DomainResult.spatially_structured`: coherence above both a plain
  and a depth-matched shuffle), or a single niche, withholds Spatial, and
  Biology then tests expression clusters instead of niches. Withheld
  producers are not gated, get no evidence, and are left out of
  `collect_report_claims`/`findings_context_for`; all withheld → escalate.
  Test with `run_comparison.py --end-to-end --null shuffle_coords,permute_genes,depth_only`;
  `depth_only` is the hard one, so never judge a structure test without it.

Two consequences of that shape that are easy to get wrong:

- `human_review` has two ways in (Critic's `escalate`, QC's `fail`), and
  only the first has Critic's envelope last in `history`. Use
  `graph/build.py::escalated_message` (which follows Critic's
  `reviewed_agent`) rather than indexing `history[-2]`.
- Vetoes are capped: after `agents/critic.py::MAX_VETOES_PER_AGENT` vetoes
  of the same agent in one run, Critic escalates instead. A vetoed agent must
  retry with a *different* method (Analyst: `annotate_cells(broad=True)`;
  Spatial: `COARSE_DOMAIN_RESOLUTION`); a retry with the same confidence
  escalates at once (`_retry_changed_nothing`).
- On the real path a producer with no claims (`common.py::makes_claims`) is
  not gated, and if none has any the run escalates. Calls below
  `CLAIM_CONFIDENCE_FLOOR` are withheld per cell (`withheld_call`) but still
  count in Analyst's gated confidence.

Two nodes (`_report_node`, `_human_review_node`) and the
`_with_message_logging` wrapper around every agent node all gate real work
behind `state.get("image_uri") or state.get("expression_uri")` — the
Phase 0/1 synthetic-stub path (no image/expression URIs) must stay a
pure in-memory no-op so unit tests never need Postgres. When adding a new
node or wrapper that touches Postgres/S3, follow this same gate.

### Agents communicate through graph state, not through the Redis bus

`bus/client.py`'s `MessageBus` validates and publishes `MessageEnvelope`s
to Redis Streams (Constitution Art. XII §4), signed per agent when
`BUS_SIGNING_SECRET` is set. Inter-agent messages flow as `MessageEnvelope`
objects appended to `state["history"]` inside the LangGraph run; with
`BUS_PUBLISH_ENABLED`, `graph/build.py::_publish_to_bus` also mirrors each
real-path message onto `BUS_STREAM` as an outbound event feed -- the graph
never reads it back. Don't assume a message crossing agents implies a
Redis round-trip.

Every agent module under `agents/` (`coordinator.py`, `qc.py`,
`vision.py`, `analyst.py`, `spatial.py`, `biology.py`, `critic.py`)
follows the same shape: a `*_node(state) ->
dict` function returning a partial `RunState` update (LangGraph merges it),
building its outgoing `MessageEnvelope`s via `agents/common.py
::build_envelope`. `agents/common.py` also holds the stub/retry
conventions shared across agents: `is_retry_after_veto` (true when the
immediately preceding message is Critic vetoing this agent) and
`resolve_stub_confidence` (retry-after-veto confidence beats the
test-only `stub_confidence_override`, which only affects the first
attempt).

Analyst, Spatial and Biology are the claim producers
(`agents/critic.py::CLAIM_PRODUCERS`); all three put their claims under
`payload["claims"]` with the claim's id in `cell_id` (Biology reuses that
key for the pathway/term id). Two helpers in `agents/common.py` exist
because reading those claims naively is wrong:

- `latest_message_from(state, agent)` — after a veto the agent's rejected
  first attempt is still in `history`; a forward `next(...)` scan picks up
  the vetoed claims instead of the retry's.
- `evidence_claim_id(agent, raw_id)` — the key a claim's `xai_evidence`
  bundle is stored and fetched under. Analyst ids are used as-is (the
  correction API and `provenance_log` key on them); Spatial's and Biology's
  are prefixed (`spatial:<id>`, `biology:<id>`) because Spatial's per-cell
  ids can equal Analyst's.

Critic builds evidence for every claim producer's latest claims on a
`pass`, not just the message it reviewed, and
`graph/build.py::collect_report_claims` gathers the same set for the
report — keep those two in step, or evidence gets stored under ids the
report never looks up. Heatmap/SHAP apply to Analyst's per-cell claims
only; Spatial/Biology claims get the literature artifact.

### Expression-side statistics live in `analysis/`

Species detection, per-section spatial graphs, markers with bootstrap
stability, spatial domains, panel-aware enrichment, marker-based
annotation, ligand-receptor and Critic's plausibility review are plain
functions in `analysis/`, called by the agents and by
`benchmark/spatial_benchmark.py` alike -- change behaviour there, not by
special-casing an agent, or the benchmark stops measuring what runs.

- Spatial, Biology and expression-only Analyst put their group-level
  results in `payload["analysis"]` / `payload["annotation"]`;
  `report/findings.py` builds the report body from those (plus Critic's
  `payload["plausibility"]`), and collapses per-claim entries below.
- Biology claim ids are `<group>:<term>` (the same term can be enriched in
  several niches); its input is Spatial's niche markers when Spatial ran.
- A multi-section sample is detected by obs column *name*
  (`analysis/sections.py::SECTION_KEY_CANDIDATES`), never from cluster
  labels; `spatial_knn_graph` builds one graph per section.
- Literature support (`xai/literature_rag.py::retrieve_support`) needs one
  sentence naming the claim's subject and one of its evidence genes, plus a
  per-embedder calibrated similarity. Don't fall back to similarity alone: it
  cited every mismatched claim. The loaded corpus decides the embedder.
- Enrichment confidence is bootstrap stability of the term's genes and the
  background is the measured genes the library annotates, with each gene
  weighted by its detection rate (`enrichment.py::enrich_groups`, one FDR per
  run). Judge changes on `by_design["matched"]`: lists drawn from the
  background itself can't fail. Don't
  reintroduce `1 - p` confidence, whole-genome backgrounds or an
  all-measured-genes background: `benchmark/comparison.py`'s random-list
  experiment shows each of them reporting enrichment on noise.
- Spatial domains are Louvain communities, not a chosen-k KMeans
  (silhouette picked 2 domains on MERFISH); `_choose_k` survives only as a
  benchmark baseline. Their features are expression alone
  (`SPATIAL_WEIGHT = 0`): any neighbourhood term let shuffled tissue pass
  the shuffled-coordinate control, which is what decides whether niches
  are spatial. Analyst's fused domains (`analyst/domains.py`) use the same
  clustering over the fused embeddings with neighbourhood weight
  `FUSED_SPATIAL_WEIGHT` (0.2); KMeans remains only without a graph or
  below 3 x `N_NEIGHBORS` cells.
- Settings tuned against published labels (`SPATIAL_WEIGHT`,
  `NICHE_CALIBRATION`, annotation thresholds) are chosen on
  `benchmark/splits.py::DEV` by a rule written into
  `examples_out/tuning_choices.json` *before* the run
  (`scripts/tune_niches.py`, `tune_annotation.py`, `calibrate_niches.py`),
  then scored once on `HELDOUT`. Don't change them by looking at
  held-out or end-to-end results.
- With `AnalyticalGoal.reference_uri`, Analyst types cells from a labelled
  reference (`analysis/reference.py`) instead of markers: label transfer
  when a row is a cell, Poisson-mixture deconvolution when it is a spot
  (`is_spot_based`: Visium-family `uns["platform"]` or spot scale factors).
  Query features are z-scored with the *reference's* gene statistics --
  per-dataset z-scoring cost 10-40 points whenever the cell-type mix
  differed. A spot claim's `cell_type` is its dominant type and
  `composition` its proportions; reference labels skip the marker-list
  plausibility checks. Benchmark: `scripts/run_reference_benchmark.py`.
- `tests/conftest.py` makes OmniPath (ligand-receptor pairs) fail in every
  non-integration test; Enrichr libraries are mocked through
  `analysis.enrichment.fetch_library` (its live fetch,
  `fetch_live_library`, is `lru_cache`d per process and file-locked per
  library: gseapy downloads through one shared `.gmt.tmp` path, and
  concurrent fetches made the losing run skip the library). Biology records
  skipped libraries in `payload["analysis"]["libraries_skipped"]`;
  `run_comparison.py --catalog-mode prefer` reads pinned snapshots instead.
- Terms with more than `MAX_SET_SIZE_IN_LIBRARY` (500) genes *in the
  library* are never tested: capping only the measured members let a small
  panel report ontology parents and root terms ("REACTOME root term").

### Real vs. stub dual path

Most nodes have two code paths selected by whether `image_uri`/
`expression_uri` are set on state: a Phase 0/1 synthetic single-cell stub
(no external calls, what the fast test suite exercises), and the real
path (CellPose segmentation + VGG16 embedding in `vision/`, graph
transformer fusion in `analyst/`, Grad-CAM++/SHAP/RAG evidence in `xai/`).
When changing a node's behavior, check which path a given test is
actually exercising — `tests/test_graph_real_pipeline.py` is the
canonical example of driving the real path end-to-end.

### Postgres tables and who owns them

`db/schema.sql` defines everything Postgres-backed *except* LangGraph's
own checkpoint tables, which `PostgresSaver.setup()` (called inside
`graph/build.py::compile_with_postgres`) migrates itself — don't add
LangGraph state tables to `db/schema.sql`. What's there: `provenance_log`
(per-claim fusion provenance, Phase 4/5), `correction_log` (Phase 5
reviewer corrections, feeds `learning/lora_finetune.py`), `literature_chunks`
(pgvector RAG corpus), `xai_evidence` (Critic's per-claim evidence, stored
independently of rendered report text), `message_log` (dashboard
substrate, written by `_with_message_logging`), `escalation_queue`
(Phase 5 human-review queue), `finetune_runs` (fine-tune/promotion-gate
log), `pipeline_runs` (the webapp's async run tracker and job queue;
`status` can be `halted`), `kill_switch`/`governance_audit`, `principals`,
and `data_catalog`/`run_data_usage`. Tables added later are also created on
first use by `shared/migrations.py`, since `db/schema.sql` only runs on a
fresh volume.

### webapp/ composes three surfaces under one FastAPI origin

`webapp/api.py` is the upload-and-view frontend's backend, and it exists
so the static frontend only ever talks to one server:

1. `POST /api/runs` / `GET /api/runs/{run_id}` — submits a sample, kicks
   the real pipeline off via FastAPI `BackgroundTasks`
   (`webapp/pipeline_runner.py`) since real CPU inference takes minutes
   and must not block the request, and polls `pipeline_runs`
   (`webapp/runs.py`) for status. `pipeline_runs.verdict` is Critic's
   verdict, or `qc_fail` when QC rejected the sample before Critic ran
   (`pipeline_runner.py::summarize_result`); `claims` is Analyst's claims
   only, since it feeds the reviewer-correction form — Spatial/Biology
   findings reach the user through `report_html`.
   The image and a labelled reference are optional (`pipeline_runs.image_uri`
   is NULL for an expression-only run); a reference is checked against the
   expression data at upload (`analysis/reference.py::check_reference`) and
   refused alongside an image, since the fused path never reads it.
   Large files arrive first through `/api/uploads` (`webapp/chunked.py`:
   chunked, checksummed, resumable, content-addressed under
   `uploads/<sha>/blob`) and are named in the run request; both routes go
   through `webapp/inputs.py::prepare_inputs`, which stores an `.h5ad` as
   uploaded and reads it backed -- don't reintroduce parsing and
   re-serializing it (15 s and 7 GB for 705k cells).
2. `GET /api/artifacts/heatmap` — proxies a stored heatmap's `s3://` URI
   into a real `image/png`, since `report/build.py`'s rendered
   `report_html` embeds the raw object-store URI no browser can load;
   `_proxy_heatmap_uris` rewrites those occurrences before the frontend
   ever sees them.
3. `/review/*` — `review/api.py`'s app (escalations, corrections,
   `/metrics`), mounted as a sub-application, unmodified.

The static-file mount (`webapp/static/`: `index.html` + `styles.css` +
`app.js`, no build step) is registered **last** — Starlette matches
routes in registration order, so mounting `/` earlier would swallow every
API route defined after it. `review/api.py::get_metrics` lazily imports
`nexus_agent.metrics.dashboards` and returns 503 if it's not
importable — that module can legitimately not exist yet.

`webapp/uploads.py::read_expression_upload` takes `list[tuple[filename,
bytes]]`, not just an `.h5ad` — a single file dispatches on extension
(`.h5ad`, `.loom`, a 10x `.h5` matrix, or a `.zip`/`.tar`/`.tar.gz`/`.tgz`
archive, itself falling back from "is it a 10x mtx bundle" to "does it
just wrap one recognizable file"), while 2+ files are an imaging platform's native
export when their names say so (`data/native_formats.py::read_native`:
CosMx `*_exprMat_file.csv` + `*_metadata_file.csv` [+ `*_fov_positions_file.csv`],
Xenium `cell_feature_matrix.h5` + `cells.csv.gz`/`cells.parquet`,
MERSCOPE `cell_by_gene.csv` + `cell_metadata.csv`), else a 10x mtx
bundle's loose components (`matrix.mtx`/`barcodes.tsv`/`features.tsv`,
each optionally `.gz`). An archive is checked for a native export before
an mtx folder: a Xenium output folder holds both, and the mtx alone has
no cell positions. `webapp/inputs.py` reads a native export from its
staged paths (a CosMx exprMat is several GB), so the original names are
passed alongside. CosMx and MERSCOPE FOV numbers go to `obs["fov_id"]`,
not `fov`: `fov` is a section key, and FOVs are tiles of one section. Any single file can also be
plain-gzipped (`_maybe_gunzip`, applied before the rest of the dispatch).
`.rds` and `.cloupe` are deliberately rejected with a specific message
pointing at a real conversion path rather than attempted — see that
module's docstring before adding a new format.

Same rationale, applied to pipeline *execution* rather than upload
*format*: the QC and Spatial Transcriptomics agents (`agents/qc.py`,
`agents/spatial.py`) intentionally do not execute FastQC, STARsolo, Cell
Ranger, Seurat, or Giotto. FastQC/STARsolo/Cell Ranger are FASTQ→counts
pipeline tools, and this repo never ingests raw FASTQ (only images and
count matrices/`.h5ad`); Seurat and Giotto are R packages, and the project
has the same deliberate no-R-interop stance that already rejects `.rds`
uploads above. QC and Spatial instead implement the Python-native subset
with real logic: Scanpy `sc.pp.calculate_qc_metrics` + scikit-image
Laplacian-variance/Otsu QC in place of FastQC/STARsolo/Cell Ranger's own
QC output, and Squidpy `nhood_enrichment`/`co_occurrence`/`spatial_autocorr`
in place of Seurat/Giotto's spatial-domain analysis.

The frontend tracks multiple runs independently, not one at a time:
`app.js`'s `pollHandles` map holds one `setInterval` per run ID, each
polling and updating only its own DOM card, and `localStorage` caches
every run's last-known status (`nexus.recentRuns`) so a reload shows
history instantly without re-fetching finished runs. Submitting a new run
never touches another run's polling.

### Config

`shared/config.py::settings` is a single `pydantic-settings` `Settings`
instance, `.env`-backed (see `.env.example`), consumed directly by
whatever module needs a DSN/endpoint — there's no dependency injection
layer. `settings.postgres_dsn` is the assembled connection string used
everywhere Postgres is touched. `settings.nexus_device` (`NEXUS_DEVICE`,
default `cpu`) selects the torch device for Vision's CellPose and
VGG16/DINOv2 inference only — the fusion transformer, the fine-tune loop
and Grad-CAM++ do not read it yet.

### Confidence is measured, and tests need data that deserves to pass

Real-path confidences are computed from the data, not constants: Vision
from CellPose's cell probability (`vision/segmentation.py::
cell_confidences`), Analyst from each cell's silhouette in its
spatial-domain assignment (`analyst/domains.py`) bounded by the cell-type
head's softmax probability, Spatial from a logistic model of neighbour
agreement, centroid margin and niche stability calibrated against
published labels (`analysis/spatial_domains.py::NICHE_CALIBRATION`;
refitting it is `scripts/calibrate_niches.py`'s job, not a hand edit).
Spatial's calibrated confidence never falls below the veto line, so
unstructured niches are withheld by the shuffled-coordinate control
rather than vetoed. A consequence for tests: structureless synthetic data
still scores low on Analyst and is vetoed, then escalated at the veto
cap. A real-path test that expects `pass` needs structured
data (see `tests/test_graph_smoke.py::_spatially_structured_adata`) --
don't "fix" such a failure by loosening the confidence.

### Spot-level Vision

For Visium-family data Vision does not segment: when the expression file
has Space Ranger scale factors (`uns["spatial"][lib]["scalefactors"]`,
kept by `scripts/fetch_platform_datasets.py`) and the spots are at least
`MIN_SPOT_DIAMETER_PX` across in the supplied image, `vision/spots.py`
places each spot in the image (the largest of full-res/hires/lowres scale
that fits), and Vision embeds one patch per spot with `cell_id` = the spot's
obs name and `payload["resolution"]["mode"] == "spots"`. Analyst aligns on
those ids, not row order. Otherwise CellPose runs as before, and fusion
still needs a 1:1 cell count. Vision therefore reads the expression input
(its register entry allows it).

### Morphology encoder: OmiCLIP by default

Vision embeds cells with `vision/embedding.py::get_embedder()`, selected by
`settings.vision_embedder`: OmiCLIP (`vision/omiclip.py`, the default
since Constitution v1.3), VGG16 or DINOv2. OmiCLIP's first use downloads a
pinned 7.7 GB checkpoint, so anything that runs the real Vision path
(integration tests, a webapp upload) pays that once. Fast tests never load
it -- `tests/test_omiclip.py` uses a tiny randomly initialized open_clip
CoCa model instead; `tests/test_omiclip_real.py` (integration) uses the
real weights. Heatmaps must explain the encoder that embedded the cells:
Critic picks Grad-CAM++ on VGG16's conv5_3 or `grad_cam_plusplus_vit` on
OmiCLIP's last block from each cell's `embedding_model_version`.

### One fusion space, identified by id

`agents/analyst.py::active_fusion_base(morphology_model_version)` returns
the fusion transformer, its expression projector and a `space_id`
(`analyst/pretrain.py::fusion_space_id`: fusion base + morphology encoder):
the pretrained base at `settings.fusion_checkpoint_uri` or, by default,
the fixed-seed untrained one. Analyst's fusion, Critic's SHAP and the
fine-tune cycle must all go through it -- embeddings from different bases
*or different encoders* share no coordinate system. The id is written to
each provenance row and each cell-type checkpoint, and a checkpoint from
another space is ignored rather than applied; anything written before ids
existed is `LEGACY_FUSION_SPACE_ID` (fixed seed + VGG16). A pretrained base
records its encoder, and Analyst raises if Vision used a different one.
With a pretrained base, expression features come from its gene-indexed
projector, never from a per-sample PCA.
The fused path is experimental and its claims are always `provisional`,
whichever base is configured, and the report says so (`ActiveFusion.trained`,
Analyst's `payload["fusion"]`). The default stays the fixed-seed base
(`FUSION_CHECKPOINT_URI` unset). Bases pretrained on HEST-1k
(`scripts/pretrain_fusion.py --hest`) beat the neighbour-average baseline
on held-out reconstruction, but their domains matched published labels no
better than expression alone, and their confidence tracked accuracy worse.
Expression-only is the recommended Analyst path. Don't mark fused claims
final, or deploy a base, until a domain benchmark shows it beating
expression alone.

### The LLM layer is optional and cannot make claims

`llm/` (off by default: `LLM_INTAKE_ENABLED`, `LLM_NARRATIVE_ENABLED`)
uses the `anthropic` SDK. Intake only sets the two opt-in analysis flags;
the narrative is written in `_report_node`, after Critic's `pass`, over
claims already in the report, and `llm/narrative.py::verify_narrative`
drops sentences that don't cite the findings they name. Both degrade to
"no LLM" on any failure. Its tests (`tests/test_llm.py`) drive the real
SDK against a mock transport, so they need the `anthropic` package but no
API key or network. Keep new LLM uses inside this pattern: no model output
may become a claim or change a confidence.

### Every node runs inside the governance layer

`build_graph()` wraps every node (seven agents plus `report`/`human_review`)
in `governance/guard.py::governed`: kill-switch check before and after the
step, data-URI validation, then the agent's policy
(`governance/policy.py::POLICIES`: who it may address, which state keys it
may write, whether it may claim) checked on its output *before* LangGraph
merges it. A halt raises `RunHalted`, a breach `GovernanceViolation`; both
stop the run and are audited. Consequences when changing agents:

- A new state key an agent writes, a new `to_agent`, or a new claim
  producer must also be added to its `AgentPolicy`, or the run stops with
  a violation. `tests/test_governance.py` checks policies against
  `CLAIM_PRODUCERS` and `AgentName`.
- The kill-switch store is chosen at compile time: `compile_with_memory`
  reads the process-wide `IN_MEMORY` store (no I/O -- the stub path stays
  infra-free), `compile_with_postgres` reads the `kill_switch` table and
  fails closed if it can't. `NEXUS_KILL_SWITCH=true` halts either.
  Operators: `python -m nexus_agent.governance status|engage|release`, or
  the webapp's `/api/governance/kill-switch` (an admin principal, or
  `GOVERNANCE_ADMIN_TOKEN`).
- Long work inside a node can call `governance.raise_if_halted()` (Vision
  does between segmentation and embedding); otherwise a running node is
  not pre-empted, only its output discarded.
- Tests that engage the in-memory switch must `IN_MEMORY.clear()` after;
  integration tests must use a `run:<uuid>` scope, never `global`, since
  the dev Postgres is shared.

### IAM, run execution and the data catalog

- **People** (`iam/`): `AUTH_MODE=off` (default) makes every request
  `ANONYMOUS_DEV` (admin); `token` requires a bearer token of an active,
  unexpired principal; `oidc` accepts identity-provider JWTs
  (`iam/oidc.py`: JWKS signature, issuer, audience, `exp` required; roles
  via `OIDC_ROLES_CLAIM`/`OIDC_ROLE_MAP`) plus issued `nxa_` tokens. Gate
  new routes with `Depends(require("<role>"))` -- roles nest admin ⊃
  reviewer ⊃ submitter. With auth on, the report's heatmaps are inlined as
  data: URIs (an `<img>` can't send a token).
- **Agents** (`governance/registry.py`): the register is the one place an
  agent's permissions are stated -- `POLICIES`, storage scopes and DB
  grants all derive from it (`governance/data_access.py`). Inside a
  governed step every `data/object_store.py` read/write is checked
  (`ENFORCE_AGENT_STORAGE_SCOPES`, on by default): run inputs the agent
  names plus its prefixes (`{run_id}`-scoped). A denial is audited and
  re-raised when the step ends, even if the agent's own `except` swallowed
  it. A new object-store key an agent reads or writes needs a register
  entry, or real runs stop with a violation. With `AGENT_DB_ROLES=true`,
  modules reached during a step connect through `shared/db.py::connect` as
  the agent's own role (`python -m nexus_agent.governance
  provision-db-roles` creates them from `db_grants`); a new table an agent
  touches needs a grant there. Migrations stay on raw `psycopg.connect`.
- **Tests**: a fake `put_*` must return a key-shaped URI
  (`f"s3://fake/{key}"`), or a later agent's read of it is denied.
- **Runs** (`jobs/`): `create_run` stores the submission's `params`;
  `RUN_EXECUTOR=inprocess` executes in the webapp behind a semaphore,
  `queue` leaves it to workers claiming with `FOR UPDATE SKIP LOCKED`.
  Both heartbeat; stale `running` rows are requeued or failed
  (`recover_stale`). A new `run_pipeline_job` keyword must be added to
  `jobs/queue.py::_PARAM_KEYS` or queued runs silently drop it.
- **Reference data** (`data/catalog.py`): `enrichment.fetch_library`,
  `communication._cellphonedb_pairs` and `annotation._database` (markers)
  read `catalog.pinned(...)` first (`DATA_CATALOG_MODE`; lookups cached
  60 s); usage is recorded once per run through
  `governance.guard.current_step()`, so it only records inside a governed
  node. Critic admits a citation only if its passage is in the pinned
  literature-corpus manifest (`agents/critic.py::_CatalogedCorpus`) and
  reports drops in `payload["data_catalog"]`. Mode `off` must never touch
  Postgres (benchmarks run without infra).
- **Heatmaps** are computed in batches (`xai/gradcam.py::*_batch`, exact:
  neither VGG16 nor the ViT mixes samples), via `critic.py::_batched_heatmaps`.
- **Schema**: add new tables/columns to both `db/schema.sql` and
  `shared/migrations.py::MIGRATIONS` (append-only, `IF NOT EXISTS`); code
  that needs them calls `ensure_schema(dsn)` first.

### Best-effort persistence logs, it doesn't raise

Dashboard/evidence/escalation writes (`_with_message_logging`,
`_human_review_node`, Critic's evidence bundles, QC's plot upload) are
deliberately wrapped so a Postgres/S3 failure never fails the run — but
each one logs a `logger.warning(..., exc_info=True)`. Keep that when adding
another best-effort write; a bare `except Exception: pass` here means a
run silently finishes with missing evidence.
