# NEXUS-Agent Work Plan

**Status:** Phase 0–5 implemented (see per-phase status notes below), plus the post-Phase-5 additions and open-work list further down — derived from [CONSTITUTION.md](CONSTITUTION.md) v1.3
**Team assumption:** small (1–3 generalists), work is mostly sequential with
parallelization called out where it pays off once foundations exist.
**Sizing:** relative effort per task — `S` (days), `M` (~1–2 weeks solo),
`L` (~3+ weeks solo or a natural split-point for a second person).
No calendar dates; re-baseline sizes once the team and stack are fixed.

This plan operationalizes Article XI's five phases plus the Phase 0
scaffolding they all depend on. Article XII is the source of truth for every
concrete parameter below (model choices, schemas, thresholds) — where this
plan sets a number, it is repeating XII, not inventing one. **Any change to a
Section 6/7 threshold is a Constitutional amendment (Art. IX §2), not just an
edit to this file.**

---

## How to use this document

- Work top to bottom; a phase's exit criteria gate the next phase.
- Each phase lists **Constitutional grounding** so a task can always be
  traced back to the Article it satisfies (Art. II Principle 6 applies to
  this project's own process, not just its outputs).
- Checkboxes are implementation steps, not tickets — split further in your
  tracker of choice as needed.
- Update the "Status" line at the top and check off phases as they close.

---

## Phase 0 — Foundations & Scaffolding

*Not an Article XI phase itself, but everything in Phase 1+ needs it. Keep
this phase small — just enough to stop later phases from re-deciding
infrastructure mid-flight.*

**Constitutional grounding:** Art. XII §1 (data standards), §4 (transport),
§8 (infra) — read as prerequisites for Art. III–V.

### Steps

- [x] `S` Repo scaffolding: `src/nexus_agent/{shared,bus,data,graph}` +
      `tests/`. Coordinator/Vision/Analyst/Critic are stub *nodes* inside
      `graph/nodes.py` rather than separate top-level packages for now —
      there's no real per-agent logic yet to justify the split. Revisit the
      package boundary in Phase 1 once each agent gets real implementation
      (model calls, prompts) that warrants its own module.
- [x] `M` LangGraph `StateGraph` skeleton (`graph/build.py`, `graph/state.py`)
      with `PostgresSaver` checkpointing (`MemorySaver` swapped in only for
      fast unit tests) — proves Art. IV §1 (inspectable run state) from day
      one. Verified: `tests/test_graph_postgres.py` confirms a completed
      run's full history is queryable from the checkpointer afterward.
- [x] `M` `MessageEnvelope` pydantic model (`shared/schemas.py`) matching
      Art. XII §4 exactly: `{run_id, task_id, from_agent, to_agent, payload,
      confidence: float[0,1], trace_id, timestamp}`, `confidence` required
      and bounded. Bus validation wired in `bus/client.py::MessageBus.publish`
      — invalid messages raise `EnvelopeRejected` before `XADD`, never
      reaching the stream (Art. III §3 enforcement).
- [x] `S` Redis Streams bus (`bus/client.py`) — local docker-compose instance;
      production topology remains a Phase 5 concern.
- [x] `M` `SpatialData` container (`data/container.py`): binds image + mask +
      `AnnData` under one CRS, plus `check_registration()` (<1 cell diameter,
      15 µm threshold) marking a sample `unregistered` when it fails.
- [x] `S` Object storage convention: MinIO (S3-compatible) service in
      `docker-compose.yml` + connection settings in `shared/config.py` — no
      client wrapper yet, first real consumer is Phase 3+. Postgres tables
      for `provenance_log`/`correction_log` in `db/schema.sql`; `run_state`
      itself is owned by LangGraph's `PostgresSaver.setup()`, not hand-rolled.
- [x] `S` Versioning convention: `shared/versioning.py::stamp()` returns a
      registered `{component, version}` pair, stamped into every stub node's
      envelope payload.

### Exit criteria

- [x] A no-op task can flow: Coordinator → stub Vision → stub Analyst → stub
  Critic → done, with every hop logged as a schema-valid message and the
  full run inspectable from the checkpointer afterward. Also verified the
  `veto` and `escalate` conditional-edge paths (`tests/test_graph_smoke.py`)
  — veto correctly re-routes to the originating agent with the objection
  appended to `payload`, rather than terminating.
- [x] A synthetic sample loads into the `SpatialData` container end-to-end
  with `check_registration()` correctly passing/failing on aligned vs.
  offset coordinates (`tests/test_data_container.py`). Note: this used
  synthetic data, not a real registered slide — the "one real sample"
  version of this criterion is deferred to Phase 3 once real segmentation
  output exists to register against.

**Status: closed.** 19/19 tests passing (`pytest tests/`), Postgres/Redis/
MinIO running via `docker compose up -d`, initial commits on `main`. Ready
to start Phase 1.

---

## Phase 1 — Architecture & Agents

**Constitutional grounding:** Article III (in full).

### Steps

- [x] `M` Coordinator Agent (`agents/coordinator.py`): `AnalyticalGoal`
      (`sample_id`, `modalities`) in, `plan_subtasks()` decomposes it into
      an ordered `subtask_plan` — `[VISION, ANALYST]` / `[VISION]` /
      `[ANALYST]` depending on which modalities were requested. A lookup,
      no domain model weights, per Art. III §1.
- [x] `L` Vision Specialist Agent shell (`agents/vision.py`): output
      contract `VisionCellRecord` matches Art. XII §2 exactly
      (`cell_id, centroid_xy, mask_polygon, embedding_vector[1024],
      embedding_model_version`), pydantic-enforced (embedding vector must
      be exactly 1024-dim). Stub emits one synthetic record — real
      segmentation/encoding is still Phase 3.
- [x] `L` Analyst Agent shell (`agents/analyst.py`): `AnalystClaim`
      contract (`cell_id, cell_type, spatial_domain, confidence,
      provisional`). `provisional` is set from whether Vision ran for this
      task (Art. V §1) — the one piece of Analyst's contract the
      Constitution pins down ahead of Phase 3's real fusion/typing.
- [x] `M` Critic/XAI Agent shell (`agents/critic.py`): real default
      verdict logic — confidence < 0.15 → `escalate`, < 0.4 → `veto`, else
      `pass` — applied to the most recent reviewed message, not a hardcoded
      `pass`. The `force_verdict` test hook still exists but is now an
      override of real logic, not the only logic. XAI artifact generation
      (Grad-CAM++, SHAP) remains Phase 4.
- [x] `M` Veto/escalate contract as conditional graph edges (Art. XII §4)
      — carried over from Phase 0's `graph/build.py`, now driven by
      Critic's real logic above instead of a stub default.
- [x] `S` Art. III §2 enforced at the graph level — carried over from
      Phase 0 (no edge from Vision/Analyst to a terminal node except via
      Critic); still true with the new coordinator/vision conditional
      routing added this phase.
- [x] `S` Confidence field mandatory, non-defaultable — carried over from
      Phase 0's `MessageEnvelope` (`shared/schemas.py`).

### Parallelization note

Once the Coordinator + message contract exist, Vision-shell and
Analyst-shell can be built by two people in parallel — they only share the
schema, not each other's internals. With 1 person, do Coordinator → Critic
→ Vision → Analyst in that order (Critic before the specialists means the
veto contract exists before there's real output to veto, which surfaces
contract bugs early rather than at integration time).

### Exit criteria

- [x] All four agents exist as distinct graph nodes with typed, logged
  contracts; a synthetic (stub-model) run exercises `pass`, `veto`, and
  `escalate` paths at least once each (`tests/test_graph_smoke.py`,
  `tests/test_critic.py`).
- [x] No code path lets Vision or Analyst output reach a "final" state
  without passing through Critic — true for all three subtask-plan shapes
  (both modalities, image-only, expression-only), not just the full
  pipeline.

**Status: closed.** 35/35 tests passing (`pytest tests/`). Coordinator,
Vision, Analyst, Critic now live in `src/nexus_agent/agents/` with real
per-agent contracts and procedural logic; `AnalyticalGoal` lives in
`shared/schemas.py` rather than `agents/coordinator.py` to avoid a
coordinator↔state import cycle (`RunState` needs it as a real, non-deferred
import for LangGraph's schema introspection). Ready to start Phase 2.

---

## Phase 2 — Logic Engine and Error Recovery

**Constitutional grounding:** Article IV.

### Steps

- [x] `S` Full run history reconstructable from the Postgres checkpointer at
      an intermediate point, not just before/after — tested strictly
      between a veto and its retry
      (`tests/test_graph_postgres.py::test_run_history_is_reconstructable_at_a_point_strictly_between_veto_and_retry`).
- [x] `M` Structured `reasoning` field added to Coordinator's and Critic's
      payloads (`agents/coordinator.py`, `agents/critic.py`), persisted as
      part of the already-checkpointed `MessageEnvelope` (Art. IV §2).
- [x] `M` Re-route path hardened with a *real* trigger: `stub_confidence_override`
      (`graph/state.py`) lets a test make Vision/Analyst's first attempt
      genuinely low-confidence, so Critic's actual threshold logic (not the
      `force_verdict` hook) triggers the veto. `is_retry_after_veto`
      (`agents/common.py`) lets the re-routed agent detect it's retrying and
      report higher confidence -- acting on the objection, not just
      receiving it (`tests/test_error_recovery.py`).
- [x] `S` Escalation path terminates at `human_review` node, not a dead end
      — carried over from Phase 0/1, re-verified alongside the above.

### Exit criteria

- [x] A task history is fully reconstructable from the checkpointer at any
  intermediate point, including after a veto/re-route.
- [x] At least one integration test forces a bad intermediate result and
  verifies it never reaches the report un-flagged
  (`tests/test_error_recovery.py::test_genuinely_low_confidence_triggers_real_veto_and_never_reaches_report_unflagged`).

**Status: closed.**

---

## Phase 3 — Multimodal Data Fusion

**Constitutional grounding:** Article V; Art. XII §2–§3; threaded start of
Article VIII (cross-platform validation).

### Steps

- [x] `L` Vision model stack (`vision/segmentation.py`, `vision/embedding.py`):
      CellPose segmentation as default; DINOv2 ViT-L/14 wired but not the
      default (weight download is lazy/opt-in), VGG16 `conv5_3` is the
      *default* embedder on this CPU-only box, zero-padded 512→1024 to
      satisfy the fixed Art. XII §2 contract. **Scope reduction:** StarDist
      is deferred, not installed (TensorFlow-based; not worth the
      disk/dependency weight for a fallback path this phase's dataset
      doesn't exercise) — `stardist_segment()` raises `NotImplementedError`
      pointing here. **Disclosure:** CellPose 4.x itself deprecated the
      separate `cyto3` checkpoint in favor of one unified "Cellpose-SAM"
      model; `model_type="cyto3"` is accepted for spec-compatibility but
      resolves to that same unified (~1.15GB) checkpoint, not a
      standalone cyto3-specific one — noted in `segment_cells()`'s
      docstring rather than silently implied otherwise.
- [x] `M` Ingestion via Scanpy (total-count normalization, `log1p`) and
      Squidpy (spatial k-NN graph, k = 6–15, auto-capped for small inputs)
      in `analyst/ingestion.py`.
- [x] `L` Fusion transformer (`analyst/fusion.py`): node features =
      `concat(morphology_embedding[1024], expression_pca[50])`, spatial
      k-NN edges, 2 transformer layers, 4 attention heads, 128-dim fused
      output (Art. XII §3). **Scope reduction:** hand-rolled PyTorch
      (`nn.TransformerEncoder` with attention masked to the k-NN adjacency)
      instead of `torch_geometric` — see module docstring. Weights are
      randomly initialized (no training data/checkpoint exists yet): this
      proves the architecture is implemented correctly, not that fusion
      *quality* has been validated.
- [x] `M` Provenance pointers (`source_image_region`,
      `source_expression_profile` on every `FusedCellRecord`) written into
      the `provenance_log` table via `data/provenance.py`.
- [x] `S` Single-modality guardrail: `analyst_node` only sets
      `provisional=False` when Vision actually ran and fusion actually
      happened; single-modality claims are `provisional=True`
      (`tests/test_graph_real_pipeline.py::test_expression_only_stays_provisional`).
- [x] `M` Art. VIII validation tracking begun: `benchmark/aji.py` measures
      AJI against real CellPose predictions on StarDist's hosted DSB2018
      demo subset (fluorescence nuclei microscopy, no login). **Measured
      result** (3 images, 2026-08-27): mean AJI = **0.791** (0.726, 0.718,
      0.927) — comfortably above the Art. XII §7 ≥0.60 threshold. This is
      one real number on one platform, not Art. VIII §1's required
      multi-platform coverage (H&E, mIF, IMC, Visium/MERFISH) — DSB2018 is
      none of those. Full cross-platform validation remains open work for
      Phases 4-5.

### Exit criteria

- [x] End-to-end: raw image + expression data in (via `image_uri`/
  `expression_uri`, object-store references per Art. XII §8, not inline
  arrays) → fused 128-dim per-cell representation out, with provenance
  intact and single-modality claims correctly flagged provisional
  (`tests/test_graph_real_pipeline.py`).
- [x] First AJI measurement recorded (0.791 mean, DSB2018 demo subset) —
  real and honestly measured, but on a platform outside Art. VIII §1's
  four named ones; not yet "on a validated platform" in the full sense.

**Status: closed**, with the two scope reductions and the partial (not
full Art. VIII) validation coverage noted above carried forward as open
items for later phases rather than silently resolved.

---

## Phase 4 — Explainability (XAI)

**Constitutional grounding:** Article VI; Art. XII §5.

### Steps

- [x] `M` Grad-CAM++ hooked at the vision backbone's final conv block
      (`xai/gradcam.py::grad_cam_plusplus`, hooked at `Vgg16Embedder`'s
      conv5_3 — the CPU-only *default* embedder, Phase 3), upsampled to
      source-tile resolution via bilinear interpolation. Wired live into
      `agents/critic.py` for every claim with real Vision evidence.
      **Attention rollout (the ViT/DINOv2 path) is wired but not
      functional**: `xai/gradcam.py::attention_rollout` correctly raises a
      disclosed `RuntimeError` against the real `facebookresearch/dinov2`
      hub checkpoint, because that model's `Attention.forward` calls the
      fused `scaled_dot_product_attention` kernel directly and never
      materializes a separate post-softmax attention tensor to hook — there
      is nothing to roll out. Making this real would require monkey-patching
      DINOv2's attention forward pass to compute softmax eagerly; not done
      here. Since DINOv2 isn't the default embedder anyway (Phase 3), this
      doesn't block the default path, but it means the ViT branch of this
      bullet is honestly incomplete, not "done."
- [x] `M` SHAP via `KernelExplainer` over the fusion layer's output
      (`xai/shap_explain.py::shap_gene_importance`), 100 randomly sampled
      background cells per tissue sample (capped to all available cells
      when fewer), top 15 genes retained per claim. Wired live into
      `agents/critic.py`, gated on a Phase 5 promoted classifier existing
      (there's no real decision to explain before that).
- [x] `L` RAG literature layer (`xai/literature_rag.py`): default
      `HashingLiteratureEmbedder` (deterministic `sklearn.HashingVectorizer`,
      disclosed as a keyword-overlap stand-in, not real biomedical
      semantics) plus the named-spec `BioSentenceTransformerEmbedder`
      (`pritamdeka/S-PubMedBert-MS-MARCO`, lazy weight download, not
      default). Vector index is real `pgvector` (`literature_chunks`,
      `docker-compose.yml` now runs `pgvector/pgvector:pg16`), top-k = 5,
      cosine similarity ≥ 0.75 to qualify. Below threshold — or the corpus
      has nothing relevant — the claim is flagged
      `no_supporting_literature_retrieved` (Art. VI §1.3), never silently
      uncited. **Corpus is a small (35-entry) hand-authored starter set**
      (`xai/data/starter_corpus.json`) proving the mechanics end-to-end, not
      a real literature database. **Superseded 2026-12-17**: see "Null tests,
      enrichment, gate and literature" below.
- [x] `S` Confidence-weighted report rendering (`report/build.py`):
      `HIGH_CONFIDENCE_THRESHOLD`/`MEDIUM_CONFIDENCE_THRESHOLD` (new
      engineering values, same disclosure style as `critic.py`'s
      thresholds) drive a `weight_tier` whose visual weight (font-size,
      opacity, font-weight) is baked into `render_report_html`'s own
      per-tier styling, not exposed as a caller-settable parameter — a
      low-confidence entry structurally cannot render at the same weight as
      a high-confidence one (test-asserted, not just eyeballed).
- [x] `M` Auditability (`xai/claims_evidence.py`): heatmaps go to object
      storage, importance scores/citations/confidence/coverage flags go to
      the new `xai_evidence` table, all retrievable via
      `fetch_evidence_bundle(dsn, run_id, claim_id)` independent of report
      generation — verified end-to-end (real Postgres+pgvector, real
      pipeline run) that a claim's full evidence bundle is fetchable without
      touching `report/build.py` at all.
- [x] `S` Explainability coverage metric (`xai/coverage.py::
      explainability_coverage`) measures (queries `xai_evidence`, doesn't
      sample) the share of claims whose `artifacts_present` covers their
      `artifacts_expected`. Measured **1.0 on a real end-to-end run**
      (image+expression pipeline, real Grad-CAM++ heatmap + real RAG
      citation-or-flag; SHAP wasn't in `artifacts_expected` yet on that run
      since no checkpoint had been promoted, so it correctly wasn't counted
      against coverage).

### Exit criteria

- [x] Every claim type in a sample report carries all applicable artifacts
  from Art. VI §1, with confidence visibly differentiated — verified via a
  real end-to-end run against ephemeral Postgres+pgvector and mocked S3
  (Docker isn't available in this sandbox — see verification note below).
- [x] Explainability coverage metric read 100% (`1.0`) on that full run.

**Status: implemented, with the attention-rollout and starter-corpus scope
reductions above carried forward honestly, same as Phase 3's own disclosed
gaps.** 33 new fast tests pass (`pytest tests/ -q -m "not integration"`);
the Postgres/pgvector/object-store-dependent tests are real and correctly
written but skip in this sandbox (no Docker access — `docker compose up -d`
needs a `docker` group membership this session doesn't have). They were,
however, additionally verified for real in this session against an
ephemeral Postgres+pgvector (bundled `pgserver` binaries, TCP mode) and a
mocked S3 (`moto` server) — see the Phase 5 status note below for what that
run confirmed, since it exercised Phase 4 and Phase 5 together end-to-end.

---

## Phase 5 — Evolutionary Learning Loop

**Constitutional grounding:** Article VII; Art. XII §6.

### Steps

- [x] `L` Expert correction interface (`review/correction.py` +
      `review/api.py`): a FastAPI API layer (no rendered frontend at the
      time this phase closed; the upload-and-view webapp added afterwards —
      see "Post-Phase-5 additions" — now drives it from a browser), lets a
      reviewer `POST /corrections` a `{field: cell_type|spatial_domain|
      interpretation, original_value, corrected_value, reviewer, reason,
      tissue_type}` correction. Writes straight into the Phase 0
      `correction_log` table (extended with `task_id`/`field`/
      `tissue_type` columns), not a separate event log.
- [x] `M` Escalation queue consumer (`review/escalation.py` +
      `review/api.py`'s `GET /escalations` / `POST /escalations/{id}/
      resolve`): `graph/build.py`'s `_human_review_node` now persists every
      escalation into a real `escalation_queue` table instead of being a
      terminating no-op edge (gated to the real pipeline so the fast
      stub-path tests never touch Postgres).
- [x] `L` PEFT/LoRA fine-tuning loop (`learning/lora_finetune.py`):
      rank-8 LoRA, through the real `peft` library, genuinely targets the
      fusion transformer's attention layers (`self_attn` as a whole —
      `nn.MultiheadAttention.forward` reads `out_proj` as a raw tensor for
      its fused kernel, never as a submodule call, so naming `out_proj`
      alone would silently produce an adapter that's never exercised;
      `peft`'s own `MultiheadAttention` docstring flags this — the module
      docstring explains this in full). Trigger rule
      (`should_trigger_finetune`): `N ≥ 50` accumulated corrections OR 7
      elapsed days, whichever first. **Disclosed scope reduction**: the
      actual persisted-correction training path (`run_finetune_cycle`)
      does *not* replay corrections through `GraphFusionTransformer` itself
      — only its already-fused 128-dim output is persisted per claim
      (`provenance_log.fused_embedding`), not the raw pre-fusion features —
      so it trains a small downstream `nn.Linear(128,128)` refiner +
      classifier directly (plain Adam, not PEFT) on those persisted pairs.
      The literal "LoRA on the fusion transformer's real attention layers"
      claim is demonstrated for real, separately, in a fast in-memory test
      (`test_lora_targets_real_fusion_transformer_attention`). Both facts
      are stated plainly in `learning/lora_finetune.py`'s docstring.
- [x] `M` Promotion gate (`learning/promotion.py::evaluate_promotion_gate`
      / `promote_checkpoint`): a new checkpoint is promoted only if every
      previously-validated platform's score is within 1 point of the prior
      checkpoint's — missing a previously-validated platform in the new
      scores counts as a failure, not a pass-by-omission.
- [x] `M` Feedback-value benchmarking (`learning/feedback_value.py::
      feedback_value_report`): per-`tissue_type`, `accuracy_before` is `0.0`
      by construction (a correction only exists where the system's original
      output was wrong), `accuracy_after` = the fraction of those same
      corrected cells the *latest promoted* checkpoint now predicts
      correctly — an honest, real, ongoing measure (Art. VII §4), not a
      fabricated global-accuracy number this repo has no held-out ground
      truth to compute.
- [x] `S` Metrics/dashboards (`metrics/dashboards.py`): `veto_rate`,
      `correction_rate_trend`, `latency_by_agent`, `confidence_distribution`
      all query the new `message_log` table (populated once per emitted
      envelope via `graph/build.py`'s `_with_message_logging` wrapper, gated
      to the real pipeline) — measured from a real store, not log-mined.
      `prometheus_exposition` is exposed at `GET /metrics` on the same
      FastAPI app.

### Exit criteria

- [x] **Verified end-to-end in this session, for real**: a correction
  submitted through `review/correction.py`'s interface *is* demonstrably
  reflected in a subsequent, independently-run `analyst_node` prediction
  after a fine-tuning cycle — not just logged. This required fixing one
  real bug discovered while verifying it (see status note below).
- [x] A checkpoint promotion was gated by the regression check with a real
  pass/fail outcome (`evaluate_promotion_gate`, unit-tested on both
  outcomes; exercised for real end-to-end too).

**Status: implemented and verified end-to-end, one real bug found and
fixed along the way.** Docker isn't reachable in this sandbox, so rather
than leave the correction → fine-tune → re-prediction loop merely
unit-tested-in-isolation, this session stood up an ephemeral Postgres (with
`pgvector`, via `pgserver`'s bundled binaries in TCP mode) and a mocked S3
(a local `moto` server) and ran the actual pipeline through it — both were
torn down afterward, nothing was left running.

That run surfaced a genuine architectural gap: `analyst/fusion.py::fuse()`
builds a **freshly random-initialized** `GraphFusionTransformer()` by
default on *every* call (Phase 3's own disclosed status — "no training
data/checkpoint exists yet"). That means the same cell got an unrelated
fused embedding on every pipeline run, so a correction trained against one
run's embedding could never actually improve a later run's prediction for
"the same" cell — only the training-time embedding, which
`feedback_value_report` measured as 100% correct while the live re-run
still failed. Fixed in `agents/analyst.py` (not Phase 3's
`analyst/fusion.py`, which stays untouched and closed) by seeding a fixed
`_fixed_seed_fusion_model()` base instead of the fully-random default —
still an untrained baseline exactly as Phase 3 disclosed, just now a fixed
(if arbitrary) function of its input rather than a new random one per call,
which is what a downstream classifier needs to hold onto a learned
association at all. `agents/critic.py`'s SHAP wiring uses the identical
fixed-seed base so its explanations stay in the same coordinate space the
promoted classifier was trained in. After the fix, the full loop — submit
correction → `run_finetune_cycle` → `promote_checkpoint` → fresh
`analyst_node` run — was re-verified to correctly predict every corrected
cell's corrected label, and `pytest tests/ -q` still shows 78 passed, 32
skipped, 0 failed (fast suite unaffected, no Postgres touched on the stub
path).

---

## Post-Phase-5 additions

*Not Article XI phases. Work that landed after Phase 5 closed, recorded
here so this file stays the place to check what is real. The per-phase
notes above describe the code as it stood when each phase closed and are
not rewritten.*

### Specialist agents (Art. III §4)

Art. III §4 allows specialist agents beyond the original four without an
amendment, provided they respect §§1–3.

- [x] QC agent (`agents/qc.py`): raw-data quality gate ahead of
      Vision/Analyst, planned by Coordinator only when a real data URI is
      set. Scanpy `calculate_qc_metrics` on the expression side,
      Laplacian-variance focus plus Otsu tissue coverage on the image side.
      Not a claim producer, so it does not route through Critic: a `fail`
      verdict goes straight to `human_review`. Thresholds are new
      engineering values, not Article XII numbers.
- [x] Spatial Transcriptomics agent (`agents/spatial.py`), opt-in via
      `AnalyticalGoal.run_spatial_analysis`: Squidpy `nhood_enrichment`,
      `co_occurrence` and Moran's I, emitting per-cell niche claims that
      route through Critic. **Disclosure:** every real-path claim carries
      the same fixed confidence (`SPATIAL_REAL_CLAIM_CONFIDENCE`), not a
      computed one.
- [x] Biology (Enrichment) agent (`agents/biology.py`), opt-in via
      `AnalyticalGoal.run_enrichment_analysis`: Enrichr via `gseapy`,
      g:Profiler, and a STRING REST call, emitting pathway claims that
      route through Critic. Needs network access at run time.
- **Scope reduction (deliberate):** none of these run FastQC, STARsolo,
  Cell Ranger, Seurat or Giotto — the repo ingests no FASTQ and has no R
  interop. See CLAUDE.md for the rationale.

### Upload-and-view webapp

- [x] `webapp/`: FastAPI plus a static frontend on one origin — upload a
      sample, run the real pipeline as a background task, poll
      `pipeline_runs`, view the report, submit corrections through the
      mounted `/review` API. Accepts `.h5ad`, `.loom`, 10x `.h5` and 10x
      mtx bundles (`webapp/uploads.py`).
- **Not done:** the webapp always requests both modalities and has no
  control for the Spatial/Biology flags, and it does not show QC's report
  or plot.

### Device selection

- [x] `settings.nexus_device` (`NEXUS_DEVICE`, default `cpu`) moves
      Vision's CellPose and VGG16/DINOv2 inference to another torch
      device. **Partial:** the fusion transformer, fine-tune loop and
      Grad-CAM++ still run on CPU regardless. Not exercised on a GPU.
- [x] Analyst and Spatial raise an actionable error when the expression
      data has no `obsm["spatial"]` and its row count differs from Vision's
      cell count, instead of failing inside AnnData. This makes the missing
      cross-modal registration explicit; it does not implement it.

### Control-flow and evidence fixes (2026-11-17)

Found by code review, not by a failing run. Each is pinned by
`tests/test_graph_regressions.py` (fast suite, Postgres/S3 monkeypatched).
**Not verified against the integration suite or a real pipeline run.**

- [x] `human_review` recorded Coordinator's plan instead of QC's report
      when QC's `fail` gate bypassed Critic (`graph/build.py::
      escalated_message`).
- [x] A QC-rejected run showed as `done` / `unknown` in the webapp; it now
      stores the verdict `qc_fail`.
- [x] Spatial and Biology claims never reached the report
      (`graph/build.py::collect_report_claims`; `report/build.py` renders
      them as `niche_enrichment` / `pathway_enrichment`).
- [x] With Spatial or Biology in the plan, Analyst's claims reached the
      report with no evidence, because Critic built bundles only for the
      message it reviewed last. Critic now covers every claim producer's
      latest claims. Spatial/Biology bundles are stored under prefixed ids
      (`agents/common.py::evidence_claim_id`); they get the literature
      artifact only, not a heatmap or SHAP.
- [x] Veto cap (Art. IV §3): after `MAX_VETOES_PER_AGENT` (2) vetoes of
      the same agent in one run, Critic escalates rather than re-routing
      again. New engineering value, not an Article XII number.
- [x] Best-effort persistence failures (message log, escalation, evidence
      store, evidence fetch, QC plot) are logged instead of swallowed.

### Trust layer (2026-11-17)

Chosen direction after a market check: compete on auditable, evidence-backed
analysis rather than on breadth against LLM-driven spatial agents. All four
items below are covered by the fast suite only. **None has been run on real
tissue, against the integration suite, or (for the LLM layer) against the
live API.**

- [x] **Measured confidence** (Art. II Principle 4). Vision: mean CellPose
      cell probability inside each mask -- checked once against the real
      CellPose model on synthetic cells (sharp 0.98, blurred 0.91). Analyst:
      the cell's silhouette in its spatial-domain assignment, bounded by the
      cell-type head's softmax probability when a call is made. Spatial:
      Laplace-smoothed share of a cell's spatial neighbours in its niche.
      **Not calibrated:** none of these has been compared against ground
      truth, and the softmax probability has no temperature scaling. A
      sample whose confidences land in Critic's veto band is now vetoed,
      then escalated at the veto cap, rather than passed at a constant 0.7.
- [x] **Spatial-domain assignment** (`analyst/domains.py`): KMeans over the
      fused representation, k chosen by silhouette. Analyst claims now carry
      `spatial_domain`. Labels are cluster ids, not anatomical names; Art.
      XII §7's ARI >= 0.70 is unmeasured. KMeans is a new engineering choice.
- [x] **Fusion pretraining** (`analyst/pretrain.py`,
      `scripts/pretrain_fusion.py`): masked cross-modal reconstruction, the
      graph-autoencoder training the xSiGra family uses, so Art. XII §3's
      architecture is unchanged. Adds a gene-indexed `ExpressionProjector`:
      the default per-sample PCA gives every sample its own coordinate
      system, so neither a trained base nor a cell-type head could transfer
      between samples without it. **No pretrained base ships and none has
      been trained on real data** -- the default is still the fixed-seed
      untrained base until `FUSION_CHECKPOINT_URI` is set.
- [x] **Untrained fusion is labelled experimental.** With the fixed-seed
      base, fused claims are `provisional` (Art. V §1: random weights are not
      a fusion), Analyst's payload carries `fusion.trained = false`, and the
      report lists it as a limitation. A trained base at
      `FUSION_CHECKPOINT_URI` sets `fusion.trained = true` but no longer
      makes claims final: no trained base has yet beaten expression alone
      (see "Train a fusion base on real paired data" below).
- [x] **Fusion-base id.** Provenance rows and cell-type checkpoints record
      the base their embeddings came from. Analyst and Critic's SHAP ignore
      a promoted checkpoint trained on another base, and the fine-tune cycle
      trains only on embeddings from the active base. Switching bases
      therefore drops cell typing until a new checkpoint is promoted.
- [x] **Governance benchmark** (`benchmark/governance.py`):
      `error_detection_report` (catch rate at Critic's veto threshold,
      false-alarm rate, AUROC, expected calibration error) and
      `correction_learning_curve` (held-out accuracy per number of expert
      corrections, using the production training step). Instruments only:
      no labelled dataset is in the repo, so there are no results yet.
- [x] **Optional LLM layer** (`llm/`, off by default; `anthropic` SDK,
      `claude-opus-5-5`). Intake maps a free-text question to the two opt-in
      analysis flags and lists what the pipeline can't answer, which is
      shown on the report. Narrative drafts a summary over already-reviewed
      claims; `verify_narrative` (plain code) drops any sentence that cites
      no finding, cites a missing one, or names a result it doesn't cite,
      and renders the rest at the tier of their weakest finding. The check
      is for grounding, not truth. **Open:** Art. XII §12 requires prompt
      templates to carry a version in provenance; these don't yet.
- [x] **OmiCLIP morphology encoder** (Constitution v1.3; `vision/omiclip.py`).
      The default Vision embedder is now OmiCLIP's image encoder (CoCa
      ViT-L/14 from the Loki release, pinned to revision `8e08d3a`, BSD-3),
      768-dim zero-padded to 1024; `VISION_EMBEDDER=vgg16` keeps the old
      path. Its shared image/expression space gives each Analyst claim a
      `modality_agreement` score -- how well the cell's image picks out its
      own expression profile among the sample's cells (0.5 = chance) --
      shown on the report beside the claim, not folded into confidence.
      Critic's heatmaps for OmiCLIP cells are Grad-CAM++ over the final
      ViT block's patch tokens, targeted at that image-expression match.
      Fusion-space ids now include the morphology encoder, so cell-type
      checkpoints trained on VGG16 embeddings are not applied to OmiCLIP
      ones; a pretrained fusion base records its encoder and Analyst
      refuses a mismatch. **Disclosed limits:** OmiCLIP was trained on
      Visium spot patches, not single-cell crops, and nothing here measures
      how well it transfers; Loki's housekeeping-gene filter is
      unpublished, so gene sentences omit that step; first use downloads
      7.7 GB. Spot-level Vision (below) would put OmiCLIP back in its
      training distribution.
- [x] `POST /api/runs` accepts `run_spatial_analysis`,
      `run_enrichment_analysis` and `question`. The frontend form has no
      controls for them yet.

### Expression-side analysis quality (2026-11-27)

Shared statistics in `src/nexus_agent/analysis/`, used by the agents and by
the benchmark alike. Constitution v1.4 records the changes to agent
behaviour.

- [x] **Enrichment statistics** (`analysis/enrichment.py`, Biology): input
      is each niche's (or expression cluster's) stable markers, not the
      whole sample's variable genes; background is the measured genes, so
      a targeted panel's design no longer reads as biology; libraries are
      species-aware (mouse KEGG; Reactome/Hallmark matched by symbol and
      disclosed); only FDR < 0.05 is reported; confidence is the bootstrap
      stability of the term's genes, not `1 - p`. A clean negative result
      is no longer escalated as a failure. Measured on Squidpy MERFISH: 411
      terms (incl. "Cocaine addiction" at 88%) became 0 significant terms.
- [x] **Spatial domains** (`analysis/spatial_domains.py`, Spatial):
      neighbourhood-augmented features, count by silhouette, per-niche
      bootstrap stability, shuffled-coordinate control; plus niche markers,
      identity, composition, neighbours and a map.
- [x] **Multi-section samples** (`analysis/sections.py`): the spatial graph
      is built per section. Squidpy's MERFISH is 12 slices in one [0, 1]
      frame; before this, cells of different slices were neighbours.
- [x] **Expression-only cell typing** (`analysis/annotation.py`, Analyst):
      canonical-marker scores per cluster, with bootstrap confidence;
      claims stay provisional (Art. V §1).
- [x] **Ligand-receptor between adjacent niches**
      (`analysis/communication.py`): CellPhoneDB pairs via OmniPath,
      Squidpy `ligrec`, kept only for niche pairs that touch.
- [x] **Critic plausibility review** (`analysis/plausibility.py`):
      advisory flags and limitations recorded on Critic's message.
- [x] **Finding-based report** (`report/findings.py`): summary, flags,
      map, niche cards, cell types, Moran's I, CSV downloads; per-claim
      evidence collapsed by claim type below.
- [x] **Benchmark** (`benchmark/spatial_benchmark.py`,
      `scripts/run_benchmark.py`) on the five Squidpy datasets against
      their published labels, with the previous method alongside.

Still open from this work:

- [x] Domain-count selection by silhouette favoured few niches (MERFISH:
      2); replaced by Louvain on the same features (see below).
- [ ] Annotation coverage is low on Slide-seqV2 (18%) and on tissues the
      marker list lacks (seqFISH embryo). Reference-based label transfer is
      the real fix; the marker list is a starting point.
- [ ] Cross-species matching is by symbol case, not an ortholog table.
- [ ] Critic's plausibility review is advisory; nothing here is calibrated
      against expert judgement yet.

### Multi-platform comparison and fixes from it (2026-12-03)

`benchmark/comparison.py` + `scripts/run_comparison.py`, on the five
Squidpy sets plus eight fetched by `scripts/fetch_platform_datasets.py`
(Allen MERFISH, three Xenium panels, Visium lymph node/breast, and a
Targeted Visium breast panel with its whole-transcriptome parent -- the
same spots). Experiments: niches vs published labels against baselines
over 3 seeds (A), cell typing (B), enrichment false positives on random
gene lists (C), the full graph end to end (D), targeted vs parent (E).
Fixes it led to:

- [x] **Enrichment universe** (`analysis/enrichment.py`, Biology): the
      background is the measured genes *that the library annotates*.
      Against all measured genes, 16-45% of random panel gene lists came
      back with a significant KEGG term; now 0-4% on all 13 datasets
      (genome background: up to 100%). g:Profiler uses
      `domain_scope="custom_annotated"` and only GO:BP/KEGG/Reactome/
      WikiPathways (its defaults returned TF motifs and tissue-atlas terms).
- [x] **QC gate** (`agents/qc.py`): scores the share of cells passing
      per-cell filters (>= 10 counts, log counts within 5 MADs of the
      median, <= 20% mitochondrial) instead of `1 - mean_mt/20`, which
      rejected the 10x mouse-brain Visium sample (mean 16% mito). All 13
      samples now pass (84-100% of cells); a count-degraded copy fails.
- [x] **Spatial domains** (`analysis/spatial_domains.py`): Louvain on the
      BANKSY features instead of KMeans with silhouette-chosen k (the
      silhouette picked 2 domains on both MERFISH brain sets).

Still open from it:

- [x] **Cell-typing coverage** (`analysis/annotation.py`,
      `cell_markers.json`): fuller canonical marker lists (types scored on
      a panel need >= 2 measured markers; Moffitt MERFISH scored 4 of 19),
      `Type|subprogram` entries (cerebellar granule, Purkinje) so a
      heterogeneous type isn't averaged into a weak score, brain-plausible
      immune types only (a brain panel's "mast cell markers" were KIT/HDC,
      both neuronal), and a score floor of 0.2 SD with margin 0.1 instead
      of 0.5/0.2. Share of all scorable cells named correctly, 2,000 cells,
      2 seeds: MERFISH 57% -> 75%, Allen MERFISH 48% -> 93%, Slide-seqV2
      9% -> 31%.
- [x] **Calibrated cell-type confidence** (`annotation.py::
      neighbourhood_agreement`, `scripts/plot_calibration.py`): a claim's
      confidence was its cluster's bootstrap share, ~1.0 for any cluster of
      a few hundred cells -- on Slide-seqV2 claims at 0.99 were right 46%
      of the time (ECE 0.40). It is now the share of the cell's 15
      expression neighbours whose own top-scoring type is the one called:
      ECE 0.10 / 0.19 / 0.06 on MERFISH / Allen MERFISH / Slide-seqV2
      (before 0.13 / 0.02 / 0.40; rerun 2026-12-16 with the tuned settings), erring low where it misses, and keeping
      only high-confidence claims now raises accuracy (Slide-seqV2: 51% of
      all claims right, ~90% of the top 15%).
- [ ] Allen MERFISH is now underconfident (claims at ~0.3 are right ~85%
      of the time). Calibration is measured on three labelled sets only,
      and for cell types only; niche and pathway confidences have no
      ground truth here yet.
- [ ] Cell typing still trails a naive baseline on two of three sets:
      Louvain clusters named by top-marker overlap (what a code-writing
      agent typically writes), with the same marker list, get 88% / 86% /
      49% of all cells right on Moffitt MERFISH / Allen MERFISH /
      Slide-seqV2 at full size (NEXUS 75% / 95% / 36%). On Slide-seqV2 both are ~50% precise:
      its beads mix cells. Reference-based label transfer is the real fix.
- [ ] Targeted vs parent Visium agree poorly on niches (ARI 0.32 on the
      same 3,000 spots) and on cell types: 9% of spots are named in both
      libraries, and those agree on 7%.
- [x] The niche spatial weight (0.8 -> 0.2) and annotation score floor
      (0.2 -> 0.1) were chosen on a development split
      (`scripts/tune_niches.py`, `scripts/tune_annotation.py`,
      `examples_out/tuning_choices.json`); held-out niche ARI rose 0.30 ->
      0.38. The cost (rerun 2026-12-16): Spatial's neighbourhood confidence
      fell, three of four real MERFISH runs escalated (Spatial 0.35-0.39)
      although their niches were 75-96% pure.
- [x] Spatial's confidence calibrated, and the weight retuned with the
      gate in the objective (`scripts/calibrate_niches.py`, 2026-12-17; rule
      recorded before the run). Calibration: logistic model of neighbour
      agreement, centroid margin and niche stability against niche purity;
      held-out ECE 0.23 -> 0.12. Weight: 0 (expression-only niches), the
      only candidate with no shuffled-coordinate run called structured
      (0.2: 5/63 dev, 3/48 held-out), held-out ARI 0.37 vs 0.38. Constitution
      1.7, ratified 2026-12-17. Rerun end to end (2026-12-17, backups in
      `examples_out/pre_rerun_20261217/`): Spatial is never vetoed, real runs
      sent to review fell from 7 to 3 (28-dataset set 2 -> 1, CELLxGENE
      4 -> 2, Squidpy set 1 -> 0; each remaining one an Analyst veto), all
      MERFISH sections pass, and every null control still withholds.
      Full-size niche ARI 0.97 on Allen and 0.50 on Moffitt MERFISH.
- [ ] Spatial's calibrated confidence is 0.65-0.68 on every run (purity 0.31-0.96) and
      can't reach the veto band: it says how often niche calls are right,
      not which runs are wrong (no label-free measure tracked niche purity
      across datasets, rank correlation <= 0.3). Niches are gated by the
      shuffled-coordinate control alone; a run-level accuracy signal is
      still missing.
- [ ] Whole-transcriptome samples report hundreds of terms per niche, led
      by ribosome/translation housekeeping sets, and Biology's confidence
      (gene stability) sits near 1.0 there, so it doesn't rank them.
- [ ] Not yet run on an external agent benchmark (SpatialBench).

**Bruker CosMx SMI** (`data/cosmx.py`; `fetch_platform_datasets.py`
fetches the 6K lymph node with Bruker's cell types, the 6K frontal cortex,
and the whole-transcriptome + 64-plex protein breast sample from Bruker's
public bucket; `examples_out/comparison_cosmx*.json`). AtoMx flat files
are also accepted as an upload, loose or zipped.

- [x] Control probes (negative, system control, false code) are dropped
      from the matrix and kept as per-cell QC counts; pixels converted to
      microns from the FOV file; FOVs stored as `fov_id` so the spatial
      graph isn't cut at tile borders.
- [x] Cell typing on the lymph node (2,000 cells x 3 seeds): NEXUS 0.65
      of all cells named correctly (precision 0.83 at coverage 0.79),
      agent-style baseline 0.62, per-cell argmax 0.34. APC,
      interferon-stimulated, epithelial and "nonspecific" cells are not
      scored.
- [x] Enrichment false positives on random panel lists: 0-4% (genome
      background 2-16%).
- [x] End to end, 3,000 cells each: 3/3 `pass`, QC passing 99-100%.
- [ ] Niches can't be scored: the only labels are cell types (ARI 0.31
      against them; Louvain on expression 0.38), and 2,000 cells sampled
      from a 1.85M-cell section are too sparse for a spatial graph.
- [ ] The protein panel is stored (`obsm["protein"]`) but no agent
      analyses it, and the morphology stains (`obsm["morphology_stains"]`)
      aren't used by Vision; there is no CosMx image.

**Imaging-based platforms, native exports** (`data/native_formats.py`:
CosMx flat files, Xenium `cell_feature_matrix.h5` + `cells.csv.gz`/
`cells.parquet`, MERSCOPE `cell_by_gene.csv` + `cell_metadata.csv`;
loose or zipped, in the upload and the fetcher alike).

- [x] Xenium reader checked on six real 10x output bundles: same cells and
      coordinates as the fetched data, 1-9 s per bundle (709k cells).
- [x] A native Xenium bundle (Prime 5K mouse brain, 63,173 cells x 5,006
      genes) uploaded through the webapp ran the full graph to `pass`.
- [x] End to end, 3,000 cells each, reports saved to
      `examples_out/reports/<dataset>/`: 12/12 `pass` on every
      imaging-based dataset -- Xenium (3), Xenium Prime 5K (3), CosMx (3),
      MERFISH (Moffitt, Allen) and seqFISH; QC passing on all, Analyst
      confidence 0.39-0.79, Spatial 0.45-0.83
      (`examples_out/comparison_imaging_e2e.json`,
      `comparison_cosmx_e2e.json`).
- [ ] MERSCOPE is tested on synthetic files only: Vizgen's public data
      needs a Google Cloud account (anonymous reads return 403).
- [ ] The platforms' own images (DAPI/morphology stains, CosMx
      immunofluorescence) are not used: Vision expects an H&E-like RGB
      image, and fusion needs image cells matched to expression cells.
      CosMx stain intensities are kept in `obsm["morphology_stains"]`.
- [ ] Protein-imaging platforms (CODEX/PhenoCycler, IMC, CosMx protein
      alone) are out of scope: the agents analyse RNA counts.

**A cell language model as a zero-shot typer** (`benchmark/c2s.py`;
`scripts/run_comparison.py ... --experiments B --c2s`;
`examples_out/comparison_c2s.json`, Supplementary Table 19). C2S-Scale
(Gemma-2 2B) given each cell's genes ranked by expression, scored like the
other experiment-B methods (2,000 cells x 3 seeds; correct of all):

| dataset | markers | agent-style | C2S-Scale 2B |
|---|---|---|---|
| Moffitt MERFISH | 0.75 | 0.86 | 0.50 |
| Allen MERFISH | 0.93 | 0.80 | 0.61 |
| Slide-seqV2 | 0.34 | 0.45 | 0.45 |
| CosMx 6K lymph node | 0.65 | 0.62 | 0.63 |

- [x] Not adopted: clearly worse on both mouse MERFISH panels, level with
      the agent-style baseline elsewhere; on the lymph node it calls 74%
      of cells B cells. It stays a benchmark baseline only (GPU, ~6 GB of
      weights); no agent uses it.
- [ ] Mouse gene symbols must be upper-cased (in their own case it called
      75% of brain cells "thymocyte"); that choice was made on a 300-cell
      Moffitt pilot, i.e. on benchmark data.

**Every open 10x chemistry with an image** (`fetch_platform_datasets.py`
now also fetches Xenium Prime 5K skin/lymph node/mouse brain, Visium v1
fresh-frozen and FFPE, CytAssist FFPE/fresh-frozen and Visium HD at 16 um
bins, with each sample's H&E; `examples_out/comparison_10x*.json`). These
have no published labels, so only C, D and F apply:

- [x] Enrichment false positives on random panel lists: 0-2% on all 12
      (genome background: 0-16%).
- [x] End to end, 3,000 cells/spots each: 12/12 `pass`, QC passing
      97-100% of cells; Analyst confidence 0.47-0.75, Spatial 0.45-0.78.
- [x] Image QC: 17 10x H&E images load and all pass except Visium lymph
      node (`flag`: its hires image is visibly soft). Visium HD's images
      are in the run-level `_spatial.tar.gz`, not the binned archive; the
      fetcher now takes them from there.
- [x] **Kidney was annotated as liver.** `cell_markers.json` had no
      kidney types and "kidney" used the generic epithelial set, so tubule
      spots scored highest on `Hepatocyte` (APOA1/SERPINA1/TF are also
      tubular) and passed Critic's tissue check. Kidney now has its own
      compartment (proximal tubule, loop of Henle, distal tubule,
      collecting duct principal and intercalated cells, podocyte);
      Hepatocyte is liver/tumor only and Basal keratinocyte skin/breast/
      lung/tumor only. Both mouse kidney samples now map cortex (proximal/
      distal tubule), outer medulla (loop of Henle), inner medulla
      (collecting duct) and hilar fat as expected; spots named 35% -> 63%
      (fresh frozen) and 10% -> 74% (FFPE). There are no published labels
      to score accuracy against.
- [ ] Spot-based samples name only 35-78% of spots, and many niches are
      flagged as mixtures: one 55 um spot holds several cells, so a
      single per-spot type is the wrong model there (deconvolution is).
- [ ] Pathway lists on whole-transcriptome samples are still 260-920
      terms per run, and 6-45 of them are disease/drug-named (flagged).

### Governance and security in every agent (2026-12-09, Constitution v1.6)

- [x] Kill switch (`governance/kill_switch.py`): `global`, `agent:<name>`
      and `run:<uuid>` scopes; env var, in-process and Postgres stores;
      checked before/after every node and inside Vision; fails closed when
      the Postgres store can't be read; halted webapp runs show `halted`.
- [x] Per-agent policies enforced on every node's output
      (`governance/policy.py`), data-URI validation on every step, and a
      `governance_audit` trail.
- [x] Webapp: admin-token-protected kill-switch endpoints, new runs refused
      while globally halted, heatmap proxy limited to this bucket's heatmaps.
- [ ] Analyst, Spatial and Biology don't yet call `raise_if_halted()`
      inside their long steps (only between steps).
- [x] People: principals with roles and hashed bearer tokens
      (`iam/`, `AUTH_MODE=token`) on the webapp and review API; corrections
      attributed to the logged-in reviewer.
- [x] Agents: one register of identities, roles, owners, versions and
      permissions (`governance/registry.py`, `GET /api/governance/agents`);
      per-agent HMAC-signed Redis-bus messages (`BUS_SIGNING_SECRET`).
- [x] Execution: Postgres-backed run queue and workers (`jobs/`,
      `RUN_EXECUTOR=queue`), concurrency limit, heartbeats, stale-run
      requeue/fail; measured per-agent step duration and queue depth in
      `/metrics`; idempotent migrations (`shared/migrations.py`).
- [x] Data: versioned, checksum-verified catalog of Enrichr libraries and
      OmniPath pairs (`data/catalog.py`, `DATA_CATALOG_MODE`), per-run usage
      recorded and listed in the report.
- [x] Per-agent data access from the register: object-store scopes
      enforced in every step; per-agent Postgres roles with exactly the
      register's grants (`provision-db-roles`, `AGENT_DB_ROLES`), verified
      by running the real pipeline as those roles.
- [x] OIDC sign-in (`AUTH_MODE=oidc`) and expiring issued tokens.
- [x] Marker database and literature-corpus manifest in the catalog;
      Critic admits only catalogued passages as citations.
- [x] Critic's heatmaps computed in exact batches.
- [x] Graph messages mirrored onto the Redis bus as an event feed
      (`BUS_PUBLISH_ENABLED`); control flow stays in graph state.
- [ ] Object-store scopes are enforced in-process; the store itself still
      has one credential (per-agent MinIO/S3 policies would need one
      client per agent).
- [ ] SHAP evidence is still one explanation per cell.

### CI

- [x] `.github/workflows/tests.yml` runs the fast suite on pushes to `main`
      and on pull requests. The integration suite is not run in CI. There
      is still no lint, format or type-check step.

### Null tests, enrichment, gate and literature (2026-12-17, Constitution v1.8)

- [x] Depth-only null (`make_null(kind="depth_only")`): one population, only
      sequencing depth varies. 7 of 14 such runs passed Critic. Both structure
      tests now use depth-matched controls (`analysis/structure.py`,
      `spatial_domains.py::DEPTH_BLOCK_CELLS`); 0 of 66 pass through the full
      graph, 0 of 264 simulations on unused seeds. Settings were revised after
      all splits had been seen (`examples_out/tuning_choices.json`).
- [x] Enrichment is weighted for detection (`enrichment.py::enrich_groups`),
      one FDR per run; g:Profiler removed. Function-free lists resembling real
      markers: 31% -> 2% called enriched. Whole-run rate 4%, up to 33%
      (visium_human_fetal_lung).
- [x] A veto changes the method (broad cell classes; coarser niches), a retry
      that changes nothing escalates, calls below 0.4 are withheld one by one.
      10 of 17 vetoed real runs recover.
- [x] Literature: PubMed corpus (`scripts/build_literature_corpus.py`) and
      sentence-level support. Art. XII §5's similarity >= 0.75 alone cited
      100% of mismatched claims (`scripts/eval_literature_support.py`).
- [ ] Spatial and Biology never reach the veto line on real data, so the
      confidence gate in practice governs Analyst only.
- [ ] Sensitivity to weak real structure (planted signals) is unmeasured.
- [ ] Moffitt MERFISH loses its niches to the depth-matched control.
- [ ] Image, full-size and reference-typing runs were not repeated.
- [ ] Niche markers are tested on clusters made from the same cells.

### Known open work

Beyond the scope reductions disclosed per phase above (StarDist, DINOv2
attention rollout, the
refiner-not-LoRA fine-tune path) and the Art. VIII checklist below:

**Scientific core**

- [x] Critic gated only the last claim producer: `critic_node` thresholded
      `history[-1].confidence` (Biology's, when enrichment runs), and a
      failed spatial-structure test was an advisory flag. Whole-run nulls
      (`run_comparison.py --end-to-end --null shuffle_coords,permute_genes`;
      before the fix `examples_out/comparison_null_before_fix.json`): all 6
      shuffled-coordinate runs passed with Spatial confidence 0.22-0.41 and
      still reported niches and 7-110 ligand-receptor pairs; 2 of 6
      permuted-gene runs passed. Fixed: Critic gates every producer
      (`critic.py::_review`), and failed null tests withhold the claims they
      govern (`agents/common.py::structure_withheld`), with a new
      expression-structure test for Analyst (`analysis/structure.py`).
      After: `examples_out/comparison_null.json`.
- [ ] Cross-modal registration (Art. XII §1) for segmented cells. Fusion
      requires Vision's cell count to equal the expression row count; for
      Visium-family data spot-level Vision (below) now meets it through
      Space Ranger's registration, but CellPose cells are still never
      matched to expression rows (Xenium H&E is unregistered), and
      `data/container.py::check_registration` is not called by the pipeline.
- [x] Train a fusion base on real paired data with OmiCLIP morphology
      (`scripts/prepare_hest.py`, `scripts/pretrain_fusion.py --hest`):
      731 HEST-1k samples from 91 studies, studies held out whole, masked
      reconstruction with per-section centring, input scaling and a
      hidden-modality marker, optional contrastive term. **Not deployed.**
      The best base (606 training samples) beat the neighbour-average
      baseline on held-out reconstruction by 0.2% (0.6951 vs 0.6965); the
      contrastive variant failed it (0.87) and its image-to-expression
      retrieval stayed near chance (~2%) on held-out studies. On 25
      labelled sections, Louvain domains over the trained fusion reached
      mean ARI 0.33-0.34 against 0.32 for expression alone, winning on 13
      of 25; it helped on TLS kidney/lung (+0.07 to +0.14) and hurt on
      standard Visium (-0.05 to -0.08), and its confidence tracked
      accuracy worse (correlation 0.36-0.54 vs 0.63). So the default stays
      the fixed-seed base, fused claims are provisional with any base, and
      expression-only is the recommended path.
- [ ] A fusion objective that beats expression alone on domains. The
      gains concentrate in immune-structure (TLS) tissue, which suggests
      testing frozen image features as an extra Spatial domain feature
      before more end-to-end fusion training.
- [ ] Validate OmiCLIP on single-cell crops, and test `modality_agreement`
      as an error detector with `benchmark/governance.py` before letting it
      affect confidence.
- [x] Spot-level Vision for Visium-style data (`vision/spots.py`). When
      the expression file carries Space Ranger's scale factors
      (`uns["spatial"][lib]["scalefactors"]`), Vision embeds the patch under
      each spot instead of segmenting cells, keyed by the spot's barcode, and
      Analyst fuses by barcode; per-spot confidence is the patch's tissue
      share. The registration is the platform's, not re-measured (the
      benchmark's `registration_check` compares spot tissue share with the
      image's and with shifted spots: 26 of 27 Visium sets pass). Vision's
      storage scope now includes the expression input, for the spot
      positions. **Found on the way:** the fused path skipped the
      expression-structure null test, so an image run on permuted data would
      not have been withheld; it now runs on both paths. `fetch_platform_
      datasets.py` keeps the scale factors (it used to drop all of `uns`).
      Benchmark: `run_comparison.py --image` (D with the image) and
      experiment M (`comparison.py::image_niches`: niches from expression,
      OmiCLIP morphology, or both).
- [ ] No cell typing on the fused (image + expression) path until a
      reviewer correction has been fine-tuned and promoted; expression-only
      runs now get marker-based, provisional types.
- [ ] QC's fixed 20% mitochondrial cutoff (`agents/qc.py::QC_MAX_MT_PCT`)
      rejects mitochondria-rich tissue: the CELLxGENE Visium muscle section
      (median 36% mitochondrial reads) fails QC and the infarcted heart is
      flagged. Needs a tissue-aware or data-driven threshold.
- [ ] Run the governance benchmark on a labelled dataset and calibrate the
      confidences against it. Critic's cross-claim checks
      (`analysis/plausibility.py`) are advisory and rule-based.
- [ ] Nothing triggers the fine-tune loop: `should_trigger_finetune` and
      `run_finetune_cycle` have no scheduler or endpoint calling them.

**Webapp and operations**

- [ ] No authentication; the corrections API accepts any `reviewer`
      string. No upload size limit (uploads are read fully into memory).
- [ ] `GET /api/artifacts/heatmap` loads any `s3://` URI it is given; it
      should be restricted to the run's own prefix.
- [ ] Runs execute in in-process `BackgroundTasks`: a restart leaves rows
      stuck in `running`, and there is no concurrency limit, stale-run
      recovery or cancellation.
- [ ] Critic's evidence loop loads the image, models and SHAP inputs once
      and batches heatmaps, but per-cell SHAP will not scale to thousands
      of cells.
- [x] The Redis bus carries a mirror of every real-path graph message when
      `BUS_PUBLISH_ENABLED` (outbound feed; the graph doesn't consume it).

**Project hygiene**

- [ ] No CLI entry point, Dockerfile, or schema migration tooling
      (`db/schema.sql` is applied whole).

---

## Cross-cutting: Validation & Cross-Platform Robustness (Article VIII)

Not a phase — a standing requirement from Phase 3 onward. Track it as an
ongoing checklist rather than a milestone to "finish":

- [ ] Benchmark harness covers all four required platform types: H&E
      histology, Multiplex-IF, IMC, spot/molecular-resolution (Visium/MERFISH)
      (Art. VIII §1). **Not started** — Phase 3's `benchmark/aji.py` proves
      the harness mechanics on DSB2018 (fluorescence nuclei demo data),
      which is none of the four required types; a real platform-labeled
      dataset is still needed for each.
- [x] Segmentation AJI metric implementation exists and is measured for
      real (`aggregated_jaccard_index`, unit-tested against known
      pass/fail/partial-overlap cases; 0.791 mean on DSB2018, 3 images,
      2026-08-27) — the *metric* is validated even though platform
      coverage isn't yet.
- [ ] Per-platform, per-capability metrics tracked against Art. XII §7
      thresholds (AJI ≥0.60, cell-typing Macro-F1 ≥0.80, domain ARI ≥0.70,
      cross-platform max drop ≤10 pts) — only the AJI row has a real (if
      single-platform, non-required-type) number so far.
- [ ] Degradation across platforms/batches is disclosed in validation
      reporting, not smoothed over by selective benchmarking (Art. VIII §2).
- [ ] When a design choice trades platform-specific accuracy for
      cross-platform robustness, default to the cross-platform choice
      (Art. VIII §3, Art. II Principle 5) — log these tradeoff decisions
      somewhere reviewable, since they're easy to make silently.

"Production-ready" for any capability = every row in the Art. XII §7 table
satisfied simultaneously, not per-platform cherry-picking.

---

## Open questions to resolve before/during Phase 0

These aren't blocking a start, but resolve them early — they shape several
phases at once:

1. **Resolved (2026-08-27):** dev compute is CPU-only, no GPU. Art. XII §8's
   Kubernetes+GPU-pool target remains the eventual production goal; Phase 3
   defaulted to VGG16 over DINOv2 and skipped StarDist (TensorFlow) as a
   direct consequence — see Phase 3's scope-reduction notes above. Revisit
   defaults once real GPU compute is available.
2. **Partially resolved:** the Phase 4 RAG layer's mechanics (embedding,
   `pgvector` index, top-k + similarity-threshold retrieval, the
   "no supporting literature retrieved" flag) are real and proven against a
   small (35-entry) hand-authored starter corpus
   (`xai/data/starter_corpus.json`) . Since 2026-12-17 a
   PubMed corpus is built locally and not redistributed; whether one can be
   shipped is still open.
3. **Partially resolved:** Phase 3's AJI harness is proven against DSB2018
   (fluorescence nuclei demo data, no login required) — 0.791 mean AJI,
   3 images. This is NOT one of Art. VIII §1's four required platform types
   (H&E, Multiplex-IF, IMC, Visium/MERFISH); picking and sourcing the first
   *required-type* labeled dataset is still open and needed before the
   cross-cutting Art. VIII checklist's first row can be checked off.

---

## Amendment discipline

If implementation reveals that a Section 6/7 number in Article XII is
wrong (e.g., the AJI threshold is unreachable given the chosen segmentation
model, or the LoRA rank needs to change), that's expected — Article XII says
so explicitly. Route it through Art. IX §2: state the Article/Section,
identify the affected Core Principle, and add a Ratification Log entry in
[CONSTITUTION.md](CONSTITUTION.md). Don't let this plan or the code silently
drift from a threshold the Constitution still states.
