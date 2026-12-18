"""The user-facing FastAPI app: upload a sample, poll for its report.

Composes three things under one origin so the static frontend
(`webapp/static/index.html`) only ever talks to one server:

1. `POST /api/runs` / `GET /api/runs/{run_id}` -- submit a sample
   (expression data, optionally an image and a labelled reference), poll
   its status. Large files go first through `/api/uploads` (chunked,
   parallel, resumable, deduplicated by content: `webapp/chunked.py`) and
   are named in the run request; small ones can be sent with it. Kicks the real pipeline off as a
   `BackgroundTasks` job (`webapp/pipeline_runner.py`) since real CellPose/
   VGG16 inference takes minutes on CPU and must not block the request that
   started it. This is a single-process, in-memory-scheduled background
   task -- fine for a dev/small-scale deployment, not a substitute for a
   real job queue at the Kubernetes-batch-job scale Art. XII §8 eventually
   targets.
2. `GET /api/artifacts/heatmap` -- a small proxy that turns a stored
   heatmap's `s3://` URI into a real `image/png` a browser can fetch.
   `report/build.py::render_report_html` (Phase 4, unmodified here) embeds
   `<img src="{heatmap_uri}">` with the raw object-store URI, which no
   browser can load directly -- `GET /api/runs/{run_id}` rewrites those
   occurrences in the stored `report_html` to point at this proxy instead.
3. `/review/*` -- `review/api.py`'s existing corrections/escalations/metrics
   app (Phase 5, unmodified), mounted as a sub-application.
4. `/api/governance/kill-switch` -- list/engage/release the kill switch
   (`governance/kill_switch.py`), for an `admin` principal or
   `X-Nexus-Admin-Token`. While a global switch is engaged, `POST /api/runs`
   refuses new runs with 503. Also `/api/governance/agents` (the agent
   register), `/api/catalog` (the data catalog), `/api/iam/me`.

Access: every `/api` route needs a principal with the right role when
`AUTH_MODE=token` (`iam/auth.py`). Execution: `RUN_EXECUTOR=inprocess` runs
submissions here, `max_concurrent_runs` at a time; `queue` leaves them to
`python -m nexus_agent.jobs.worker` processes (`jobs/`).

The static-file mount for `/` is registered LAST: Starlette matches routes
in registration order, so a `/` mount registered earlier would swallow
every route defined after it.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from nexus_agent.data.object_store import get_array
from nexus_agent.governance.kill_switch import PostgresGovernance
from nexus_agent.governance.registry import REGISTRY
from nexus_agent.iam.auth import current_principal, require, warn_if_auth_off
from nexus_agent.iam.principals import Principal
from nexus_agent.governance.security import admin_token_matches, validate_data_uri
from nexus_agent.review.api import app as review_app
from nexus_agent.shared.config import settings
from nexus_agent.webapp import chunked
from nexus_agent.webapp.inputs import PreparedInputs, UploadedFile, prepare_inputs
from nexus_agent.webapp.runs import PipelineRun, create_run, fetch_run

_STATIC_DIR = Path(__file__).parent / "static"
_HEATMAP_URI_PATTERN = re.compile(r'src="(s3://[^"]+/heatmap\.npy)"')


class _RevalidateStaticFiles(StaticFiles):
    """`StaticFiles` sets no `Cache-Control` header, so browsers fall back to
    RFC 7234 heuristic caching -- for `index.html`/`app.js`/`styles.css`,
    which change often during dev and carry no version/hash in their URL,
    that can silently serve a stale copy for hours with no request ever
    reaching the server, not even a conditional one. `no-cache` forces a
    revalidation (a fast, small `If-None-Match` round trip -- ETag/
    Last-Modified already do the rest) on every load instead.
    """

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


logger = logging.getLogger(__name__)
_submitter = require("submitter")


@asynccontextmanager
async def _lifespan(_app):
    warn_if_auth_off()
    try:
        removed = await run_in_threadpool(chunked.prune_staging)
        if removed:
            logger.info("removed %d stale partial upload(s)", removed)
    except Exception:
        logger.warning("could not prune the upload staging directory", exc_info=True)
    if settings.run_executor == "inprocess":
        # In-process runs die with this process: a `running` row left by a
        # restart is failed (not requeued -- there is no worker to pick it up).
        try:
            from nexus_agent.jobs.queue import recover_stale

            await run_in_threadpool(
                recover_stale, settings.postgres_dsn,
                timeout_seconds=settings.run_heartbeat_timeout_seconds, max_attempts=0,
            )
        except Exception:
            logger.warning("could not recover stale runs at startup", exc_info=True)
    yield


app = FastAPI(title="NEXUS-Agent", lifespan=_lifespan)
app.mount("/review", review_app)


def _proxy_heatmap_uris(report_html: str) -> str:
    """Rewrite `src="s3://.../heatmap.npy"` to the `/api/artifacts/heatmap`
    proxy so a browser can actually load it, without touching Phase 4's
    `report/build.py`.
    """
    return _HEATMAP_URI_PATTERN.sub(lambda m: f'src="/api/artifacts/heatmap?uri={m.group(1)}"', report_html)


def _inline_heatmaps(report_html: str) -> str:
    """With authentication on, an `<img>` inside the report iframe can't send
    a bearer token to the proxy, so heatmaps are embedded as data: URIs."""

    def embed(match) -> str:
        try:
            png = _heatmap_png(match.group(1))
        except Exception:
            logger.warning("could not inline heatmap %s", match.group(1), exc_info=True)
            return 'src=""'
        return f'src="data:image/png;base64,{base64.b64encode(png).decode()}"'

    return _HEATMAP_URI_PATTERN.sub(embed, report_html)


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=500)
    size: int
    chunk_size: int
    chunk_hashes: list[str]


@app.post("/api/uploads", dependencies=[Depends(_submitter)])
async def start_upload(request: UploadRequest) -> dict:
    """Register a chunked upload (`webapp/chunked.py`). The response says
    whether the server already has these bytes (`complete`: send nothing)
    and otherwise which chunks are still missing -- all of them for a new
    file, the rest for an interrupted one."""
    try:
        return await run_in_threadpool(
            chunked.create_upload, request.filename, request.size, request.chunk_size, request.chunk_hashes
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/uploads/{upload_id}/chunks/{index}", status_code=204, dependencies=[Depends(_submitter)])
async def put_upload_chunk(upload_id: str, index: int, request: Request) -> Response:
    """One chunk as the raw request body (no multipart parsing), verified
    against its declared SHA-256 before it is written."""
    body = await request.body()
    try:
        await run_in_threadpool(chunked.write_chunk, upload_id, index, body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(status_code=204)


@app.post("/api/uploads/{upload_id}/complete", dependencies=[Depends(_submitter)])
async def finish_upload(upload_id: str) -> dict:
    try:
        return await run_in_threadpool(chunked.complete_upload, upload_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _spool(upload: UploadFile, directory: Path) -> UploadedFile:
    """Copy a multipart upload to disk in blocks, never whole into memory."""
    path = directory / f"{uuid.uuid4().hex}-{Path(upload.filename).name}"
    upload.file.seek(0)
    with open(path, "wb") as out:
        shutil.copyfileobj(upload.file, out, length=8 * 1024**2)
    return UploadedFile(upload.filename, path)


def _resolve_uploads(spec: list[dict], directory: Path) -> list[UploadedFile]:
    files = []
    for item in spec:
        upload_id, filename = str(item.get("upload_id", "")), str(item.get("filename", ""))
        if not filename:
            raise ValueError("each upload needs a filename")
        path = chunked.local_copy(upload_id, directory)
        files.append(UploadedFile(filename, path, stored_uri=chunked.blob_uri(upload_id)))
    return files


@app.post("/api/runs", status_code=202)
async def create_pipeline_run(
    background_tasks: BackgroundTasks,
    sample_id: str = Form(...),
    # Optional: without one the run is expression-only (no Vision, no fusion).
    image: UploadFile | None = File(None),
    # A single `.h5ad`/`.loom`/`.h5`/archive, or several loose 10x mtx
    # bundle components (matrix.mtx + barcodes.tsv + features.tsv)
    # selected together -- see webapp/uploads.py::read_expression_upload.
    # Either sent here, or uploaded first in chunks and named in `uploads`.
    expression: list[UploadFile] | None = File(None),
    # Files already sent through /api/uploads, as JSON:
    # {"expression": [{"upload_id", "filename"}, ...], "image": [...],
    #  "reference": [...]}. A role given here must not also be sent as a file.
    uploads: str | None = Form(None),
    # Opt-in analyses (Spatial Transcriptomics / Biology agents).
    run_spatial_analysis: bool = Form(False),
    run_enrichment_analysis: bool = Form(False),
    # Free-text question. Only read when LLM_INTAKE_ENABLED is set, where it
    # can switch on the opt-in analyses it calls for (webapp/pipeline_runner.py).
    question: str | None = Form(None),
    # Tissue of origin, optional: selects candidate cell types for marker
    # annotation and what Critic's plausibility check treats as expected.
    tissue: str | None = Form(None),
    # Optional labelled reference (single-cell AnnData) for reference-based
    # cell typing (analysis/reference.py), the obs column holding its labels
    # (blank: detected) and whether a row of the sample is a cell or a spot
    # (blank: detected).
    reference: list[UploadFile] | None = File(None),
    reference_label_key: str | None = Form(None),
    resolution: str | None = Form(None),
    principal: Principal = Depends(_submitter),
) -> dict:
    halted = await run_in_threadpool(_governance().check)
    if halted is not None:
        raise HTTPException(status_code=503, detail=f"new runs are halted by the kill switch: {halted.reason}")
    image_files = [image] if image is not None and image.filename else []
    expression_files = [f for f in expression or [] if f.filename]
    reference_files = [f for f in reference or [] if f.filename]
    try:
        uploaded = json.loads(uploads) if uploads else {}
        if not isinstance(uploaded, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=400, detail="uploads must be a JSON object") from None
    for role, sent in (("expression", expression_files), ("image", image_files), ("reference", reference_files)):
        if sent and uploaded.get(role):
            raise HTTPException(status_code=400, detail=f"{role} was both uploaded and sent as a file")
    has_image = bool(image_files or uploaded.get("image"))
    has_reference = bool(reference_files or uploaded.get("reference"))
    if not (expression_files or uploaded.get("expression")):
        raise HTTPException(status_code=400, detail="no expression data: send a file or a completed upload")
    resolution = (resolution or "").strip().lower() or None
    if resolution not in (None, "cell", "spot"):
        raise HTTPException(status_code=400, detail="resolution must be 'cell', 'spot' or empty (detect)")
    if has_image and has_reference:
        # With an image Analyst types cells through image-expression fusion
        # and never reads the reference; refuse rather than ignore it.
        raise HTTPException(
            status_code=400,
            detail="a reference is only used for expression-only runs: remove the image to type cells "
            "against the reference, or remove the reference to run with the image",
        )

    run_id = uuid.uuid4()
    task_id = uuid.uuid4()

    def prepare(directory: Path) -> PreparedInputs:
        # Synchronous file and object-store work, run in the threadpool so a
        # large upload doesn't block the event loop (and every other request
        # this process is serving) while it is read and stored.
        def role(name: str, sent: list[UploadFile]) -> list[UploadedFile]:
            return [_spool(f, directory) for f in sent] + _resolve_uploads(uploaded.get(name) or [], directory)

        images = role("image", image_files)
        return prepare_inputs(
            run_id,
            expression=role("expression", expression_files),
            image=images[0] if images else None,
            reference=role("reference", reference_files),
            reference_label_key=(reference_label_key or "").strip() or None,
            resolution=resolution,
        )

    with tempfile.TemporaryDirectory(dir=chunked.staging_root()) as scratch:
        try:
            prepared = await run_in_threadpool(prepare, Path(scratch))
        except LookupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    params = {
        "run_spatial_analysis": run_spatial_analysis,
        "run_enrichment_analysis": run_enrichment_analysis,
        "question": question,
        "tissue": (tissue or "").strip() or None,
        "reference_uri": prepared.reference_uri,
        "reference_label_key": prepared.reference_label_key,
        "resolution": resolution,
    }
    await run_in_threadpool(
        create_run,
        settings.postgres_dsn,
        run_id=run_id,
        task_id=task_id,
        sample_id=sample_id,
        image_uri=prepared.image_uri,
        expression_uri=prepared.expression_uri,
        params=params,
        submitted_by=principal.name,
    )
    if settings.run_executor == "inprocess":
        from nexus_agent.jobs.queue import execute_inprocess

        background_tasks.add_task(execute_inprocess, settings.postgres_dsn, run_id)
    return {
        "run_id": str(run_id),
        "status": "pending",
        "executor": settings.run_executor,
        "inputs": prepared.summary,
    }


@app.get("/api/runs/{run_id}", dependencies=[Depends(_submitter)])
def get_pipeline_run(run_id: uuid.UUID) -> dict:
    run = fetch_run(settings.postgres_dsn, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    payload = run.model_dump(mode="json")
    if run.report_html:
        rewrite = _inline_heatmaps if settings.auth_mode != "off" else _proxy_heatmap_uris
        payload["report_html"] = rewrite(run.report_html)
    payload["data_sources"] = _data_sources(run_id) if run.status == "done" else []
    return payload


def _data_sources(run_id: uuid.UUID) -> list[dict]:
    """The catalogued data versions this run's agents used (`data/catalog.py`)."""
    try:
        from nexus_agent.data.catalog import usage_for_run

        return usage_for_run(settings.postgres_dsn, run_id)
    except Exception:
        logger.warning("could not read data usage for run %s", run_id, exc_info=True)
        return []


@app.get("/api/artifacts/heatmap", dependencies=[Depends(_submitter)])
def get_heatmap(uri: str) -> Response:
    # Only heatmaps in this deployment's bucket: without this the proxy would
    # read any object (uploads included) for any caller who names it.
    try:
        _, key = validate_data_uri(uri, allowed_buckets=[settings.s3_bucket])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not key.endswith("/heatmap.npy"):
        raise HTTPException(status_code=400, detail="not a heatmap URI")
    return Response(content=_heatmap_png(uri), media_type="image/png")


def _heatmap_png(uri: str) -> bytes:
    heatmap = get_array(uri)
    normalized = heatmap - heatmap.min()
    max_value = normalized.max()
    if max_value > 0:
        normalized = normalized / max_value
    image = Image.fromarray((normalized * 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _governance() -> PostgresGovernance:
    return PostgresGovernance(settings.postgres_dsn)


def _require_admin(
    x_nexus_admin_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
    x_nexus_actor: str | None = Header(default=None),
) -> str:
    """An `admin` principal (AUTH_MODE=token) or the break-glass
    `X-Nexus-Admin-Token`. With auth off, only the token -- the open dev API
    must not let anyone pull the switch. Returns the actor name the audit
    trail records."""
    if admin_token_matches(x_nexus_admin_token):
        return f"api:admin-token:{x_nexus_actor or 'unnamed'}"
    if settings.auth_mode != "off":
        principal = current_principal(authorization)
        if not principal.has("admin"):
            raise HTTPException(status_code=403, detail="requires the admin role")
        return f"api:{principal.name}"
    if settings.governance_admin_token is None:
        raise HTTPException(
            status_code=503,
            detail="kill-switch API disabled: set GOVERNANCE_ADMIN_TOKEN or AUTH_MODE=token, "
            "or use `python -m nexus_agent.governance`",
        )
    raise HTTPException(status_code=401, detail="missing or invalid X-Nexus-Admin-Token")


class KillSwitchRequest(BaseModel):
    scope: str = "global"
    reason: str = Field(min_length=1, max_length=500)


@app.get("/api/governance/kill-switch", dependencies=[Depends(_require_admin)])
def list_kill_switch() -> list[dict]:
    return [e.as_dict() for e in _governance().list_engaged()]


@app.post("/api/governance/kill-switch", status_code=201)
def engage_kill_switch(request: KillSwitchRequest, actor: str = Depends(_require_admin)) -> dict:
    try:
        engagement = _governance().engage(request.scope, request.reason, actor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return engagement.as_dict()


@app.delete("/api/governance/kill-switch")
def release_kill_switch(scope: str = "global", actor: str = Depends(_require_admin)) -> dict:
    try:
        released = _governance().release(scope, actor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not released:
        raise HTTPException(status_code=404, detail=f"no engaged kill switch for scope {scope!r}")
    return {"scope": scope, "released": True}


@app.get("/api/iam/me")
def who_am_i(principal: Principal = Depends(current_principal)) -> dict:
    return {"name": principal.name, "roles": sorted(principal.roles), "auth_mode": settings.auth_mode}


@app.get("/api/governance/agents", dependencies=[Depends(_submitter)])
def list_agents() -> list[dict]:
    """The agent register: each agent's role, owner, version and permissions."""
    return [identity.as_dict() for identity in REGISTRY.values()]


@app.get("/api/catalog", dependencies=[Depends(_submitter)])
def list_catalog() -> dict:
    from nexus_agent.data.catalog import list_entries

    return {
        "mode": settings.data_catalog_mode,
        "entries": [e.as_dict() for e in list_entries(settings.postgres_dsn)],
    }


app.mount("/", _RevalidateStaticFiles(directory=_STATIC_DIR, html=True), name="static")


__all__ = ["app", "PipelineRun"]
