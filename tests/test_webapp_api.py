"""Tests for the upload-and-view frontend's FastAPI surface
(src/nexus_agent/webapp/api.py).

The first test is fast and needs no infra -- it just verifies the app is
constructible and routed correctly (including the mounted `/review` sub-app
and the static `/` mount). The full-flow test is `pytest.mark.integration`
and genuinely slow: it runs the real pipeline (real CellPose/VGG16
inference measured ~5 minutes on a CPU-only box), same cost as
tests/test_aji_benchmark.py already accepts -- not shortened, since there's
nothing left to fake once the endpoint is actually invoking `graph.invoke()`.
"""

import io
import time
import uuid

import numpy as np
import pandas as pd
import psycopg
import pytest
from anndata import AnnData
from fastapi.routing import APIRoute, Mount
from fastapi.testclient import TestClient
from PIL import Image
from skimage.draw import disk

from nexus_agent.data.object_store import ensure_bucket
from nexus_agent.shared.config import settings
from nexus_agent.webapp.api import app


def test_app_routes_exist():
    api_paths = {r.path for r in app.routes if isinstance(r, APIRoute)}
    assert "/api/runs" in api_paths
    assert "/api/runs/{run_id}" in api_paths
    assert "/api/artifacts/heatmap" in api_paths

    mount_paths = {r.path for r in app.routes if isinstance(r, Mount)}
    assert "/review" in mount_paths
    assert "" in mount_paths or "/" in mount_paths  # the static-file mount


@pytest.fixture()
def _require_infra():
    try:
        ensure_bucket()
        with psycopg.connect(settings.postgres_dsn, connect_timeout=2):
            pass
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"MinIO/Postgres not reachable ({exc}); run `docker compose up -d`.")


@pytest.fixture()
def client():
    return TestClient(app)


N_SYNTHETIC_CELLS = 4


def _synthetic_image_bytes(size: int = 128) -> bytes:
    """`N_SYNTHETIC_CELLS` separated nuclei-sized blobs, so CellPose
    segments the same number of cells the expression file has rows: the
    pipeline pairs an image with an expression file that has no
    `obsm["spatial"]` only when the two counts agree (see
    `agents/analyst.py::_ingest_and_fuse`).
    """
    image = np.zeros((size, size), dtype=np.uint8)
    for cy, cx in [(32, 32), (32, 96), (96, 32), (96, 96)][:N_SYNTHETIC_CELLS]:
        rr, cc = disk((cy, cx), 10, shape=image.shape)
        image[rr, cc] = 200
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _synthetic_expression_bytes() -> bytes:
    import tempfile
    from pathlib import Path

    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(3, size=(N_SYNTHETIC_CELLS, 12)).astype(np.float32),
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(N_SYNTHETIC_CELLS)]),
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "expression.h5ad"
        adata.write_h5ad(tmp_path)
        return tmp_path.read_bytes()


def _adata_bytes(adata) -> bytes:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "data.h5ad"
        adata.write_h5ad(path)
        return path.read_bytes()


def _labelled_reference(n_per_type: int = 40, n_genes: int = 30, label_key: str = "cell_type") -> AnnData:
    rng = np.random.default_rng(1)
    types = ["Alpha", "Beta", "Gamma"]
    labels = [t for t in types for _ in range(n_per_type)]
    rates = np.full((len(types), n_genes), 0.5)
    for k in range(len(types)):
        rates[k, k * 10 : (k + 1) * 10] = 8.0
    return AnnData(
        X=rng.poisson(rates[[types.index(t) for t in labels]]).astype(np.float32),
        obs=pd.DataFrame({label_key: labels}, index=[f"ref_{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=[f"Gene{i}" for i in range(n_genes)]),
    )


@pytest.fixture()
def _no_kill_switch(monkeypatch):
    """The kill-switch check reads Postgres; these tests stop before
    anything is stored, so they need no infra."""
    import nexus_agent.webapp.api as api

    monkeypatch.setattr(api, "_governance", lambda: type("G", (), {"check": lambda self: None})())


def test_a_reference_with_an_image_is_refused_rather_than_ignored(_no_kill_switch, client):
    reference = _labelled_reference()
    response = client.post(
        "/api/runs",
        data={"sample_id": "s"},
        files=[
            ("image", ("image.png", _synthetic_image_bytes(), "image/png")),
            ("expression", ("q.h5ad", _adata_bytes(reference[:20].copy()), "application/octet-stream")),
            ("reference", ("ref.h5ad", _adata_bytes(reference), "application/octet-stream")),
        ],
    )
    assert response.status_code == 400
    assert "only used for expression-only runs" in response.json()["detail"]


def test_a_reference_without_the_named_label_column_is_refused_at_upload(_no_kill_switch, client):
    reference = _labelled_reference(label_key="subclass")
    response = client.post(
        "/api/runs",
        data={"sample_id": "s", "reference_label_key": "cell_type"},
        files=[
            ("expression", ("q.h5ad", _adata_bytes(reference[:20].copy()), "application/octet-stream")),
            ("reference", ("ref.h5ad", _adata_bytes(reference), "application/octet-stream")),
        ],
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail.startswith("reference:") and "'cell_type'" in detail and "subclass" in detail


def test_an_unknown_resolution_and_an_unreadable_image_are_400s(_no_kill_switch, client):
    expression = ("q.h5ad", _synthetic_expression_bytes(), "application/octet-stream")
    response = client.post("/api/runs", data={"sample_id": "s", "resolution": "tile"}, files=[("expression", expression)])
    assert response.status_code == 400 and "resolution" in response.json()["detail"]
    response = client.post(
        "/api/runs", data={"sample_id": "s"},
        files=[("image", ("image.png", b"not a png", "image/png")), ("expression", expression)],
    )
    assert response.status_code == 400 and "could not read the image" in response.json()["detail"]


@pytest.mark.integration
def test_expression_only_run_with_a_reference(_require_infra, client):
    reference = _labelled_reference(n_per_type=60)
    query = reference[::3].copy()
    query.obsm["spatial"] = np.random.default_rng(2).uniform(0, 500, size=(query.n_obs, 2))
    response = client.post(
        "/api/runs",
        data={"sample_id": "webapp-reference-test", "resolution": "cell"},
        files=[
            ("expression", ("q.h5ad", _adata_bytes(query), "application/octet-stream")),
            ("reference", ("ref.h5ad", _adata_bytes(reference), "application/octet-stream")),
        ],
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["inputs"]["n_obs"] == query.n_obs and body["inputs"]["image_shape"] is None
    assert body["inputs"]["resolution"] == "cell" and not body["inputs"]["resolution_detected"]
    assert body["inputs"]["reference"]["label_key"] == "cell_type"
    assert body["inputs"]["reference"]["n_types"] == 3

    run = client.get(f"/api/runs/{body['run_id']}").json()  # TestClient ran the job already
    assert run["status"] == "done", run.get("error")
    assert run["image_uri"] is None
    assert run["claims"] and {c["cell_type"] for c in run["claims"]} <= {"Alpha", "Beta", "Gamma", None}
    assert "reference" in (run["report_html"] or "").lower()


@pytest.mark.integration
def test_upload_run_and_poll_to_done(_require_infra, client):
    response = client.post(
        "/api/runs",
        data={"sample_id": "webapp-test-sample"},
        files={
            "image": ("image.png", _synthetic_image_bytes(), "image/png"),
            "expression": ("expression.h5ad", _synthetic_expression_bytes(), "application/octet-stream"),
        },
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert response.json()["status"] == "pending"

    # TestClient runs BackgroundTasks synchronously as part of the request
    # above (unlike a real ASGI server, where it runs after the response is
    # sent) -- so by the time we get here the job has already finished, real
    # CellPose/VGG16 inference and all. Poll anyway, bounded, matching the
    # real frontend's behavior rather than assuming synchronous execution.
    deadline = time.monotonic() + 600
    run = None
    while time.monotonic() < deadline:
        poll = client.get(f"/api/runs/{run_id}")
        assert poll.status_code == 200
        run = poll.json()
        if run["status"] in ("done", "failed"):
            break
        time.sleep(2)

    assert run is not None
    assert run["status"] == "done", run.get("error")
    assert run["verdict"] in ("pass", "veto", "escalate")
    assert run["claims"]
    if run["report_html"]:
        assert "/api/artifacts/heatmap?uri=" in run["report_html"] or "s3://" not in run["report_html"]
