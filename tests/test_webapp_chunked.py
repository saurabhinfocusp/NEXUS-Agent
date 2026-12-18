"""Chunked, resumable, content-addressed uploads (webapp/chunked.py) and
storing uploaded inputs without re-serializing them (webapp/inputs.py).

The object store is replaced by a local directory, so these need no infra.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from fastapi.testclient import TestClient

from nexus_agent.webapp import chunked

CHUNK = chunked.MIN_CHUNK_BYTES


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A fake object store under tmp_path, and a private staging directory."""
    root = tmp_path / "s3"

    def local(uri: str) -> Path:
        return root / uri.removeprefix("s3://")

    def put_file(key, path, bucket=None):
        uri = f"s3://{bucket or 'nexus-agent'}/{key}"
        local(uri).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, local(uri))
        return uri

    def put_anndata(key, adata, bucket=None):
        uri = f"s3://{bucket or 'nexus-agent'}/{key}"
        local(uri).parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(local(uri))
        return uri

    monkeypatch.setattr("nexus_agent.data.object_store.exists", lambda uri: local(uri).exists())
    monkeypatch.setattr("nexus_agent.data.object_store.put_file", put_file)
    monkeypatch.setattr("nexus_agent.data.object_store.get_file", lambda uri, p: Path(shutil.copyfile(local(uri), p)))
    monkeypatch.setattr("nexus_agent.webapp.inputs.put_file", put_file)
    monkeypatch.setattr("nexus_agent.webapp.inputs.put_anndata", put_anndata)
    monkeypatch.setattr(chunked.settings, "upload_staging_dir", str(tmp_path / "staging"))
    monkeypatch.setattr(chunked.settings, "s3_bucket", "nexus-agent")
    return local


def _chunks(data: bytes, size: int = CHUNK) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


def _hashes(data: bytes) -> list[str]:
    return [hashlib.sha256(c).hexdigest() for c in _chunks(data)]


def test_a_chunked_upload_is_verified_resumable_and_never_sent_twice(store):
    data = os.urandom(int(2.5 * CHUNK))
    started = chunked.create_upload("sample.h5ad", len(data), CHUNK, _hashes(data))
    upload_id = started["upload_id"]
    assert started == {"upload_id": upload_id, "status": "partial", "missing": [0, 1, 2]}
    assert upload_id == chunked.upload_digest(len(data), CHUNK, _hashes(data))

    parts = _chunks(data)
    # A corrupted or truncated chunk is refused, and nothing is recorded.
    with pytest.raises(ValueError, match="does not match its hash"):
        chunked.write_chunk(upload_id, 0, b"x" * CHUNK)
    with pytest.raises(ValueError, match="must be"):
        chunked.write_chunk(upload_id, 2, parts[2][:-1])

    # Out of order, then "interrupted": starting again lists only what's missing.
    chunked.write_chunk(upload_id, 2, parts[2])
    chunked.write_chunk(upload_id, 0, parts[0])
    assert chunked.create_upload("sample.h5ad", len(data), CHUNK, _hashes(data))["missing"] == [1]
    with pytest.raises(ValueError, match="1 chunk"):
        chunked.complete_upload(upload_id)

    chunked.write_chunk(upload_id, 1, parts[1])
    assert chunked.complete_upload(upload_id)["status"] == "complete"
    assert store(chunked.blob_uri(upload_id)).read_bytes() == data

    # The same bytes again, under any name: nothing to send.
    again = chunked.create_upload("renamed.h5ad", len(data), CHUNK, _hashes(data))
    assert again == {"upload_id": upload_id, "status": "complete", "missing": []}


def test_bad_declarations_and_ids_are_refused(store):
    with pytest.raises(ValueError, match="chunk size"):
        chunked.create_upload("a", 10, 1000, [hashlib.sha256(b"").hexdigest()])
    with pytest.raises(ValueError, match="expected 2 chunk hashes"):
        chunked.create_upload("a", CHUNK + 1, CHUNK, ["0" * 64])
    with pytest.raises(ValueError, match="hex SHA-256"):
        chunked.create_upload("a", 10, CHUNK, ["not-a-hash"])
    with pytest.raises(ValueError, match="malformed upload id"):
        chunked.write_chunk("../../etc", 0, b"x")
    with pytest.raises(LookupError):
        chunked.write_chunk("a" * 64, 0, b"x")


def test_stale_partial_uploads_are_pruned(store):
    data = os.urandom(CHUNK)
    upload_id = chunked.create_upload("a.h5ad", len(data), CHUNK, _hashes(data))["upload_id"]
    old = time.time() - 3 * 3600
    os.utime(chunked.staging_root() / upload_id / "manifest.json", (old, old))
    assert chunked.prune_staging(max_age_hours=4) == 0
    assert chunked.prune_staging(max_age_hours=2) == 1
    assert not (chunked.staging_root() / upload_id).exists()


def _h5ad_bytes(tmp_path, n_obs=200, n_vars=40) -> bytes:
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(2, size=(n_obs, n_vars)).astype(np.float32),
        obs=pd.DataFrame({"cell_type": np.repeat(["A", "B"], n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(n_vars)]),
    )
    adata.obsm["spatial"] = rng.uniform(size=(n_obs, 2))
    path = tmp_path / "made.h5ad"
    adata.write_h5ad(path)
    return path.read_bytes()


def test_runs_from_chunked_uploads_store_the_h5ad_as_uploaded(store, tmp_path, monkeypatch):
    """Through the HTTP API: upload in chunks, submit by id. The run's
    expression URI is the uploaded blob itself (no re-serialized copy),
    and the server read only the metadata to describe it."""
    import nexus_agent.webapp.api as api

    created = {}
    monkeypatch.setattr(api, "_governance", lambda: type("G", (), {"check": lambda self: None})())
    monkeypatch.setattr(api, "create_run", lambda dsn, **kw: created.update(kw))
    monkeypatch.setattr(api.settings, "run_executor", "queue")
    client = TestClient(api.app)

    data = _h5ad_bytes(tmp_path)
    started = client.post(
        "/api/uploads", json={"filename": "s.h5ad", "size": len(data), "chunk_size": CHUNK, "chunk_hashes": _hashes(data)}
    ).json()
    for index in started["missing"]:
        part = _chunks(data)[index]
        assert client.put(f"/api/uploads/{started['upload_id']}/chunks/{index}", content=part).status_code == 204
    assert client.post(f"/api/uploads/{started['upload_id']}/complete").json()["status"] == "complete"

    spec = '{"expression": [{"upload_id": "%s", "filename": "s.h5ad"}], ' % started["upload_id"]
    spec += '"reference": [{"upload_id": "%s", "filename": "ref.h5ad"}]}' % started["upload_id"]
    response = client.post("/api/runs", data={"sample_id": "s", "uploads": spec})
    assert response.status_code == 202, response.text
    inputs = response.json()["inputs"]
    assert (inputs["n_obs"], inputs["n_vars"], inputs["has_spatial"]) == (200, 40, True)
    assert inputs["reference"]["label_key"] == "cell_type" and inputs["reference"]["n_types"] == 2
    assert created["expression_uri"] == chunked.blob_uri(started["upload_id"])
    assert created["params"]["reference_uri"] == chunked.blob_uri(started["upload_id"])

    # A role can't come both ways, and an unfinished upload is refused.
    both = client.post(
        "/api/runs", data={"sample_id": "s", "uploads": spec}, files=[("expression", ("x.h5ad", data, "application/octet-stream"))]
    )
    assert both.status_code == 400 and "both uploaded and sent" in both.json()["detail"]
    missing = client.post(
        "/api/runs", data={"sample_id": "s", "uploads": '{"expression": [{"upload_id": "%s", "filename": "x.h5ad"}]}' % ("b" * 64)}
    )
    assert missing.status_code == 400 and "not completed" in missing.json()["detail"]


def test_a_directly_sent_h5ad_is_also_stored_without_re_serializing(store, tmp_path, monkeypatch):
    import nexus_agent.webapp.api as api

    created = {}
    monkeypatch.setattr(api, "_governance", lambda: type("G", (), {"check": lambda self: None})())
    monkeypatch.setattr(api, "create_run", lambda dsn, **kw: created.update(kw))
    monkeypatch.setattr(api.settings, "run_executor", "queue")
    data = _h5ad_bytes(tmp_path)
    response = TestClient(api.app).post(
        "/api/runs", data={"sample_id": "s"}, files=[("expression", ("s.h5ad", data, "application/octet-stream"))]
    )
    assert response.status_code == 202, response.text
    assert store(created["expression_uri"]).read_bytes() == data
