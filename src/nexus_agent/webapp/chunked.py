"""Chunked, resumable, content-addressed uploads for large files.

A single multipart POST has to carry a multi-gigabyte expression matrix in
one piece: no parallelism, no progress the server can confirm, and a
dropped connection restarts it from zero. Here the browser instead:

1. hashes the file in fixed-size chunks (SHA-256 each) and declares the
   chunk hashes (`create_upload`). The upload's id is a digest of those
   hashes, so the same bytes always get the same id;
2. sends only the chunks the server doesn't have, several in parallel
   (`write_chunk`). Each is checked against its declared hash before it is
   written at its offset, so the assembled file is exactly what was hashed;
3. completes it (`complete_upload`): the file goes to the object store under
   `uploads/<id>/blob`, as a concurrent multipart transfer from disk.

Because the id is the content, a file the object store already holds is
never sent again (a reference reused across runs, a resubmitted sample),
and an interrupted upload resumes from its missing chunks -- also after a
page reload or a server restart, since partial uploads live on disk
(`settings.upload_staging_dir`) with a marker file per received chunk.

Partial uploads are assembled on the local disk of the process that
receives them, so several webapp replicas need a shared staging directory
(or sticky sessions). Unfinished uploads older than
`settings.upload_staging_max_age_hours` are deleted by `prune_staging`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from nexus_agent.shared.config import settings

MIN_CHUNK_BYTES = 1024**2
MAX_CHUNK_BYTES = 64 * 1024**2
MAX_CHUNKS = 20_000
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def staging_root() -> Path:
    root = Path(settings.upload_staging_dir or Path(tempfile.gettempdir()) / "nexus-uploads")
    root.mkdir(parents=True, exist_ok=True)
    return root


def blob_uri(upload_id: str) -> str:
    return f"s3://{settings.s3_bucket}/uploads/{upload_id}/blob"


def upload_digest(size: int, chunk_size: int, chunk_hashes: list[str]) -> str:
    """The upload's id: SHA-256 over the size, chunk size and chunk hashes.
    Computed here from the declared hashes, never taken from the client."""
    text = f"{size}:{chunk_size}:{''.join(chunk_hashes)}"
    return hashlib.sha256(text.encode()).hexdigest()


def _check_id(upload_id: str) -> str:
    # Also what keeps a path-y id from escaping the staging directory.
    if not _HEX64.match(upload_id):
        raise ValueError("malformed upload id")
    return upload_id


def _dir(upload_id: str) -> Path:
    return staging_root() / _check_id(upload_id)


@dataclass
class Manifest:
    filename: str
    size: int
    chunk_size: int
    chunk_hashes: list[str]

    @property
    def n_chunks(self) -> int:
        return len(self.chunk_hashes)

    def chunk_length(self, index: int) -> int:
        start = index * self.chunk_size
        return min(self.chunk_size, self.size - start)


def _load_manifest(upload_id: str) -> Manifest:
    path = _dir(upload_id) / "manifest.json"
    if not path.exists():
        raise LookupError("unknown upload; start it again")
    return Manifest(**json.loads(path.read_text()))


def _received(upload_id: str, manifest: Manifest) -> set[int]:
    chunks = _dir(upload_id) / "chunks"
    if not chunks.exists():
        return set()
    return {int(p.stem) for p in chunks.glob("*.ok") if p.stem.isdigit() and int(p.stem) < manifest.n_chunks}


def create_upload(filename: str, size: int, chunk_size: int, chunk_hashes: list[str]) -> dict:
    """Register an upload. Returns `{"upload_id", "status", "missing"}`:
    status `complete` (the object store already has these bytes; send
    nothing) or `partial` with the chunk indices still to send."""
    from nexus_agent.data.object_store import exists

    if not (0 < size <= settings.max_upload_bytes):
        raise ValueError(f"file size must be between 1 byte and {settings.max_upload_bytes} bytes")
    if not (MIN_CHUNK_BYTES <= chunk_size <= MAX_CHUNK_BYTES):
        raise ValueError(f"chunk size must be between {MIN_CHUNK_BYTES} and {MAX_CHUNK_BYTES} bytes")
    expected = -(-size // chunk_size)
    if len(chunk_hashes) != expected or expected > MAX_CHUNKS:
        raise ValueError(f"expected {expected} chunk hashes for {size} bytes in {chunk_size}-byte chunks")
    hashes = [h.lower() for h in chunk_hashes]
    if not all(_HEX64.match(h) for h in hashes):
        raise ValueError("chunk hashes must be hex SHA-256 digests")

    upload_id = upload_digest(size, chunk_size, hashes)
    if exists(blob_uri(upload_id)):
        return {"upload_id": upload_id, "status": "complete", "missing": []}

    directory = _dir(upload_id)
    (directory / "chunks").mkdir(parents=True, exist_ok=True)
    manifest = Manifest(filename=Path(filename).name, size=size, chunk_size=chunk_size, chunk_hashes=hashes)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        tmp = directory / f"manifest.{os.getpid()}.{time.monotonic_ns()}.tmp"
        tmp.write_text(json.dumps(manifest.__dict__))
        tmp.replace(manifest_path)
    data = directory / "data.part"
    if not data.exists():
        with open(data, "wb") as f:
            f.truncate(size)  # sparse: chunks are written at their offsets
    os.utime(manifest_path)  # an active upload isn't pruned as stale
    missing = sorted(set(range(manifest.n_chunks)) - _received(upload_id, manifest))
    return {"upload_id": upload_id, "status": "partial", "missing": missing}


def write_chunk(upload_id: str, index: int, data: bytes) -> None:
    """Verify one chunk against its declared hash and write it in place.
    Safe to call concurrently for different chunks of the same upload."""
    manifest = _load_manifest(upload_id)
    if not (0 <= index < manifest.n_chunks):
        raise ValueError(f"chunk index must be between 0 and {manifest.n_chunks - 1}")
    if len(data) != manifest.chunk_length(index):
        raise ValueError(f"chunk {index} must be {manifest.chunk_length(index)} bytes, got {len(data)}")
    if hashlib.sha256(data).hexdigest() != manifest.chunk_hashes[index]:
        raise ValueError(f"chunk {index} does not match its hash; it was corrupted in transit, send it again")
    directory = _dir(upload_id)
    fd = os.open(directory / "data.part", os.O_WRONLY)
    try:
        os.pwrite(fd, data, index * manifest.chunk_size)
        os.fsync(fd)
    finally:
        os.close(fd)
    (directory / "chunks" / f"{index}.ok").touch()


def complete_upload(upload_id: str) -> dict:
    """Move a fully received upload to the object store. The local copy is
    kept (as `data`) so the run submitted next can read it without
    downloading it again."""
    from nexus_agent.data.object_store import exists, put_file

    uri = blob_uri(_check_id(upload_id))
    if exists(uri):
        return {"upload_id": upload_id, "status": "complete"}
    manifest = _load_manifest(upload_id)
    missing = sorted(set(range(manifest.n_chunks)) - _received(upload_id, manifest))
    if missing:
        raise ValueError(f"{len(missing)} chunk(s) not received yet, first {missing[:5]}")
    directory = _dir(upload_id)
    part, data = directory / "data.part", directory / "data"
    if part.exists():
        part.replace(data)
    put_file(f"uploads/{upload_id}/blob", data)
    shutil.rmtree(directory / "chunks", ignore_errors=True)
    return {"upload_id": upload_id, "status": "complete"}


def local_copy(upload_id: str, scratch_dir: Path) -> Path:
    """A local path holding a completed upload's bytes: the staged copy when
    this process received it, else a download into `scratch_dir`."""
    from nexus_agent.data.object_store import exists, get_file

    staged = _dir(upload_id) / "data"
    if staged.exists() and not (_dir(upload_id) / "data.part").exists():
        return staged
    uri = blob_uri(upload_id)
    if not exists(uri):
        raise LookupError(f"upload {upload_id[:12]}… was not completed")
    return get_file(uri, scratch_dir / upload_id)


def prune_staging(max_age_hours: float | None = None) -> int:
    """Delete staged uploads untouched for longer than `max_age_hours`.
    Returns how many were removed."""
    max_age = (max_age_hours if max_age_hours is not None else settings.upload_staging_max_age_hours) * 3600
    removed = 0
    now = time.time()
    for directory in staging_root().iterdir():
        if not (directory.is_dir() and _HEX64.match(directory.name)):
            continue
        manifest = directory / "manifest.json"
        last = manifest.stat().st_mtime if manifest.exists() else directory.stat().st_mtime
        if now - last > max_age:
            shutil.rmtree(directory, ignore_errors=True)
            removed += 1
    return removed
