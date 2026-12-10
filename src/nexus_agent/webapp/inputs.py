"""Turn uploaded files (on local disk) into the object-store URIs a run
reads, and the summary shown back to the submitter.

An `.h5ad` is stored exactly as uploaded and inspected in backed mode
(only `obs`, `var`, `obsm` and `uns` are read, never the matrix). Parsing a
705,000-cell `.h5ad` and re-serializing it took 15 s and 7 GB of memory,
and stored an uncompressed copy several times the size of the upload.
Other formats (`.loom`, 10x `.h5`, mtx bundles, CosMx flat files,
archives, gzipped files) must be converted, so they are read in full and
written as `.h5ad`. CosMx flat files are streamed from their paths in row
chunks rather than loaded as bytes: a 6K-panel exprMat is several GB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad

from nexus_agent.analysis.reference import check_reference, is_spot_based
from nexus_agent.data.cosmx import find_cosmx_files, is_cosmx_name, read_cosmx
from nexus_agent.data.object_store import put_anndata, put_array, put_file
from nexus_agent.webapp.uploads import read_expression_upload, read_image_upload


@dataclass
class UploadedFile:
    filename: str
    path: Path
    # Set when the bytes are already in the object store as is (a chunked
    # upload's blob), so an `.h5ad` needn't be copied again.
    stored_uri: str | None = None


@dataclass
class PreparedInputs:
    expression_uri: str
    image_uri: str | None = None
    reference_uri: str | None = None
    summary: dict = field(default_factory=dict)
    reference_label_key: str | None = None


def _is_plain_h5ad(files: list[UploadedFile]) -> bool:
    return len(files) == 1 and files[0].filename.lower().endswith(".h5ad")


def _open(files: list[UploadedFile]):
    """`(adata, backed)`: a plain `.h5ad` opened backed (its matrix stays
    on disk), anything else converted in memory."""
    if _is_plain_h5ad(files):
        try:
            return ad.read_h5ad(files[0].path, backed="r"), True
        except Exception as exc:  # noqa: BLE001 -- surfaced as the upload's error
            raise ValueError(f"{files[0].filename!r} is not a readable .h5ad file: {exc}") from exc
    if any(is_cosmx_name(f.filename) for f in files):
        cosmx = find_cosmx_files([f.path for f in files], [f.filename for f in files])
        if cosmx is None:
            raise ValueError("a CosMx export needs its *_exprMat_file.csv; only its other flat files were uploaded")
        return read_cosmx(cosmx["expr"], cosmx["metadata"], cosmx["fov"]), False
    return read_expression_upload([(f.filename, f.path.read_bytes()) for f in files]), False


def _store(files: list[UploadedFile], adata, backed: bool, key: str) -> str:
    if backed:
        return files[0].stored_uri or put_file(key, files[0].path)
    return put_anndata(key, adata)


def _close(adata, backed: bool) -> None:
    if backed and adata is not None and adata.file.is_open:
        adata.file.close()


def prepare_inputs(
    run_id,
    *,
    expression: list[UploadedFile],
    image: UploadedFile | None = None,
    reference: list[UploadedFile] | None = None,
    reference_label_key: str | None = None,
    resolution: str | None = None,
) -> PreparedInputs:
    """Validate and store a submission's files. Raises `ValueError` with a
    message for the submitter; nothing is stored if validation fails."""
    if not expression:
        raise ValueError("no expression file provided")
    image_array = None
    if image is not None:
        try:
            image_array = read_image_upload(image.path.read_bytes(), image.filename)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"could not read the image {image.filename!r}: {exc}") from exc

    query, query_backed = _open(expression)
    ref, ref_backed, reference_summary = None, False, None
    try:
        if reference:
            try:
                ref, ref_backed = _open(reference)
                reference_summary = check_reference(query, ref, reference_label_key)
            except ValueError as exc:
                raise ValueError(f"reference: {exc}") from exc

        summary = {
            "n_obs": int(query.n_obs),
            "n_vars": int(query.n_vars),
            "resolution": resolution or ("spot" if is_spot_based(query) else "cell"),
            "resolution_detected": resolution is None,
            "has_spatial": "spatial" in query.obsm,
            "image_shape": list(image_array.shape) if image_array is not None else None,
            "reference": reference_summary,
        }
        prepared = PreparedInputs(
            expression_uri=_store(expression, query, query_backed, f"webapp/{run_id}/expression.h5ad"),
            summary=summary,
            reference_label_key=reference_summary["label_key"] if reference_summary else None,
        )
        if ref is not None:
            prepared.reference_uri = _store(reference, ref, ref_backed, f"webapp/{run_id}/reference.h5ad")
        if image_array is not None:
            prepared.image_uri = put_array(f"webapp/{run_id}/image.npy", image_array)
        return prepared
    finally:
        _close(query, query_backed)
        _close(ref, ref_backed)
