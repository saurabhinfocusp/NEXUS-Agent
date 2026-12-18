"""Imaging-platform native exports: 10x Xenium (`data/xenium.py`), Vizgen
MERSCOPE (`data/merscope.py`), and their upload paths (`webapp/uploads.py`,
`webapp/inputs.py`). CosMx has its own tests (`test_cosmx.py`)."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from nexus_agent.analysis.sections import section_key
from nexus_agent.data.native_formats import read_native
from nexus_agent.webapp import inputs
from nexus_agent.webapp.inputs import UploadedFile, prepare_inputs
from nexus_agent.webapp.uploads import read_expression_upload

# --- Xenium ------------------------------------------------------------------

FEATURES = [  # (name, type): two genes, one negative-control probe, one codeword
    ("CD3E", "Gene Expression"),
    ("MS4A1", "Gene Expression"),
    ("NegControlProbe_00042", "Negative Control Probe"),
    ("NegControlCodeword_0500", "Negative Control Codeword"),
]
COUNTS = np.array([[5, 0, 1, 0], [0, 7, 0, 1], [2, 2, 0, 0]], dtype=np.int32)  # cells x features
CELL_IDS = ["aaa-1", "aab-1", "aac-1"]


def _write_10x_h5(path: Path) -> None:
    """A 10x feature-barcode matrix (CellRanger/Xenium v3 HDF5 layout)."""
    csc = COUNTS.T  # features x cells, stored column-compressed by cell
    data, indices, indptr = [], [], [0]
    for cell in range(csc.shape[1]):
        rows = np.flatnonzero(csc[:, cell])
        data += list(csc[rows, cell])
        indices += list(rows)
        indptr.append(len(data))
    with h5py.File(path, "w") as h5:
        m = h5.create_group("matrix")
        m["barcodes"] = np.array(CELL_IDS, dtype="S")
        m["data"] = np.array(data, dtype=np.int32)
        m["indices"] = np.array(indices, dtype=np.int64)
        m["indptr"] = np.array(indptr, dtype=np.int64)
        m["shape"] = np.array(csc.shape, dtype=np.int32)
        f = m.create_group("features")
        f["id"] = np.array([n for n, _ in FEATURES], dtype="S")
        f["name"] = np.array([n for n, _ in FEATURES], dtype="S")
        f["feature_type"] = np.array([t for _, t in FEATURES], dtype="S")
        f["genome"] = np.array(["Unknown"] * len(FEATURES), dtype="S")
        f["_all_tag_keys"] = np.array([b"genome"])


def _write_xenium(directory: Path, prefix: str = "Xenium_V1_test_") -> dict[str, Path]:
    matrix = directory / f"{prefix}cell_feature_matrix.h5"
    _write_10x_h5(matrix)
    cells = pd.DataFrame(
        {
            # One extra cell the matrix doesn't have (filtered by the instrument).
            "cell_id": CELL_IDS + ["zzz-1"],
            "x_centroid": [10.0, 20.0, 30.0, 40.0],
            "y_centroid": [1.0, 2.0, 3.0, 4.0],
            "transcript_counts": [5, 7, 4, 0],
            "control_probe_counts": [1, 0, 0, 0],
            "cell_area": [50.0, 60.0, 70.0, 80.0],
        }
    )
    table = directory / f"{prefix}cells.csv.gz"
    table.write_bytes(gzip.compress(cells.to_csv(index=False).encode()))
    return {"matrix": matrix, "cells": table}


def _assert_xenium(adata):
    assert list(adata.var_names) == ["CD3E", "MS4A1"]  # controls dropped
    assert list(adata.obs_names) == CELL_IDS
    np.testing.assert_array_equal(adata.X.toarray(), COUNTS[:, :2])
    np.testing.assert_allclose(adata.obsm["spatial"][2], [30.0, 3.0])  # already microns
    assert list(adata.obs["control_probe_counts"]) == [1, 0, 0]
    assert adata.uns["platform"] == "Xenium"


def test_read_xenium_bundle(tmp_path):
    paths = _write_xenium(tmp_path)
    _assert_xenium(read_native(list(paths.values())))


def test_xenium_cells_parquet(tmp_path):
    paths = _write_xenium(tmp_path)
    with gzip.open(paths["cells"]) as fh:
        table = pd.read_csv(fh)
    parquet = tmp_path / "cells.parquet"
    table.to_parquet(parquet)
    _assert_xenium(read_native([paths["matrix"], parquet]))


def test_a_xenium_matrix_without_its_cell_table_is_refused(tmp_path):
    paths = _write_xenium(tmp_path)
    with pytest.raises(ValueError, match="cells.csv.gz"):
        read_native([paths["matrix"]])


def test_xenium_upload_loose_and_as_a_zipped_output_folder(tmp_path):
    paths = _write_xenium(tmp_path)
    loose = [(p.name, p.read_bytes()) for p in paths.values()]
    _assert_xenium(read_expression_upload(loose))

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("outs/cell_feature_matrix.h5", paths["matrix"].read_bytes())
        archive.writestr("outs/cells.csv.gz", paths["cells"].read_bytes())
        # An mtx copy of the matrix, as in a real output folder; it must not
        # be read instead (it has no positions).
        archive.writestr("outs/cell_feature_matrix/matrix.mtx.gz", b"")
        archive.writestr("outs/transcripts.csv.gz", b"")
    _assert_xenium(read_expression_upload([("outs.zip", buffer.getvalue())]))


# --- MERSCOPE ----------------------------------------------------------------


def _write_merscope(directory: Path, suffix: str = "_S1R1") -> dict[str, Path]:
    counts = pd.DataFrame(
        {"Gad1": [3, 0, 1], "Slc17a7": [0, 4, 2], "Blank-0": [1, 0, 0], "Blank-12": [0, 1, 1]},
        index=pd.Index([111, 222, 333], name="cell"),
    )
    meta = pd.DataFrame(
        {"fov": [0, 0, 1], "volume": [500.0, 600.0, 700.0],
         "center_x": [100.0, 110.0, 900.0], "center_y": [5.0, 6.0, 50.0]},
        index=pd.Index([333, 222, 111], name="cell"),  # another order
    )
    matrix = directory / f"cell_by_gene{suffix}.csv"
    metadata = directory / f"cell_metadata{suffix}.csv.gz"
    counts.to_csv(matrix)
    metadata.write_bytes(gzip.compress(meta.to_csv().encode()))
    return {"matrix": matrix, "metadata": metadata}


def _assert_merscope(adata):
    assert list(adata.var_names) == ["Gad1", "Slc17a7"]
    assert list(adata.obs_names) == ["111", "222", "333"]
    np.testing.assert_array_equal(adata.obs["n_blank_counts"], [1, 1, 1])
    np.testing.assert_allclose(adata.obsm["spatial"][0], [900.0, 50.0])  # cell 111, matched by id
    assert "fov" not in adata.obs and section_key(adata) is None
    assert adata.uns["platform"] == "MERSCOPE"


def test_read_merscope_export(tmp_path):
    _assert_merscope(read_native(list(_write_merscope(tmp_path).values())))


def test_merscope_upload_and_staged_paths(tmp_path, monkeypatch):
    paths = _write_merscope(tmp_path)
    _assert_merscope(read_expression_upload([(p.name, p.read_bytes()) for p in paths.values()]))

    staged = []
    for i, path in enumerate(paths.values()):
        blob = tmp_path / f"blob{i}"
        blob.write_bytes(path.read_bytes())
        staged.append(UploadedFile(filename=path.name, path=blob))
    stored = {}

    def put_anndata(key, adata, bucket=None):
        stored[key] = adata
        return f"s3://fake/{key}"

    monkeypatch.setattr(inputs, "put_anndata", put_anndata)
    prepared = prepare_inputs("run-1", expression=staged)
    assert prepared.summary["has_spatial"]
    _assert_merscope(stored["webapp/run-1/expression.h5ad"])


def test_a_cell_table_alone_is_refused(tmp_path):
    paths = _write_merscope(tmp_path)
    with pytest.raises(ValueError, match="counts file is missing"):
        read_native([paths["metadata"]])
