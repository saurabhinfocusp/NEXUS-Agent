"""CosMx SMI flat files -> AnnData (`data/cosmx.py`) and the upload paths
that accept them (`webapp/uploads.py`, `webapp/inputs.py`)."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nexus_agent.analysis.reference import is_spot_based
from nexus_agent.analysis.sections import section_key
from nexus_agent.data.cosmx import find_cosmx_files, read_cosmx
from nexus_agent.webapp import inputs
from nexus_agent.webapp.inputs import UploadedFile, prepare_inputs
from nexus_agent.webapp.uploads import read_expression_upload

# 0.12 um per pixel, from the FOV file's mm and px offsets.
UM_PER_PX = 0.12


def _frames():
    expr = pd.DataFrame(
        {
            "fov": [1, 1, 1, 2, 2],
            "cell_ID": [0, 1, 2, 1, 2],  # cell_ID 0: transcripts outside any cell
            "CD3E": [9, 5, 0, 1, 0],
            "NEGR1": [0, 1, 2, 0, 3],  # a real gene, not a negative probe
            "MS4A1": [4, 0, 6, 2, 1],
            "Negative1": [1, 1, 0, 0, 2],
            "NegPrb2": [0, 0, 1, 0, 0],
            "SystemControl3": [0, 2, 0, 0, 0],
            "FalseCode4": [0, 0, 0, 1, 0],
        }
    )
    meta = pd.DataFrame(
        {
            "fov": [1, 1, 2, 2],
            "cell_ID": [1, 2, 1, 2],
            "CenterX_global_px": [100.0, 200.0, 1000.0, 1100.0],
            "CenterY_global_px": [50.0, 60.0, 500.0, 600.0],
            "Mean.DAPI": [10.0, 20.0, 30.0, 40.0],
            "Mean.CD45": [1.0, 2.0, 3.0, 4.0],
            "Area": [100, 200, 300, 400],
            "cell_type": ["T cell", "B cell", np.nan, "B cell"],
            "slide_ID": [1, 1, 1, 1],
        }
    )
    fov = pd.DataFrame({"fov": [1, 2], "x_global_px": [1000.0, 5000.0], "x_global_mm": [0.12, 0.6]})
    return expr, meta, fov


def _write(directory: Path, prefix: str = "Run5_S1", gz: bool = True) -> dict[str, Path]:
    expr, meta, fov = _frames()
    paths = {}
    for kind, frame in (("exprMat", expr), ("metadata", meta), ("fov_positions", fov)):
        path = directory / f"{prefix}_{kind}_file.csv{'.gz' if gz else ''}"
        text = frame.to_csv(index=False)
        path.write_bytes(gzip.compress(text.encode()) if gz else text.encode())
        paths[kind] = path
    return paths


def _assert_reads(adata):
    # Cell 0 dropped; controls out of X but summed into obs.
    assert adata.n_obs == 4
    assert list(adata.var_names) == ["CD3E", "NEGR1", "MS4A1"]
    np.testing.assert_array_equal(adata.X.toarray()[:, 0], [5, 0, 1, 0])
    np.testing.assert_array_equal(adata.obs["n_negprobe_counts"], [1, 1, 0, 2])
    np.testing.assert_array_equal(adata.obs["n_systemcontrol_counts"], [2, 0, 0, 0])
    np.testing.assert_array_equal(adata.obs["n_falsecode_counts"], [0, 0, 1, 0])
    assert adata.uns["cosmx"]["n_control_columns"] == 4
    # Pixels to microns with the FOV file's pixel size.
    np.testing.assert_allclose(adata.obsm["spatial"][0], [100 * UM_PER_PX, 50 * UM_PER_PX])
    assert adata.uns["cosmx"]["um_per_px"] == pytest.approx(UM_PER_PX)
    assert list(adata.obsm["morphology_stains"].columns) == ["DAPI", "CD45"]
    # FOVs are tiles of one section, not separate sections.
    assert "fov" not in adata.obs and list(adata.obs["fov_id"]) == [1, 1, 2, 2]
    assert section_key(adata) is None
    assert adata.uns["platform"] == "CosMx" and not is_spot_based(adata)
    # A blank label is "not typed", not a category.
    assert list(adata.obs["cell_type"].cat.categories) == ["B cell", "T cell"]
    assert adata.obs["cell_type"].isna().sum() == 1


def test_read_cosmx_flat_files(tmp_path):
    paths = _write(tmp_path)
    found = find_cosmx_files(list(paths.values()))
    assert found == {"expr": paths["exprMat"], "metadata": paths["metadata"], "fov": paths["fov_positions"]}
    _assert_reads(read_cosmx(found["expr"], found["metadata"], found["fov"]))


def test_read_cosmx_without_fov_file_uses_default_pixel_size(tmp_path):
    paths = _write(tmp_path, gz=False)
    adata = read_cosmx(paths["exprMat"], paths["metadata"])
    assert adata.uns["cosmx"]["um_per_px"] == pytest.approx(0.12028)


def test_read_cosmx_aligns_a_protein_panel_to_the_rna_cells(tmp_path):
    paths = _write(tmp_path)
    protein = tmp_path / "protein.csv"
    pd.DataFrame(
        {"fov": [2, 1, 9], "cell_ID": [2, 1, 9], "CD3": [7.0, 3.0, 1.0], "Ms IgG1": [0.1, 0.2, 0.3]}
    ).to_csv(protein, index=False)
    adata = read_cosmx(paths["exprMat"], paths["metadata"], paths["fov_positions"], protein_expr_path=protein)
    table = adata.obsm["protein"]
    assert list(table.columns) == ["CD3", "Ms IgG1"]
    assert table.loc["1_1", "CD3"] == 3.0 and table.loc["2_2", "CD3"] == 7.0
    assert table.loc[["1_2", "2_1"]].isna().all().all()
    assert adata.uns["cosmx"]["protein_controls"] == ["Ms IgG1"]
    assert adata.uns["cosmx"]["protein_matched_fraction"] == 0.5


def test_an_exprmat_without_its_metadata_is_refused(tmp_path):
    paths = _write(tmp_path)
    with pytest.raises(ValueError, match="metadata"):
        find_cosmx_files([paths["exprMat"]])


def test_upload_of_loose_flat_files_and_of_a_zip(tmp_path):
    paths = _write(tmp_path)
    loose = [(p.name, p.read_bytes()) for p in paths.values()]
    _assert_reads(read_expression_upload(loose))

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in loose:
            archive.writestr(f"export/{name}", data)
    _assert_reads(read_expression_upload([("export.zip", buffer.getvalue())]))

    with pytest.raises(ValueError, match="imaging platform.s export"):
        read_expression_upload([("counts.csv", b"a,b\n1,2\n")])


def test_prepare_inputs_reads_staged_flat_files_by_their_original_names(tmp_path, monkeypatch):
    paths = _write(tmp_path)
    # Staged uploads keep their bytes, not their names.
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
    assert prepared.expression_uri == "s3://fake/webapp/run-1/expression.h5ad"
    assert prepared.summary["resolution"] == "cell" and prepared.summary["has_spatial"]
    _assert_reads(stored["webapp/run-1/expression.h5ad"])
