"""Recognize an imaging-based platform's native export among uploaded
files and read it: Bruker CosMx flat files (`data/cosmx.py`), a 10x
Xenium bundle (`data/xenium.py`) or a Vizgen MERSCOPE export
(`data/merscope.py`). Each needs more than one file -- counts plus a table
of cell positions -- and is recognized by file name, so `names` are the
original upload names when `paths` are staged blobs.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad

from nexus_agent.data.cosmx import find_cosmx_files, is_cosmx_name, read_cosmx
from nexus_agent.data.merscope import find_merscope_files, is_merscope_name, read_merscope
from nexus_agent.data.xenium import find_xenium_files, is_xenium_name, read_xenium


def is_native_name(name: str) -> bool:
    return is_cosmx_name(name) or is_xenium_name(name) or is_merscope_name(name)


def read_native(paths: list[Path], names: list[str] | None = None) -> ad.AnnData | None:
    """The AnnData of the native export among `paths`, or None if there is
    none. Raises `ValueError` for an incomplete one (e.g. a matrix without
    its cell positions)."""
    names = names or [p.name for p in paths]
    if (found := find_cosmx_files(paths, names)) is not None:
        return read_cosmx(found["expr"], found["metadata"], found["fov"])
    if (found := find_xenium_files(paths, names)) is not None:
        return read_xenium(found["matrix"], found["cells"])
    if (found := find_merscope_files(paths, names)) is not None:
        return read_merscope(found["matrix"], found["metadata"])
    if any(is_native_name(n) for n in names):
        raise ValueError(
            "these look like part of a CosMx, Xenium or MERSCOPE export, but its counts file is missing: "
            "CosMx needs *_exprMat_file.csv, Xenium cell_feature_matrix.h5, MERSCOPE cell_by_gene.csv"
        )
    return None
