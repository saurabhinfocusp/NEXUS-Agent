"""Spot-level Vision for Visium-family data (ROADMAP: "Spot-level Vision").

A Visium spot is ~55 um across and holds several cells, so CellPose's
segmented cells can never be matched 1:1 to the expression rows that
`analyst/fusion.py::fuse` needs. Space Ranger has already registered every
spot to the tissue image (fiducial alignment), and records the mapping as
scale factors: `obsm["spatial"]` is in full-resolution pixels and
`uns["spatial"][library]["scalefactors"]` gives `tissue_hires_scalef`,
`tissue_lowres_scalef` and `spot_diameter_fullres`. With those, Vision
embeds the image patch under each spot and keys it by the spot's obs name,
so fusion has one morphology vector per expression row. OmiCLIP was trained
on exactly such patches.

The registration is Space Ranger's, not measured here: Art. XII §1's
"under one cell diameter" is taken on the platform's word, and the reasoning
says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Below this many pixels a spot patch is too coarse to carry morphology;
# lowres images (~0.02-0.05 x full resolution) land here.
MIN_SPOT_DIAMETER_PX = 8.0


@dataclass
class SpotGeometry:
    centres_xy: np.ndarray  # (n_spots, 2) image pixels, x = column, y = row
    diameter_px: float
    scale: float  # full-resolution pixels -> this image's pixels
    image_level: str  # "fullres", "hires" or "lowres"


def scalefactors(adata) -> dict | None:
    """Space Ranger's scale factors from `uns["spatial"]`, or None."""
    for library in (adata.uns.get("spatial") or {}).values():
        if isinstance(library, dict) and "spot_diameter_fullres" in (library.get("scalefactors") or {}):
            return {k: float(v) for k, v in library["scalefactors"].items()}
    return None


def spot_geometry(adata, image_shape: tuple[int, ...]) -> SpotGeometry | None:
    """Where each spot lies in an image of `image_shape`, or None when the
    data carry no spot registration (not Visium-family, or scale factors
    lost) or no known scale places the spots inside the image.

    Which image was supplied (full resolution, Space Ranger's hires or
    lowres) isn't recorded with it, so the largest scale whose spot
    coordinates fit inside the image is taken: full-resolution coordinates
    overrun a hires image by the inverse of its scale factor (~6-12x)."""
    factors = scalefactors(adata)
    if factors is None or "spatial" not in adata.obsm:
        return None
    coords = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    height, width = image_shape[:2]
    levels = [("fullres", 1.0), ("hires", factors.get("tissue_hires_scalef")), ("lowres", factors.get("tissue_lowres_scalef"))]
    for level, scale in levels:
        if not scale:
            continue
        scaled = coords * scale
        if scaled[:, 0].max() <= width * 1.02 and scaled[:, 1].max() <= height * 1.02 and scaled.min() >= -0.02 * max(width, height):
            return SpotGeometry(scaled, factors["spot_diameter_fullres"] * scale, scale, level)
    return None


def spot_patches(image: np.ndarray, geometry: SpotGeometry) -> list[np.ndarray]:
    """The square patch circumscribing each spot (edge-padded at the image
    border), RGB uint8."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    image = image[..., :3]
    half = max(1, int(round(geometry.diameter_px / 2)))
    padded = np.pad(image, ((half, half), (half, half), (0, 0)), mode="edge")
    patches = []
    for x, y in geometry.centres_xy:
        r, c = int(round(y)) + half, int(round(x)) + half
        patches.append(padded[r - half : r + half, c - half : c + half])
    return patches


def tissue_mask(image: np.ndarray) -> np.ndarray:
    """Otsu tissue mask; the image border (mostly slide) decides whether
    tissue is the dark (brightfield H&E) or bright (fluorescence) side."""
    from skimage.color import rgb2gray
    from skimage.filters import threshold_otsu

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]
    gray = rgb2gray(image) if image.ndim == 3 else image.astype(float)
    try:
        threshold = threshold_otsu(gray)
    except ValueError:  # a flat image: no tissue to separate
        return np.zeros(gray.shape, dtype=bool)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    return gray < threshold if np.median(border) > threshold else gray > threshold


def spot_tissue_fraction(mask: np.ndarray, geometry: SpotGeometry) -> np.ndarray:
    """Share of each spot's patch that is tissue: a spot over bare slide or
    a tear carries no morphology, whatever its embedding says."""
    patches = spot_patches(mask.astype(np.uint8)[..., None].repeat(3, axis=-1), geometry)
    return np.array([float(p[..., 0].mean()) if p.size else 0.0 for p in patches])


def square_polygon(x: float, y: float, diameter: float) -> list[tuple[float, float]]:
    half = diameter / 2
    return [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]
