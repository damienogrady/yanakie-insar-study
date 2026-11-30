"""S2: georeferencing recovery and validation (investigation-first; never invents a transform).

Finding that motivated this design: the product GeoTIFFs already carry an EPSG:4326 CRS and a
north-up affine transform in their GeoTIFF tags. S2 therefore *recovers* and *validates*
those, rather than reconstructing from burst parameters. Validation is quantitative: the
valid-data footprint is compared with a land polygon under trial shifts; a correct
georeference peaks at (near) zero shift.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

AOI_BOX_TOL_PX = 1.0


class GeoreferenceError(RuntimeError):
    """Raised when a raster lacks usable georeferencing (never silently repaired)."""


def recover(path) -> dict[str, Any]:  # noqa: ANN001
    """Georeferencing from GeoTIFF tags; raises if CRS/transform are missing or implausible."""
    import rasterio

    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise GeoreferenceError(f"{path}: no CRS in GeoTIFF tags")
        if ds.crs.to_epsg() != 4326:
            raise GeoreferenceError(f"{path}: unexpected CRS {ds.crs}")
        t = ds.transform
        if t.b or t.d or t.is_identity:
            raise GeoreferenceError(f"{path}: rotated or identity transform {t}")
        return {
            "crs": "EPSG:4326",
            "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
            "shape": [ds.height, ds.width],
            "source": "geotiff_tags",
        }


def land_shift_score(
    path,  # noqa: ANN001
    land_geoms: list,
    shifts_px: tuple[int, ...] = (-200, -100, -50, -20, -10, 0, 10, 20, 50, 100, 200),
    decimate: int = 8,
) -> dict[str, Any]:
    """Overlap (IoU) of the valid footprint with ``land_geoms`` under trial pixel shifts.

    Shifts are in full-resolution pixels (~20 m). The valid mask is the unwrapped band
    being finite (sea is no-data in these products, so footprint-vs-land is informative).
    """
    import rasterio
    from rasterio import features
    from rasterio.transform import Affine

    with rasterio.open(path) as ds:
        h, w = ds.height // decimate, ds.width // decimate
        band = ds.read(2, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)
        t = ds.transform * Affine.scale(ds.width / w, ds.height / h)
    valid = np.isfinite(band)
    out = {}
    for s in shifts_px:
        ts = t * Affine.translation(s / decimate, 0)  # east-west trial shift of the raster
        land = features.rasterize(
            [(g, 1) for g in land_geoms], out_shape=(h, w), transform=ts, fill=0, dtype="uint8"
        ).astype(bool)
        inter = np.logical_and(valid, land).sum()
        union = np.logical_or(valid, land).sum()
        out[s] = float(inter / union) if union else 0.0
    best = max(out, key=lambda k: out[k])
    return {"iou_by_shift_px_ew": out, "best_shift_px": best}
