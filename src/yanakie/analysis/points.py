"""Build contract-compliant ``points.geoparquet`` products (DESIGN-00 §6.1)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from insar_geodesy_core.conventions import points as core_points
from insar_geodesy_core.conventions.constants import FRAME_LOCAL_RELATIVE

from yanakie.config import StackSpec

PASS = {"ASCENDING": "ascending", "DESCENDING": "descending"}


def stack_points_frame(
    stack: StackSpec,
    *,
    lon: np.ndarray,
    lat: np.ndarray,
    velocity_mm_yr: np.ndarray,
    sigma_mm_yr: np.ndarray,
    sensor: str,
    quality_flags: list[str] | str = "",
    reference_frame: str = FRAME_LOCAL_RELATIVE,
    point_prefix: str | None = None,
) -> gpd.GeoDataFrame:
    """Assemble one geometry-stack point cloud. Geometry must be *measured*, not assumed.

    Raises:
        ValueError: ``heading_deg``/``incidence_deg`` unset on the stack.
    """
    if stack.era_geometry:
        raise ValueError(
            f"{stack.stack_id}: geometry is per-era; select one with stack.for_era(i) "
            "(heading/incidence unset on the whole stack)"
        )
    if (
        stack.heading_deg is None
        or stack.incidence_deg is None
        or stack.geometry_source == "unmeasured"
    ):
        raise ValueError(
            f"{stack.stack_id}: heading_deg/incidence_deg unset; they must come from the "
            "producing stack's measured geometry (never nominal values)"
        )
    n = len(lon)
    prefix = point_prefix or stack.stack_id
    df = pd.DataFrame(
        {
            "point_id": [f"{prefix}-{i:07d}" for i in range(n)],
            "lon": np.asarray(lon, float),
            "lat": np.asarray(lat, float),
            "velocity_mm_yr": np.asarray(velocity_mm_yr, float),
            "velocity_sigma_mm_yr": np.asarray(sigma_mm_yr, float),
            "heading_deg": float(stack.heading_deg),
            "incidence_deg": float(stack.incidence_deg),
            "sensor": sensor,
            "pass_direction": PASS[stack.direction],
            "reference_frame": reference_frame,
            "quality_flags": quality_flags
            if isinstance(quality_flags, list)
            else [quality_flags] * n,
            "stack_id": stack.stack_id,
        }
    )
    df["quality_flags"] = df["quality_flags"].map(lambda x: x if isinstance(x, str) else str(x))
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    return core_points.validate_points(gdf, source=stack.stack_id)


def write_stack_points(gdf: gpd.GeoDataFrame, path: str) -> None:
    """Validate (core) and write ``points.geoparquet``."""
    core_points.write_points(gdf, path)
