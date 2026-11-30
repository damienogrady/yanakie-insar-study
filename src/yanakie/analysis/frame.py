"""Reference-frame connection policy for the study; all maths lives in insar-geodesy-core."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import geopandas as gpd
import numpy as np
from insar_geodesy_core import frames
from insar_geodesy_core.conventions import constants as K
from insar_geodesy_core.interp import to_local_metres


@dataclass(frozen=True)
class CorsDistance:
    """Distance from the AOI centre to a CORS (coordinates carry their own provenance)."""

    cors_id: str
    distance_km: float | None
    within_radius: bool | None
    position_source: str


def cors_distances(
    cors: list[frames.CorsRate], aoi_centre: tuple[float, float], radius_m: float = 85_000.0
) -> list[CorsDistance]:
    """Planar-local distances AOI centre -> each CORS with known coordinates (honest, no guess)."""
    out = []
    for c in cors:
        if c.lon is None or c.lat is None:
            out.append(CorsDistance(c.cors_id, None, None, "no coordinates"))
            continue
        xy = to_local_metres([c.lon], [c.lat], *aoi_centre)[0]
        d = float(np.hypot(*xy))
        out.append(CorsDistance(c.cors_id, d / 1000, d <= radius_m, str(c.position_source)))
    return out


def connect(
    points: gpd.GeoDataFrame,
    cors: list[frames.CorsRate],
    *,
    insar_epoch: tuple[float, float],
    policy: str = "connect-if-supported",
    rp_override: dict[str, tuple[float, float]] | None = None,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Connect to a terrestrial frame only if the core library supports it, else stay local.

    Preference order: MCRP (>= 3 usable CORS) -> SCRP (``rp_override``) -> unchanged
    ``local-relative``. The frame label is whatever the core library stamps; this function never
    relabels. The returned report is JSON-serialisable for the provenance manifest.
    """
    if policy == "local-relative":
        return points.copy(), {"method": "none", "reason": "policy=local-relative"}
    attempts: list[str] = []
    for name, fn in (
        ("mcrp", lambda: frames.connect_mcrp(points, cors, insar_epoch=insar_epoch)),
        (
            "scrp",
            lambda: frames.connect_scrp(
                points, cors, insar_epoch=insar_epoch, rp_override=rp_override
            ),
        ),
    ):
        try:
            out, rep = fn()
        except (frames.FrameConnectionError, ValueError) as exc:
            attempts.append(f"{name}: {exc}")
            continue
        rd = asdict(rep)
        rd["attempts_failed"] = attempts
        rd["supports_itrf2014_aus"] = rep.supports_itrf2014_aus
        return out, rd
    out = points.copy()
    out["reference_frame"] = K.FRAME_LOCAL_RELATIVE
    return out, {"method": "none", "reason": "no connection method supported", "attempts": attempts}
