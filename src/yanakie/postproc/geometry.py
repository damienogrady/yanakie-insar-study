"""Incidence/heading providers (swappable). AOI-centre is the default; per-pixel awaits D3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from yanakie.postproc import annotations


class GeometryUnmeasuredError(RuntimeError):
    """Hard stop: geometry is null / 'unmeasured' (DESIGN-00 owner ruling; no borrowed values)."""


@dataclass(frozen=True)
class LosGeometry:
    """Heading/incidence for a point with the pointer to the measurement that supplied it."""

    heading_deg: float
    incidence_deg: float
    pass_direction: str
    provenance: str


class GeometryProvider(Protocol):
    """Interface consumed by S3+: geometry for a stack at an epoch and (optionally) a point."""

    def geometry(
        self, stack_id: str, date: str, lon: float | None = None, lat: float | None = None
    ) -> LosGeometry:
        """Geometry for a stack at ``date`` (and point, for per-pixel providers)."""
        ...


class AoiCentreProvider:
    """Per-granule values measured at the Area-E centre (``data/geometry_measured.json``).

    A pair spans two granules; the secondary-date granule is not mixed with the reference:
    values are looked up for the reference-date granule and the mean heading/incidence of
    the two is only used when both exist. Missing granule or null values raise.
    """

    def __init__(self, path: str | Path, stack_pass: dict[str, str]):
        """Load the measured-geometry JSON; ``stack_pass`` maps stack_id to pass direction."""
        self._doc = json.loads(Path(path).read_text())
        self._pass = stack_pass
        self._src = str(path)

    def _lookup(self, stack_id: str, date: str) -> dict:
        stacks = self._doc["stacks"]
        key = next((k for k in stacks if k.split("/", 1)[-1] == stack_id), None)
        if key is None:
            raise GeometryUnmeasuredError(f"{stack_id}: no measured geometry in {self._src}")
        compact = date.replace("-", "")
        for g in stacks[key]:
            if f"_{compact}T" in g["granule"]:
                if g.get("heading_deg") is None or g.get("incidence_deg") is None:
                    raise GeometryUnmeasuredError(f"{stack_id} {date}: null geometry")
                return g | {"_key": key}
        raise GeometryUnmeasuredError(f"{stack_id} {date}: granule not in {self._src}")

    def geometry(
        self, stack_id: str, date: str, lon: float | None = None, lat: float | None = None
    ) -> LosGeometry:
        """Geometry for ``stack_id`` at ``date`` (point arguments ignored: one centre value)."""
        g = self._lookup(stack_id, date)
        return LosGeometry(
            g["heading_deg"],
            g["incidence_deg"],
            self._pass[stack_id],
            f"{self._src}#{g['_key']}:{g['granule']}",
        )


class PerPixelProvider:
    """S2b: incidence interpolated from the annotation geolocationGrid at each point.

    Heading is the granule's single ``platformHeading``. Granule lookup reuses the measured-
    geometry JSON; XML comes from ``cache`` (see :func:`annotations.fetch_all`). Points outside
    the grid's convex hull raise (no extrapolation). If the XML is not cached and a ``fallback``
    provider is given, that is used and the provenance says so; otherwise it raises.
    """

    def __init__(
        self,
        cache: str | Path,
        measured_json: str | Path,
        stack_pass: dict[str, str],
        fallback: GeometryProvider | None = None,
    ):
        """``cache``: annotation XML directory; ``fallback``: e.g. an AoiCentreProvider."""
        self._cache = Path(cache)
        self._centre = AoiCentreProvider(measured_json, stack_pass)
        self._pass = stack_pass
        self._fallback = fallback
        self._grids: dict[str, Any] = {}

    def _grid(self, stack_id: str, date: str) -> tuple[Any, str] | None:
        g = self._centre._lookup(stack_id, date)
        path = self._cache / annotations.cache_name(g["granule"])
        if not path.exists():
            return None
        if g["granule"] not in self._grids:
            self._grids[g["granule"]] = annotations.parse_annotation(path.read_bytes())
        return self._grids[g["granule"]], f"{path.name}"

    def incidence_grid(
        self, stack_id: str, date: str, lon: np.ndarray, lat: np.ndarray
    ) -> np.ndarray:
        """Incidence (deg) on arrays of coordinates; NaN outside the annotation grid."""
        got = self._grid(stack_id, date)
        if got is None:
            raise GeometryUnmeasuredError(f"{stack_id} {date}: annotation XML not cached")
        return got[0].incidence_at(lon, lat)

    def geometry(
        self, stack_id: str, date: str, lon: float | None = None, lat: float | None = None
    ) -> LosGeometry:
        """Geometry at (lon, lat); both are required for the per-pixel provider."""
        if lon is None or lat is None:
            raise ValueError("PerPixelProvider needs lon and lat")
        got = self._grid(stack_id, date)
        if got is None:
            if self._fallback is None:
                raise GeometryUnmeasuredError(f"{stack_id} {date}: annotation XML not cached")
            fb = self._fallback.geometry(stack_id, date, lon, lat)
            return LosGeometry(
                fb.heading_deg, fb.incidence_deg, fb.pass_direction, "FALLBACK " + fb.provenance
            )
        grid, name = got
        inc = float(grid.incidence_at(np.array(lon), np.array(lat)))
        if not np.isfinite(inc):
            raise GeometryUnmeasuredError(f"{stack_id} {date}: ({lon},{lat}) outside grid")
        return LosGeometry(
            grid.heading_deg, inc, self._pass[stack_id], f"annotation geolocationGrid {name}"
        )
