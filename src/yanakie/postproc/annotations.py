"""S2b: SLC annotation geolocation grids -> per-pixel incidence (heading is one value per granule).

Annotation XML is fetched from CDSE S3 (keys from env only: CDSE_S3_ACCESS_KEY /
CDSE_S3_SECRET_KEY) into a cache directory *outside git*; only a manifest of sizes and sha256
is written alongside. The granule -> annotation key list comes from the D3 probe output.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import LinearNDInterpolator


@dataclass(frozen=True)
class AnnotationGrid:
    """geolocationGrid nodes (lon, lat, incidence) plus the granule's platformHeading."""

    lon: np.ndarray
    lat: np.ndarray
    incidence: np.ndarray
    line: np.ndarray
    pixel: np.ndarray
    heading_deg: float

    def interpolator(self) -> LinearNDInterpolator:
        """Linear interpolant in lon/lat (same method as scripts/measure_geometry.py)."""
        return LinearNDInterpolator(np.column_stack([self.lon, self.lat]), self.incidence)

    def incidence_at(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Incidence (deg) at the given coordinates; NaN outside the grid's convex hull."""
        return self.interpolator()(lon, lat)

    def incidence_native(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Independent check: bilinear in the native (line, pixel) node lattice.

        Points are first mapped to (line, pixel) by linear interpolation of the node
        coordinates, then bilinear on the node lattice (a different interpolation basis from
        :meth:`incidence_at`, so agreement is a real cross-check).
        """
        lines, pixels = np.unique(self.line), np.unique(self.pixel)
        xy = np.column_stack([self.lon, self.lat])
        ql = LinearNDInterpolator(xy, self.line.astype(float))(lon, lat)
        qp = LinearNDInterpolator(xy, self.pixel.astype(float))(lon, lat)
        table = np.full((lines.size, pixels.size), np.nan)
        li = np.searchsorted(lines, self.line)
        pi = np.searchsorted(pixels, self.pixel)
        table[li, pi] = self.incidence
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((lines, pixels), table, bounds_error=False, fill_value=np.nan)
        return f(np.column_stack([ql.ravel(), qp.ravel()])).reshape(lon.shape)


def parse_annotation(raw: bytes) -> AnnotationGrid:
    """Parse heading and geolocation grid from annotation XML bytes."""
    root = ET.fromstring(raw)
    heading = float(next(e.text for e in root.iter("platformHeading"))) % 360.0
    pts = [
        (
            float(p.findtext("longitude")),
            float(p.findtext("latitude")),
            float(p.findtext("incidenceAngle")),
            int(p.findtext("line")),
            int(p.findtext("pixel")),
        )
        for p in root.iter("geolocationGridPoint")
    ]
    a = np.array(pts)
    return AnnotationGrid(
        a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(int), a[:, 4].astype(int), heading
    )


def s3_client() -> Any:
    """CDSE eodata S3 client; keys from env only."""
    import boto3

    return boto3.client(
        "s3",
        endpoint_url="https://eodata.dataspace.copernicus.eu",
        aws_access_key_id=os.environ["CDSE_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["CDSE_S3_SECRET_KEY"],
    )


def cache_name(granule_id: str) -> str:
    """Cache filename for a granule's annotation XML."""
    return granule_id.removesuffix(".SAFE") + ".annotation.xml"


def fetch_all(
    probe_json: Path, cache: Path, threads: int = 8, s3: Any = None, limit: int | None = None
) -> dict[str, Any]:
    """Download missing annotation XMLs listed in the D3 probe (idempotent; size-verified).

    Returns a manifest {granule: {bytes, sha256, annotation_path}} also written to
    ``cache/manifest.json``. Existing files whose size matches the probe's HEAD size are kept.
    """
    probe = json.loads(probe_json.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    todo = [g for g in probe["granules"] if g.get("on_s3")][:limit]
    s3 = s3 or s3_client()

    def one(g: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        path = cache / cache_name(g["granule_id"])
        if not (path.exists() and path.stat().st_size == g["size_bytes"]):
            for attempt in range(4):
                try:
                    raw = s3.get_object(Bucket="eodata", Key=g["annotation_path"])["Body"].read()
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(2**attempt)
            else:
                raise RuntimeError(f"download failed: {g['granule_id']}")
            if len(raw) != g["size_bytes"]:
                raise RuntimeError(f"size mismatch {g['granule_id']}: {len(raw)}")
            path.write_bytes(raw)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return g["granule_id"], {
            "bytes": path.stat().st_size,
            "sha256": sha,
            "annotation_path": g["annotation_path"],
        }

    with ThreadPoolExecutor(threads) as ex:
        manifest = dict(ex.map(one, todo))
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest
