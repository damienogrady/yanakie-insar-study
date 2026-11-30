"""S1: per-pair QA with the owner-approved D6 gates (PROPOSAL-postprocessing §4).

Gates (defaults are the approved values; changing them requires owner sign-off and is
recorded in every QA record):
  * exclude if unwrapped-phase edge jump > 2*pi rms across >= 2 borders;
  * exclude if mean coherence < 0.3;
  * exclude if no-data fraction > 0.40, measured over the pair's *valid footprint* (owner
    ruling 26 Nov 2026): the part of the AOI the stack's burst actually covers, i.e. pixels
    valid in >= 50% of the stack's pairs. Full-AOI no-data stays recorded (informational).

Operationalisation choices the gate wording leaves open (flagged to the owner):
  * region: gates are evaluated over ``gate_region`` (``aoi`` = confirmed Area-E box,
    ``frame`` = the whole product grid). Frame values are always recorded as well.
  * no-data basis: ``footprint`` (default, ruling) or ``region`` (literal full region).
    Footprint excess is computed per stack after all pairs are read (``cli._footprint_pass``),
    then the decision is re-applied with :func:`decide`.
  * no-data: pixel is no-data when the unwrapped phase or coherence is non-finite.
  * border: the four sides of the valid-data footprint (outward-normal quadrant of the
    footprint boundary). Jump = median unwrapped phase in a strip just inside the edge minus
    the strip behind it, per boundary segment; rms over segments.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from yanakie.provenance import sha256_file

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

GATE_VERSION = "D6-v2"
TWO_PI = 2 * np.pi


@dataclass(frozen=True)
class QAThresholds:
    """Configurable D6 gate thresholds."""

    edge_jump_rms_rad: float = TWO_PI
    min_borders_exceeding: int = 2
    min_mean_coherence: float = 0.3
    max_nodata_fraction: float = 0.40
    gate_region: str = "aoi"  # "aoi" | "frame"
    nodata_basis: str = "footprint"  # "footprint" | "region"
    strip_px: int = 6
    segment_px: int = 64
    min_island_px: int = 2000
    aliasing_fringe_rad_px: float = np.pi / 2


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % TWO_PI - np.pi


def aoi_window(ds: Any, bbox: tuple[float, float, float, float]):
    """Pixel window of ``bbox`` clipped to the raster, or None if there is no overlap."""
    from rasterio.windows import Window, from_bounds

    w = from_bounds(*bbox, transform=ds.transform)
    col0, row0 = max(int(np.floor(w.col_off)), 0), max(int(np.floor(w.row_off)), 0)
    col1 = min(int(np.ceil(w.col_off + w.width)), ds.width)
    row1 = min(int(np.ceil(w.row_off + w.height)), ds.height)
    if col1 <= col0 or row1 <= row0:
        return None
    return Window(col0, row0, col1 - col0, row1 - row0)


def _edge_jumps(unw: np.ndarray, valid: np.ndarray, t: QAThresholds) -> dict[str, Any]:
    """Per-side rms jump of unwrapped phase across the footprint boundary."""
    k = t.strip_px
    if valid.sum() < 100:
        return {"n_borders_exceeding": 0, "borders": {}, "n_segments": 0}
    filled = ndimage.binary_fill_holes(valid)
    inner1 = ndimage.binary_erosion(filled, iterations=k)
    inner2 = ndimage.binary_erosion(filled, iterations=2 * k)
    edge = valid & ~inner1  # strip just inside the boundary
    behind = valid & inner1 & ~inner2  # strip behind it
    sm = ndimage.gaussian_filter(filled.astype(np.float32), 4)
    gy, gx = np.gradient(sm)
    # outward normal = -grad(mask); quadrant: N/S use rows (down = +y), E/W columns
    side = np.where(np.abs(gx) > np.abs(gy), np.where(gx < 0, 1, 3), np.where(gy < 0, 2, 0))
    names = {0: "north", 1: "east", 2: "south", 3: "west"}
    # segment ids: coarse blocks so a segment is a localised stretch of one side
    rr, cc = np.nonzero(edge)
    seg = (rr // t.segment_px) * 100000 + (cc // t.segment_px)
    out: dict[str, Any] = {}
    nseg = 0
    for s, name in names.items():
        sel = side[rr, cc] == s
        deltas = []
        for sid in np.unique(seg[sel]):
            m = sel & (seg == sid)
            if m.sum() < 30:
                continue
            r0, r1 = rr[m].min(), rr[m].max() + 1
            c0, c1 = cc[m].min(), cc[m].max() + 1
            e = unw[r0:r1, c0:c1][edge[r0:r1, c0:c1] & (side[r0:r1, c0:c1] == s)]
            bm = behind[max(r0 - k, 0) : r1 + k, max(c0 - k, 0) : c1 + k]
            bv = unw[max(r0 - k, 0) : r1 + k, max(c0 - k, 0) : c1 + k][bm]
            if e.size >= 30 and bv.size >= 30:
                deltas.append(float(np.median(e) - np.median(bv)))
        nseg += len(deltas)
        if deltas:
            out[name] = {
                "n_segments": len(deltas),
                "rms_jump_rad": float(np.sqrt(np.mean(np.square(deltas)))),
            }
    exceed = sum(1 for v in out.values() if v["rms_jump_rad"] > t.edge_jump_rms_rad)
    return {"n_borders_exceeding": exceed, "borders": out, "n_segments": nseg}


def region_metrics(
    wrapped: np.ndarray, unw: np.ndarray, coh: np.ndarray, t: QAThresholds
) -> dict[str, Any]:
    """All S1 metrics over one array region."""
    valid = np.isfinite(unw) & np.isfinite(coh)
    n = valid.size
    m: dict[str, Any] = {"n_pixels": int(n), "nodata_fraction": float(1 - valid.sum() / n)}
    c = coh[valid]
    m["mean_coherence"] = float(c.mean()) if c.size else None
    m["coherence_hist"] = np.histogram(c, bins=10, range=(0, 1))[0].tolist() if c.size else []
    m["coherence_p10_p50_p90"] = (
        [float(x) for x in np.percentile(c, [10, 50, 90])] if c.size else None
    )
    if valid.sum() < 100:
        return m | {"fringe_rate_rad_px": None, "aliasing_flag": None}
    w_ok = np.isfinite(wrapped)
    dx = np.abs(_wrap(np.diff(wrapped, axis=1)))
    dy = np.abs(_wrap(np.diff(wrapped, axis=0)))
    dx, dy = dx[np.isfinite(dx)], dy[np.isfinite(dy)]
    fr = float(np.median(np.concatenate([dx, dy]))) if dx.size + dy.size else None
    m["fringe_rate_rad_px"] = fr
    m["aliasing_flag"] = bool(fr is not None and fr > t.aliasing_fringe_rad_px)
    both = valid & w_ok
    resid = np.abs(_wrap(unw[both] - wrapped[both])) if both.any() else np.array([])
    m["unw_wrapped_inconsistent_frac"] = float((resid > 0.5).mean()) if resid.size else None
    lab, nlab = ndimage.label(valid)
    sizes = ndimage.sum(valid, lab, range(1, nlab + 1)) if nlab else np.array([])
    big = [i + 1 for i, s in enumerate(sizes) if s >= t.min_island_px]
    m["n_components"] = int(nlab)
    m["n_islands_ge_min"] = len(big)
    m["largest_component_frac"] = float(sizes.max() / valid.sum()) if nlab else None
    if len(big) > 1:
        main = int(np.argmax(sizes)) + 1
        ref = np.median((unw - wrapped)[(lab == main) & w_ok]) if w_ok.any() else 0.0
        offs = []
        for i in big:
            if i == main:
                continue
            sel = (lab == i) & w_ok
            if sel.any():
                offs.append(float(np.median((unw - wrapped)[sel]) - ref) / TWO_PI)
        m["island_offsets_2pi_units"] = [round(x, 3) for x in offs]
    m |= {"edge_jump": _edge_jumps(unw, valid, t)}
    return m


def decide(
    frame: dict[str, Any],
    aoi: dict[str, Any] | None,
    t: QAThresholds,
    footprint_excess: float | None = None,
) -> dict[str, Any]:
    """Apply the D6 gates; every exclusion carries a machine-readable reason.

    With ``nodata_basis="footprint"`` the no-data gate needs ``footprint_excess`` (share of the
    stack footprint missing in this pair); when it is None the gate is not evaluated and the
    decision is flagged ``nodata_gate_pending``.
    """
    g = aoi if (t.gate_region == "aoi" and aoi is not None) else frame
    reasons: list[dict[str, Any]] = []
    if t.gate_region == "aoi" and aoi is None:
        reasons.append(
            {
                "gate": "aoi_coverage",
                "value": 0.0,
                "threshold": None,
                "detail": "AOI does not overlap the product grid",
            }
        )
    pending = False
    if t.nodata_basis == "footprint":
        nd, basis = footprint_excess, "valid_footprint"
        pending = nd is None
    else:
        nd, basis = g.get("nodata_fraction", 1.0), t.gate_region
    if nd is not None and nd > t.max_nodata_fraction:
        reasons.append(
            {
                "gate": "nodata_fraction",
                "value": nd,
                "threshold": t.max_nodata_fraction,
                "basis": basis,
            }
        )
    mc = g.get("mean_coherence")
    if mc is None or mc < t.min_mean_coherence:
        reasons.append({"gate": "mean_coherence", "value": mc, "threshold": t.min_mean_coherence})
    ej = g.get("edge_jump", {}).get("n_borders_exceeding", 0)
    if ej >= t.min_borders_exceeding:
        reasons.append(
            {
                "gate": "edge_jump",
                "value": ej,
                "threshold": t.min_borders_exceeding,
                "detail": f"borders with rms jump > {t.edge_jump_rms_rad:.3f} rad",
            }
        )
    return {
        "decision": "exclude" if reasons else "pass",
        "reasons": reasons,
        "region": t.gate_region,
        "nodata_basis": t.nodata_basis,
        "nodata_gate_pending": pending,
    }


def qa_pair(
    tif: Path, aoi_bbox: tuple[float, float, float, float], t: QAThresholds | None = None
) -> dict[str, Any]:
    """QA record for one product GeoTIFF (read-only)."""
    import rasterio

    t = t or QAThresholds()
    with rasterio.open(tif) as ds:
        if ds.count != 3:
            return {"decision": "exclude", "reasons": [{"gate": "bands", "value": ds.count}]}
        wrapped, unw, coh = ds.read()
        win = aoi_window(ds, aoi_bbox)
        aoi = None
        if win is not None:
            sl = win.toslices()
            aoi = region_metrics(wrapped[sl], unw[sl], coh[sl], t)
            aoi["aoi_window_px"] = [
                int(win.col_off),
                int(win.row_off),
                int(win.width),
                int(win.height),
            ]
            aoi["aoi_frac_of_box_covered"] = float(
                (win.width * win.height)
                / max(
                    1,
                    (aoi_bbox[2] - aoi_bbox[0])
                    / abs(ds.transform.a)
                    * (aoi_bbox[3] - aoi_bbox[1])
                    / abs(ds.transform.e),
                )
            )
    frame = region_metrics(wrapped, unw, coh, t)
    dec = decide(frame, aoi, t)
    return {
        **dec,
        "frame": frame,
        "aoi": aoi,
        "provenance": {
            "gate_version": GATE_VERSION,
            "thresholds": asdict(t),
            "input_sha256": sha256_file(tif),
            "aoi_bbox": list(aoi_bbox),
        },
    }
