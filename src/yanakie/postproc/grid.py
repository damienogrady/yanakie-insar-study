"""S7: fusion check and natural-neighbour gridding (Etherington 2020, vendored) with ê fields.

Computation grid EPSG:7855 (GDA2020 MGA55); export EPSG:4326 (bilinear reprojection, stated).
ê (expected-|error| field from the NN cross-validation) and the NN-interpolated per-point
1-sigma are written as SEPARATE bands; they are not combined (calibration pending).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

COMPUTE_EPSG = 7855
EXPORT_EPSG = 4326
MIN_OVERLAP_DAYS = 365.0
MIN_CYCLES_FOR_SEASONAL = 2.0
_NNI = Path(__file__).parents[1] / "vendor/etherington2020/discreteNaturalNeighbourInterpolation.py"


def load_nni() -> Any:
    """Import the vendored (unmodified, hash-pinned) Etherington module."""
    spec = importlib.util.spec_from_file_location("etherington_nni", _NNI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fusion_status(comps: list[dict[str, Any]], min_overlap_days: float = MIN_OVERLAP_DAYS) -> dict:
    """Asc+desc fusion needs rate_usable components of both passes that overlap in time.

    ``comps``: dicts with pass_direction, rate_usable, first/last (YYYYMMDD), id. Returns an
    explicit status ('empty' with the reason, or the usable pairs); never silently succeeds.
    """
    import datetime as dt

    def d(s: str) -> dt.date:
        return dt.datetime.strptime(s, "%Y%m%d").date()

    usable = [c for c in comps if c["rate_usable"]]
    asc = [c for c in usable if c["pass_direction"] == "ascending"]
    desc = [c for c in usable if c["pass_direction"] == "descending"]
    out: dict[str, Any] = {
        "min_overlap_days": min_overlap_days,
        "ascending_rate_usable": [c["id"] for c in asc],
        "descending_rate_usable": [c["id"] for c in desc],
        "pairs": [],
        "ranges": {c["id"]: [c["first"], c["last"]] for c in usable},
    }
    for a in asc:
        for e in desc:
            lo = max(d(a["first"]), d(e["first"]))
            hi = min(d(a["last"]), d(e["last"]))
            ov = (hi - lo).days
            if ov >= min_overlap_days:
                out["pairs"].append({"asc": a["id"], "desc": e["id"], "overlap_days": ov})
            else:
                out.setdefault("rejected", []).append(
                    {"asc": a["id"], "desc": e["id"], "overlap_days": max(ov, 0)}
                )
    if out["pairs"]:
        out["status"] = "available"
    else:
        reason = (
            "no rate_usable ascending component"
            if not asc
            else "no rate_usable descending component"
            if not desc
            else f"rate_usable asc/desc components overlap < {min_overlap_days:g} d"
        )
        out["status"] = "empty"
        out["reason"] = reason
    return out


def seasonal_grids_allowed(span_days: float, mode: str) -> tuple[bool, str]:
    """Amplitude/phase grids only for >= 2 full annual cycles and an annual-fitting S4b mode."""
    cycles = span_days / 365.25
    if mode != "trend_and_annual":
        return False, f"S4b mode '{mode}' did not fit annual terms"
    if cycles < MIN_CYCLES_FOR_SEASONAL:
        return False, f"span {cycles:.2f} cycles < {MIN_CYCLES_FOR_SEASONAL:g}"
    return True, f"span {cycles:.2f} cycles"


def lonlat_to_mga55(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:4326 -> EPSG:7855."""
    from pyproj import Transformer

    t = Transformer.from_crs(4326, COMPUTE_EPSG, always_xy=True)
    x, y = t.transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def make_domain(x: np.ndarray, y: np.ndarray, cell: float) -> list[float]:
    """Etherington domain C = [xMin, yMin, nRow, nCol, cellSize] covering the points."""
    xmin = np.floor(x.min() / cell) * cell
    ymin = np.floor(y.min() / cell) * cell
    ncol = int(np.ceil((x.max() - xmin) / cell)) + 1
    nrow = int(np.ceil((y.max() - ymin) / cell)) + 1
    return [float(xmin), float(ymin), nrow, ncol, float(cell)]


def grid_field(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, domain: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """NN interpolation and ê (the cross-validation error-distance field) for z at points x, y."""
    nni, e_hat = load_nni().nni(np.column_stack([x, y, z]), domain)
    return np.asarray(nni), np.asarray(e_hat)


def nearest_point_distance(x: np.ndarray, y: np.ndarray, domain: list[float]) -> np.ndarray:
    """Distance (m) from each grid-cell centre to the nearest data point (nRow x nCol)."""
    from scipy.spatial import cKDTree

    nn = load_nni()
    c = nn.rasterDomainCellCoordinates(domain)
    d, _ = cKDTree(np.column_stack([x, y])).query(c)
    return d.reshape(int(domain[2]), int(domain[3]))


def seasonal_components(amp: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian components of the annual term (interpolate these, not the wrapped phase)."""
    return amp * np.cos(phase), amp * np.sin(phase)


def amp_phase_from_components(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`seasonal_components`."""
    return np.hypot(a, b), np.arctan2(b, a)


def write_geotiff(path: Path, bands: dict[str, np.ndarray], domain: list[float], nodata=np.nan):
    """Write EPSG:7855 bands (north-up) as a float32 GeoTIFF with band descriptions."""
    import rasterio
    from rasterio.transform import from_origin

    xmin, ymin, nrow, ncol, cell = domain
    tr = from_origin(xmin, ymin + nrow * cell, cell, cell)
    with rasterio.open(
        path, "w", driver="GTiff", height=nrow, width=ncol, count=len(bands), dtype="float32",
        crs=f"EPSG:{COMPUTE_EPSG}", transform=tr, nodata=nodata,
    ) as ds:  # fmt: skip
        for i, (name, arr) in enumerate(bands.items(), 1):
            ds.write(arr.astype("float32"), i)
            ds.set_band_description(i, name)


def reproject_to_4326(src: Path, dst: Path) -> None:
    """Bilinear reprojection of a 7855 GeoTIFF to EPSG:4326 (resampling is a stated choice)."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    with rasterio.open(src) as s:
        tr, w, h = calculate_default_transform(
            s.crs, f"EPSG:{EXPORT_EPSG}", s.width, s.height, *s.bounds
        )
        prof = s.profile | {"crs": f"EPSG:{EXPORT_EPSG}", "transform": tr, "width": w, "height": h}
        with rasterio.open(dst, "w", **prof) as d:
            for i in range(1, s.count + 1):
                reproject(
                    rasterio.band(s, i), rasterio.band(d, i), resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                )  # fmt: skip
                d.set_band_description(i, s.descriptions[i - 1])


def grid_component(
    pts_dir: Path,
    stack_dir: Path,
    comp: str,
    out_dir: Path,
    cell_m: float = 100.0,
    max_gap_m: float = 300.0,
) -> dict[str, Any]:
    """Grid one exported component: velocity+ê, NN sigma, and (if allowed) amplitude/phase."""
    import h5py
    from insar_geodesy_core.conventions import read_points

    from yanakie.postproc.export import sign_of_product

    pts = read_points(pts_dir / "points.geoparquet")
    rep = json.loads((stack_dir / "report.json").read_text())["components"][comp]
    x, y = lonlat_to_mga55(pts.lon.to_numpy(), pts.lat.to_numpy())
    dom = make_domain(x, y, cell_m)
    vel, e_vel = grid_field(x, y, pts.velocity_mm_yr.to_numpy(), dom)
    sig, _ = grid_field(x, y, pts.velocity_sigma_mm_yr.to_numpy(), dom)
    gap = nearest_point_distance(x, y, dom)
    keep = gap <= max_gap_m
    bands = {
        "velocity_mm_yr": vel,
        "nn_error_distance_ehat_mm_yr": e_vel,
        "velocity_sigma_nn_mm_yr": sig,
    }
    s4b_path = stack_dir / "s4b_report.json"
    s4b = json.loads(s4b_path.read_text()).get(comp, {}) if s4b_path.exists() else {}
    ok, why = seasonal_grids_allowed(rep["span_days"], s4b.get("mode", "none"))
    seasonal: dict[str, Any] = {"produced": ok, "reason": why}
    if ok and not (stack_dir / f"comp{comp}" / "s4b_decomposition.h5").exists():
        ok, seasonal["reason"] = False, "no s4b_decomposition.h5"
        seasonal["produced"] = False
    if ok:
        rc = pts.point_id.str.extract(r"_r(\d+)_c(\d+)").astype(int).to_numpy()
        with h5py.File(stack_dir / f"comp{comp}" / "s4b_decomposition.h5") as f:
            amp = f["annual_amp_m"][:][rc[:, 0], rc[:, 1]] * 1000.0
            ph = f["annual_phase_rad"][:][rc[:, 0], rc[:, 1]]
        a, b = seasonal_components(amp, ph)
        ga, e_a = grid_field(x, y, a, dom)
        gb, _ = grid_field(x, y, b, dom)
        gamp, gph = amp_phase_from_components(ga, gb)
        bands |= {"annual_amplitude_mm": gamp, "annual_phase_rad": gph, "annual_amp_ehat_mm": e_a}
        seasonal["note"] = (
            "phase from NN-interpolated cos/sin components; ehat is that of the cos component"
        )
    for k in bands:
        bands[k] = np.where(keep, bands[k], np.nan)
    out_dir.mkdir(parents=True, exist_ok=True)
    tif7855 = out_dir / "grid_epsg7855.tif"
    write_geotiff(tif7855, bands, dom)
    reproject_to_4326(tif7855, out_dir / "grid_epsg4326.tif")
    qf = json.loads(pts["quality_flags"].iloc[0])
    extra = (
        {"level_pair_sensitive": qf["level_pair_sensitive"]} if "level_pair_sensitive" in qf else {}
    )
    return {
        **extra,
        "domain_xmin_ymin_nrow_ncol_cell": dom,
        "compute_epsg": COMPUTE_EPSG,
        "export_epsg": EXPORT_EPSG,
        "export_resampling": "bilinear",
        "sign_of_product": sign_of_product(str(pts["pass_direction"].iloc[0])),
        "n_points": len(pts),
        "n_cells": int(keep.size),
        "n_cells_valid": int(keep.sum()),
        "coverage_fraction_of_bbox": float(keep.mean()),
        "max_gap_m": max_gap_m,
        "bands": list(bands),
        "seasonal": seasonal,
        "method": "etherington2020:supplementary (vendored, hash-pinned); ehat = cross-validation"
        " error-distance field; ehat and sigma not combined",
    }
