"""S5: tropospheric correction (MintPy ``tropo_pyaps3`` / pyaps3 ERA5), local only.

Corrected and uncorrected series are both kept; nothing is overwritten. The closure gate stays on
the uncorrected series. The CDS key in ``~/.cdsapirc`` is used by pyaps3 and never read here.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

DEM_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_"
    "{ew}{lon:03d}_00_DEM/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
)
DEM_SOURCE = "Copernicus DEM GLO-30 (DSM, EGM2008 heights), AWS open data, tile COG"
_TIME_RE = re.compile(r"phase_coh_(\d{8})T(\d{6})_(\d{8})T(\d{6})\.tif$")


def dem_tile_url(lon: float, lat: float) -> str:
    """URL of the 1x1 degree GLO-30 tile containing (lon, lat)."""
    la = int(np.ceil(-lat)) if lat < 0 else int(np.floor(lat))
    lo = int(np.ceil(-lon)) if lon < 0 else int(np.floor(lon))
    return DEM_URL.format(ns="S" if lat < 0 else "N", lat=la, ew="W" if lon < 0 else "E", lon=lo)


def sample_dem(lon: np.ndarray, lat: np.ndarray, cache: Path) -> tuple[np.ndarray, dict]:
    """Bilinear DEM heights [m] at the grid; the tile windows are cached outside git."""
    import rasterio
    from rasterio.windows import from_bounds

    cache.mkdir(parents=True, exist_ok=True)
    pad = 0.01
    w, s, e, n = lon.min() - pad, lat.min() - pad, lon.max() + pad, lat.max() + pad
    url = dem_tile_url(float((w + e) / 2), float((s + n) / 2))
    key = cache / f"dem_{w:.4f}_{s:.4f}_{e:.4f}_{n:.4f}.npz"
    if key.exists():
        z = np.load(key)
        arr, tr = z["arr"], z["tr"]
    else:
        with rasterio.open("/vsicurl/" + url) as ds:
            win = from_bounds(w, s, e, n, ds.transform).round_offsets().round_lengths()
            arr = ds.read(1, window=win).astype("float32")
            tr = np.array(ds.window_transform(win))[:6]
        np.savez(key, arr=arr, tr=tr)
    x0, dx, _, y0, _, dy = tr[2], tr[0], tr[1], tr[5], tr[3], tr[4]
    fx = (lon - x0) / dx - 0.5
    fy = (lat - y0) / dy - 0.5
    from scipy.ndimage import map_coordinates

    h = map_coordinates(arr, [fy, fx], order=1, mode="nearest").astype("float32")
    return h, {
        "source": DEM_SOURCE,
        "tile_url": url,
        "interpolation": "bilinear",
        "height_min_max_m": [float(h.min()), float(h.max())],
    }


def acquisition_utc(catalogue_rows) -> dict[str, float]:
    """Per-date UTC seconds-of-day from the burst timestamps in product file names."""
    secs: dict[str, list[float]] = {}
    for p in catalogue_rows.tif_path:
        m = _TIME_RE.search(str(p))
        if not m:
            continue
        for d, t in ((m.group(1), m.group(2)), (m.group(3), m.group(4))):
            secs.setdefault(d, []).append(int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:]))
    return {d: float(np.mean(v)) for d, v in secs.items()}


def era5_hour(seconds: float) -> str:
    """Closest ERA5 hour (HH) to the acquisition time."""
    return f"{int(round(seconds / 3600.0)) % 24:02d}"


def write_geometry_with_height(geom_in: Path, geom_out: Path, height: np.ndarray, meta: dict):
    """Copy the fullpass geometry and add the DEM ``height`` dataset (MintPy requirement)."""
    import h5py

    with h5py.File(geom_in) as src, h5py.File(geom_out, "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        for k in src:
            dst.create_dataset(k, data=src[k][:])
        dst.create_dataset("height", data=height)
        dst.attrs["NOTE_HEIGHT"] = json.dumps(meta)


def correction_stats(ts_raw: np.ndarray, ts_cor: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Correction magnitude vs signal over coherent pixels (all in the series' unit, metres)."""
    delta = ts_raw - ts_cor
    m = mask[None].repeat(len(ts_raw), 0)
    dd = np.where(m, delta, np.nan)
    rr = np.where(m, ts_raw, np.nan)
    rc = np.where(m, ts_cor, np.nan)

    def rms(a):
        return float(np.sqrt(np.nanmean(a**2)))

    # epoch scatter: spatial std per epoch (after removing the spatial mean per epoch)
    sp = lambda a: float(np.nanmedian(np.nanstd(a, axis=(1, 2))))  # noqa: E731
    return {
        "delta_rms_mm": rms(dd) * 1e3,
        "delta_spatial_std_median_mm": sp(dd) * 1e3,
        "uncorrected_spatial_std_median_mm": sp(rr) * 1e3,
        "corrected_spatial_std_median_mm": sp(rc) * 1e3,
        "n_px": int(mask.sum()),
    }


def grib_name(date: str, hour: str, snwe: tuple[int, int, int, int]) -> str:
    """MintPy's ERA5 grib file name for a date/hour/extent."""

    def f(v, pos, neg):
        return f"{pos}{v}" if v >= 0 else f"{neg}{-v}"

    s_, n_, w_, e_ = snwe
    area = f"{f(s_, 'N', 'S')}_{f(n_, 'N', 'S')}_{f(w_, 'E', 'W')}_{f(e_, 'E', 'W')}"
    return f"ERA5_{area}_{date}_{hour}.grb"


def prefetch(dates: list[str], hour: str, weather_dir: Path, snwe, workers: int = 4) -> dict:
    """Download ERA5 grib files in parallel (pyaps3/CDS); skips files already present."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pyaps3 as pa

    out = weather_dir / "ERA5"
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates if not (out / grib_name(d, hour, snwe)).exists()]
    t0 = time.time()

    def one(d: str) -> tuple[str, bool]:
        fn = out / grib_name(d, hour, snwe)
        for _ in range(3):
            try:
                pa.ECMWFdload([d], hour, str(out), model="ERA5", snwe=snwe, flist=[str(fn)])
            except Exception:  # noqa: BLE001 - retried; failure reported below
                continue
            if fn.exists() and fn.stat().st_size > 0:
                return d, True
        return d, False

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, todo))
    failed = [d for d, ok in res if not ok]
    return {
        "requested": len(dates),
        "downloaded": len(todo) - len(failed),
        "already_cached": len(dates) - len(todo),
        "failed": failed,
        "wall_s": round(time.time() - t0, 1),
        "workers": workers,
    }


def run_component(
    stack_dir: Path,
    comp: str,
    rows,
    weather_dir: Path,
    dem_cache: Path,
    tcoh: float = 0.7,
    workers: int = 4,
) -> dict[str, Any]:
    """Run S5 on one component of a fullpass stack; returns the provenance/diagnostic record."""
    import h5py
    import mintpy
    import pyaps3
    from mintpy.tropo_pyaps3 import get_snwe

    cdir = stack_dir / f"comp{comp}"
    s5 = cdir / "s5"
    s5.mkdir(exist_ok=True)
    ts_file = cdir / "timeseries.h5"
    with h5py.File(ts_file) as f:
        ts_dates = [d.decode() for d in f["date"][:]]
        ts_raw = f["timeseries"][:]
    sec = acquisition_utc(rows)
    mine = [sec[d] for d in ts_dates if d in sec]
    hours = Counter(era5_hour(s) for s in mine)
    hour = hours.most_common(1)[0][0]
    center = float(np.mean(mine))
    with h5py.File(stack_dir / "geometryGeo.h5") as g:
        lon, lat = g["longitude"][:], g["latitude"][:]
        meta = {k: str(v) for k, v in g.attrs.items()}
    height, dem_meta = sample_dem(lon, lat, dem_cache)
    geom = s5 / "geometryGeo_dem.h5"
    write_geometry_with_height(stack_dir / "geometryGeo.h5", geom, height, dem_meta)
    # MintPy reads CENTER_LINE_UTC from the series file; keep the fullpass original untouched
    ts_in = s5 / "timeseries_in.h5"
    with h5py.File(ts_file) as src, h5py.File(ts_in, "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        for k in src:
            dst.create_dataset(k, data=src[k][:])
        dst.attrs["CENTER_LINE_UTC"] = f"{center:.1f}"
    snwe = tuple(int(x) for x in get_snwe(meta, str(geom)))
    pre = prefetch(ts_dates, hour, weather_dir, snwe, workers)
    out = cdir / "timeseries_ERA5.h5"
    cmd = [
        sys.executable, "-m", "mintpy.cli.tropo_pyaps3",
        "-f", str(ts_in), "-g", str(geom), "-m", "ERA5", "-w", str(weather_dir),
        "--tropo-file", str(s5 / "ERA5.h5"), "-o", str(out),
    ]  # fmt: skip
    log = s5 / "tropo_pyaps3.log"
    with open(log, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=s5, check=False)
    if pre["failed"] or r.returncode != 0 or not out.exists():
        return {"status": "failed", "returncode": r.returncode, "prefetch": pre, "log": str(log)}
    with h5py.File(out) as f:
        ts_cor = f["timeseries"][:]
    with h5py.File(cdir / "temporalCoherence.h5") as f:
        mask = f["temporalCoherence"][:] >= tcoh
    stats = correction_stats(ts_raw, ts_cor, mask)
    return {
        "status": "computed",
        "tropo.method": "pyaps3-era5",
        "pyaps3_version": pyaps3.__version__,
        "mintpy_version": mintpy.__version__,
        "weather_model": "ERA5 hourly pressure levels via CDS (pyaps3)",
        "hour_utc_used": hour,
        "center_line_utc_s": center,
        "hour_histogram": dict(hours),
        "n_dates": len(ts_dates),
        "snwe": list(snwe),
        "uncorrected_file": str(ts_file),
        "corrected_file": str(out),
        "dem": dem_meta,
        "tcoh_mask_min": tcoh,
        "prefetch": pre,
        "stats": stats,
        "gate_basis": "uncorrected series (unchanged)",
    }


def quality_flag(stats: dict[str, Any]) -> str | None:
    """Flag when the correction magnitude is comparable to the signal scale (DESIGN-S5-S7 §2.3)."""
    ratio = stats["delta_spatial_std_median_mm"] / max(
        stats["uncorrected_spatial_std_median_mm"], 1e-9
    )
    if ratio >= 0.5:
        return f"tropo_correction_comparable_to_signal: delta/uncorrected spatial std = {ratio:.2f}"
    return None
