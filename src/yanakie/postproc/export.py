"""S6: emit DESIGN-00 6.1 points.geoparquet and 6.2 timeseries.parquet for rate_usable components.

Round-trips every output through the insar-geodesy-core readers (clamps applied on read).
Velocity/sigma are populated only for rate_usable components; other components are NOT written
(core's validator rejects null velocity/sigma), they get a manifest entry with the reasons.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd

SIGN_VERIFIED_DESC = (
    "verified vs LiCSAR/LiCSBAS convention (positive = toward satellite), desc o45 only; "
    "asc UNVERIFIED (evidence: BUILD-LOG LiCSAR sign check, scripts/licsar_sign_check.py, "
    "scripts/licsar_ts_check.py, outputs licsar_check/)"
)


def sign_of_product(pass_direction: str) -> str:
    """Conditional sign label: only descending o45 was checked against LiCSAR."""
    return SIGN_VERIFIED_DESC if str(pass_direction).lower().startswith("desc") else "UNVERIFIED"


# Owner ruling (BUILD-LOG, c1 unwrap test): rate_usable by the gate, but level/amplitude are
# sensitive to individual pairs; keyed by (stack_id, component).
LEVEL_PAIR_SENSITIVE = {
    ("yanakie-desc-o45", "1"): (
        "level_pair_sensitive: absolute level and amplitude change materially when single pairs "
        "are dropped (see c1_unwrap_test: figures/c1_unwrap_test.json, scripts/c1_unwrap_test.py); "
        "no headline rates"
    ),
    ("yanakie-asc-o126-s1b", "0"): (
        "level_pair_sensitive: absolute level changes materially when single pairs are dropped "
        "(see c0_asc_unwrap_test: figures/c0_asc_unwrap_test.json, "
        "scripts/c0_asc_unwrap_test.py); no headline rates"
    ),
}


SIGMA_VEL_SOURCE = (
    "OLS linear fit of the exported series; sigma = sqrt(diag(s2 (G'G)^-1)), s2 from the fit "
    "residuals (assumes white noise; temporally correlated atmosphere/seasonal signal makes it "
    "optimistic)"
)
SIGMA_EPOCH_SOURCE = (
    "per-point RMS of the series about its S4b LOESS(+annual) fit (s4b_decomposition.h5 "
    "resid_rms_m, mm); constant over epochs; empirical scatter, not a propagated InSAR error"
)


def decimal_years(dates: list[dt.datetime]) -> np.ndarray:
    """Years since the first epoch (float)."""
    t0 = dates[0]
    return np.array([(d - t0).total_seconds() / (365.25 * 86400.0) for d in dates])


def ols_velocity(t_yr: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel OLS slope and its 1-sigma for y (n_t, n_px) against t_yr; units of y per year."""
    n = len(t_yr)
    tc = t_yr - t_yr.mean()
    sxx = float((tc**2).sum())
    yc = y - y.mean(axis=0)
    slope = (tc[:, None] * yc).sum(axis=0) / sxx
    res = yc - tc[:, None] * slope
    s2 = (res**2).sum(axis=0) / (n - 2)
    return slope, np.sqrt(s2 / sxx)


def sensor_label(satellites: list[str]) -> str:
    """Config satellite order is kept; a multi-satellite stack is labelled 'S1A+S1D' (owner ruling).

    Core only warns on sensors outside KNOWN_SENSORS, so the mixed label is not blocked.
    """
    return "+".join(satellites)


def export_component(
    stack_dir: Path,
    comp: str,
    out_dir: Path,
    seconds_of_day: dict[str, float],
    satellites: list[str],
    min_tcoh: float = 0.7,
    use_tropo: bool = True,
) -> dict[str, Any]:
    """Write points/timeseries for one component; returns the manifest record."""
    from insar_geodesy_core.conventions import (
        read_points,
        read_timeseries,
        write_points,
    )

    rep = json.loads((stack_dir / "report.json").read_text())
    c = rep["components"][comp]
    gate = c["gate"]
    rec: dict[str, Any] = {
        "stack_id": rep["stack_id"],
        "window": rep["window"],
        "component": comp,
        "gate_status": gate["status"],
        "rate_usable": gate["rate_usable"],
        "gate_reasons": gate["reasons"],
        "qa_gate": "D6-v2",
    }
    if not gate["rate_usable"]:
        rec["status"] = "not_exported"
        rec["why"] = (
            "velocity/sigma are null for non-rate_usable components and core's 6.1 validator "
            "rejects null/NaN velocity or sigma, so no points.geoparquet is emitted"
        )
        return rec

    cdir = stack_dir / f"comp{comp}"
    tropo_file = cdir / "timeseries_ERA5.h5"
    series_file = tropo_file if (use_tropo and tropo_file.exists()) else cdir / "timeseries.h5"
    rec["tropo_corrected"] = series_file == tropo_file
    rec["series_file"] = series_file.name
    with h5py.File(series_file) as f:
        dates = [d.decode() for d in f["date"][:]]
        ts = f["timeseries"][:].astype(np.float64) * 1000.0
        wavelength = float(f.attrs.get("WAVELENGTH", "nan"))
    with h5py.File(cdir / "temporalCoherence.h5") as f:
        tcoh = f["temporalCoherence"][:]
    with h5py.File(cdir / "s4b_decomposition.h5") as f:
        scat = f["resid_rms_m"][:] * 1000.0
    with h5py.File(stack_dir / "geometryGeo.h5") as g:
        lon, lat, inc = g["longitude"][:], g["latitude"][:], g["incidenceAngle"][:]
        heading = float(g.attrs["HEADING"])
        orbit = str(g.attrs["ORBIT_DIRECTION"]).lower()
    valid = (
        np.isfinite(ts).all(axis=0)
        & (tcoh >= min_tcoh)
        & np.isfinite(scat)
        & (scat > 0)
        & np.isfinite(inc)
    )
    rr, cc = np.nonzero(valid)
    n = len(rr)
    when = [
        dt.datetime.strptime(d, "%Y%m%d").replace(tzinfo=dt.UTC)
        + dt.timedelta(seconds=seconds_of_day[d])
        for d in dates
    ]
    y = ts[:, rr, cc]
    vel, vsig = ols_velocity(decimal_years(when), y)
    ids = [f"{rep['stack_id']}_r{r}_c{k}" for r, k in zip(rr, cc, strict=True)]
    flags = {
        "gate": gate["status"],
        "qa_gate": "D6-v2",
        "tropo_corrected": rec["tropo_corrected"],
        "decomposition": "none (single-geometry LOS)",
        "reference_frame_note": "local-relative to the MintPy reference pixel/date",
        "sign_of_product": sign_of_product(orbit),
        "velocity_sigma_source": SIGMA_VEL_SOURCE,
        "displacement_sigma_source": SIGMA_EPOCH_SOURCE,
        "min_temporal_coherence": min_tcoh,
        "coverage_fraction_of_aoi_grid": c["covered"][
            "fraction_of_aoi_grid_valid_in_ge_50pct_pairs"
        ],
        "extent_wsen": c["covered"]["extent_wsen"],
        "claims": "no geophysical claims",
        **(
            {"level_pair_sensitive": LEVEL_PAIR_SENSITIVE[(rep["stack_id"], comp)]}
            if (rep["stack_id"], comp) in LEVEL_PAIR_SENSITIVE
            else {}
        ),
        **{
            k: True
            for k in ("partial_coverage", "no_geophysical_claims")
            if any(k in q for q in gate.get("quality_flags", []))
        },
    }
    pts = gpd.GeoDataFrame(
        {
            "point_id": ids,
            "lon": lon[rr, cc].astype(float),
            "lat": lat[rr, cc].astype(float),
            "velocity_mm_yr": vel,
            "velocity_sigma_mm_yr": vsig,
            "heading_deg": heading,
            "incidence_deg": inc[rr, cc].astype(float),
            "sensor": sensor_label(satellites),
            "pass_direction": orbit,
            "reference_frame": "local-relative",
            "quality_flags": json.dumps(flags, sort_keys=True),
            "stack_id": rep["stack_id"],
        },
        geometry=gpd.points_from_xy(lon[rr, cc], lat[rr, cc]),
        crs="EPSG:4326",
    )
    tdf = pd.DataFrame(
        {
            "point_id": np.tile(np.array(ids), len(dates)),
            "datetime_utc": np.repeat(pd.DatetimeIndex(when), n),
            "displacement_mm": y.reshape(-1),
            "displacement_sigma_mm": np.tile(scat[rr, cc], len(dates)),
            "coherence": np.nan,
        }
    )
    sub = out_dir / f"{rep['window']}__{rep['stack_id']}__comp{comp}"
    sub.mkdir(parents=True, exist_ok=True)
    write_points(pts, sub / "points.geoparquet")
    tdf.to_parquet(sub / "timeseries.parquet")
    back = read_points(sub / "points.geoparquet", sanitise=True)
    tback = read_timeseries(sub / "timeseries.parquet", point_ids=set(back.point_id), sanitise=True)
    clamp = {
        "points": [str(x) for x in back.attrs.get("clamp_manifest", [])][:20],
        "timeseries": [str(x) for x in tback.attrs.get("clamp_manifest", [])][:20],
    }
    rec.update(
        status="exported",
        out_dir=str(sub),
        n_points=n,
        n_points_roundtrip=len(back),
        n_epochs=len(dates),
        n_rows_roundtrip=len(tback),
        wavelength_m=wavelength,
        vel_mm_yr_p5_p50_p95=[float(x) for x in np.percentile(vel, [5, 50, 95])],
        vel_sigma_mm_yr_p5_p50_p95=[float(x) for x in np.percentile(vsig, [5, 50, 95])],
        clamp_manifest=clamp,
        quality_flags=flags,
    )
    return rec


def connection_report(n_points: int) -> dict[str, Any]:
    """Core ConnectionReport for a window: no CORS rates supplied, so nothing is connected."""
    from insar_geodesy_core.frames import ConnectionReport

    r = ConnectionReport(
        method="none",
        provenance=(),
        cors_used=[],
        cors_skipped={},
        datum_offsets={},
        n_points=n_points,
        n_connected=0,
        reasons={"no_cors_rates_supplied": n_points},
        notes=["reference_frame stays local-relative; no ITRF2014-AUS connection attempted"],
    )
    return {
        "method": r.method,
        "n_points": r.n_points,
        "n_connected": r.n_connected,
        "supports_itrf2014_aus": r.supports_itrf2014_aus,
        "reasons": r.reasons,
        "notes": r.notes,
    }
