"""S5 pure helpers and S6 export contract round-trip (no network)."""

import datetime as dt
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from yanakie.postproc import export, tropo


def test_dem_tile_url_southern_eastern():
    assert "S39_00_E146_00" in tropo.dem_tile_url(146.2, -38.85)


def test_era5_hour_and_grib_name():
    assert tropo.era5_hour(19 * 3600 + 25 * 60) == "19"
    assert tropo.era5_hour(23.8 * 3600) == "00"
    assert tropo.grib_name("20200101", "19", (-50, -30, 140, 150)) == (
        "ERA5_S50_S30_E140_E150_20200101_19.grb"
    )


def test_correction_stats_and_flag():
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 0.01, (5, 8, 8))
    cor = raw - 0.005
    st = tropo.correction_stats(raw, cor, np.ones((8, 8), bool))
    assert st["delta_rms_mm"] == pytest.approx(5.0)
    assert st["delta_spatial_std_median_mm"] == pytest.approx(0.0, abs=1e-9)
    assert tropo.quality_flag(st) is None
    assert tropo.quality_flag({**st, "delta_spatial_std_median_mm": 9.0}) is not None


def test_ols_velocity_recovers_slope():
    t = np.linspace(0, 3, 40)
    rng = np.random.default_rng(1)
    y = (2.5 * t)[:, None] + rng.normal(0, 0.1, (40, 3))
    v, s = export.ols_velocity(t, y)
    assert np.allclose(v, 2.5, atol=0.15)
    assert (s > 0).all() and (s < 0.2).all()


def _fake_stack(tmp_path, rate_usable):
    import h5py

    d = tmp_path / "w" / "stk"
    c = d / "comp0"
    c.mkdir(parents=True)
    ny, nx, nt = 4, 5, 12
    dates = [
        (dt.date(2020, 1, 1) + dt.timedelta(days=12 * i)).strftime("%Y%m%d") for i in range(nt)
    ]
    t = np.arange(nt)[:, None, None] * 1e-4
    ts = np.broadcast_to(t, (nt, ny, nx)) + np.random.default_rng(2).normal(0, 1e-5, (nt, ny, nx))
    with h5py.File(c / "timeseries.h5", "w") as f:
        f["date"] = np.array(dates, dtype="S8")
        f["timeseries"] = ts.astype("float32")
        f.attrs["WAVELENGTH"] = "0.0555"
    with h5py.File(c / "temporalCoherence.h5", "w") as f:
        f["temporalCoherence"] = np.full((ny, nx), 0.9, "float32")
    with h5py.File(c / "s4b_decomposition.h5", "w") as f:
        f["resid_rms_m"] = np.full((ny, nx), 1e-3, "float32")
    lon, lat = np.meshgrid(146.15 + np.arange(nx) * 1e-3, -38.8 - np.arange(ny) * 1e-3)
    with h5py.File(d / "geometryGeo.h5", "w") as g:
        g["longitude"], g["latitude"] = lon, lat
        g["incidenceAngle"] = np.full((ny, nx), 39.6, "float32")
        g.attrs["HEADING"] = 193.6
        g.attrs["ORBIT_DIRECTION"] = "DESCENDING"
    rep = {
        "stack_id": "stk",
        "window": "w",
        "components": {
            "0": {
                "gate": {
                    "status": "pass" if rate_usable else "short_span",
                    "rate_usable": rate_usable,
                    "reasons": [] if rate_usable else ["span"],
                    "quality_flags": ["partial_coverage: x", "no_geophysical_claims"],
                },
                "covered": {
                    "fraction_of_aoi_grid_valid_in_ge_50pct_pairs": 1.0,
                    "extent_wsen": [0, 0, 1, 1],
                },
            }
        },
    }
    (d / "report.json").write_text(json.dumps(rep))
    return d, {x: 19 * 3600.0 for x in dates}


def test_export_roundtrip_through_core(tmp_path):
    d, sec = _fake_stack(tmp_path, True)
    rec = export.export_component(d, "0", tmp_path / "out", sec, ["S1A"])
    assert rec["status"] == "exported"
    assert rec["n_points"] == rec["n_points_roundtrip"] == 20
    assert rec["n_rows_roundtrip"] == 20 * 12
    assert rec["clamp_manifest"] == {"points": [], "timeseries": []}
    from insar_geodesy_core.conventions import read_points

    p = read_points(next((tmp_path / "out").glob("*/points.geoparquet")))
    assert isinstance(p, gpd.GeoDataFrame) and (p.velocity_sigma_mm_yr > 0).all()
    assert json.loads(p.quality_flags.iloc[0])["sign_of_product"].startswith("verified vs LiCSAR")
    from yanakie.postproc.export import sign_of_product

    assert sign_of_product("ascending") == "UNVERIFIED"
    assert (
        pd.read_parquet(next((tmp_path / "out").glob("*/timeseries.parquet"))).datetime_utc.dt.tz
        is not None
    )


def test_level_pair_sensitive_flag_only_for_listed_component(tmp_path, monkeypatch):
    d, sec = _fake_stack(tmp_path, True)
    export.export_component(d, "0", tmp_path / "plain", sec, ["S1A"])
    flags = json.loads(
        gpd.read_parquet(next((tmp_path / "plain").glob("*/points.geoparquet"))).quality_flags.iloc[
            0
        ]
    )
    assert "level_pair_sensitive" not in flags
    monkeypatch.setitem(export.LEVEL_PAIR_SENSITIVE, ("stk", "0"), "level_pair_sensitive: x")
    export.export_component(d, "0", tmp_path / "flagged", sec, ["S1A"])
    flags = json.loads(
        gpd.read_parquet(
            next((tmp_path / "flagged").glob("*/points.geoparquet"))
        ).quality_flags.iloc[0]
    )
    assert flags["level_pair_sensitive"] == "level_pair_sensitive: x"
    assert flags["gate"] == "pass" and flags["sign_of_product"].startswith("verified")


def test_export_skips_non_rate_usable(tmp_path):
    d, sec = _fake_stack(tmp_path, False)
    rec = export.export_component(d, "0", tmp_path / "out", sec, ["S1A"])
    assert rec["status"] == "not_exported" and rec["gate_reasons"] == ["span"]
    assert not (tmp_path / "out").exists()
