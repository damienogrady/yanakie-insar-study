"""Analysis tests on SYNTHETIC inputs (labelled; no real results exist yet) + contract tests."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from insar_geodesy_core import frames, geometry
from insar_geodesy_core.conventions import ContractError, read_points
from insar_geodesy_core.synthetic import make_scene, triangle_network

from yanakie.analysis.frame import connect, cors_distances
from yanakie.analysis.grids import nn_grid
from yanakie.analysis.points import stack_points_frame, write_stack_points
from yanakie.analysis.twod import fuse_pair
from yanakie.config import load_windows

ROOT = Path(__file__).resolve().parents[1]
WINS = {w.window_id: w for w in load_windows(ROOT / "configs")}


def _stacks(win="dual_2019_2021"):
    w = WINS[win]
    asc, desc = (
        s.model_copy(
            update={"heading_deg": h, "incidence_deg": 39.0, "geometry_source": "synthetic"}
        )
        for s, h in zip(w.stacks, (347.0, 193.0), strict=True)
    )
    return asc, desc


def _frame(stack, n=50, seed=0, sensor="S1B"):
    rng = np.random.default_rng(seed)
    return stack_points_frame(
        stack,
        lon=146.4 + rng.random(n) * 0.1,
        lat=-38.9 + rng.random(n) * 0.1,
        velocity_mm_yr=rng.normal(0, 2, n),
        sigma_mm_yr=np.full(n, 1.2),
        sensor=sensor,
        quality_flags="coh>=0.3",
    )


def test_points_roundtrip_zero_transformation(tmp_path):
    asc, _ = _stacks()
    gdf = _frame(asc)
    p = tmp_path / "points.geoparquet"
    write_stack_points(gdf, str(p))
    back = read_points(p)
    assert gdf.crs.to_epsg() == back.crs.to_epsg() == 4326
    for col in (
        "point_id",
        "lon",
        "lat",
        "velocity_mm_yr",
        "velocity_sigma_mm_yr",
        "heading_deg",
        "incidence_deg",
        "sensor",
        "pass_direction",
        "reference_frame",
        "stack_id",
    ):
        assert (gdf[col].to_numpy() == back[col].to_numpy()).all(), col
    assert set(back["reference_frame"]) == {"local-relative"}


def test_unset_geometry_and_missing_sigma_fail_loudly():
    w = WINS["stradbroke_secondary"]
    with pytest.raises(ValueError, match="heading"):
        stack_points_frame(
            w.stacks[0],
            lon=np.array([146.4]),
            lat=np.array([-38.9]),
            velocity_mm_yr=np.array([0.0]),
            sigma_mm_yr=np.array([1.0]),
            sensor="S1B",
        )
    asc, _ = _stacks()
    with pytest.raises(ContractError):
        stack_points_frame(
            asc,
            lon=np.array([146.4]),
            lat=np.array([-38.9]),
            velocity_mm_yr=np.array([0.0]),
            sigma_mm_yr=np.array([0.0]),
            sensor="S1B",
        )


def test_two_d_fusion_recovers_truth_within_sigma():
    asc, desc = _stacks()
    rng = np.random.default_rng(1)
    n = 4000
    enu = np.column_stack([np.full(n, 6.0), np.zeros(n), np.full(n, -10.0)])
    s = 1.0
    la = geometry.enu_to_los(enu, asc.heading_deg, asc.incidence_deg) + rng.normal(0, s, n)
    ld = geometry.enu_to_los(enu, desc.heading_deg, desc.incidence_deg) + rng.normal(0, s, n)
    df = fuse_pair(asc, desc, la, np.full(n, s), ld, np.full(n, s))
    assert abs(df.east_mm_yr.mean() - 6.0) < 5 * df.sigma_east_mm_yr.iloc[0] / np.sqrt(n) + 0.05
    assert abs(df.up_mm_yr.mean() + 10.0) < 5 * df.sigma_up_mm_yr.iloc[0] / np.sqrt(n) + 0.05
    assert abs(df.up_mm_yr.std() - df.sigma_up_mm_yr.iloc[0]) < 0.05 * df.sigma_up_mm_yr.iloc[0]
    assert "north" in " ".join(df.attrs["notes"]).lower()


def test_fusion_rejects_same_geometry():
    asc, _ = _stacks()
    with pytest.raises(Exception, match="(?i)ascending|descending|pass"):
        fuse_pair(
            asc,
            asc.model_copy(update={"direction": "ASCENDING"}),
            np.zeros(2),
            np.ones(2),
            np.zeros(2),
            np.ones(2),
        )


def test_connect_mcrp_on_labelled_synthetic_network():
    sc = make_scene(triangle_network((146.5, -38.3)), noise=False, seed=3)
    cors3 = [c.model_copy(update={"provenance": "synthetic"}) for c in sc.cors]
    out, rep = connect(sc.points, cors3, insar_epoch=sc.insar_epoch)
    assert rep["supports_itrf2014_aus"]
    assert out["reference_frame"].str.contains("ITRF2014").any()
    assert isinstance(out, gpd.GeoDataFrame)


def test_connect_stays_local_when_unsupported():
    cors, _rp = frames.load_johnston2021_fixture()  # LOS-only, no ENU: MCRP must not label
    sc = make_scene(triangle_network((146.5, -38.3)), noise=False, seed=3)
    out, rep = connect(sc.points, cors, insar_epoch=sc.insar_epoch)
    assert set(out["reference_frame"]) == {"local-relative"}
    assert rep["method"] == "none" and rep["attempts"]


def test_connect_policy_local_relative():
    sc = make_scene(triangle_network((146.5, -38.3)), noise=False, seed=3)
    out, rep = connect(sc.points, sc.cors, insar_epoch=sc.insar_epoch, policy="local-relative")
    assert rep["method"] == "none" and set(out["reference_frame"]) == {"local-relative"}


def test_cors_distances_to_yanakie_use_sitelog_coordinates():
    cors, _ = frames.load_johnston2021_fixture()
    d = {c.cors_id: c for c in cors_distances(cors, (146.45, -39.05))}
    assert {"YALL", "EBNK", "YRRM"} <= set(d)
    # YALL site-log position is 146.349 E, -38.182 S: ~96 km from the Yanakie search-box centre
    assert d["YALL"].distance_km == pytest.approx(96.8, abs=2.0)
    assert d["YALL"].position_source.startswith("ga:sitelog")


def test_nn_grid_with_derived_error():
    rng = np.random.default_rng(2)
    lon = 146.4 + rng.random(300) * 0.06
    lat = -38.95 + rng.random(300) * 0.05
    val = 2.0 * (lon - 146.4) / 0.06  # linear field: NN reproduces it closely
    g = nn_grid(lon, lat, val, step_arcsec=12)
    inside = np.isfinite(g.value)
    assert inside.sum() > 100 and np.nanmax(g.interp_sigma) < 0.5
    ref = 2.0 * (np.meshgrid(g.lon, g.lat)[0] - 146.4) / 0.06
    assert np.nanmedian(np.abs(g.value - ref)) < 0.1
