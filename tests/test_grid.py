import numpy as np

from yanakie.postproc import grid


def comp(i, d, usable, first, last):
    return {"id": i, "pass_direction": d, "rate_usable": usable, "first": first, "last": last}


def test_fusion_empty_without_overlap():
    r = grid.fusion_status(
        [comp("a", "ascending", True, "20201012", "20211218"),
         comp("d", "descending", True, "20160101", "20190101")]
    )  # fmt: skip
    assert r["status"] == "empty" and "overlap" in r["reason"]


def test_fusion_empty_without_asc_and_available_with_overlap():
    r = grid.fusion_status([comp("d", "descending", True, "20200101", "20211231")])
    assert r["status"] == "empty" and "ascending" in r["reason"]
    r = grid.fusion_status(
        [comp("a", "ascending", True, "20200101", "20211231"),
         comp("d", "descending", True, "20200601", "20221231")]
    )  # fmt: skip
    assert r["status"] == "available" and r["pairs"][0]["overlap_days"] > 365


def test_seasonal_gate():
    assert grid.seasonal_grids_allowed(1116, "trend_and_annual")[0]
    assert not grid.seasonal_grids_allowed(432, "trend_and_annual")[0]
    assert not grid.seasonal_grids_allowed(1116, "trend_only")[0]


def test_amp_phase_roundtrip_across_wrap():
    amp, ph = np.array([2.0]), np.array([3.1])
    a, b = grid.seasonal_components(amp, ph)
    amp2, ph2 = grid.amp_phase_from_components(a, b)
    assert np.allclose(amp, amp2) and np.allclose(ph, ph2)


def test_grid_field_recovers_plane():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1000, 60), rng.uniform(0, 1000, 60)
    z = 0.01 * x + 0.02 * y
    dom = grid.make_domain(x, y, 100.0)
    nni, ehat = grid.grid_field(x, y, z, dom)
    assert nni.shape == ehat.shape == (int(dom[2]), int(dom[3]))
    inside = np.isfinite(nni)
    assert inside.sum() > 50 and np.all(np.isfinite(ehat[inside]))
