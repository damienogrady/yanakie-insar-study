import numpy as np

from yanakie.postproc import decompose as d


def _dates(n, step=12):
    base = np.datetime64("2016-01-07")
    return [str(base + step * i).replace("-", "") for i in range(n)]


def test_label_rules():
    a = d.label_component(False, 348)
    assert a["label"] == "diagnostic_only" and a["mode"] == "trend_only"
    b = d.label_component(True, 800, frac=0.1)
    assert b["mode"] == "trend_and_annual" and any("absorb" in n for n in b["notes"])


def test_recovers_annual_and_trend():
    dates = _dates(65)
    t = d.years(dates)
    rng = np.random.default_rng(1)
    y = 0.01 * t + 0.004 * np.sin(2 * np.pi * t + 0.7) + rng.normal(0, 2e-4, t.size)
    r = d.decompose_pixel(t, y, 1.0, 1)
    assert abs(r["amp"] - 0.004) < 5e-4
    assert np.sqrt(np.mean(r["resid"] ** 2)) < 1e-3
    # a small frac lets the trend absorb part of the annual signal (DESIGN-S5-S7 section 3)
    assert d.decompose_pixel(t, y, 0.3, 1)["amp"] < r["amp"]


def test_run_component_trend_only_short_span():
    dates = _dates(30)
    t = d.years(dates)
    ts = (0.01 * t)[:, None, None] * np.ones((1, 3, 3))
    ts = ts + np.random.default_rng(0).normal(0, 1e-4, ts.shape)
    out = d.run_component(ts, dates, np.ones((3, 3), bool), False, n_cv=4)
    assert out["provenance"]["mode"] == "trend_only"
    assert np.all(np.isnan(out["products"]["annual_amp_m"]))
    assert out["provenance"]["label"] == "diagnostic_only"


def test_short_series_reported_unscorable():
    dates = _dates(6)
    ts = np.random.default_rng(0).normal(0, 1e-3, (6, 2, 2))
    out = d.run_component(ts, dates, np.ones((2, 2), bool), False, n_cv=3)
    assert out["status"] == "cv_unscorable"


def test_frac_forced_when_annual_fitted(monkeypatch):
    monkeypatch.setattr(
        d, "cv_frac", lambda t, s, **k: {"frac_selected": 0.15, "cv_rmse_m_by_frac": {}}
    )
    dates = _dates(65)
    t = d.years(dates)
    ts = (0.003 * np.sin(2 * np.pi * t))[:, None, None] * np.ones((1, 2, 2))
    out = d.run_component(ts, dates, np.ones((2, 2), bool), True, n_cv=2)
    assert out["provenance"]["frac_cv"]["frac_selected"] == 0.2
    assert out["provenance"]["frac_cv"]["cv_frac_unconstrained"] == 0.15
