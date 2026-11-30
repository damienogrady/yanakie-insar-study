import json
import os
import time

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from yanakie.postproc import catalogue as cat
from yanakie.postproc import diagnostics, georef, qa
from yanakie.postproc import stack as stack_mod
from yanakie.postproc.geometry import AoiCentreProvider, GeometryUnmeasuredError, PerPixelProvider

os.environ["GDAL_PAM_ENABLED"] = "NO"
BBOX = (146.0, -39.0, 146.2, -38.8)


def _tif(path, wrapped=None, unw=None, coh=None, crs="EPSG:4326", shape=(200, 200)):
    rng = np.random.default_rng(0)
    w = wrapped if wrapped is not None else rng.uniform(-3, 3, shape).astype("float32")
    u = unw if unw is not None else np.cumsum(rng.normal(0, 0.05, shape), axis=1).astype("float32")
    c = coh if coh is not None else np.full(shape, 0.6, "float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"crs": crs, "transform": from_origin(146.0, -38.8, 0.001, 0.001)} if crs else {}
    with rasterio.open(
        path, "w", driver="GTiff", height=shape[0], width=shape[1], count=3, dtype="float32", **kw
    ) as ds:
        ds.write(np.stack([w, u, c]).astype("float32"))
        ds.descriptions = cat.EXPECTED_BANDS
    return path


def _runs(tmp_path, n=2):
    for i in range(n):
        d = tmp_path / "runs" / "win" / f"stk_2021-01-0{i + 1}_2021-01-1{i + 1}"
        _tif(d / "p.tif")
        (d / "job-results.json").write_text(
            json.dumps(
                {
                    "id": f"j-{i}",
                    "assets": {
                        "p.tif": {
                            "proj:shape": [200, 200],
                            "eo:bands": [{"name": b} for b in cat.EXPECTED_BANDS],
                            "href": "https://secret?token=abc",
                        }
                    },
                }
            )
        )
        old = time.time() - 1000
        os.utime(d / "p.tif", (old, old))
    return tmp_path / "runs"


def test_catalogue_incremental_idempotent_and_no_secrets(tmp_path):
    runs = _runs(tmp_path)
    led = {"stk|2021-01-01|2021-01-11": cat.LedgerEntry("finished", 9.0, "j-0", 1, 5.0, "ledger:x")}
    a = cat.harvest(runs, led)
    assert list(a["tif_status"]) == ["ok", "ok"] and a["sha256"].notna().all()
    assert a.loc[0, "pu"] == 9.0 and pd.isna(a.loc[1, "pu"])
    assert "secret" not in a.to_json()
    b = cat.harvest(runs, led, previous=a)
    pd.testing.assert_frame_equal(a, b)


def test_partial_and_settling_files_are_flagged_not_skipped(tmp_path):
    runs = _runs(tmp_path)
    bad = runs / "win" / "stk_2021-01-05_2021-01-15"
    bad.mkdir()
    (bad / "p.tif").write_bytes(b"II*\x00truncated")
    old = time.time() - 1000
    os.utime(bad / "p.tif", (old, old))
    fresh = runs / "win" / "stk_2021-01-06_2021-01-16"
    _tif(fresh / "p.tif")
    df = cat.harvest(runs, {}).set_index("pair_id")
    assert df.loc["stk|2021-01-05|2021-01-15", "tif_status"] == cat.STATUS_UNREADABLE
    assert df.loc["stk|2021-01-06|2021-01-16", "tif_status"] == cat.STATUS_SETTLING


def test_completeness_lists_missing_and_orphans():
    df = pd.DataFrame(
        [
            {"pair_id": "s|a|b", "window": "w", "tif_status": "ok"},
            {"pair_id": "s|x|y", "window": "w", "tif_status": "ok"},
        ]
    )
    exp = pd.DataFrame(
        [
            {"pair_id": "s|a|b", "window": "w", "stack_id": "s"},
            {"pair_id": "s|c|d", "window": "w", "stack_id": "s"},
        ]
    )
    led = {"s|a|b": cat.LedgerEntry("finished", 10.0, None, None, None, "log")}
    r = cat.completeness(df, exp, led)["windows"]["w"]
    assert r["missing_from_disk"] == ["s|c|d"] and r["orphans_not_in_expected"] == ["s|x|y"]
    assert r["readable_but_not_ledger_confirmed"] == ["s|x|y"] and r["pu_recorded"] == 10.0


def test_qa_passes_good_and_each_gate_excludes(tmp_path):
    good = _tif(tmp_path / "g.tif")
    assert qa.qa_pair(good, BBOX)["decision"] == "pass"
    nan = np.full((200, 200), np.nan, "float32")
    nan[:60] = 0.5
    region = qa.QAThresholds(nodata_basis="region")
    r = qa.qa_pair(_tif(tmp_path / "n.tif", unw=nan.copy(), coh=nan.copy()), BBOX, region)
    assert [x["gate"] for x in r["reasons"]] == ["nodata_fraction"]
    r = qa.qa_pair(_tif(tmp_path / "c.tif", coh=np.full((200, 200), 0.1, "float32")), BBOX)
    assert [x["gate"] for x in r["reasons"]] == ["mean_coherence"]
    assert r["provenance"]["thresholds"]["max_nodata_fraction"] == 0.4
    assert len(r["provenance"]["input_sha256"]) == 64


def _padded(unw):
    out = np.full((unw.shape[0] + 80, unw.shape[1] + 80), np.nan, "float32")
    out[40:-40, 40:-40] = unw
    return out


def test_nodata_gate_uses_footprint_excess_not_geometry(tmp_path):
    t = qa.QAThresholds()
    nan = np.full((200, 200), np.nan, "float32")
    nan[:60] = 0.5  # 70% no-data, but geometric: footprint excess decides
    r = qa.qa_pair(_tif(tmp_path / "n.tif", unw=nan.copy(), coh=nan.copy()), BBOX, t)
    assert r["nodata_gate_pending"] and r["aoi"]["nodata_fraction"] > 0.4
    assert qa.decide(r["frame"], r["aoi"], t, 0.05)["decision"] == "pass"
    out = qa.decide(r["frame"], r["aoi"], t, 0.55)
    assert out["reasons"][0]["basis"] == "valid_footprint"


def test_qa_edge_jump_needs_two_borders():
    t = qa.QAThresholds()
    unw = np.zeros((300, 300), "float32")
    unw[:, :6] += 10.0  # one side: strong step at the west edge only
    u = _padded(unw)
    m = qa.region_metrics(np.zeros_like(u), u, np.where(np.isfinite(u), 0.6, np.nan), t)
    assert m["edge_jump"]["n_borders_exceeding"] == 1
    assert qa.decide(m, m, t)["decision"] == "pass"
    unw[:6, :] += 10.0
    u = _padded(unw)
    m = qa.region_metrics(np.zeros_like(u), u, np.where(np.isfinite(u), 0.6, np.nan), t)
    assert m["edge_jump"]["n_borders_exceeding"] >= 2
    assert qa.decide(m, m, t)["reasons"][0]["gate"] == "edge_jump"


def test_georef_recover_and_fail_loudly_without_crs(tmp_path):
    ok = georef.recover(_tif(tmp_path / "a.tif"))
    assert ok["crs"] == "EPSG:4326" and ok["source"] == "geotiff_tags"
    with pytest.raises(georef.GeoreferenceError):
        georef.recover(_tif(tmp_path / "b.tif", crs=None))


def test_geometry_provider_hard_stop_and_lookup(tmp_path):
    doc = {
        "stacks": {
            "w/s": [
                {"granule": "S1A_X_20210101T000000_Y", "heading_deg": 193.5, "incidence_deg": 39.6},
                {"granule": "S1A_X_20210113T000000_Y", "heading_deg": None, "incidence_deg": None},
            ]
        }
    }
    p = tmp_path / "g.json"
    p.write_text(json.dumps(doc))
    prov = AoiCentreProvider(p, {"s": "descending"})
    g = prov.geometry("s", "2021-01-01")
    assert (g.heading_deg, g.pass_direction) == (193.5, "descending") and "w/s" in g.provenance
    for args in (("s", "2021-01-13"), ("s", "2030-01-01"), ("zz", "2021-01-01")):
        with pytest.raises(GeometryUnmeasuredError):
            prov.geometry(*args)


def _annotation_xml(heading=193.5):
    pts = "".join(
        f"<geolocationGridPoint><line>{li * 1000}</line><pixel>{pj * 1000}</pixel>"
        f"<longitude>{146.0 + 0.05 * pj}</longitude><latitude>{-38.0 - 0.05 * li}</latitude>"
        f"<incidenceAngle>{30 + 2 * pj}</incidenceAngle></geolocationGridPoint>"
        for li in range(4)
        for pj in range(5)
    )
    return (
        f"<product><platformHeading>{heading - 360}</platformHeading>"
        f"<geolocationGrid><geolocationGridPointList>{pts}</geolocationGridPointList>"
        "</geolocationGrid></product>"
    )


def _perpixel(tmp_path, cached=True):
    from yanakie.postproc import annotations

    gran = "S1A_X_20210101T000000_Y"
    doc = {"stacks": {"w/s": [{"granule": gran, "heading_deg": 193.5, "incidence_deg": 33.0}]}}
    (tmp_path / "g.json").write_text(json.dumps(doc))
    cache = tmp_path / "cache"
    cache.mkdir()
    if cached:
        (cache / annotations.cache_name(gran)).write_text(_annotation_xml())
    fb = AoiCentreProvider(tmp_path / "g.json", {"s": "descending"})
    return PerPixelProvider(cache, tmp_path / "g.json", {"s": "descending"}, fb)


def test_per_pixel_incidence_interpolates_and_cross_checks(tmp_path):
    from yanakie.postproc import annotations

    prov = _perpixel(tmp_path)
    g = prov.geometry("s", "2021-01-01", 146.075, -38.05)
    assert g.incidence_deg == pytest.approx(33.0) and g.heading_deg == pytest.approx(193.5)
    grid = annotations.parse_annotation(_annotation_xml().encode())
    lon, lat = np.meshgrid(np.linspace(146.01, 146.19, 7), np.linspace(-38.14, -38.01, 5))
    np.testing.assert_allclose(
        grid.incidence_at(lon, lat), grid.incidence_native(lon, lat), atol=1e-6
    )
    with pytest.raises(GeometryUnmeasuredError):  # outside the grid: no extrapolation
        prov.geometry("s", "2021-01-01", 150.0, -38.05)


def test_per_pixel_falls_back_labelled_when_xml_not_cached(tmp_path):
    g = _perpixel(tmp_path, cached=False).geometry("s", "2021-01-01", 146.1, -38.1)
    assert g.incidence_deg == 33.0 and g.provenance.startswith("FALLBACK")


def test_network_components_detects_disconnection():
    dates = ["a", "b", "c", "d"]
    out = stack_mod.network_components(dates, [("a", "b"), ("c", "d")])
    assert out["n_components"] == 2 and out["rank_needed"] == 3
    assert (
        stack_mod.network_components(dates, [("a", "b"), ("b", "c"), ("c", "d")])["n_components"]
        == 1
    )


def test_triplets_finds_only_closed():
    pairs = [("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")]
    assert diagnostics.triplets(pairs) == [(0, 1, 2)]


def test_derived_conncomp_drops_small_regions():
    unw = np.zeros((1, 40, 40), "float32")
    unw[0, :20, :20] = 1.0
    unw[0, 30:32, 30:32] = 1.0
    cc = stack_mod.derived_conncomp(unw, min_px=50)
    assert cc[0, 5, 5] == 1 and cc[0, 30, 30] == 0


def test_pick_reference_prefers_coherent_valid_pixel():
    unw = np.ones((3, 30, 30), "float32")
    coh = np.full((3, 30, 30), 0.3, "float32")
    coh[:, 10:17, 20:27] = 0.9
    unw[:, 0, 0] = 0
    ref = stack_mod.pick_reference(coh, unw)
    assert 10 <= ref["row"] < 17 and 20 <= ref["col"] < 27


def test_modal_closure_separates_global_offset_from_local_errors():
    from yanakie.postproc.diagnostics import modal_closure

    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    rng = np.random.default_rng(1)
    u = np.stack([rng.normal(0, 0.1, (30, 30)) + 1 for _ in range(3)]).astype("float32")
    u[2] = u[0] + u[1] + 2 * np.pi  # global one-cycle offset on the third pair
    u[2, :3, :] += 2 * np.pi  # 10% of pixels with an extra cycle
    out = modal_closure(u, np.full(u.shape, 0.9, "float32"), pairs, min_px=50)
    assert out["frac_triplets_nonzero_modal_k"] == 1.0
    assert out["off_modal_frac"]["median"] == pytest.approx(0.1)


def test_band_inconsistency_exact_vs_perturbed():
    from yanakie.postproc.reunwrap import band_inconsistency

    rng = np.random.default_rng(2)
    w = rng.uniform(-3, 3, (2, 40, 40)).astype("float32")
    coh = np.full(w.shape, 0.7, "float32")
    exact = band_inconsistency(w + 4 * np.pi, w, coh)
    assert exact["frac_gt_0.5"] == 0 and exact["frac_exact_lt_1e-3"] > 0.99
    pert = w + 4 * np.pi
    pert[:, :10] += 1.0
    assert band_inconsistency(pert, w, coh)["frac_gt_0.5"] == pytest.approx(0.25, abs=0.01)


def test_ref_component_mask_and_footprint():
    from yanakie.postproc.reunwrap import footprint, ref_component_mask

    cc = np.zeros((2, 4, 4), np.int16)
    cc[0, :2], cc[0, 2:] = 1, 2
    cc[1] = 0
    m = ref_component_mask(cc, (0, 0))
    assert m[0, :2].all() and not m[0, 2:].any() and not m[1].any()
    coh = np.zeros((4, 3, 3), "float32")
    coh[:2] = 0.5
    assert footprint(coh).all() and not footprint(coh, 0.75).any()


def test_snaphu_unwraps_noiseless_ramp():
    pytest.importorskip("snaphu")
    from yanakie.postproc.reunwrap import _unwrap_one

    yy, xx = np.mgrid[:64, :64]
    true = (0.4 * xx + 0.2 * yy).astype("float32")
    w = np.angle(np.exp(1j * true)).astype("float32")
    c = np.full(w.shape, 0.95, "float32")
    _, unw, cc, _, _ = _unwrap_one((0, w, c, np.ones(w.shape, bool), 4.0, "smooth", (1, 1), 0, 0))
    d = unw - true
    assert np.ptp(d) < 1e-3 and cc.shape == w.shape


def _synthetic_network():
    from yanakie.postproc.reconcile import design_matrix

    dates = [f"2020010{i}" for i in range(1, 7)]
    pairs = [(dates[i], dates[j]) for i in range(6) for j in range(i + 1, 6)]
    a, _ = design_matrix(pairs)
    rng = np.random.default_rng(1)
    phi = rng.normal(0, 3, (5, 8, 8))
    unw = np.tensordot(a, phi, axes=(1, 0))
    return pairs, unw


def test_temporal_reconcile_fixes_single_pair_error():
    from yanakie.postproc.reconcile import temporal_reconcile

    pairs, unw = _synthetic_network()
    bad = unw.copy()
    bad[3, 2:5, 2:5] += 2 * np.pi
    fixed, info = temporal_reconcile(bad, pairs)
    assert np.allclose(fixed, unw, atol=1e-6)
    assert info["skipped_fraction"] == 0.0


def test_global_pair_offsets_recovers_whole_image_offset():
    from yanakie.postproc.diagnostics import triplets
    from yanakie.postproc.reconcile import global_pair_offsets

    pairs, unw = _synthetic_network()
    unw = unw + 0.1
    bad = unw.copy()
    bad[4] += 2 * np.pi
    coh = np.ones_like(unw)
    n = global_pair_offsets(bad, coh, pairs, min_px=10)
    fixed = bad + 2 * np.pi * n[:, None, None]
    for i, j, k in triplets(pairs):
        assert np.allclose(fixed[i] + fixed[j] - fixed[k], unw[i] + unw[j] - unw[k], atol=1e-6)


def test_block_reduce_validity_and_phasor_mean():
    from yanakie.postproc.fullpass import block_reduce

    n = 2
    wrap = np.full((4, 4), 0.5, np.float32)
    unw = np.full((4, 4), 7.0, np.float32)
    coh = np.full((4, 4), 0.8, np.float32)
    valid = np.ones((4, 4), bool)
    valid[:2, :2] = [[True, False], [False, False]]  # 25% valid block -> no data
    wrap[2:, 2:] = [[3.1, -3.1], [3.1, -3.1]]  # phasor mean sits at +/-pi, not 0
    out = block_reduce(wrap, unw, coh, unw.copy(), valid, n)
    assert out["unw"][0, 0] == 0 and out["wrap"][0, 0] == 0
    assert out["unw"][0, 1] == pytest.approx(7.0)
    assert abs(out["wrap"][1, 1]) > 3.0


def test_residual_removes_reference_pixel(tmp_path):
    import h5py

    pytest.importorskip("mintpy")
    from yanakie.postproc.sbas import _ref_from_stack

    p = tmp_path / "s.h5"
    with h5py.File(p, "w") as f:
        f.attrs["REF_Y"], f.attrs["REF_X"] = 3, 4
    assert _ref_from_stack(p) == (3, 4)
    with h5py.File(p, "w") as f:
        pass
    assert _ref_from_stack(p) == (None, None)


def test_gate_component_classes():
    from yanakie.postproc.fullpass import gate_component

    def comp(f, span=("20190101", "20210101")):
        return {
            "inverted": True,
            "dates_first_last": list(span),
            "closure_unw_summary": {"triplet_fail_frac": {"median": f}},
        }

    assert gate_component(comp(0.02))["status"] == "pass"
    assert gate_component(comp(0.15))["status"] == "fail_closure"
    g = gate_component(comp(None))
    assert g["status"] == "unscorable" and g["rate_usable"] is False
    g = gate_component(comp(0.02, ("20250101", "20250301")))
    assert g["status"] == "short_span" and not g["rate_usable"]
    g = gate_component({"inverted": False, "reason": "x"})
    assert g["status"] == "not_inverted" and g["rate_usable"] is False


def _merge_cat():
    import pandas as pd

    rows = [
        ("A|d1|d2", "w1", "s1", "2019-01-01", "2019-01-13"),
        ("A|d2|d3", "w1", "s1", "2019-01-13", "2019-01-25"),
        ("B|d3|d4", "w2", "s2", "2019-01-25", "2019-02-06"),
        ("C|x", "w1", "asc", "2019-01-01", "2019-01-13"),
    ]
    return pd.DataFrame(
        [
            dict(pair_id=a, window=b, stack_id=c, date_ref=d, date_sec=e, sha256=a[0])
            for a, b, c, d, e in rows
        ]
    )


def test_merge_stacks_keeps_ids_records_origin_and_drops_qa_excluded():
    from yanakie.postproc.merge import merge_stacks

    qa = {k: {"decision": "pass"} for k in ("A|d1|d2", "B|d3|d4", "C|x")}
    qa["A|d2|d3"] = {"decision": "exclude"}
    out, prov = merge_stacks(_merge_cat(), qa, [("w1", "s1"), ("w2", "s2")], "wm", "sm")
    m = out[out.window == "wm"]
    assert list(m.pair_id) == ["A|d1|d2", "B|d3|d4"]
    assert set(m.stack_id) == {"sm"}
    assert list(m.window_origin) == ["w1", "w2"]
    assert prov["n_excluded_by_qa"] == 1 and prov["per_source"] == {"w1/s1": 1, "w2/s2": 1}
    assert out[out.stack_id == "asc"].window.iloc[0] == "w1"
    assert "A|d2|d3" not in set(out.pair_id)


def test_merge_stacks_rejects_duplicate_pairs_and_empty_sources():
    from yanakie.postproc.merge import merge_stacks

    cat = _merge_cat()
    cat.loc[2, ["date_ref", "date_sec"]] = ["2019-01-01", "2019-01-13"]
    qa = {p: {"decision": "pass"} for p in cat.pair_id}
    with pytest.raises(ValueError, match="more than one"):
        merge_stacks(cat, qa, [("w1", "s1"), ("w2", "s2")], "wm", "sm")
    with pytest.raises(ValueError, match="no catalogue rows"):
        merge_stacks(_merge_cat(), qa, [("w9", "s9")], "wm", "sm")
