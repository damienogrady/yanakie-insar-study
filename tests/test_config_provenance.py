import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from yanakie.config import Aoi, WindowConfig, load_windows
from yanakie.provenance import ProvenanceManifest, SourcedValue, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def test_all_configs_load_and_order():
    ws = load_windows(ROOT / "configs")
    assert [w.window_id for w in ws][0] == "desc_decade"
    assert all(w.aoi.status == "confirmed" for w in ws if w.window_id != "stradbroke_secondary")


def test_bad_bbox_and_window_kind_rejected():
    with pytest.raises(ValidationError):
        Aoi(name="x", bbox=(10, 5, 9, 6))
    base = load_windows(ROOT / "configs")[0].model_dump()
    base["kind"] = "dual_geometry"
    with pytest.raises(ValidationError):
        WindowConfig.model_validate(base)


def test_manifest_roundtrip(tmp_path):
    m = ProvenanceManifest.new("t1", ROOT)
    m.add(step="s", mode="synthetic", dataset="d", processing_version="v")
    p = m.save(tmp_path / "m.json")
    assert ProvenanceManifest.load(p) == m
    assert json.loads(p.read_text())["entries"][0]["created_utc"].endswith("Z")
    assert len(sha256_file(p)) == 64


def test_sourced_value_requires_source():
    with pytest.raises(ValidationError):
        SourcedValue(key="k", value=1.0, source="", kind="result")


def test_geometry_requires_measured_source():
    st = next(
        w for w in load_windows(ROOT / "configs") if w.window_id == "stradbroke_secondary"
    ).stacks[0]
    assert st.geometry_source == "unmeasured" and st.heading_deg is None
    with pytest.raises(ValidationError, match="geometry_source"):
        type(st).model_validate({**st.model_dump(), "heading_deg": 193.0})
    ok = type(st).model_validate(
        {
            **st.model_dump(),
            "heading_deg": 193.0,
            "incidence_deg": 39.0,
            "geometry_source": "synthetic",
        }
    )
    assert ok.heading_deg == 193.0


def test_measured_stacks_match_record():
    rec = json.loads((ROOT / "data/geometry_measured.json").read_text())["stacks"]
    for w in load_windows(ROOT / "configs"):
        for st in w.stacks:
            if st.geometry_source != "slc_annotation":
                assert st.heading_deg is None and not st.era_geometry
                continue
            recs = rec[f"{w.window_id}/{st.stack_id}"]
            if st.era_geometry:
                assert sum(e.n_granules for e in st.era_geometry) == len(recs)
                for e in st.era_geometry:
                    assert e.heading_range_deg[0] <= e.heading_deg <= e.heading_range_deg[1]
            else:
                hs = [r["heading_deg"] for r in recs]
                assert st.heading_deg == pytest.approx(sum(hs) / len(hs), abs=1e-3)
                ii = [r["incidence_deg"] for r in recs]
                assert st.incidence_deg == pytest.approx(sum(ii) / len(ii), abs=1e-3)


def test_era_stack_needs_era_selection():
    import numpy as np

    from yanakie.analysis.points import stack_points_frame

    st = load_windows(ROOT / "configs")[0].stacks[0]
    assert len(st.era_geometry) == 2 and st.heading_deg is None
    kw = {
        "lon": np.array([146.2]),
        "lat": np.array([-38.9]),
        "velocity_mm_yr": np.array([0.0]),
        "sigma_mm_yr": np.array([1.0]),
        "sensor": "S1A",
    }
    with pytest.raises(ValueError, match="per-era"):
        stack_points_frame(st, **kw)
    assert stack_points_frame(st.for_era(1), **kw)["heading_deg"].iloc[0] == pytest.approx(193.608)
