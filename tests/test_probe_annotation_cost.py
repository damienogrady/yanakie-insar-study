import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_annotation_cost.py"
spec = importlib.util.spec_from_file_location("probe_annotation_cost", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def _xml(nl=3, npx=4):
    pts = "".join(
        f"<geolocationGridPoint><line>{i * 1500}</line><pixel>{j * 1200}</pixel>"
        f"<longitude>{146 + j * 0.04}</longitude><latitude>{-38 - i * 0.17}</latitude>"
        f"</geolocationGridPoint>"
        for i in range(nl)
        for j in range(npx)
    )
    return f"<product><geolocationGrid>{pts}</geolocationGrid></product>".encode()


def test_grid_spacing_reads_node_steps():
    g = probe.grid_spacing(_xml())
    assert (g["n_points"], g["n_unique_lines"], g["n_unique_pixels"]) == (12, 3, 4)
    assert g["line_step_samples"] == 1500 and g["pixel_step_samples"] == 1200
    assert 3000 < g["range_node_spacing_m_approx"] < 4000
    assert 18000 < g["azimuth_node_spacing_m_approx"] < 20000


def test_extrapolate_band_and_totals():
    e = probe.extrapolate([100, 100], [1.0, 3.0], 10, 1000)
    assert (e["est_total_s_low"], e["est_total_s_mean"], e["est_total_s_high"]) == (10, 20, 30)


def test_decision_rule_falls_back_on_any_gap_size_or_time():
    assert probe.decide(400e6, 1800.0, 0)["recommendation"] == "s2b"
    assert probe.decide(400e6, 1800.0, 1)["recommendation"] == "s2a"
    assert probe.decide(600e6, 1800.0, 0)["recommendation"] == "s2a"
    assert probe.decide(400e6, 4000.0, 0)["recommendation"] == "s2a"
