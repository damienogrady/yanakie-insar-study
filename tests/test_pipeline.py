import json
from pathlib import Path

import pytest

from yanakie.catalogue.inventory import load_inventory
from yanakie.config import load_windows
from yanakie.pipeline import credentials, orchestrate
from yanakie.pipeline.mintpy_config import mintpy_config_text
from yanakie.pipeline.openeo_graphs import (
    GraphError,
    build_interferogram_arguments,
    build_process_graph,
    udp_parameters,
)
from yanakie.provenance import ProvenanceManifest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inv():
    return load_inventory(sorted((ROOT / "data/inventory").glob("*_slc_granules.csv")))[0]


@pytest.fixture(scope="module")
def win():
    return next(w for w in load_windows(ROOT / "configs") if w.window_id == "dual_2019_2021")


def test_udp_parameter_names_are_the_published_ones():
    assert {"InSAR_pairs", "burst_id", "sub_swath", "polarization", "n_rg_looks"} <= set(
        udp_parameters()
    )


def test_burst_gate_blocks_submittable_graph(win):
    st = win.stacks[0].model_copy(update={"burst_id": None, "sub_swath": None})
    with pytest.raises(GraphError, match="burst_id"):
        build_interferogram_arguments(st, [("2020-01-01", "2020-01-13")], win)


def test_graph_with_burst_set(win):
    st = win.stacks[0].model_copy(update={"burst_id": 123, "sub_swath": "IW2"})
    args = build_interferogram_arguments(st, [("2020-01-01", "2020-01-13")], win)
    g = build_process_graph(args)["insar1"]
    assert g["process_id"] == "sentinel1_sar_interferogram" and g["result"] is True
    assert g["arguments"]["InSAR_pairs"] == [["2020-01-01", "2020-01-13"]]


def test_dry_run_writes_flagged_templates_and_manifest(tmp_path, inv, win):
    m = ProvenanceManifest.new("t")
    win = win.model_copy(
        update={"stacks": tuple(s.model_copy(update={"burst_id": None}) for s in win.stacks)}
    )
    out = orchestrate.dry_run(win, inv, tmp_path, m, allow_unset_burst=True)
    doc = json.loads(next(iter(out.values())).read_text())
    assert doc["status"].startswith("TEMPLATE-NOT-SUBMITTABLE") and doc["n_pairs"] == 1
    assert len(m.entries) == len(win.stacks) and m.entries[0].mode == "dry-run"
    with pytest.raises(GraphError):
        orchestrate.dry_run(win, inv, tmp_path, m)


def test_live_is_gated_on_credentials(win):
    with pytest.raises(credentials.CredentialsRequired, match="CDSE_CLIENT_ID"):
        orchestrate.submit_live(win, env={})
    assert credentials.cdse_available({"CDSE_CLIENT_ID": "a", "CDSE_CLIENT_SECRET": "b"})
    assert not credentials.cds_available({}, home=Path("/nonexistent"))
    with pytest.raises(credentials.CredentialsRequired, match="cdsapirc"):
        credentials.require_cds({}, home=Path("/nonexistent"))


def test_mintpy_config_uses_era5(win):
    txt = mintpy_config_text(win, win.stacks[0].stack_id, "runs/x")
    assert "weatherModel = ERA5" in txt and "method = pyaps" in txt
    with pytest.raises(ValueError):
        mintpy_config_text(win, "nope", "x")
