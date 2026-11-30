from pathlib import Path

import pandas as pd

from yanakie.catalogue.inventory import load_inventory
from yanakie.catalogue.pairs import coverage, generate_pairs, select_stack, window_pairs
from yanakie.config import PairNetwork, load_windows

ROOT = Path(__file__).resolve().parents[1]


def _row(g, dt, sat="S1A", d="DESCENDING", orbit=45, sl=14, aoi="yanakie_prom"):
    return dict(
        granule=g,
        datetime_utc=dt,
        satellite=sat,
        orbit_direction=d,
        relative_orbit=orbit,
        slice_number=sl,
        absolute_orbit=1,
        aoi=aoi,
    )


def test_dedupe_iw_filter_and_aoi_merge(tmp_path):
    rows = [
        _row("S1A_IW_SLC__1SDV_A", "2018-01-01T19:25:10Z"),
        _row("S1A_IW_SLC__1SDV_A", "2018-01-01T19:25:10Z"),
        _row("S1A_IW_SLC__1SDV_A", "2018-01-01T19:25:10Z", aoi="latrobe_valley"),
        _row("S1A_WV_SLC__1SSV_B", "2018-01-02T19:25:10Z"),
    ]
    p = tmp_path / "x_slc_granules.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    inv, rep = load_inventory([p])
    assert (rep.raw_rows, rep.duplicates_dropped, rep.non_iw_dropped, rep.kept) == (4, 2, 1, 1)
    assert inv.loc[0, "aoi"] == "latrobe_valley,yanakie_prom"
    assert str(inv["datetime_utc"].dt.tz) == "UTC"


def test_real_inventory_counts_match_recomputation():
    files = sorted((ROOT / "data/inventory").glob("*_slc_granules.csv"))
    inv, rep = load_inventory(files)
    raw = pd.concat([pd.read_csv(f) for f in files])
    uniq = raw.drop_duplicates("granule")
    assert rep.kept == int(uniq["granule"].str.contains("_1SDV_").sum())
    assert inv["granule"].is_unique


def test_window_selection_is_aoi_scoped():
    inv, _ = load_inventory(sorted((ROOT / "data/inventory").glob("*_slc_granules.csv")))
    wins = {w.window_id: w for w in load_windows(ROOT / "configs")}
    w = wins["dual_2019_2021"]
    asc = w.stacks[0]
    with_aoi = select_stack(inv, asc, w.aoi.name)
    assert set(with_aoi["satellite"]) == {"S1B"}
    assert all("yanakie_prom" in a.split(",") for a in with_aoi["aoi"])
    assert len(with_aoi) <= len(select_stack(inv, asc))


def test_coverage_reports_gaps():
    df = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-13", "2020-06-01"],
            "slice_number": [14, 14, 14],
            "satellite": ["S1A"] * 3,
        }
    )
    c = coverage(df, "s", gap_threshold_days=24)
    assert c.n_epochs == 3 and c.max_gap_days == 140
    assert c.gaps_over_days == [("2020-06-01", 140)]


def test_generate_pairs_nearest_neighbour_and_budget():
    ep = ["2020-01-01", "2020-01-13", "2020-01-25", "2020-02-06", "2020-06-01"]
    net = PairNetwork(nearest_neighbours=2, max_temporal_baseline_days=24)
    ps = generate_pairs(ep, net)
    assert ("2020-01-01", "2020-01-13") in ps and ("2020-01-01", "2020-01-25") in ps
    assert ("2020-01-01", "2020-02-06") not in ps
    assert all(b > a for a, b in ps)
    assert all("2020-06-01" not in p for p in ps)  # beyond baseline limit
    capped = generate_pairs(
        ep, PairNetwork(nearest_neighbours=2, max_temporal_baseline_days=24, max_pairs=2)
    )
    assert len(capped) == 2


def test_window_pairs_cover_each_stack():
    inv, _ = load_inventory(sorted((ROOT / "data/inventory").glob("*_slc_granules.csv")))
    w = next(x for x in load_windows(ROOT / "configs") if x.window_id == "dual_2025_present")
    res = window_pairs(inv, w)
    assert set(res) == {s.stack_id for s in w.stacks} and all(res.values())
