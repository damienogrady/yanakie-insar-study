"""Coherent fraction of footprint-valid cells per rate-usable component (v2 outputs, read-only).

Usage: coherent_fraction.py V2_ROOT OUT_JSON
Grid: the MintPy AOI grid of each stack (rows x cols of ifgramStack.h5).
Footprint-valid cell: unwrapped phase finite and non-zero in >= 50% of the retained pairs
(the same footprint rule as the S1 no-data gate and S6 `coverage_fraction_of_aoi_grid`).
Gated point: a cell that is an S6 point (point_id suffix _r<row>_c<col>), i.e. temporal
coherence >= the S6 minimum recorded in the manifest.
"""

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np

warnings.filterwarnings("ignore")
V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COMPS = {
    "desc_c0": ("fullpass/desc_o45_merged/yanakie-desc-o45", "comp0"),
    "desc_c1": ("fullpass/desc_o45_merged/yanakie-desc-o45", "comp1"),
    "asc_s1b_c0": ("fullpass/dual_2019_2021/yanakie-asc-o126-s1b", "comp0"),
}
S6 = {
    "desc_c0": "desc_o45_merged__yanakie-desc-o45__comp0",
    "desc_c1": "desc_o45_merged__yanakie-desc-o45__comp1",
    "asc_s1b_c0": "dual_2019_2021__yanakie-asc-o126-s1b__comp0",
}
res = {
    "definition": {
        "denominator": "footprint-valid cells = native MintPy grid cells with finite, non-zero "
        "unwrapped phase in >= 50% of the retained (non-dropped) pairs",
        "numerator": "footprint-valid cells that are S6 points (temporal coherence >= the S6 "
        "minimum and rate_usable component)",
        "whole_aoi_denominator": "all cells of the stack's MintPy AOI grid (existing S6 "
        "coverage_fraction_of_aoi_grid uses footprint/AOI grid)",
    },
    "provenance": "scripts/coherent_fraction.py on v2 fullpass + s6 outputs",
    "components": {},
}
for tag, (fp, comp) in COMPS.items():
    cd = V / fp / comp
    with h5py.File(cd / "ifgramStack.h5") as f:
        keep = f["dropIfgram"][:]
        unw = f["unwrapPhase"][:][keep]
    foot = (np.isfinite(unw) & (unw != 0)).mean(axis=0) >= 0.5
    with h5py.File(cd / "temporalCoherence.h5") as f:
        tc = f["temporalCoherence"][:]
    pts = gpd.read_parquet(V / "s6" / S6[tag] / "points.geoparquet")
    rc = pts["point_id"].str.extract(r"_r(\d+)_c(\d+)").astype(int).to_numpy()
    pm = np.zeros(foot.shape, bool)
    pm[rc[:, 0], rc[:, 1]] = True
    n_foot = int(foot.sum())
    res["components"][tag] = dict(
        grid_shape=list(foot.shape),
        n_grid_cells=int(foot.size),
        n_footprint_valid=n_foot,
        footprint_fraction_of_grid=float(foot.mean()),
        n_points=int(len(pts)),
        n_points_inside_footprint=int((pm & foot).sum()),
        n_points_outside_footprint=int((pm & ~foot).sum()),
        coherent_fraction_of_footprint=float((pm & foot).sum() / n_foot),
        points_fraction_of_whole_grid=float(pm.mean()),
        footprint_tcoh_median=float(np.median(tc[foot])),
        footprint_frac_tcoh_ge_0p7=float((tc[foot] >= 0.7).mean()),
    )
OUT.write_text(json.dumps(res, indent=1))
for k, v in res["components"].items():
    print(k, v)
