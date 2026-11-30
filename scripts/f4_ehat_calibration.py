"""F4 calibration: withheld-data-cell test of the S7 natural-neighbour error field (ê).

Usage: f4_ehat_calibration.py V2_ROOT OUT_DIR
For each rate-usable component, the S6 points are aggregated to the 100 m data cells used by
S7 (cell mean, as the vendored Etherington code does). A subset of data cells is withheld, the
field and ê are regridded from the remainder on the same domain, and the withheld cell mean is
compared with the regridded value; the observed absolute error is compared with ê at that cell.
Two withholding designs: random cells (10 folds x 2 seeded repeats) and spatial blocks
(500 m blocks, 5 folds, seeded). Read-only on V2_ROOT; zero PU.
"""

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from yanakie.postproc import grid as g

warnings.filterwarnings("ignore")
V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261129
CELL = 100.0
COMPS = {
    "desc_c0": "desc_o45_merged__yanakie-desc-o45__comp0",
    "desc_c1": "desc_o45_merged__yanakie-desc-o45__comp1",
    "asc_s1b_c0": "dual_2019_2021__yanakie-asc-o126-s1b__comp0",
}
BLOCK_CELLS = 5


def run_fold(args):
    """Regrid without the withheld cells; return observed |error| and ê at those cells."""
    cx, cy, cz, rows, cols, dom, held = args
    keep = np.ones(len(cx), bool)
    keep[held] = False
    nni, eh = g.grid_field(cx[keep], cy[keep], cz[keep], dom)
    pred, ehat = nni[rows[held], cols[held]], eh[rows[held], cols[held]]
    return np.abs(cz[held] - pred), ehat, cz[held] - pred


def summarise(obs, ehat):
    """Calibration metrics for observed |error| against predicted ê."""
    ok = np.isfinite(obs) & np.isfinite(ehat)
    o, e = obs[ok], ehat[ok]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, 11)))
    b = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, len(edges) - 2)
    bins = [
        dict(
            n=int((b == i).sum()),
            ehat_lo=float(edges[i]),
            ehat_hi=float(edges[i + 1]),
            mean_ehat=float(e[b == i].mean()),
            mean_obs=float(o[b == i].mean()),
            median_obs=float(np.median(o[b == i])),
        )
        for i in range(len(edges) - 1)
    ]
    from scipy.stats import spearmanr

    return dict(
        n_withheld=int(ok.sum()),
        median_obs_abs_err=float(np.median(o)),
        median_ehat=float(np.median(e)),
        ratio_median_obs_to_median_ehat=float(np.median(o) / np.median(e))
        if np.median(e) > 0
        else None,
        ratio_mean_obs_to_mean_ehat=float(o.mean() / e.mean()),
        frac_obs_le_ehat=float((o <= e).mean()),
        frac_obs_le_2ehat=float((o <= 2 * e).mean()),
        frac_ehat_lt_0p01=float((e < 0.01).mean()),
        median_obs_where_ehat_lt_0p01=float(np.median(o[e < 0.01])) if (e < 0.01).any() else None,
        p90_obs_abs_err=float(np.quantile(o, 0.9)),
        spearman_obs_vs_ehat=float(spearmanr(o, e)[0]),
        bins=bins,
    )


def main():
    """Run all folds for all components and write the JSON."""
    from insar_geodesy_core.conventions import read_points

    res = {"seed": SEED, "cell_m": CELL, "block_cells": BLOCK_CELLS, "components": {}}
    raw = {}
    pool = ProcessPoolExecutor(max_workers=6)
    for tag, d in COMPS.items():
        p = read_points(V / "s6" / d / "points.geoparquet")
        x, y = g.lonlat_to_mga55(p.lon.to_numpy(), p.lat.to_numpy())
        z = p.velocity_mm_yr.to_numpy()
        dom = g.make_domain(x, y, CELL)
        xmin, ymin, nrow, ncol, cell = dom
        col = np.floor((x - xmin) / cell).astype(int)
        row = (nrow - np.floor((y - ymin) / cell) - 1).astype(int)
        key = row * ncol + col
        uk, inv = np.unique(key, return_inverse=True)
        cz = np.bincount(inv, weights=z) / np.bincount(inv)
        rows, cols = uk // ncol, uk % ncol
        cx = xmin + (cols + 0.5) * cell
        cy = ymin + (nrow - rows - 0.5) * cell
        n = len(uk)
        jobs = []
        rng = np.random.default_rng(SEED)
        for rep in range(2):
            perm = rng.permutation(n)
            for f in range(10):
                jobs.append(("random", rep, (cx, cy, cz, rows, cols, dom, np.sort(perm[f::10]))))
        blk = (rows // BLOCK_CELLS) * 1000 + (cols // BLOCK_CELLS)
        ub = np.unique(blk)
        bperm = rng.permutation(ub)
        for f in range(5):
            sel = np.isin(blk, bperm[f::5])
            jobs.append(("block", 0, (cx, cy, cz, rows, cols, dom, np.where(sel)[0])))
        futs = [(m, r, pool.submit(run_fold, a)) for m, r, a in jobs]
        raw[tag] = (n, len(x), futs)
    for tag, (n, npts, futs) in raw.items():
        by = {"random": ([], []), "block": ([], [])}
        for m, _, f in futs:
            o, e, _ = f.result()
            by[m][0].append(o)
            by[m][1].append(e)
        res["components"][tag] = dict(
            n_points=npts,
            n_data_cells=n,
            **{
                m: summarise(np.concatenate(v[0]), np.concatenate(v[1]))
                | dict(n_folds=len(v[0]))
                for m, v in by.items()
            },
        )
        print(tag, flush=True)
    res["definition"] = (
        "obs = |withheld data-cell mean velocity - NN value regridded from remaining cells|; "
        "ehat = Etherington cross-validation error-distance field of that regrid at the cell. "
        "Random: 10 disjoint 10% folds x 2 repeats (each cell withheld twice). Block: 500 m "
        "blocks, 5 disjoint folds (each cell once). Units mm/yr."
    )
    res["provenance"] = "scripts/f4_ehat_calibration.py on v2 s6 points; yanakie.postproc.grid"
    (OUT / "f4_ehat_calibration.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
