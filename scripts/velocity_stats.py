"""Velocity distribution statistics and desc c1 coherence/artefact diagnostics (read-only, zero PU).

Usage: velocity_stats.py V2_ROOT OUT_JSON
Reads the v2 S6 points and the MintPy/ERA5 series; writes OUT_JSON. No product is modified.
Velocities are LOS mm/yr relative to the reference pixel (positive = toward satellite).
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
from scipy import ndimage, stats

from yanakie.postproc.export import ols_velocity

V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COMPS = [
    ("desc_c0", "desc_o45_merged", "yanakie-desc-o45", "0"),
    ("desc_c1", "desc_o45_merged", "yanakie-desc-o45", "1"),
    ("asc_c0", "dual_2019_2021", "yanakie-asc-o126-s1b", "0"),
]
THRESH = 10.0
rng = np.random.default_rng(20261128)


def dist_stats(v, sig):  # noqa: D103
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(
        n_points=int(v.size),
        median_mm_yr=float(q[2]),
        iqr_mm_yr=float(q[3] - q[1]),
        p25_mm_yr=float(q[1]),
        p75_mm_yr=float(q[3]),
        p5_mm_yr=float(q[0]),
        p95_mm_yr=float(q[4]),
        min_mm_yr=float(v.min()),
        max_mm_yr=float(v.max()),
        frac_abs_gt_10=float((np.abs(v) > THRESH).mean()),
        mean_sigma_mm_yr=float(sig.mean()),
        median_abs_over_sigma=float(np.median(np.abs(v) / sig)),
    )


def morans_i(grid, valid, nperm=199):
    """Rook-neighbour Moran's I on the valid mask, with a permutation p-value."""
    z = np.where(valid, grid - np.nanmean(grid[valid]), 0.0)

    def stat(zz):
        num = w = 0.0
        for ax in (0, 1):
            a, b = (zz[:-1], zz[1:]) if ax == 0 else (zz[:, :-1], zz[:, 1:])
            ma, mb = (valid[:-1], valid[1:]) if ax == 0 else (valid[:, :-1], valid[:, 1:])
            m = ma & mb
            num += 2 * (a * b)[m].sum()
            w += 2 * m.sum()
        return (valid.sum() / w) * num / (zz[valid] ** 2).sum()

    i0 = stat(z)
    vals = z[valid]
    perm = []
    for _ in range(nperm):
        zz = np.zeros_like(z)
        zz[valid] = rng.permutation(vals)
        perm.append(stat(zz))
    perm = np.array(perm)
    return float(i0), float((1 + (perm >= i0).sum()) / (nperm + 1)), float(perm.std())


out = {
    "provenance": "v2 S6 points.geoparquet, fullpass timeseries(_ERA5).h5, geometryGeo.h5; "
    "scripts/velocity_stats.py; LOS mm/yr, positive toward satellite, relative to ref pixel",
    "seed": 20261128,
    "components": {},
}
for key, win, stack, comp in COMPS:
    s6 = V / "s6" / f"{win}__{stack}__comp{comp}"
    fp = V / "fullpass" / win / stack
    cd = fp / f"comp{comp}"
    pts = gpd.read_parquet(s6 / "points.geoparquet")
    v = pts["velocity_mm_yr"].to_numpy()
    sg = pts["velocity_sigma_mm_yr"].to_numpy()
    res = dict(distribution=dist_stats(v, sg))

    rr = pts["point_id"].str.extract(r"_r(\d+)_c(\d+)").astype(int).to_numpy()
    r, c = rr[:, 0], rr[:, 1]
    with h5py.File(cd / "velocity.h5") as f:
        shape = f["velocity"].shape
    with h5py.File(cd / "timeseries.h5") as f:
        ref_y, ref_x = int(f.attrs["REF_Y"]), int(f.attrs["REF_X"])
        t_raw = f["timeseries"][:].astype(np.float64)[:, r, c] * 1000.0
        dates = [d.decode() for d in f["date"][:]]
    with h5py.File(cd / "timeseries_ERA5.h5") as f:
        t_cor = f["timeseries"][:].astype(np.float64)[:, r, c] * 1000.0
    with h5py.File(fp / "geometryGeo.h5") as g:
        lon, lat = g["longitude"][:], g["latitude"][:]
        hgt = None
        for name in ("height", "dem"):
            if name in g:
                hgt = g[name][:]
    dem_src = "geometryGeo.h5"
    if hgt is None or not np.isfinite(hgt[r, c]).any():
        with h5py.File(cd / "s5" / "geometryGeo_dem.h5") as g:
            hgt = g["height"][:]
        dem_src = "s5/geometryGeo_dem.h5 (Copernicus GLO-30 DSM)"

    # the exported series are the corrected ones; refit both for the sensitivity test
    t_yr = np.array(
        [
            (
                np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}")
                - np.datetime64(f"{dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:]}")
            ).astype(float)
            / 365.25
            for d in dates
        ]
    )
    v_cor, _ = ols_velocity(t_yr, t_cor)
    v_raw, _ = ols_velocity(t_yr, t_raw)
    res["era5_sensitivity"] = dict(
        refit_corrected_vs_s6_max_abs_diff_mm_yr=float(np.abs(v_cor - v).max()),
        note="S6 velocities use daily-hour acquisition times; refit uses dates only",
        corr_vs_uncorr_pearson=float(np.corrcoef(v_cor, v_raw)[0, 1]),
        delta_median_mm_yr=float(np.median(v_cor - v_raw)),
        delta_rms_mm_yr=float(np.sqrt(np.mean((v_cor - v_raw) ** 2))),
        delta_max_abs_mm_yr=float(np.abs(v_cor - v_raw).max()),
        uncorrected=dist_stats(v_raw, sg),
        frac_abs_gt_10_corrected=float((np.abs(v_cor) > THRESH).mean()),
        frac_abs_gt_10_uncorrected=float((np.abs(v_raw) > THRESH).mean()),
        std_corrected=float(v_cor.std()),
        std_uncorrected=float(v_raw.std()),
    )

    # spatial structure
    cos = np.cos(np.deg2rad(lat[ref_y, ref_x]))
    dx = (lon[r, c] - lon[ref_y, ref_x]) * 111320.0 * cos
    dy = (lat[r, c] - lat[ref_y, ref_x]) * 110574.0
    d_ref = np.hypot(dx, dy)
    valid = np.zeros(shape, bool)
    valid[r, c] = True
    pix_m = float(
        np.median(np.hypot(np.diff(lon, axis=1) * 111320.0 * cos, np.diff(lat, axis=1) * 110574.0))
    )
    d_edge = ndimage.distance_transform_edt(valid) * pix_m
    d_edge_pts = d_edge[r, c]
    grid = np.full(shape, np.nan)
    grid[r, c] = v
    mi, mp, mperm_sd = morans_i(grid, valid)
    h = hgt[r, c]
    ok = np.isfinite(h)

    # neighbour-difference: robust small-scale roughness vs total spread
    gv = np.where(valid, grid, np.nan)
    nd = np.concatenate(
        [
            (gv[1:] - gv[:-1])[valid[1:] & valid[:-1]],
            (gv[:, 1:] - gv[:, :-1])[valid[:, 1:] & valid[:, :-1]],
        ]
    )
    # smooth-vs-residual: 5x5 median of valid neighbours
    filled = np.where(valid, grid, np.nan)
    med = ndimage.generic_filter(filled, np.nanmedian, size=5, mode="constant", cval=np.nan)
    smooth_frac = float(1 - np.nanvar(v - med[r, c]) / v.var())

    # high-|v| points: where are they?
    hi = np.abs(v) > THRESH
    big = {}
    for nm, arr in (("dist_to_ref_m", d_ref), ("dist_to_valid_edge_m", d_edge_pts)):
        big[nm] = dict(
            all_median=float(np.median(arr)),
            high_median=float(np.median(arr[hi])) if hi.any() else None,
            spearman_absv_rho=float(stats.spearmanr(np.abs(v), arr)[0]),
            spearman_absv_p=float(stats.spearmanr(np.abs(v), arr)[1]),
        )
    if ok.sum() > 10:
        sr = stats.spearmanr(np.abs(v[ok]), h[ok])
        big["height_m"] = dict(
            all_median=float(np.median(h[ok])),
            high_median=float(np.median(h[ok & hi])) if (ok & hi).any() else None,
            spearman_absv_rho=float(sr[0]),
            spearman_absv_p=float(sr[1]),
            signed_v_rho=float(stats.spearmanr(v[ok], h[ok])[0]),
        )
    # edge band: first 3 pixels from the valid-footprint edge
    band = d_edge_pts <= 3 * pix_m
    big["edge_band_3px"] = dict(
        n_band=int(band.sum()),
        frac_high_in_band=float(hi[band].mean()) if band.any() else None,
        frac_high_interior=float(hi[~band].mean()) if (~band).any() else None,
    )
    # distance bins of |v| to the reference pixel
    bins = np.quantile(d_ref, [0, 0.25, 0.5, 0.75, 1.0])
    big["median_abs_v_by_dist_ref_quartile"] = [
        float(np.median(np.abs(v)[(d_ref >= bins[i]) & (d_ref <= bins[i + 1])])) for i in range(4)
    ]
    big["dist_ref_quartile_edges_m"] = [float(b) for b in bins]
    A = np.column_stack([np.ones(v.size), dx / 1000.0, dy / 1000.0])
    coef = np.linalg.lstsq(A, v, rcond=None)[0]
    ramp = dict(
        plane_r2=float(1 - ((v - A @ coef) ** 2).sum() / ((v - v.mean()) ** 2).sum()),
        plane_gradient_mm_yr_per_km_east_north=[float(coef[1]), float(coef[2])],
        plane_residual_std_mm_yr=float((v - A @ coef).std()),
    )
    res["spatial"] = dict(
        pixel_size_m=pix_m,
        dem_source=dem_src,
        morans_I=mi,
        morans_I_perm_p=mp,
        morans_I_perm_sd=mperm_sd,
        neighbour_diff_rms_mm_yr=float(np.sqrt(np.mean(nd**2))),
        neighbour_diff_over_sqrt2_std=float(np.sqrt(np.mean(nd**2)) / (np.sqrt(2) * v.std())),
        frac_variance_explained_by_5x5_median=smooth_frac,
        ramp=ramp,
        n_high=int(hi.sum()),
        **big,
    )
    # temporal side: span and net trend
    res["span_days"] = int(
        (
            np.datetime64(dates[-1][:4] + "-" + dates[-1][4:6] + "-" + dates[-1][6:])
            - np.datetime64(dates[0][:4] + "-" + dates[0][4:6] + "-" + dates[0][6:])
        ).astype(int)
    )
    res["n_dates"] = len(dates)
    out["components"][key] = res

OUT.write_text(json.dumps(out, indent=1))
print(f"wrote {OUT}")
