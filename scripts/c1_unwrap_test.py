"""Per-pair unwrapping-error test for desc c1 (read-only on v2, zero PU).

Usage: c1_unwrap_test.py V2_ROOT OUT_DIR [FULLPASS_STACK_REL COMP S6_DIR_NAME TAG]
Defaults reproduce the desc c1 test; other args reuse the same method (c0_asc_unwrap_test.py).
Re-implements MintPy's unweighted per-pixel SBAS inversion (validated against the stored
timeseries.h5) so pairs can be dropped/replaced and velocity refitted on the fixed S6 point set.
ERA5: the stored per-date delta (timeseries_ERA5 - timeseries) is applied to every variant
so velocities are comparable with the S6 product. Nothing under V2_ROOT is modified.
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd

from yanakie.postproc.export import ols_velocity

V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261128
THR = 10.0
A_ = sys.argv[3:]
fp = V / (A_[0] if A_ else "fullpass/desc_o45_merged/yanakie-desc-o45")
cd = fp / (A_[1] if A_ else "comp1")
s6 = V / "s6" / (A_[2] if A_ else "desc_o45_merged__yanakie-desc-o45__comp1")
TAG = A_[3] if A_ else "c1_unwrap_test"

pts = gpd.read_parquet(s6 / "points.geoparquet")
tab = pts["point_id"].str.extract(r"_r(\d+)_c(\d+)").astype(int).to_numpy()
R, C = tab[:, 0], tab[:, 1]
v_s6 = pts["velocity_mm_yr"].to_numpy()

with h5py.File(cd / "ifgramStack.h5") as f:
    keep = f["dropIfgram"][:]
    pairs = [tuple(x.decode() for x in r) for r in f["date"][:][keep]]
    unw = f["unwrapPhase"][:][keep].astype(np.float64)
    wrap = f["wrapPhase"][:][keep].astype(np.float64)
    band2 = f["unwrapPhase_band2"][:][keep].astype(np.float64)
    ry, rx = int(f.attrs["REF_Y"]), int(f.attrs["REF_X"])
with h5py.File(cd / "timeseries.h5") as f:
    dates = [d.decode() for d in f["date"][:]]
    ts_raw = f["timeseries"][:].astype(np.float64)
    wl = float(f.attrs["WAVELENGTH"])
with h5py.File(cd / "timeseries_ERA5.h5") as f:
    ts_cor = f["timeseries"][:].astype(np.float64)
delta = (ts_cor - ts_raw)[:, R, C]  # (n_date, n_pt), m
ts6 = pd.read_parquet(s6 / "timeseries.parquet", columns=["datetime_utc"])
when = sorted(ts6["datetime_utc"].unique())
t_yr = np.array([(w - when[0]).total_seconds() / (365.25 * 86400.0) for w in when])

n_d, n_p = len(dates), len(pairs)
di = {d: i for i, d in enumerate(dates)}
A = np.zeros((n_p, n_d - 1))
for k, (a, b) in enumerate(pairs):
    i, j = sorted((di[a], di[b]))
    A[k, j - 1] = 1.0
    if i > 0:
        A[k, i - 1] = -1.0
K = -wl / (4 * np.pi)  # phase -> metres


def connected(idx):
    """True if the pair subset still connects all dates (rank n_d-1)."""
    return np.linalg.matrix_rank(A[idx]) == n_d - 1


def invert(obs, idx):
    """Unweighted per-point LS on pairs idx; obs (n_p, n_pt) in rad, NaN = no data."""
    out = np.full((n_d, obs.shape[1]), np.nan)
    out[0] = 0.0
    o = obs[idx]
    ok = np.isfinite(o)
    pat = np.packbits(ok, axis=0)
    keys = {}
    for p in range(o.shape[1]):
        keys.setdefault(pat[:, p].tobytes(), []).append(p)
    for cols in keys.values():
        m = ok[:, cols[0]]
        Am = A[idx][m]
        if np.linalg.matrix_rank(Am) < n_d - 1:
            continue
        out[1:, cols] = np.linalg.lstsq(Am, o[m][:, cols], rcond=None)[0]
    return out * K


def prep(band):
    """Reference-corrected observations at the S6 points; zeros (no data) -> NaN."""
    b = band.copy()
    b[b == 0] = np.nan
    refv = np.where(band[:, ry, rx] != 0, band[:, ry, rx], np.nan)
    return (b[:, R, C] - refv[:, None]), refv


def vel_from(ts_m):
    """OLS velocity (mm/yr) of the ERA5-corrected series, as S6 does."""
    y = (ts_m + delta) * 1000.0
    ok = np.isfinite(y).all(axis=0)
    v = np.full(y.shape[1], np.nan)
    v[ok] = ols_velocity(t_yr, y[:, ok])[0]
    return v


def summ(v, base):  # noqa: D103
    ok = np.isfinite(v)
    d = v[ok] - base[ok]
    return dict(
        n_valid=int(ok.sum()),
        n_lost=int((~ok).sum()),
        delta_rms_mm_yr=float(np.sqrt(np.mean(d**2))),
        delta_median_mm_yr=float(np.median(d)),
        delta_std_mm_yr=float(d.std()),
        median_removed_delta_rms_mm_yr=float(
            np.sqrt(np.mean(((v[ok] - np.median(v[ok])) - (base[ok] - np.median(base[ok]))) ** 2))
        ),
        median_removed_frac_abs_gt_10=float((np.abs(v[ok] - np.median(v[ok])) > THR).mean()),
        delta_max_abs_mm_yr=float(np.abs(d).max()),
        median_mm_yr=float(np.median(v[ok])),
        p95_mm_yr=float(np.percentile(v[ok], 95)),
        frac_abs_gt_10=float((np.abs(v[ok]) > THR).mean()),
        corr_with_baseline=float(np.corrcoef(v[ok], base[ok])[0, 1]),
    )


obs_u, _ = prep(unw)
allidx = np.arange(n_p)
ts_base = invert(obs_u, allidx)
v_base = vel_from(ts_base)
chk = np.nanmax(np.abs(v_base - v_s6))
ts_chk = np.nanmax(np.abs(ts_base - ts_raw[:, R, C])) * 1000
res = dict(
    seed=SEED,
    n_pairs=n_p,
    n_dates=n_d,
    n_points=len(R),
    validation=dict(
        baseline_refit_vs_s6_max_abs_mm_yr=float(chk),
        refit_vs_mintpy_timeseries_max_abs_mm=float(ts_chk),
        n_nan_baseline=int(np.isnan(v_base).sum()),
    ),
    provenance="scripts/c1_unwrap_test.py; v2 comp1 stack, timeseries(_ERA5), S6 c1 points",
)
base = np.where(np.isfinite(v_base), v_base, v_s6)
res["baseline"] = summ(base, base)

# (1) per-pair residual diagnostics on the S6 point set
phase_ts = ts_base[1:] / K
model = A @ phase_ts
resid = obs_u - model
wres = np.angle(
    np.exp(
        1j
        * (np.where(np.isfinite(obs_u), wrap[:, R, C] - wrap[:, ry, rx][:, None], np.nan) - model)
    )
)
rows = []
for k, p in enumerate(pairs):
    r = resid[k]
    ok = np.isfinite(r)
    if ok.sum() == 0:
        rows.append(dict(pair=f"{p[0]}-{p[1]}", n_px=0))
        continue
    ar = np.abs(r[ok])
    wr = np.abs(wres[k][ok])
    rows.append(
        dict(
            pair=f"{p[0]}-{p[1]}",
            n_px=int(ok.sum()),
            rms_rad=float(np.sqrt(np.mean(r[ok] ** 2))),
            frac_abs_gt_pi_2=float((ar > np.pi / 2).mean()),
            frac_abs_gt_pi=float((ar > np.pi).mean()),
            frac_2pi_quantised=float(((ar > np.pi) & (wr < np.pi / 2)).mean()),
            wrapped_rms_rad=float(np.sqrt(np.mean(wres[k][ok] ** 2))),
        )
    )
res["per_pair"] = rows
rms = np.array([r.get("rms_rad", np.nan) for r in rows])
res["per_pair_summary"] = dict(
    median_rms_rad=float(np.nanmedian(rms)),
    max_rms_rad=float(np.nanmax(rms)),
    n_pairs_rms_gt_pi_2=int((rms > np.pi / 2).sum()),
    n_pairs_frac_gt_pi_2_above_0p1=int(sum(r.get("frac_abs_gt_pi_2", 0) > 0.1 for r in rows)),
    n_pairs_frac_2pi_quantised_above_0p05=int(
        sum(r.get("frac_2pi_quantised", 0) > 0.05 for r in rows)
    ),
)
order = np.argsort(-np.nan_to_num(rms, nan=-1))

# (2a) drop worst-K pairs; (2b) random 10% subsets; (2c) leave-one-out
res["drop_worst"] = {}
for kdrop in (1, 3, 5, 10):
    idx = np.setdiff1d(allidx, order[:kdrop])
    if not connected(idx):
        res["drop_worst"][str(kdrop)] = dict(skipped="date network disconnected")
        continue
    v = vel_from(invert(obs_u, idx))
    res["drop_worst"][str(kdrop)] = dict(
        dropped=[rows[i]["pair"] for i in order[:kdrop]], **summ(v, base)
    )
rng = np.random.default_rng(SEED)
nd = max(1, round(0.1 * n_p))
rand = []
for _ in range(30):
    idx = np.setdiff1d(allidx, rng.choice(n_p, nd, replace=False))
    if not connected(idx):
        rand.append(None)
        continue
    rand.append(summ(vel_from(invert(obs_u, idx)), base))
okr = [x for x in rand if x]
res["random_10pct_dropped"] = dict(
    n_dropped_each=nd,
    n_draws=30,
    n_connected=len(okr),
    delta_rms_mm_yr_median=float(np.median([x["delta_rms_mm_yr"] for x in okr])),
    delta_rms_mm_yr_max=float(np.max([x["delta_rms_mm_yr"] for x in okr])),
    frac_abs_gt_10_range=[
        float(min(x["frac_abs_gt_10"] for x in okr)),
        float(max(x["frac_abs_gt_10"] for x in okr)),
    ],
)
loo = []
for k in range(n_p):
    idx = np.setdiff1d(allidx, [k])
    if not connected(idx):
        loo.append(dict(pair=rows[k]["pair"], skipped="disconnects network"))
        continue
    s = summ(vel_from(invert(obs_u, idx)), base)
    loo.append(
        dict(
            pair=rows[k]["pair"],
            delta_rms_mm_yr=s["delta_rms_mm_yr"],
            delta_max_abs_mm_yr=s["delta_max_abs_mm_yr"],
            frac_abs_gt_10=s["frac_abs_gt_10"],
        )
    )
res["leave_one_out"] = loo
vals = [x["delta_rms_mm_yr"] for x in loo if "delta_rms_mm_yr" in x]
res["leave_one_out_summary"] = dict(
    n_run=len(vals),
    n_skipped=n_p - len(vals),
    max_delta_rms_mm_yr=float(max(vals)),
    median_delta_rms_mm_yr=float(np.median(vals)),
    top3=sorted([x for x in loo if "delta_rms_mm_yr" in x], key=lambda x: -x["delta_rms_mm_yr"])[
        :3
    ],
)

# (3) archived band 2 vs re-unwrapped (used) band
obs_b2, _ = prep(band2)
ts_b2 = invert(obs_b2, allidx)
vb2 = vel_from(ts_b2)
res["band2_inversion"] = summ(np.where(np.isfinite(vb2), vb2, np.nan), base)
dd = obs_u - obs_b2
okb = np.isfinite(dd)
res["band2_vs_used_pair_difference"] = dict(
    note="used (SNAPHU re-unwrap) minus delivered band 2 at S6 points, each reference-removed",
    median_abs_rad=float(np.median(np.abs(dd[okb]))),
    frac_abs_gt_pi=float((np.abs(dd[okb]) > np.pi).mean()),
    n_pairs_with_median_abs_gt_pi=int(
        sum(np.nanmedian(np.abs(dd[k])) > np.pi for k in range(n_p) if okb[k].any())
    ),
)

# (4) wrapped-consistent subset: keep pairs with <=5% (and, stricter, <=2%) of points above pi/2
res["consistent_subsets"] = {}
for thr in (0.5, 0.3, 0.2, 0.1, 0.05):
    good = np.array([r.get("frac_abs_gt_pi_2", 1) <= thr for r in rows])
    idx = np.where(good)[0]
    if len(idx) == 0 or not connected(idx):
        res["consistent_subsets"][str(thr)] = dict(
            n_pairs=int(len(idx)), skipped="empty or date network disconnected"
        )
        continue
    v = vel_from(invert(obs_u, idx))
    res["consistent_subsets"][str(thr)] = dict(n_pairs=int(len(idx)), **summ(v, base))

# epoch leverage: delete-one-epoch OLS refit of the baseline corrected series
y_all = (ts_base + delta) * 1000.0
deg = {d: 0 for d in dates}
for a_, b_ in pairs:
    deg[a_] += 1
    deg[b_] += 1
ep = []
for e in range(1, n_d - 1):
    sel = np.setdiff1d(np.arange(n_d), [e])
    v = ols_velocity(t_yr[sel], y_all[sel])[0]
    s_ = summ(v, base)
    ep.append(
        dict(
            date=dates[e],
            n_pairs_touching=deg[dates[e]],
            **{k: s_[k] for k in ("delta_rms_mm_yr", "delta_median_mm_yr", "frac_abs_gt_10")},
        )
    )
res["epoch_delete_one"] = dict(
    max_delta_rms_mm_yr=float(max(x["delta_rms_mm_yr"] for x in ep)),
    top3=sorted(ep, key=lambda x: -x["delta_rms_mm_yr"])[:3],
    dates_with_le2_pairs=[d for d, k in deg.items() if k <= 2],
    min_pairs_per_date=int(min(deg.values())),
)

(OUT / f"{TAG}.json").write_text(json.dumps(res, indent=1))
np.save(OUT / f"{TAG}_v_baseline.npy", base)
print("done", chk, ts_chk)
