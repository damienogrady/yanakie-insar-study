"""End-to-end sign check: MintPy time-series epoch differences vs LiCSAR unwrapped phase.

For date pairs present in both, compares ts[d2]-ts[d1] (metres, uncorrected series, the product
the S6 velocity is fitted to) with -lambda/(4 pi) * LiCSAR unw (LiCSBAS13: coef_r2m).
Usage: licsar_ts_check.py FULLPASS_STACK_DIR LICSAR_DIR OUT_JSON
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import rasterio

STACK, LIC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BBOX = (146.15, -38.97, 146.27, -38.79)
K = 10
with h5py.File(STACK / "geometryGeo.h5") as g:
    lon, lat = g["longitude"][:], g["latitude"][:]
res = []
for comp in sorted(STACK.glob("comp*")):
    f = comp / "timeseries.h5"
    if not f.exists():
        continue
    with h5py.File(f) as h:
        dates = [d.decode() for d in h["date"][:]]
        ts = h["timeseries"][:].astype("float64")
        wl = float(h.attrs["WAVELENGTH"])
    tcoh = h5py.File(comp / "temporalCoherence.h5")["temporalCoherence"][:]
    for pdir in sorted(LIC.iterdir()):
        d1, d2 = pdir.name.split("_")
        if d1 not in dates or d2 not in dates:
            continue
        with rasterio.open(pdir / "unw.tif") as ds:
            a = ds.read(1)
            tf = ds.transform
        c = np.floor((lon - tf.c) / tf.a).astype(int)
        r = np.floor((lat - tf.f) / tf.e).astype(int)
        inside = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
        u = np.full(lon.shape, np.nan)
        u[inside] = a[r[inside], c[inside]]
        d = ts[dates.index(d2)] - ts[dates.index(d1)]
        lic_m = -wl / (4 * np.pi) * u
        v = (
            np.isfinite(d)
            & np.isfinite(lic_m)
            & (u != 0)
            & (tcoh >= 0.7)
            & (lon >= BBOX[0])
            & (lon <= BBOX[2])
            & (lat >= BBOX[1])
            & (lat <= BBOX[3])
        )
        if v.sum() < 2000:
            res.append(
                {"comp": comp.name, "pair": pdir.name, "n_px": int(v.sum()), "skipped": True}
            )
            continue
        x, y = lic_m[v] - np.median(lic_m[v]), d[v] - np.median(d[v])
        # ~1 km blocks of the 20 m grid are too many cells; use LiCSAR-pixel (~100 m) blocks of 10
        bi = ((lat[v] - BBOX[3]) / -0.001).astype(int) // K
        bj = ((lon[v] - BBOX[0]) / 0.001).astype(int) // K
        key = bi * 1000 + bj
        ub, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        xm = np.bincount(inv, x) / cnt
        ym = np.bincount(inv, y) / cnt
        ok = cnt >= 50
        rb = float(np.corrcoef(xm[ok], ym[ok])[0, 1]) if ok.sum() >= 6 else float("nan")
        res.append(
            {
                "comp": comp.name,
                "pair": pdir.name,
                "n_px": int(v.sum()),
                "pearson": float(np.corrcoef(x, y)[0, 1]),
                "slope_ts_per_licsar_m": float(np.polyfit(x, y, 1)[0]),
                "pearson_block_1km": rb,
                "n_blocks": int(ok.sum()),
                "std_ts_mm": float(y.std() * 1e3),
                "std_licsar_mm": float(x.std() * 1e3),
            }
        )
OUT.write_text(json.dumps(res, indent=1))
for r in res:
    print(r)
