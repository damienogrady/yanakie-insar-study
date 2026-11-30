"""Time-matched sign check against COMET LiCSAR interferograms (read-only, zero PU).

Compares our unwrapped/wrapped phase with the LiCSAR product of the same date pair on
frame 045D_12779_101313 (descending o45), resampled to the LiCSAR 0.001 deg grid.
Usage: licsar_sign_check.py RUNS_DIR LICSAR_DIR OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

RUNS, LIC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BBOX = (146.15, -38.97, 146.27, -38.79)
COH_MIN = 0.3
cat = pd.read_parquet("data/postproc/catalogue.parquet")
qa = json.loads(Path("data/postproc/qa_records.json").read_text())
cat = cat[cat.stack_id.str.startswith("yanakie-desc-o45") & (cat.tif_status == "ok")]


def lic_read(path: Path):
    """Read band 1 of a LiCSAR GeoTIFF over the AOI box; returns (array, window transform)."""
    with rasterio.open(path) as ds:
        win = from_bounds(*BBOX, transform=ds.transform).round_offsets().round_lengths()
        return ds.read(1, window=win).astype("float32"), ds.window_transform(win)


def ours_on(grid_shape, grid_tf, tif: Path, band: int, mode: Resampling):
    """Resample one band of our pair onto the LiCSAR grid."""
    out = np.full(grid_shape, np.nan, dtype="float32")
    with rasterio.open(tif) as ds:
        src = ds.read(band).astype("float32")
        tf = ds.transform
    reproject(
        src,
        out,
        src_transform=tf,
        src_crs="EPSG:4326",
        dst_transform=grid_tf,
        dst_crs="EPSG:4326",
        resampling=mode,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return out


def block_r(x: np.ndarray, y: np.ndarray, valid: np.ndarray, k: int = 10, min_px: int = 20):
    """Correlation of k x k block means (k=10 -> ~1 km).

    The block count is the sample size used for significance, since neighbouring pixels are
    strongly spatially correlated.
    """
    h, w = (valid.shape[0] // k) * k, (valid.shape[1] // k) * k
    v = valid[:h, :w].reshape(h // k, k, w // k, k)
    cnt = v.sum(axis=(1, 3))
    xs = np.where(valid, x, 0)[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
    ys = np.where(valid, y, 0)[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
    ok = cnt >= min_px
    if ok.sum() < 6:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(xs[ok] / cnt[ok], ys[ok] / cnt[ok])[0, 1]), int(ok.sum())


rows = []
for pair in sorted(p.name for p in LIC.iterdir() if p.is_dir()):
    d1, d2 = (f"{pair[:4]}-{pair[4:6]}-{pair[6:8]}", f"{pair[9:13]}-{pair[13:15]}-{pair[15:17]}")
    m = cat[(cat.date_ref == d1) & (cat.date_sec == d2)]
    if len(m) != 1:
        rows.append({"pair": pair, "skipped": f"{len(m)} local matches"})
        continue
    r = m.iloc[0]
    lu, tf = lic_read(LIC / pair / "unw.tif")
    ours_u = ours_on(lu.shape, tf, RUNS / r.tif_path, 2, Resampling.average)
    ours_c = ours_on(lu.shape, tf, RUNS / r.tif_path, 3, Resampling.average)
    lc, _ = lic_read(LIC / pair / "cc.tif")
    lc = lc / 255.0
    ours_w = None
    valid = (
        np.isfinite(lu)
        & (lu != 0)
        & np.isfinite(ours_u)
        & (ours_u != 0)
        & (ours_c > COH_MIN)
        & (lc > COH_MIN)
    )
    rec = {
        "pair": pair,
        "qa": qa[r.pair_id]["decision"],
        "n_valid": int(valid.sum()),
        "frac_of_overlap_box": float(valid.mean()),
    }
    if valid.sum() < 500:
        rec["skipped"] = "too few valid pixels"
        rows.append(rec)
        continue
    a = ours_u[valid] - np.median(ours_u[valid])
    b = lu[valid] - np.median(lu[valid])
    rho = float(np.corrcoef(a, b)[0, 1])
    slope = float(np.polyfit(b, a, 1)[0])
    rb, nb = block_r(ours_u - np.median(ours_u[valid]), lu - np.median(lu[valid]), valid)
    z = (
        np.arctanh(np.clip(rb, -0.999999, 0.999999)) * np.sqrt(max(nb - 3, 1.0))
        if nb > 3
        else np.nan
    )
    # wrapped-phase cross-check (independent of unwrapping)
    with rasterio.open(RUNS / r.tif_path) as ds:
        w_src = ds.read(1).astype("float32")
        wtf = ds.transform
    wr = np.full(lu.shape, np.nan, dtype="float32")
    wi = np.full(lu.shape, np.nan, dtype="float32")
    reproject(
        np.cos(w_src),
        wr,
        src_transform=wtf,
        src_crs="EPSG:4326",
        dst_transform=tf,
        dst_crs="EPSG:4326",
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    reproject(
        np.sin(w_src),
        wi,
        src_transform=wtf,
        src_crs="EPSG:4326",
        dst_transform=tf,
        dst_crs="EPSG:4326",
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    lw, _ = lic_read(LIC / pair / "wrap.tif")
    vw = valid & np.isfinite(wr) & np.isfinite(lw)
    za = (wr + 1j * wi)[vw]
    zb = np.exp(1j * lw[vw])
    za = za / np.maximum(np.abs(za), 1e-9)
    r_same = float(np.abs(np.mean(za * np.conj(zb))))
    r_opp = float(np.abs(np.mean(za * zb)))
    rec.update(
        pearson_unw=rho,
        slope_ours_per_licsar=slope,
        pearson_block_1km=rb,
        n_blocks=nb,
        z_blocks=float(z),
        std_ours_rad=float(a.std()),
        std_licsar_rad=float(b.std()),
        wrapped_R_same=r_same,
        wrapped_R_opposite=r_opp,
    )
    rows.append(rec)

OUT.write_text(json.dumps({"bbox": BBOX, "coh_min": COH_MIN, "pairs": rows}, indent=1))
ok = [r for r in rows if "pearson_unw" in r]
print(len(rows), "pairs,", len(ok), "compared")
for r in ok:
    print(
        r["pair"],
        r["qa"],
        r["n_valid"],
        f"r={r['pearson_unw']:+.2f}",
        f"slope={r['slope_ours_per_licsar']:+.2f}",
        f"r_blk={r['pearson_block_1km']:+.2f} nblk={r['n_blocks']}",
        f"Rsame={r['wrapped_R_same']:.2f}",
        f"Ropp={r['wrapped_R_opposite']:.2f}",
    )
