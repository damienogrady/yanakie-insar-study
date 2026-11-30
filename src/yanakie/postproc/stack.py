"""S3: assemble a MintPy-ready stack (ifgramStack.h5 + geometryGeo.h5) from QA-passing pairs.

Recover-not-reconstruct: every product GeoTIFF is already georeferenced and all grids of a
stack sit on one pixel lattice (integer offsets), so the common grid is an integer-pixel crop
of each pair; nothing is resampled. runs/ is only ever read.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from yanakie.postproc.geometry import PerPixelProvider

# MintPy's own Sentinel-1 carrier frequency (mintpy/objects/sensor.py, SEN['carrier_frequency']).
S1_CARRIER_HZ = 5.405e9
SPEED_OF_LIGHT = 299792458.0
# Product phase-sign/ordering convention is documented-assumption only (see BUILD-LOG).
SIGN_NOTE = "product phase sign/ref-sec order not verified empirically; MintPy convention assumed"


@dataclass(frozen=True)
class Grid:
    """Common grid: top-left corner of pixel (0, 0), step in degrees (north-up)."""

    lon0: float
    lat0: float
    px: float
    py: float
    ncols: int
    nrows: int

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """2-D lon/lat of pixel centres."""
        lon = self.lon0 + (np.arange(self.ncols) + 0.5) * self.px
        lat = self.lat0 - (np.arange(self.nrows) + 0.5) * self.py
        return np.meshgrid(lon, lat)


def common_grid(rows: pd.DataFrame, bbox: tuple[float, float, float, float]) -> tuple[Grid, list]:
    """Integer-pixel common grid inside ``bbox`` (w, s, e, n) and each row's (col0, row0) offset.

    Raises if the pair grids are not on a common lattice or do not all cover the bbox.
    """
    px = float(rows.pixel_x.iloc[0])
    py = abs(float(rows.pixel_y.iloc[0]))
    if rows.pixel_x.nunique() != 1 or not np.allclose(rows.pixel_y.abs(), py):
        raise ValueError("pixel sizes differ within the stack")
    lon_ref = float(rows.origin_lon.min())
    lat_ref = float(rows.origin_lat.max())
    fx = (rows.origin_lon - lon_ref) / px
    fy = (lat_ref - rows.origin_lat) / py
    if max(np.abs(fx - fx.round()).max(), np.abs(fy - fy.round()).max()) > 1e-3:
        raise ValueError("pair grids are not on one pixel lattice; resampling would be needed")
    w, s, e, n = bbox
    c0 = int(np.ceil((w - lon_ref) / px - 1e-6))
    c1 = int(np.floor((e - lon_ref) / px + 1e-6))
    r0 = int(np.ceil((lat_ref - n) / py - 1e-6))
    r1 = int(np.floor((lat_ref - s) / py + 1e-6))
    offs = [(int(round(a)), int(round(b))) for a, b in zip(fx, fy, strict=True)]
    for (ox, oy), (_, r) in zip(offs, rows.iterrows(), strict=True):
        if c0 < ox or r0 < oy or c1 > ox + int(r.width) or r1 > oy + int(r.height):
            raise ValueError(f"{r.pair_id}: bbox not inside the pair grid")
    return Grid(lon_ref + c0 * px, lat_ref - r0 * py, px, py, c1 - c0, r1 - r0), [
        (c0 - ox, r0 - oy) for ox, oy in offs
    ]


def read_pair(tif: Path, off: tuple[int, int], grid: Grid) -> np.ndarray:
    """Read the 3 bands (wrapped, unwrapped, coherence) on the common grid, shape (3, H, W)."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(tif) as ds:
        return ds.read(window=Window(off[0], off[1], grid.ncols, grid.nrows)).astype(np.float32)


def network_components(dates: list[str], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Connected components of the date graph (a disconnected network cannot be inverted)."""
    idx = {d: i for i, d in enumerate(dates)}
    a = [idx[p[0]] for p in pairs]
    b = [idx[p[1]] for p in pairs]
    m = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(dates),) * 2)
    n, lab = connected_components(m, directed=False)
    comps = [[dates[i] for i in np.flatnonzero(lab == k)] for k in range(n)]
    return {
        "n_dates": len(dates),
        "n_pairs": len(pairs),
        "n_components": int(n),
        "components": sorted(comps, key=len, reverse=True),
        "rank_needed": len(dates) - 1,
    }


def pick_reference(
    coh: np.ndarray, unw: np.ndarray, min_valid_frac: float = 0.95, win: int = 7
) -> dict[str, Any]:
    """Pick the reference pixel.

    Rule: max window-mean of temporal-mean coherence among pixels valid in
    >= ``min_valid_frac`` of pairs (finite, non-zero unwrapped phase). Window-mean in
    ``win``x``win`` so a lone noisy pixel cannot win. Returns row/col plus the evidence.
    """
    valid = np.isfinite(unw) & (unw != 0)
    frac = valid.mean(axis=0)
    mcoh = np.nanmean(np.where(valid, coh, np.nan), axis=0)
    score = ndimage.uniform_filter(np.nan_to_num(mcoh), size=win)
    ok = (frac >= min_valid_frac) & (ndimage.uniform_filter(frac, size=win) >= min_valid_frac)
    if not ok.any():
        raise ValueError(f"no pixel valid in >= {min_valid_frac:.0%} of pairs")
    score = np.where(ok, score, -1.0)
    r, c = np.unravel_index(int(np.argmax(score)), score.shape)
    return {
        "row": int(r),
        "col": int(c),
        "rule": f"max {win}x{win}-mean of temporal-mean coherence over pixels valid in "
        f">={min_valid_frac:.0%} of pairs (finite, non-zero unwrapped phase)",
        "mean_coherence_window": float(score[r, c]),
        "valid_frac": float(frac[r, c]),
        "n_candidate_pixels": int(ok.sum()),
    }


def triplet_closure(
    unw: np.ndarray, pairs: list[tuple[str, str]], ref_rc: tuple[int, int]
) -> dict[str, Any]:
    """Phase-closure check of the unwrapped stack, a reference-consistency test.

    Per date triplet (a<b<c with all three pairs present), closure = u(a,b)+u(b,c)-u(a,c), after
    referencing every pair to ``ref_rc``. Closure should be ~0; whole-2pi multiples reveal
    unwrapping islands/offsets. Reports the fraction of pixels with |closure| > pi.
    """
    r, c = ref_rc
    u = unw - unw[:, r : r + 1, c : c + 1]
    key = {p: i for i, p in enumerate(pairs)}
    dates = sorted({d for p in pairs for d in p})
    fr, rms, n = [], [], 0
    for ia, a in enumerate(dates):
        for ib in range(ia + 1, len(dates)):
            b = dates[ib]
            if (a, b) not in key:
                continue
            for cc in dates[ib + 1 :]:
                if (b, cc) in key and (a, cc) in key:
                    cl = u[key[(a, b)]] + u[key[(b, cc)]] - u[key[(a, cc)]]
                    v = np.isfinite(cl) & np.isfinite(u[key[(a, b)]]) & (u[key[(a, cc)]] != 0)
                    if v.sum():
                        fr.append(float((np.abs(cl[v]) > np.pi).mean()))
                        rms.append(float(np.sqrt(np.mean(cl[v] ** 2))))
                        n += 1
    if not n:
        return {"n_triplets": 0}
    fr_a = np.array(fr)
    return {
        "n_triplets": n,
        "frac_px_abs_closure_gt_pi_mean": float(fr_a.mean()),
        "frac_px_abs_closure_gt_pi_p90": float(np.percentile(fr_a, 90)),
        "frac_px_abs_closure_gt_pi_max": float(fr_a.max()),
        "closure_rms_rad_median": float(np.median(rms)),
    }


MIN_CC_PX = 2000


def derived_conncomp(unw: np.ndarray, min_px: int = MIN_CC_PX) -> np.ndarray:
    """Per-pair int16 labels (1..n, 0=none) of 4-connected finite-unwrapped regions >= min_px."""
    out = np.zeros(unw.shape, np.int16)
    for i in range(unw.shape[0]):
        lab, n = ndimage.label(np.isfinite(unw[i]) & (unw[i] != 0))
        if n:
            size = np.bincount(lab.ravel())
            keep = np.flatnonzero(size >= min_px)
            keep = keep[keep != 0]
            remap = np.zeros(n + 1, np.int16)
            remap[keep] = np.arange(1, len(keep) + 1)
            out[i] = remap[lab]
    return out


def _stack_attrs(grid: Grid, stack_id: str, heading: float, ref_date: str, n: int) -> dict:
    return {
        "FILE_TYPE": "ifgramStack",
        "PROCESSOR": "openeo-snap",
        "PLATFORM": "Sen",
        "ORBIT_DIRECTION": "ASCENDING" if "-asc-" in stack_id else "DESCENDING",
        "HEADING": float(heading),
        "ANTENNA_SIDE": -1,
        "WAVELENGTH": SPEED_OF_LIGHT / S1_CARRIER_HZ,
        "UNIT": "radian",
        "LENGTH": grid.nrows,
        "WIDTH": grid.ncols,
        "X_FIRST": grid.lon0,
        "Y_FIRST": grid.lat0,
        "X_STEP": grid.px,
        "Y_STEP": -grid.py,
        "X_UNIT": "degrees",
        "Y_UNIT": "degrees",
        "RLOOKS": 4,
        "ALOOKS": 1,
        "REF_DATE": ref_date,
        "NOTE_SIGN": SIGN_NOTE,
        "NOTE_CONNCOMP": "connectComponent is DERIVED (4-connected finite-unw regions >= "
        f"{MIN_CC_PX} px, labelled 1..n), not SNAPHU's conncomp (not in product)",
        "NOTE_BPERP": "bperp unknown (not in product); stored as 0, do not use for DEM error",
        "N_IFGRAM": n,
    }


def build_stack(
    rows: pd.DataFrame,
    runs: Path,
    out_dir: Path,
    stack_id: str,
    bbox: tuple[float, float, float, float],
    provider: PerPixelProvider,
    heading: float,
) -> dict[str, Any]:
    """Write ``ifgramStack.h5`` and ``geometryGeo.h5`` for one stack; return a report dict."""
    import h5py

    rows = rows.sort_values(["date_ref", "date_sec"]).reset_index(drop=True)
    grid, offs = common_grid(rows, bbox)
    n = len(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(r.date_ref.replace("-", ""), r.date_sec.replace("-", "")) for r in rows.itertuples()]
    shape = (n, grid.nrows, grid.ncols)
    wrap = np.empty(shape, np.float32)
    unw = np.empty(shape, np.float32)
    coh = np.empty(shape, np.float32)
    for i, r in enumerate(rows.itertuples()):
        band = read_pair(runs / r.tif_path, offs[i], grid)
        wrap[i], unw[i], coh[i] = band
    nodata = ~np.isfinite(unw)
    ref = pick_reference(coh, unw)
    dates = sorted({d for p in pairs for d in p})
    net = network_components(dates, pairs)
    clos = triplet_closure(unw, pairs, (ref["row"], ref["col"]))
    ref_date = dates[0]
    attrs = _stack_attrs(grid, stack_id, heading, ref_date, n)
    with h5py.File(out_dir / "ifgramStack.h5", "w") as f:
        f.create_dataset("unwrapPhase", data=np.where(nodata, 0, unw), chunks=(1, 128, 128))
        f.create_dataset("wrapPhase", data=np.where(np.isfinite(wrap), wrap, 0))
        f.create_dataset("coherence", data=np.where(np.isfinite(coh), coh, 0))
        f.create_dataset("connectComponent", data=derived_conncomp(unw))
        f.create_dataset("date", data=np.array(pairs, dtype="S8"))
        f.create_dataset("bperp", data=np.zeros(n, np.float32))
        f.create_dataset("dropIfgram", data=np.ones(n, bool))
        for k, v in attrs.items():
            f.attrs[k] = v
    lon, lat = grid.centres()
    inc_dates = sorted({r.date_ref for r in rows.itertuples()})
    incs = [provider.incidence_grid(stack_id, d, lon, lat) for d in inc_dates]
    inc = np.nanmedian(np.stack(incs), axis=0).astype(np.float32)
    spread = float(np.nanmax(np.nanmax(np.stack(incs), 0) - np.nanmin(np.stack(incs), 0)))
    gattrs = {k: v for k, v in attrs.items() if k not in ("FILE_TYPE", "N_IFGRAM")}
    gattrs["FILE_TYPE"] = "geometry"
    with h5py.File(out_dir / "geometryGeo.h5", "w") as f:
        f.create_dataset("incidenceAngle", data=np.nan_to_num(inc))
        f.create_dataset("azimuthAngle", data=np.full(inc.shape, _azimuth(heading), np.float32))
        f.create_dataset("latitude", data=lat.astype(np.float32))
        f.create_dataset("longitude", data=lon.astype(np.float32))
        for k, v in gattrs.items():
            f.attrs[k] = v
    return {
        "stack_id": stack_id,
        "n_pairs": n,
        "grid": asdict(grid),
        "extent_wsen": [
            grid.lon0,
            grid.lat0 - grid.nrows * grid.py,
            grid.lon0 + grid.ncols * grid.px,
            grid.lat0,
        ],
        "reference_point": {
            **ref,
            "lon": float(lon[ref["row"], ref["col"]]),
            "lat": float(lat[ref["row"], ref["col"]]),
        },
        "reference_date": ref_date,
        "network": net,
        "closure": clos,
        "valid_pixel_fraction_mean": float((~nodata).mean()),
        "pixels_valid_in_all_pairs_frac": float((~nodata).all(axis=0).mean()),
        "incidence_deg_range": [float(np.nanmin(inc)), float(np.nanmax(inc))],
        "incidence_nan_frac": float(np.isnan(inc).mean()),
        "incidence_across_dates_max_spread_deg": spread,
        "heading_deg": heading,
        "attrs": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in attrs.items()},
    }


def _azimuth(heading: float) -> float:
    """MintPy/ISCE azimuth angle of the LOS vector (utils0.heading2azimuth_angle, right-looking)."""
    az = (heading - 90) * -1
    return az - round(az / 360.0) * 360.0


def dump(path: Path, doc: Any) -> None:
    """Write JSON."""
    path.write_text(json.dumps(doc, indent=1, default=str, sort_keys=True) + "\n")
