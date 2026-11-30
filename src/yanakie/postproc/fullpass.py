"""S3+S4 full pass: 5x5 pre-multilook + SNAPHU 2-D -> MintPy stack -> SBAS, per track/component.

Stage design (repeatable, incremental, idempotent; ``runs/`` is only read):

1. Per pair (cached on ``sha256(tif) + parameters``): crop the archived 20 m product to the
   track's common grid, run SNAPHU (2-D, smooth cost, MCF, coherence weights) on the band-1
   phase after a 5x5 sliding complex boxcar (validated in the re-unwrapping tests), then
   decimate to non-overlapping 5x5 blocks (valid-pixel mean). The archived bands are untouched;
   the delivered band 2 is block-averaged and kept as ``unwrapPhase_band2`` for comparison only.
2. Per track: assemble the coarse MintPy ``ifgramStack.h5`` + ``geometryGeo.h5``; incidence is
   evaluated by the S2b per-pixel provider at the coarse pixel centres (validated against the
   block mean of the fine-grid incidence).
3. Per connected network component: reference point (documented rule), SBAS inversion, velocity
   (+std), residuals, closure statistics, masks, extent. No troposphere correction.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from yanakie.postproc import stack as stk

BLOCK = 5
MIN_BLOCK_FRAC = 0.5
NLOOKS_PER_PX = 4.0  # product is 4x1 multilooked; effective looks = 4 * block^2 (assumption)
CACHE_VERSION = "fp1"
# Provisional gate, set inside the measured gap between the clean components
# (closure fail 0.004, 0.024) and the failing ones (0.122, 0.158); see BUILD-LOG.
GATE = {"max_closure_fail_median": 0.10, "min_span_days_for_rate": 365, "min_dates": 3}


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def block_reduce(
    wrap: np.ndarray, unw: np.ndarray, coh: np.ndarray, band2: np.ndarray, valid: np.ndarray, n: int
) -> dict[str, np.ndarray]:
    """Decimate to non-overlapping n x n blocks using only ``valid`` fine pixels.

    A block is valid when >= MIN_BLOCK_FRAC of its pixels are valid. wrap = angle of the mean
    unit phasor; unw/band2/coh = mean over valid pixels. 0 means no data.
    """
    h, w = (wrap.shape[0] // n) * n, (wrap.shape[1] // n) * n

    def blk(a: np.ndarray) -> np.ndarray:
        return a[:h, :w].reshape(h // n, n, w // n, n)

    v = blk(valid).astype(np.float32)
    cnt = v.sum(axis=(1, 3))
    ok = cnt >= MIN_BLOCK_FRAC * n * n
    div = np.where(ok, cnt, 1)

    def mean(a: np.ndarray) -> np.ndarray:
        return np.where(ok, (blk(a) * v).sum(axis=(1, 3)) / div, 0).astype(np.float32)

    ph = blk(np.where(valid, np.exp(1j * wrap), 0).astype(np.complex64))
    wr = np.where(ok, np.angle(ph.sum(axis=(1, 3))), 0).astype(np.float32)
    out = {"wrap": wr, "unw": mean(unw), "coh": mean(coh), "band2": mean(band2)}
    for k in ("wrap", "unw", "band2"):
        out[k] = np.where(ok & (out[k] == 0), np.float32(1e-6), out[k])
    out["valid_frac"] = ok.astype(np.float32)
    return out


def _coarse_pair(args: tuple) -> dict[str, Any]:
    from yanakie.postproc.reunwrap import _unwrap_one

    tif, off, grid, block, nlooks, cache_file = args
    t0 = time.perf_counter()
    if cache_file.exists():
        return {"cache_file": str(cache_file), "cached": True, "wall_s": 0.0, "peak_rss_mb": 0}
    wrap, unw2, coh = stk.read_pair(Path(tif), off, grid)
    valid = np.isfinite(unw2) & np.isfinite(wrap) & (wrap != 0) & (coh > 0)
    wrap = np.where(valid, wrap, 0)
    coh = np.where(valid, coh, 0)
    unw2 = np.where(valid, unw2, 0)
    _, unw, _, dt, _ = _unwrap_one((0, wrap, coh, valid, nlooks, "smooth", (1, 1), 0, block))
    red = block_reduce(wrap, unw, coh, unw2, valid, block)
    tmp = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **red)
    os.replace(tmp, cache_file)
    return {
        "cache_file": str(cache_file),
        "cached": False,
        "snaphu_s": round(dt, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
    }


def versions() -> dict[str, str]:
    """Software versions and git commit for provenance."""
    from importlib import metadata

    def ver(p: str) -> str:
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return "n/a"

    try:
        commit = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "python": sys.version.split()[0],
        **{p: ver(p) for p in ("numpy", "scipy", "h5py", "snaphu", "mintpy", "rasterio")},
        "git_commit": commit,
    }


def _checksums(rows: Any, runs: Path, store: Path) -> dict[str, str]:
    """sha256 per pair TIFF, cached by (size, mtime) so unchanged files are not re-read."""
    known = json.loads(store.read_text()) if store.exists() else {}
    out: dict[str, str] = {}
    for r in rows.itertuples():
        p = runs / r.tif_path
        st = p.stat()
        key = f"{r.pair_id}|{st.st_size}|{st.st_mtime_ns}"
        if key not in known:
            known[key] = sha256_file(p)
        out[r.pair_id] = known[key]
    store.write_text(json.dumps(known, indent=0, sort_keys=True))
    return out


def sbas_component(
    stack: Path, work: Path, idx: list[int], mean_coh: np.ndarray, grid: stk.Grid
) -> dict[str, Any]:
    """Reference, invert, velocity, residual/closure/mask statistics for one network component."""
    from yanakie.postproc.diagnostics import closure_diagnostics, modal_closure
    from yanakie.postproc.reunwrap import masked
    from yanakie.postproc.sbas import (
        _bt_days,
        network_residual_px,
        run_step,
        subset_stack,
        velocity_summary,
    )

    work.mkdir(parents=True, exist_ok=True)
    st = work / "ifgramStack.h5"
    subset_stack(stack, st, idx)
    with h5py.File(st) as f:
        pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
        unw, coh, wrap = f["unwrapPhase"][:], f["coherence"][:], f["wrapPhase"][:]
        band2 = f["unwrapPhase_band2"][:]
    dates = sorted({d for p in pairs for d in p})
    out: dict[str, Any] = {
        "n_pairs": len(pairs),
        "n_dates": len(dates),
        "dates_first_last": [dates[0], dates[-1]],
        "redundancy_pairs_minus_(dates-1)": len(pairs) - (len(dates) - 1),
    }
    if len(dates) < 3:
        out["inverted"] = False
        out["reason"] = "fewer than 3 dates: no time series/velocity possible"
        return out
    ref = None
    for frac in (0.95, 0.9, 0.8, 0.5):
        try:
            ref = stk.pick_reference(coh, unw, min_valid_frac=frac)
            ref["min_valid_frac_used"] = frac
            break
        except ValueError:
            continue
    if ref is None:
        out["inverted"] = False
        out["reason"] = "no reference pixel valid in >= 50% of pairs"
        return out
    lon, lat = grid.centres()
    ref["lon"], ref["lat"] = float(lon[ref["row"], ref["col"]]), float(lat[ref["row"], ref["col"]])
    out["reference_point"] = ref
    steps = [
        run_step(
            "reference_point",
            ["reference_point.py", "ifgramStack.h5", "-y", str(ref["row"]), "-x", str(ref["col"])],
            work,
        ),
        run_step(
            "invert",
            [
                "ifgram_inversion.py",
                "ifgramStack.h5",
                "-i",
                "unwrapPhase",
                "-w",
                "no",
                "--num-worker",
                "4",
                "-o",
                "timeseries.h5",
                "temporalCoherence.h5",
                "numInvIfgram.h5",
            ],
            work,
        ),
        run_step(
            "velocity", ["timeseries2velocity.py", "timeseries.h5", "-o", "velocity.h5"], work
        ),
    ]
    out["inverted"] = True
    out["steps"] = steps
    rr = (ref["row"], ref["col"])
    bt = _bt_days(pairs)
    common = (unw != 0) & (band2 != 0)
    out["closure_unw"] = closure_diagnostics(unw, coh, wrap, pairs, rr, bt, mean_coh)
    out["closure_unw_summary"] = {
        k: out["closure_unw"][k] for k in ("n_triplets_scored", "triplet_fail_frac")
    }
    out["closure_identical_px_vs_band2"] = {
        "unw": closure_diagnostics(masked(unw, common), coh, wrap, pairs, rr, bt, mean_coh)[
            "triplet_fail_frac"
        ],
        "band2_block_mean": closure_diagnostics(
            masked(band2, common), coh, wrap, pairs, rr, bt, mean_coh
        )["triplet_fail_frac"],
        "note": "band 2 is the delivered unwrapped band, block-averaged (comparison only)",
    }
    out["modal_closure"] = modal_closure(unw, coh, pairs)
    res = network_residual_px(st, "unwrapPhase", work / "timeseries.h5")
    fin = np.isfinite(res)
    mcoh = coh.mean(axis=0)
    out["residual_rms_rad"] = {
        "n_px": int(fin.sum()),
        "median": float(np.median(res[fin])),
        "p10": float(np.percentile(res[fin], 10)),
        "p90": float(np.percentile(res[fin], 90)),
        "median_mean_coh_ge_0.5": float(np.median(res[fin & (mcoh >= 0.5)]))
        if (fin & (mcoh >= 0.5)).any()
        else None,
    }
    wrapped_diff = np.abs(np.angle(np.exp(1j * (unw - wrap))))[(unw != 0) & (wrap != 0)]
    out["unw_vs_wrap_mod2pi_abs_rad"] = {
        "median": float(np.median(wrapped_diff)),
        "p95": float(np.percentile(wrapped_diff, 95)),
    }
    out["velocity"] = velocity_summary(work / "velocity.h5", work / "temporalCoherence.h5")
    with h5py.File(work / "velocity.h5") as f:
        vstd = f["velocityStd"][:] * 1000.0
    with h5py.File(work / "temporalCoherence.h5") as f:
        tc = f["temporalCoherence"][:]
    nz = tc > 0
    out["velocity_std_mm_yr_pctiles_10_50_90"] = [
        float(x) for x in np.percentile(vstd[nz], [10, 50, 90])
    ]
    out["coherence_masks"] = {
        "fraction_of_grid_with_temporal_coherence_ge": {
            str(t): float((tc >= t).mean()) for t in (0.5, 0.7, 0.9)
        },
        "fraction_of_grid_mean_coherence_ge": {
            str(t): float((mcoh >= t).mean()) for t in (0.3, 0.5, 0.7)
        },
    }
    cover = (unw != 0).mean(axis=0) >= 0.5
    rows, cols = np.where(cover)
    out["covered"] = {
        "fraction_of_aoi_grid_valid_in_ge_50pct_pairs": float(cover.mean()),
        "extent_wsen": [
            grid.lon0 + cols.min() * grid.px,
            grid.lat0 - (rows.max() + 1) * grid.py,
            grid.lon0 + (cols.max() + 1) * grid.px,
            grid.lat0 - rows.min() * grid.py,
        ],
    }
    _write_geotiffs(work, grid, tc, cover)
    return out


def _write_geotiffs(work: Path, grid: stk.Grid, tc: np.ndarray, cover: np.ndarray) -> None:
    import rasterio
    from rasterio.transform import from_origin

    with h5py.File(work / "velocity.h5") as f:
        vel, vstd = f["velocity"][:] * 1000.0, f["velocityStd"][:] * 1000.0
    layers = np.stack([vel, vstd, tc, cover.astype(np.float32)]).astype(np.float32)
    with rasterio.open(
        work / "velocity_mm_yr.tif",
        "w",
        driver="GTiff",
        height=grid.nrows,
        width=grid.ncols,
        count=4,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(grid.lon0, grid.lat0, grid.px, grid.py),
        compress="deflate",
    ) as ds:
        ds.write(layers)
        ds.descriptions = (
            "velocity_mm_per_yr",
            "velocity_std_mm_per_yr",
            "temporal_coherence",
            "covered",
        )


def gate_component(comp: dict[str, Any], gate: dict[str, float] = GATE) -> dict[str, Any]:
    """Classify a component; never drops it. Returns status + reasons (all failing checks)."""
    from datetime import datetime

    reasons: list[str] = []
    if not comp.get("inverted"):
        return {
            "status": "not_inverted",
            "rate_usable": False,
            "reasons": [comp.get("reason", "not inverted")],
            "gate": gate,
        }
    d0, d1 = (datetime.strptime(d, "%Y%m%d") for d in comp["dates_first_last"])
    span = (d1 - d0).days
    comp["span_days"] = span
    if span < gate["min_span_days_for_rate"]:
        reasons.append(f"span {span} d < {gate['min_span_days_for_rate']} d: not usable for rates")
    f = comp.get("closure_unw_summary", {}).get("triplet_fail_frac", {}).get("median")
    status = "pass"
    if f is None:
        status = "unscorable"
        reasons.append("closure not scorable (too few coherent common pixels)")
    elif f > gate["max_closure_fail_median"]:
        status = "fail_closure"
        reasons.append(f"closure fail median {f:.3f} > {gate['max_closure_fail_median']}")
    if status == "pass" and reasons:
        status = "short_span"
    flags: list[str] = []
    if status == "pass":
        cov = (comp.get("covered") or {}).get("fraction_of_aoi_grid_valid_in_ge_50pct_pairs")
        flags = [
            "sign_of_product_UNVERIFIED: velocity sign conditional",
            f"partial_coverage: valid in >=50% of pairs over {cov} of the AOI grid",
            "no_geophysical_claims",
        ]
    return {
        "status": status,
        "rate_usable": status == "pass",
        "reasons": reasons,
        "quality_flags": flags,
        "gate": gate,
    }


def run_track(
    rows: Any,
    runs: Path,
    out: Path,
    stack_id: str,
    bbox: tuple[float, float, float, float],
    provider: Any,
    heading: float,
    qa_params: dict[str, Any],
    workers: int = 6,
    block: int = BLOCK,
    force: bool = False,
) -> dict[str, Any]:
    """Run the full pass for one stack; skip entirely when inputs/parameters are unchanged."""
    from yanakie.postproc.sbas import subset_stack  # noqa: F401  (import check for MintPy extra)

    rows = rows.sort_values(["date_ref", "date_sec"]).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    pair_dir = out / "pairs"
    pair_dir.mkdir(exist_ok=True)
    t_all = time.perf_counter()
    grid, offs = stk.common_grid(rows, bbox)
    nlooks = NLOOKS_PER_PX * block * block
    params = {
        "block": block,
        "min_block_valid_frac": MIN_BLOCK_FRAC,
        "snaphu": {"cost": "smooth", "init": "mcf", "ntiles": [1, 1], "nlooks": nlooks},
        "grid_fine": [grid.lon0, grid.lat0, grid.px, grid.py, grid.ncols, grid.nrows],
        "cache_version": CACHE_VERSION,
    }
    sums = _checksums(rows, runs, out / "checksums.json")
    pgrid = json.dumps(params, sort_keys=True)
    keys = {
        r.pair_id: hashlib.sha256(f"{sums[r.pair_id]}|{offs[i]}|{pgrid}".encode()).hexdigest()[:16]
        for i, r in enumerate(rows.itertuples())
    }
    manifest_key = hashlib.sha256(json.dumps([keys, GATE], sort_keys=True).encode()).hexdigest()[
        :16
    ]
    rep_file = out / "report.json"
    if rep_file.exists() and not force:
        old = json.loads(rep_file.read_text())
        if old.get("manifest_key") == manifest_key:
            old["status"] = "up-to-date (no input or parameter change)"
            return old
    jobs = [
        (
            str(runs / r.tif_path),
            offs[i],
            grid,
            block,
            nlooks,
            pair_dir / f"{r.pair_id.replace('|', '_')}.{keys[r.pair_id]}.npz",
        )
        for i, r in enumerate(rows.itertuples())
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        pair_info = list(ex.map(_coarse_pair, jobs))
    unwrap_wall = time.perf_counter() - t0
    live = {Path(j["cache_file"]).name for j in pair_info}
    for stale in pair_dir.glob("*.npz"):
        if stale.name not in live:
            stale.unlink()
    arrs = [np.load(j["cache_file"]) for j in pair_info]
    cg = stk.Grid(
        grid.lon0,
        grid.lat0,
        grid.px * block,
        grid.py * block,
        grid.ncols // block,
        grid.nrows // block,
    )
    n = len(rows)
    pairs = [(r.date_ref.replace("-", ""), r.date_sec.replace("-", "")) for r in rows.itertuples()]
    stack = {k: np.stack([a[k] for a in arrs]) for k in ("wrap", "unw", "coh", "band2")}
    dates = sorted({d for p in pairs for d in p})
    attrs = stk._stack_attrs(cg, stack_id, heading, dates[0], n)
    attrs["NOTE_MULTILOOK"] = (
        f"{block}x{block} sliding complex boxcar -> SNAPHU 2-D -> {block}x{block} block decimation "
        f"of the 20 m archived product; ground pixel ~{block * 20} m N-S"
    )
    attrs["NOTE_CONNCOMP"] = (
        "connectComponent is DERIVED (4-connected valid regions), not SNAPHU's conncomp"
    )
    with h5py.File(out / "ifgramStack.h5", "w") as f:
        f.create_dataset("unwrapPhase", data=stack["unw"])
        f.create_dataset("unwrapPhase_band2", data=stack["band2"])
        f.create_dataset("wrapPhase", data=stack["wrap"])
        f.create_dataset("coherence", data=stack["coh"])
        f.create_dataset("connectComponent", data=stk.derived_conncomp(stack["unw"], min_px=4))
        f.create_dataset("date", data=np.array(pairs, dtype="S8"))
        f.create_dataset("bperp", data=np.zeros(n, np.float32))
        f.create_dataset("dropIfgram", data=np.ones(n, bool))
        for k, v in attrs.items():
            f.attrs[k] = v
    inc_info = _write_geometry(out, grid, cg, rows, stack_id, provider, heading, attrs)
    net = stk.network_components(dates, pairs)
    mcoh = stack["coh"].reshape(n, -1)
    mean_coh = np.array([c[c > 0].mean() if (c > 0).any() else 0.0 for c in mcoh])
    comps: dict[str, Any] = {}
    t1 = time.perf_counter()
    for k, comp in enumerate(net["components"]):
        cs = set(comp)
        idx = [i for i, (a, b) in enumerate(pairs) if a in cs and b in cs]
        comps[str(k)] = sbas_component(
            out / "ifgramStack.h5", out / f"comp{k}", idx, mean_coh[idx], cg
        )
        comps[str(k)]["gate"] = gate_component(comps[str(k)])
        comps[str(k)]["pair_ids"] = [rows.pair_id[i] for i in idx]
    sbas_wall = time.perf_counter() - t1
    rep = {
        "stack_id": stack_id,
        "window": str(rows.window.iloc[0]),
        "status": "computed",
        "manifest_key": manifest_key,
        "n_pairs": n,
        "grid_coarse": {
            "ncols": cg.ncols,
            "nrows": cg.nrows,
            "px_deg": cg.px,
            "py_deg": cg.py,
            "ground_px_m_approx": [
                round(cg.py * 111_195, 1),
                round(cg.px * 111_195 * np.cos(np.radians(bbox[1] / 2 + bbox[3] / 2)), 1),
            ],
        },
        "extent_wsen_coarse_grid": [
            cg.lon0,
            cg.lat0 - cg.nrows * cg.py,
            cg.lon0 + cg.ncols * cg.px,
            cg.lat0,
        ],
        "network": {
            "n_dates": net["n_dates"],
            "n_pairs": net["n_pairs"],
            "n_components": net["n_components"],
            "component_sizes_dates": [len(c) for c in net["components"]],
        },
        "components": comps,
        "incidence": inc_info,
        "unwrap_stage": {
            "workers": workers,
            "wall_s": round(unwrap_wall, 1),
            "n_computed": sum(not j["cached"] for j in pair_info),
            "n_cached": sum(j["cached"] for j in pair_info),
            "worker_peak_rss_mb_max": max((j["peak_rss_mb"] for j in pair_info), default=0),
            "snaphu_s_per_pair_mean": round(
                float(np.mean([j["snaphu_s"] for j in pair_info if "snaphu_s" in j] or [0])), 1
            ),
        },
        "gate_summary": {k: c["gate"]["status"] for k, c in comps.items()},
        "sbas_stage_wall_s": round(sbas_wall, 1),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "main_process_peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        ),
        "sign_of_product": "UNVERIFIED (see BUILD-LOG); velocity sign is conditional",
        "provenance": {
            "params": params,
            "qa_gate": qa_params,
            "versions": versions(),
            "inputs": {
                r.pair_id: {
                    "tif": r.tif_path,
                    "sha256": sums[r.pair_id],
                    "cache_key": keys[r.pair_id],
                }
                for r in rows.itertuples()
            },
        },
    }
    stk.dump(rep_file, rep)
    return rep


def _write_geometry(
    out: Path,
    grid: stk.Grid,
    cg: stk.Grid,
    rows: Any,
    stack_id: str,
    provider: Any,
    heading: float,
    attrs: dict[str, Any],
) -> dict[str, Any]:
    """geometryGeo.h5 on the coarse grid; incidence validated against the fine-grid block mean."""
    lon, lat = cg.centres()
    dates = sorted(set(rows.date_ref))
    incs = np.stack([provider.incidence_grid(stack_id, d, lon, lat) for d in dates])
    inc = np.nanmedian(incs, axis=0).astype(np.float32)
    flon, flat = grid.centres()
    fine = provider.incidence_grid(stack_id, dates[0], flon, flat)
    h, w = cg.nrows * BLOCK, cg.ncols * BLOCK
    bm = np.nanmean(fine[:h, :w].reshape(cg.nrows, BLOCK, cg.ncols, BLOCK), axis=(1, 3))
    diff = np.abs(incs[0] - bm)
    gattrs = {k: v for k, v in attrs.items() if k not in ("FILE_TYPE", "N_IFGRAM")}
    gattrs["FILE_TYPE"] = "geometry"
    with h5py.File(out / "geometryGeo.h5", "w") as f:
        f.create_dataset("incidenceAngle", data=np.nan_to_num(inc))
        f.create_dataset("azimuthAngle", data=np.full(inc.shape, stk._azimuth(heading), np.float32))
        f.create_dataset("latitude", data=lat.astype(np.float32))
        f.create_dataset("longitude", data=lon.astype(np.float32))
        for k, v in gattrs.items():
            f.attrs[k] = v
    return {
        "method": (
            "S2b PerPixelProvider evaluated at the coarse pixel centres (analytic interpolation "
            "of the annotation geolocation grid); median over the stack's reference dates"
        ),
        "range_deg": [float(np.nanmin(inc)), float(np.nanmax(inc))],
        "nan_frac": float(np.isnan(inc).mean()),
        "max_abs_diff_vs_fine_block_mean_deg": float(np.nanmax(diff)),
        "median_abs_diff_vs_fine_block_mean_deg": float(np.nanmedian(diff)),
        "across_dates_max_spread_deg": float(np.nanmax(np.nanmax(incs, 0) - np.nanmin(incs, 0))),
        "heading_deg": heading,
    }
