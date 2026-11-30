"""Re-unwrapping test: SNAPHU on the wrapped band (band 1), compared with delivered band 2.

SNAPHU (statistical-cost network-flow unwrapper, Chen & Zebker) is used through the
``snaphu`` PyPI wrapper (v0.4.1, bundled SNAPHU source, BSD-3/Apache-2.0). Each pair is
unwrapped independently (2-D, ``smooth`` cost, MCF init) with coherence as the weight and the
stack's valid footprint as the mask; SNAPHU's own connected components are kept.
"""

from __future__ import annotations

import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import ndimage

NLOOKS_DEFAULT = 4.0  # product is 4x1 multilooked; effective looks are an assumption


def footprint(coh: np.ndarray, min_frac: float = 0.5) -> np.ndarray:
    """Pixels with coherence > 0 (product valid) in >= ``min_frac`` of the pairs (QA footprint)."""
    return (coh > 0).mean(axis=0) >= min_frac


def _unwrap_one(args: tuple) -> tuple[int, np.ndarray, np.ndarray, float, float]:
    import snaphu

    i, w, c, fp, nlooks, cost, ntiles, tile_overlap, smooth = args
    v = (w != 0) & (c > 0) & fp
    ig = np.where(v, np.exp(1j * w), 0).astype(np.complex64)
    corr = np.where(v, c, 0).astype(np.float32)
    if smooth > 1:
        n = ndimage.uniform_filter(v.astype(np.float32), smooth)
        n = np.where(n > 0, n, 1)
        ig = (
            ndimage.uniform_filter(ig.real, smooth) + 1j * ndimage.uniform_filter(ig.imag, smooth)
        ) / n
        ig = np.where(v, ig / np.maximum(np.abs(ig), 1e-6), 0).astype(np.complex64)
        corr = np.where(v, ndimage.uniform_filter(corr, smooth) / n, 0).astype(np.float32)
    t0 = time.perf_counter()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = (os.dup(1), os.dup(2))
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    try:
        unw, cc = snaphu.unwrap(
            ig,
            corr,
            nlooks=nlooks,
            cost=cost,
            init="mcf",
            mask=v,
            ntiles=ntiles,
            tile_overlap=tile_overlap,
        )
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, devnull):
            os.close(fd)
    unw = np.where(v, unw, 0).astype(np.float32)
    peak_child_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return i, unw, np.where(v, cc, 0).astype(np.int16), time.perf_counter() - t0, peak_child_mb


def reunwrap_stack(
    src: Path,
    dst: Path,
    workers: int = 4,
    nlooks: float = NLOOKS_DEFAULT,
    cost: str = "smooth",
    ntiles: tuple[int, int] = (1, 1),
    tile_overlap: int = 0,
    smooth: int = 0,
) -> dict[str, Any]:
    """Copy ``src`` stack to ``dst`` with unwrapPhase/connectComponent from SNAPHU on wrapPhase.

    The delivered unwrapped phase is kept as ``unwrapPhase_band2``. Nothing is dropped: each pair
    keeps its valid pixels (footprint & product-valid). Returns timing and peak-RSS figures.
    """
    from yanakie.postproc.sbas import subset_stack

    with h5py.File(src) as f:
        n = f["wrapPhase"].shape[0]
        wrap, coh = f["wrapPhase"][:], f["coherence"][:]
        band2 = f["unwrapPhase"][:]
    subset_stack(src, dst, list(range(n)))
    fp = footprint(coh)
    jobs = [(i, wrap[i], coh[i], fp, nlooks, cost, ntiles, tile_overlap, smooth) for i in range(n)]
    unw = np.zeros_like(band2)
    cc = np.zeros(band2.shape, np.int16)
    per_pair_s: list[float] = []
    peaks: list[float] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        for i, u, c, dt, pk in ex.map(_unwrap_one, jobs):
            unw[i], cc[i] = u, c
            per_pair_s.append(dt)
            peaks.append(pk)
    wall = time.perf_counter() - t0
    with h5py.File(dst, "r+") as g:
        g["unwrapPhase"][...] = unw
        g["connectComponent"][...] = cc
        g.create_dataset("unwrapPhase_band2", data=band2)
        g.attrs["NOTE_UNW"] = (
            f"unwrapPhase re-unwrapped from band 1 with SNAPHU (snaphu-py, cost={cost}, "
            f"nlooks={nlooks}, init=mcf, ntiles={ntiles}, boxcar={smooth}); "
            "delivered band 2 kept as unwrapPhase_band2; connectComponent from SNAPHU"
        )
    return {
        "n_pairs": n,
        "workers": workers,
        "nlooks": nlooks,
        "cost": cost,
        "smooth_boxcar_px": smooth,
        "ntiles": list(ntiles),
        "wall_s": round(wall, 1),
        "per_pair_s": {
            "mean": round(float(np.mean(per_pair_s)), 1),
            "max": round(float(np.max(per_pair_s)), 1),
        },
        "snaphu_child_peak_rss_mb_max": round(float(np.max(peaks))),
        "footprint_frac": float(fp.mean()),
    }


def conncomp_stats(cc: np.ndarray, ref_rc: tuple[int, int]) -> dict[str, Any]:
    """Island behaviour of SNAPHU connected components (0 = none)."""
    r, c = ref_rc
    n_comp, big, in_ref, ref_lab = [], [], [], []
    for i in range(cc.shape[0]):
        lab = cc[i]
        valid = lab > 0
        if not valid.any():
            n_comp.append(0)
            big.append(0.0)
            in_ref.append(0.0)
            ref_lab.append(0)
            continue
        size = np.bincount(lab[valid])
        n_comp.append(int((size > 0).sum() - (size[0] > 0)))
        big.append(float(size.max() / valid.sum()))
        rl = int(lab[r, c])
        ref_lab.append(rl)
        in_ref.append(float((lab == rl).sum() / valid.sum()) if rl else 0.0)
    return {
        "n_components_per_pair": {
            "median": float(np.median(n_comp)),
            "max": int(np.max(n_comp)),
        },
        "largest_component_frac_of_valid": {
            "median": float(np.median(big)),
            "p10": float(np.percentile(big, 10)),
        },
        "ref_component_frac_of_valid": {
            "median": float(np.median(in_ref)),
            "p10": float(np.percentile(in_ref, 10)),
        },
        "n_pairs_ref_px_in_no_component": int(sum(1 for x in ref_lab if x == 0)),
    }


def ref_component_mask(cc: np.ndarray, ref_rc: tuple[int, int]) -> np.ndarray:
    """Per pair: pixels in the same SNAPHU component as the reference pixel."""
    r, c = ref_rc
    ref = cc[:, r, c][:, None, None]
    return (cc == ref) & (ref > 0)


def band_inconsistency(
    band2: np.ndarray, wrap: np.ndarray, coh: np.ndarray, looks: float = NLOOKS_DEFAULT
) -> dict[str, Any]:
    """Characterise band2 - band1 (mod 2pi) where band 2 is valid.

    d = angle(exp(i(band2-band1))): 0 if band 2 is the wrapped band + 2pi k. Reported: exact
    agreement fraction, tail fractions, by coherence bin the rms of d versus the Cramer-Rao
    phase std for ``looks`` looks, and spatial coherence of the mismatch (lag-1 autocorrelation
    of the |d|>0.5 indicator against its prevalence: ~prevalence for noise, ~1 for blobs).
    """
    m = (band2 != 0) & (wrap != 0)
    d = np.angle(np.exp(1j * (band2 - wrap)))
    ad = np.abs(d)
    out: dict[str, Any] = {
        "n_px": int(m.sum()),
        "frac_exact_lt_1e-3": float((ad[m] < 1e-3).mean()),
        "frac_gt_0.1": float((ad[m] > 0.1).mean()),
        "frac_gt_0.5": float((ad[m] > 0.5).mean()),
        "frac_gt_1.0": float((ad[m] > 1.0).mean()),
        "abs_pctiles_50_90_99": [float(x) for x in np.percentile(ad[m], [50, 90, 99])],
    }
    bins = [(0.0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.01)]
    by = {}
    for lo, hi in bins:
        s = m & (coh >= lo) & (coh < hi)
        if s.sum() < 100:
            continue
        g = float(coh[s].mean())
        crb = float(np.sqrt(1 - g * g) / (np.sqrt(2 * looks) * g))
        by[f"{lo:.1f}-{min(hi, 1.0):.1f}"] = {
            "n_px": int(s.sum()),
            "frac_gt_0.5": float((ad[s] > 0.5).mean()),
            "rms_d_rad": float(np.sqrt((d[s] ** 2).mean())),
            "cramer_rao_std_rad": crb,
        }
    out["by_coherence"] = by
    # spatial clustering: probability the right-hand neighbour is also a mismatch
    bad = (ad > 0.5) & m
    both = bad[:, :, :-1] & bad[:, :, 1:]
    nb = m[:, :, :-1] & m[:, :, 1:]
    out["mismatch_prevalence"] = float(bad.sum() / max(m.sum(), 1))
    out["p_neighbour_also_mismatch"] = float(both.sum() / max(bad[:, :, :-1][nb].sum(), 1))
    # smoothness of d itself (a filter-induced change is spatially smooth, noise is not)
    dd = np.abs(d[:, :, 1:] - d[:, :, :-1])[nb]
    out["median_abs_d_gradient_rad_per_px"] = float(np.median(dd))
    # per-pair mismatch prevalence spread
    per_pair = [float(((ad[i] > 0.5) & m[i]).sum() / max(m[i].sum(), 1)) for i in range(len(m))]
    out["per_pair_mismatch_frac"] = {
        "min": float(np.min(per_pair)),
        "median": float(np.median(per_pair)),
        "max": float(np.max(per_pair)),
    }
    return out


def masked(unw: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Set unwrapped phase to 0 (no data) outside ``keep`` so variants share one pixel set."""
    return np.where(keep, unw, 0.0).astype(np.float32)


def _closure_summary(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_triplets_scored": d["n_triplets_scored"],
        "triplet_fail_frac": d["triplet_fail_frac"],
        "pairs_mean_fail_median": d["per_pair_mean_fail_frac"]["median"],
        "n_pairs_with_fail_gt_0.1": d["per_pair_mean_fail_frac"]["n_pairs_with_fail_gt_0.1"],
        "worst5": d["per_pair_mean_fail_frac"]["worst5"],
    }


def run_component(
    root_stack: Path,
    sbas_dir: Path,
    work: Path,
    idx: list[int],
    ref_rc: tuple[int, int],
    pair_mean_coh: np.ndarray,
    workers: int = 4,
    nlooks: float = NLOOKS_DEFAULT,
    smooth: int = 0,
) -> dict[str, Any]:
    """Re-unwrap one connected component, invert it, and compare with band 2 / MintPy-corrected.

    ``sbas_dir`` is the earlier ``comp<k>`` directory holding the band-2 inversions
    (``timeseries_raw.h5``, ``timeseries_pc.h5``) for the same pairs. All variants are scored on
    the same pixels: pairs' valid pixels common to band 2 and SNAPHU.
    """
    from yanakie.postproc.diagnostics import closure_diagnostics
    from yanakie.postproc.sbas import (
        _bt_days,
        network_residual_px,
        run_step,
        subset_stack,
        velocity_summary,
    )

    work.mkdir(parents=True, exist_ok=True)
    src = work / "src_stack.h5"
    subset_stack(root_stack, src, idx)
    unwrap_info = reunwrap_stack(
        src, work / "ifgramStack.h5", workers=workers, nlooks=nlooks, smooth=smooth
    )
    src.unlink()
    st = work / "ifgramStack.h5"
    y, x = ref_rc
    steps = [
        run_step(
            "reference_point",
            ["reference_point.py", "ifgramStack.h5", "-y", str(y), "-x", str(x)],
            work,
        ),
        run_step(
            "invert_snaphu",
            [
                "ifgram_inversion.py",
                "ifgramStack.h5",
                "-i",
                "unwrapPhase",
                "-w",
                "no",
                "-m",
                "4",
                "--num-worker",
                "4",
                "-o",
                "timeseries_snaphu.h5",
                "temporalCoherence_snaphu.h5",
                "numInvIfgram_snaphu.h5",
            ],
            work,
        ),
        run_step(
            "velocity_snaphu",
            ["timeseries2velocity.py", "timeseries_snaphu.h5", "-o", "velocity_snaphu.h5"],
            work,
        ),
    ]
    with h5py.File(st) as f:
        pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
        sn, cc, b2 = f["unwrapPhase"][:], f["connectComponent"][:], f["unwrapPhase_band2"][:]
        coh, wrap = f["coherence"][:], f["wrapPhase"][:]
    with h5py.File(sbas_dir / "ifgramStack.h5") as f:
        pc = f["unwrapPhase_phaseClosure"][:]
    bt = _bt_days(pairs)
    ref = (y, x)
    k_all = (b2 != 0) & (sn != 0) & (wrap != 0)
    k_ref = k_all & ref_component_mask(cc, ref)
    out: dict[str, Any] = {"n_pairs": len(pairs), "unwrap": unwrap_info}
    out["conncomp"] = conncomp_stats(cc, ref)
    out["same_pixels"] = {
        "all_common": float(k_all.sum() / max((b2 != 0).sum(), 1)),
        "ref_component": float(k_ref.sum() / max((b2 != 0).sum(), 1)),
        "note": "fractions of band-2 valid pair-pixels",
    }
    for tag, keep in (("common_px", k_all), ("ref_component_px", k_ref)):
        out[f"closure_{tag}"] = {
            name: _closure_summary(
                closure_diagnostics(masked(u, keep), coh, wrap, pairs, ref, bt, pair_mean_coh)
            )
            for name, u in (("band2", b2), ("mintpy_pc", pc), ("snaphu", sn))
        }
    out["band2_vs_band1"] = band_inconsistency(b2, wrap, coh)
    out["snaphu_vs_band1_mod2pi_max_abs_rad"] = float(
        np.abs(np.angle(np.exp(1j * (sn - wrap))))[sn != 0].max()
    )
    # SBAS network residual on identical pixels
    r_b2 = network_residual_px(
        sbas_dir / "ifgramStack.h5", "unwrapPhase", sbas_dir / "timeseries_raw.h5"
    )
    r_pc = network_residual_px(
        sbas_dir / "ifgramStack.h5", "unwrapPhase_phaseClosure", sbas_dir / "timeseries_pc.h5"
    )
    r_sn = network_residual_px(st, "unwrapPhase", work / "timeseries_snaphu.h5")
    mcoh = coh.mean(axis=0)
    common = np.isfinite(r_b2) & np.isfinite(r_pc) & np.isfinite(r_sn)
    res: dict[str, Any] = {}
    for sel_name, sel in (
        ("common_valid_px", common),
        ("common_and_mean_coh_ge_0.5", common & (mcoh >= 0.5)),
    ):
        res[sel_name] = {
            "n_px": int(sel.sum()),
            **{
                n: {
                    "median": float(np.median(r[sel])),
                    "p10": float(np.percentile(r[sel], 10)),
                    "p90": float(np.percentile(r[sel], 90)),
                }
                for n, r in (("band2", r_b2), ("mintpy_pc", r_pc), ("snaphu", r_sn))
            },
        }
    out["residual_rms_rad"] = res
    out["velocity_snaphu"] = velocity_summary(
        work / "velocity_snaphu.h5", work / "temporalCoherence_snaphu.h5"
    )
    out["steps"] = steps
    return out
