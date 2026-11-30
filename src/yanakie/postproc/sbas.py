"""S4 rehearsal helpers: run MintPy steps with per-step wall/peak-RAM, residuals, summaries.

MintPy itself does the work (reference_point, unwrap_error_phase_closure, ifgram_inversion,
timeseries2velocity); this module drives it as subprocesses so each step's peak RSS is the
child's own ``ru_maxrss`` (no shared-process contamination), and computes the network
residual MintPy does not write.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def run_step(name: str, args: list[str], cwd: Path) -> dict[str, Any]:
    """Run a MintPy CLI in ``cwd``; return wall seconds and the child's peak RSS (MB)."""
    exe = Path(sys.executable).parent / args[0]
    log = cwd / f"{name}.log"
    t0 = time.perf_counter()
    with log.open("w") as fh:
        proc = subprocess.Popen([str(exe), *args[1:]], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)  # noqa: S603
        _, status, ru = os.wait4(proc.pid, 0)
    wall = time.perf_counter() - t0
    code = os.waitstatus_to_exitcode(status)
    if code != 0:
        raise RuntimeError(f"{name} failed (exit {code}):\n{log.read_text()[-1500:]}")
    return {"step": name, "wall_s": round(wall, 2), "peak_rss_mb": round(ru.ru_maxrss / 1024.0)}


def subset_stack(src: Path, dst: Path, idx: list[int]) -> None:
    """Copy the pairs ``idx`` of an ifgramStack into a new file (all 3-D + per-pair datasets)."""
    with h5py.File(src) as f, h5py.File(dst, "w") as g:
        for k, v in f.attrs.items():
            g.attrs[k] = v
        for name, ds in f.items():
            g.create_dataset(name, data=ds[:][idx] if ds.shape[:1] == (len(f["date"]),) else ds[:])
        g.attrs["N_IFGRAM"] = len(idx)


def _ref_from_stack(stack: Path) -> tuple[int | None, int | None]:
    with h5py.File(stack) as f:
        y, x = f.attrs.get("REF_Y"), f.attrs.get("REF_X")
    return (int(y), int(x)) if y is not None and x is not None else (None, None)


def network_residual_px(
    stack: Path,
    dset: str,
    ts_file: Path,
    mask_dset: str = "unwrapPhase",
    ref_yx: tuple[int, int] | None = None,
) -> np.ndarray:
    """Per-pixel RMS (rad) of observed - modelled phase over the pairs valid at that pixel.

    Model = design matrix (MintPy's own, from the stack's date12 list) x the inverted phase
    time series (timeseries / (-lambda/4pi), MintPy's convention in ifgram_inversion.py).
    Pairs with 0 (no data) in ``mask_dset`` are excluded per pixel; NaN where no pair is valid.
    """
    from mintpy.objects import ifgramStack

    obj = ifgramStack(str(stack))
    obj.open(print_msg=False)
    date12 = obj.get_date12_list(dropIfgram=True)
    a, _ = obj.get_design_matrix4timeseries(date12)
    with h5py.File(ts_file) as f:
        ts = f["timeseries"][:]
        wl = float(f.attrs["WAVELENGTH"])
    shape = ts.shape[1:]
    phase_ts = (ts[1:] / (-wl / (4 * np.pi))).reshape(ts.shape[0] - 1, -1)
    with h5py.File(stack) as f:
        keep = f["dropIfgram"][:]
        obs = f[dset][:][keep].reshape(int(keep.sum()), -1)
        raw = f[mask_dset][:][keep].reshape(int(keep.sum()), -1)
    ry, rx = ref_yx if ref_yx is not None else _ref_from_stack(stack)
    if ry is not None:
        # MintPy applies the reference pixel on the fly; remove each pair's reference value too
        shp = ts.shape[1:]
        obs = obs - obs.reshape(obs.shape[0], *shp)[:, ry, rx][:, None]
    res = np.where(raw != 0, obs - a @ phase_ts, np.nan)
    with np.errstate(all="ignore"):
        rms = np.sqrt(np.nanmean(res**2, axis=0))
    rms[~np.isfinite(phase_ts).all(axis=0)] = np.nan
    return rms.reshape(shape)


def network_residual(
    stack: Path, dset: str, ts_file: Path, mask_dset: str = "unwrapPhase"
) -> dict[str, Any]:
    """Summary of :func:`network_residual_px` (median/p10/p90 over pixels with a residual)."""
    rms = network_residual_px(stack, dset, ts_file, mask_dset)
    ok = np.isfinite(rms)
    with h5py.File(stack) as f:
        obs = f[dset][:][f["dropIfgram"][:]]
    return {
        "n_pixels": int(ok.sum()),
        "residual_rms_rad": {
            "median": float(np.median(rms[ok])),
            "p10": float(np.percentile(rms[ok], 10)),
            "p90": float(np.percentile(rms[ok], 90)),
        },
        "obs_rms_rad_median": float(np.median(np.sqrt(np.mean(obs[:, ok] ** 2, axis=0)))),
    }


def velocity_summary(vel_file: Path, tcoh_file: Path, min_tcoh: float = 0.7) -> dict[str, Any]:
    """Statistics of the velocity map in mm/yr (no geophysical interpretation)."""
    with h5py.File(vel_file) as f:
        v = f["velocity"][:] * 1000.0
        vstd = f["velocityStd"][:] * 1000.0 if "velocityStd" in f else None
    with h5py.File(tcoh_file) as f:
        tc = f["temporalCoherence"][:]
    ok = np.isfinite(v) & (v != 0)
    good = ok & (tc >= min_tcoh)
    out: dict[str, Any] = {
        "unit": "mm/yr",
        "n_px_nonzero": int(ok.sum()),
        "pctiles_all_1_5_50_95_99": [float(x) for x in np.percentile(v[ok], [1, 5, 50, 95, 99])],
        "temporal_coherence_pctiles_10_50_90": [
            float(x) for x in np.percentile(tc[ok], [10, 50, 90])
        ],
        f"n_px_tcoh_ge_{min_tcoh}": int(good.sum()),
    }
    if good.any():
        out["pctiles_tcoh_ok_1_5_50_95_99"] = [
            float(x) for x in np.percentile(v[good], [1, 5, 50, 95, 99])
        ]
    if vstd is not None:
        out["velocity_std_median_mm_yr"] = float(np.median(vstd[ok]))
    return out


def _bt_days(pairs: list[tuple[str, str]]) -> np.ndarray:
    from datetime import datetime

    return np.array(
        [(datetime.strptime(b, "%Y%m%d") - datetime.strptime(a, "%Y%m%d")).days for a, b in pairs]
    )


def run_component(
    src_stack: Path,
    work: Path,
    idx: list[int],
    ref_rc: tuple[int, int],
    pair_mean_coh: np.ndarray,
    weight: str = "no",
) -> dict[str, Any]:
    """One connected component: reference -> closure check/correct -> invert raw & corrected.

    Two variants are inverted so the effect of MintPy's phase-closure unwrap-error correction is
    measured against the untouched unwrapped phase: ``raw`` (unwrapPhase) and ``pc``
    (unwrapPhase_phaseClosure). Nothing is dropped: a pair keeps all pixels in both variants.
    """
    from yanakie.postproc.diagnostics import closure_diagnostics

    work.mkdir(parents=True, exist_ok=True)
    st = work / "ifgramStack.h5"
    subset_stack(src_stack, st, idx)
    steps = []
    y, x = ref_rc
    steps.append(
        run_step(
            "reference_point",
            ["reference_point.py", "ifgramStack.h5", "-y", str(y), "-x", str(x)],
            work,
        )
    )
    steps.append(
        run_step(
            "generate_mask",
            ["generate_mask.py", "ifgramStack.h5", "--nonzero", "-o", "maskConnComp.h5"],
            work,
        )
    )
    steps.append(
        run_step(
            "phase_closure_calculate",
            [
                "unwrap_error_phase_closure.py",
                "ifgramStack.h5",
                "-c",
                "maskConnComp.h5",
                "-a",
                "calculate",
            ],
            work,
        )
    )
    steps.append(
        run_step(
            "phase_closure_correct",
            [
                "unwrap_error_phase_closure.py",
                "ifgramStack.h5",
                "-c",
                "maskConnComp.h5",
                "-a",
                "correct",
            ],
            work,
        )
    )
    res: dict[str, Any] = {"n_pairs": len(idx)}
    for tag, dset in (("raw", "unwrapPhase"), ("pc", "unwrapPhase_phaseClosure")):
        steps.append(
            run_step(
                f"invert_{tag}",
                [
                    "ifgram_inversion.py",
                    "ifgramStack.h5",
                    "-i",
                    dset,
                    "-w",
                    weight,
                    "-m",
                    "4",
                    "--num-worker",
                    "4",
                    "-o",
                    f"timeseries_{tag}.h5",
                    f"temporalCoherence_{tag}.h5",
                    f"numInvIfgram_{tag}.h5",
                ],
                work,
            )
        )
        steps.append(
            run_step(
                f"velocity_{tag}",
                ["timeseries2velocity.py", f"timeseries_{tag}.h5", "-o", f"velocity_{tag}.h5"],
                work,
            )
        )
        res[tag] = {
            "residual": network_residual(st, dset, work / f"timeseries_{tag}.h5"),
            "velocity": velocity_summary(
                work / f"velocity_{tag}.h5", work / f"temporalCoherence_{tag}.h5"
            ),
        }
    with h5py.File(st) as f:
        pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
        raw, pc = f["unwrapPhase"][:], f["unwrapPhase_phaseClosure"][:]
        coh, wrap = f["coherence"][:], f["wrapPhase"][:]
    chg = (raw != 0) & (np.abs(pc - raw) > np.pi)
    res["phase_closure_correction"] = {
        "frac_of_valid_pair_px_shifted_by_ge_pi": float(chg.sum() / max((raw != 0).sum(), 1)),
        "n_pairs_with_any_shift": int(chg.reshape(len(pairs), -1).any(axis=1).sum()),
        "note": "MintPy shifts by integer 2pi multiples per common region; nothing is dropped",
    }
    bt = _bt_days(pairs)
    ref = (y, x)
    res["closure_raw"] = closure_diagnostics(raw, coh, wrap, pairs, ref, bt, pair_mean_coh)
    res["closure_after_phase_closure"] = closure_diagnostics(
        pc, coh, wrap, pairs, ref, bt, pair_mean_coh
    )
    res["steps"] = steps
    return res
