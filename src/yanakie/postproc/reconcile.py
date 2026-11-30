"""Network-level integer-cycle reconciliation of per-pair unwrapped phase (MintPy-independent).

Two formulations, both least-squares on the interferogram network:

* ``global_pair_offsets``: one integer per pair (constant over the image) from the modal triplet
  closure cycle ``k_t``; solves ``n_ab + n_bc - n_ac = -k_t`` (minimum-norm least squares,
  rounded). Fixes whole-image cycle offsets only, not spatially varying unwrapping errors.
* ``temporal_reconcile``: per pixel, fit the date-phase time series by least squares
  (SBAS design matrix, first date = 0), round the residual of each pair to whole cycles and add
  it back, iterating. This is the integer-ambiguity-from-temporal-consistency idea used in
  temporal unwrapping (e.g. Hooper & Zebker 2007 3-D; Lauknes et al.), implemented here
  directly; it is NOT a published tool and is only valid where the network is redundant and the
  majority of pairs at a pixel are correct.

Phase is in radians; 0 in the input means no data and is left untouched.
"""

from __future__ import annotations

import numpy as np

from yanakie.postproc.diagnostics import triplets

TWO_PI = 2 * np.pi


def design_matrix(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, list[str]]:
    """SBAS incidence matrix (pairs x dates-1); the first date is the zero reference."""
    dates = sorted({d for p in pairs for d in p})
    col = {d: i - 1 for i, d in enumerate(dates)}
    a = np.zeros((len(pairs), len(dates) - 1))
    for r, (d0, d1) in enumerate(pairs):
        if col[d1] >= 0:
            a[r, col[d1]] = 1
        if col[d0] >= 0:
            a[r, col[d0]] = -1
    return a, dates


def global_pair_offsets(
    unw: np.ndarray,
    coh: np.ndarray,
    pairs: list[tuple[str, str]],
    coh_thr: float = 0.5,
    min_px: int = 200,
) -> np.ndarray:
    """Integer cycle offset per pair that minimises the modal triplet closure (see module doc)."""
    tri = triplets(pairs)
    rows, rhs = [], []
    valid = unw != 0
    for i, j, k in tri:
        ok = (
            valid[i]
            & valid[j]
            & valid[k]
            & (np.minimum(np.minimum(coh[i], coh[j]), coh[k]) > coh_thr)
        )
        if ok.sum() < min_px:
            continue
        kk = np.rint((unw[i] + unw[j] - unw[k])[ok] / TWO_PI).astype(int)
        vals, cnt = np.unique(kk, return_counts=True)
        r = np.zeros(len(pairs))
        r[[i, j]] = 1
        r[k] = -1
        rows.append(r)
        rhs.append(-float(vals[np.argmax(cnt)]))
    if not rows:
        return np.zeros(len(pairs), dtype=int)
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return np.rint(sol).astype(int)


def temporal_reconcile(
    unw: np.ndarray,
    pairs: list[tuple[str, str]],
    max_iter: int = 20,
    thr: float = np.pi,
) -> tuple[np.ndarray, dict[str, float]]:
    """Per-pixel iterative integer correction from the temporal least-squares fit.

    Only pixels valid in every pair are processed (a single design matrix); others are returned
    unchanged and counted in ``skipped_fraction``. Each iteration shifts only the pair with the
    largest |residual| above ``thr`` at each pixel (avoids spreading one error over its
    neighbours in the network).
    """
    n, h, w = unw.shape
    a, _ = design_matrix(pairs)
    pinv = np.linalg.pinv(a)
    full = (unw != 0).all(axis=0)
    flat = unw.reshape(n, -1)[:, full.ravel()].astype(np.float64)
    changed = 0
    for _ in range(max_iter):
        res = flat - a @ (pinv @ flat)
        worst = np.abs(res).argmax(axis=0)
        cols = np.arange(flat.shape[1])
        rw = res[worst, cols]
        bad = np.abs(rw) > thr
        if not bad.any():
            break
        flat[worst[bad], cols[bad]] -= TWO_PI * np.rint(rw[bad] / TWO_PI)
        changed += int(bad.sum())
    out = unw.copy().reshape(n, -1)
    out[:, full.ravel()] = flat.astype(unw.dtype)
    return out.reshape(n, h, w), {
        "pixels_processed": int(full.sum()),
        "skipped_fraction": float(1 - full.mean()),
        "pair_shifts": changed,
    }


def _resid_rms(unw: np.ndarray, a: np.ndarray, pinv: np.ndarray) -> np.ndarray:
    n = unw.shape[0]
    flat = unw.reshape(n, -1).astype(np.float64)
    res = flat - a @ (pinv @ flat)
    return np.sqrt((res**2).mean(axis=0)).reshape(unw.shape[1:])


def evaluate(
    variants: dict[str, np.ndarray],
    coh: np.ndarray,
    wrap: np.ndarray,
    pairs: list[tuple[str, str]],
    ref_rc: tuple[int, int],
    bt_days: np.ndarray,
) -> dict:
    """Score every variant (and variant + temporal reconcile) on identical pixels.

    Pixels: valid (non-zero) in every pair for every variant. Metrics: median per-triplet share of
    coherent (>0.5) pixels with |closure|>pi (referenced at ``ref_rc``), the reference-independent
    off-modal share, and the median per-pixel SBAS residual RMS (rad, unweighted L2).
    """
    from yanakie.postproc.diagnostics import closure_diagnostics, modal_closure

    common = np.ones(coh.shape[1:], bool)
    for u in variants.values():
        common &= (u != 0).all(axis=0)
    a, _ = design_matrix(pairs)
    pinv = np.linalg.pinv(a)
    mcoh = coh.mean(axis=0)
    pmc = coh.reshape(coh.shape[0], -1).mean(axis=1)
    out: dict = {"n_common_px": int(common.sum())}
    todo = dict(variants)
    for name, u in variants.items():
        todo[f"{name}+temporal"], info = temporal_reconcile(np.where(common, u, 0), pairs)
        out.setdefault("temporal_info", {})[name] = info
    for name, u in todo.items():
        um = np.where(common, u, 0).astype(np.float32)
        cd = closure_diagnostics(um, coh, wrap, pairs, ref_rc, bt_days, pmc)
        mc = modal_closure(um, coh, pairs)
        rr = _resid_rms(um, a, pinv)
        sel = common & (mcoh >= 0.5)
        out[name] = {
            "triplet_fail_frac": cd["triplet_fail_frac"],
            "off_modal_median": mc["off_modal_frac"]["median"],
            "residual_rms_rad_median_common": float(np.median(rr[common])),
            "residual_rms_rad_median_coh_ge_0.5": float(np.median(rr[sel])) if sel.any() else None,
        }
    return out
