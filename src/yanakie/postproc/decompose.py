"""S4b prototype: LOESS trend + annual harmonics on SBAS displacement time series.

Method per DESIGN-S5-S7 section 3. This is a diagnostic decomposition only: it never rescues a
failed closure gate and makes no rate claims. ``frac`` is chosen by K-fold cross-validation at a
random sample of coherent pixels and then applied uniformly to every pixel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CPY_MIN_CYCLES = 2.0
FRAC_GRID = (0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60)
MIN_FRAC_SEASONAL = 0.20


def years(dates: list[str]) -> np.ndarray:
    """Decimal years since the first date from YYYYMMDD strings."""
    d = np.array(
        [np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}") for s in dates], dtype="datetime64[D]"
    )
    return (d - d[0]).astype(float) / 365.25


def _lowess(t: np.ndarray, y: np.ndarray, frac: float, xvals: np.ndarray | None = None):
    from statsmodels.nonparametric.smoothers_lowess import lowess

    if xvals is None:
        return lowess(y, t, frac=frac, it=2, return_sorted=False)
    return lowess(y, t, frac=frac, it=2, xvals=xvals)


def cv_frac(
    t: np.ndarray, series: np.ndarray, grid=FRAC_GRID, k: int = 5, seed: int = 0
) -> dict[str, Any]:
    """K-fold CV (random time folds) of the LOESS frac over sampled pixels; mean RMSE per frac."""
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(t)) % k
    rmse = {}
    for f in grid:
        errs = []
        for y in series:
            e = 0.0
            for j in range(k):
                te = folds == j
                pred = _lowess(t[~te], y[~te], f, xvals=t[te])
                if not np.all(np.isfinite(pred)):
                    e = np.nan
                    break
                e += float(np.sum((y[te] - pred) ** 2))
            errs.append(np.sqrt(e / len(t)))
        ok = np.isfinite(errs)
        # a frac too small for the fold's neighbourhood gives NaN; require all sampled pixels valid
        rmse[f] = float(np.mean(errs)) if ok.all() else float("nan")
    valid = {f: v for f, v in rmse.items() if np.isfinite(v)}
    if not valid:
        raise ValueError("no frac in the grid is scorable for this series length")
    best = min(valid, key=valid.get)
    return {
        "frac_selected": best,
        "cv_rmse_m_by_frac": {str(k_): v for k_, v in rmse.items()},
        "note": "NaN = frac not scorable (too few points per local window)",
    }


def _design(t: np.ndarray, cpy: int) -> np.ndarray:
    cols = []
    for h in range(1, cpy + 1):
        cols += [np.sin(2 * np.pi * h * t), np.cos(2 * np.pi * h * t)]
    return np.stack(cols, axis=1)


def decompose_pixel(t: np.ndarray, y: np.ndarray, frac: float, cpy: int) -> dict[str, Any]:
    """LOESS trend, then harmonic regression (cpy cycles/yr, 0 = trend only) on the residual."""
    trend = _lowess(t, y, frac)
    res = y - trend
    out = {"trend": trend}
    if cpy == 0:
        out.update(seasonal=np.zeros_like(y), resid=res, amp=np.nan, phase=np.nan)
        return out
    a = _design(t, cpy)
    coef, *_ = np.linalg.lstsq(a, res, rcond=None)
    seasonal = a @ coef
    out.update(
        seasonal=seasonal,
        resid=res - seasonal,
        amp=float(np.hypot(coef[0], coef[1])),
        phase=float(np.arctan2(coef[1], coef[0])),
    )
    return out


def choose_cpy(t: np.ndarray, series: np.ndarray, frac: float) -> dict[str, Any]:
    """Decide on a 2 cpy term by median BIC over sampled pixels; record the decision either way."""
    n = len(t)
    bic = {1: [], 2: []}
    for y in series:
        res = y - _lowess(t, y, frac)
        for cpy in (1, 2):
            a = _design(t, cpy)
            c, *_ = np.linalg.lstsq(a, res, rcond=None)
            rss = float(np.sum((res - a @ c) ** 2))
            bic[cpy].append(n * np.log(max(rss, 1e-30) / n) + a.shape[1] * np.log(n))
    d = np.array(bic[2]) - np.array(bic[1])
    use2 = bool(np.median(d) < 0)
    return {
        "cpy_selected": 2 if use2 else 1,
        "median_bic_2cpy_minus_1cpy": float(np.median(d)),
        "frac_pixels_2cpy_preferred": float(np.mean(d < 0)),
        "criterion": "median BIC over sampled pixels; negative favours 2 cpy",
    }


def label_component(rate_usable: bool, span_days: float, frac: float | None = None) -> dict:
    """Mode and label rules (never rescues a failed gate; no rate claims)."""
    cycles = span_days / 365.25
    mode = "trend_and_annual" if cycles >= CPY_MIN_CYCLES else "trend_only"
    notes = []
    if not rate_usable:
        notes.append("component failed the closure/span gate: diagnostic only, not a rate product")
    if mode == "trend_only":
        notes.append(f"span {cycles:.2f} cycles < {CPY_MIN_CYCLES}: no annual harmonic fitted")
    if frac is not None and frac < MIN_FRAC_SEASONAL and mode == "trend_and_annual":
        notes.append(f"frac {frac} < {MIN_FRAC_SEASONAL}: trend may absorb seasonal signal")
    return {
        "mode": mode,
        "label": "diagnostic_only" if not rate_usable else "gate_passed_diagnostic",
        "notes": notes,
    }


def run_component(
    ts: np.ndarray,
    dates: list[str],
    mask: np.ndarray,
    rate_usable: bool,
    n_cv: int = 150,
    seed: int = 0,
) -> dict[str, Any]:
    """Decompose a (T, H, W) series [m] over mask; return products and provenance."""
    t = years(dates)
    idx = np.flatnonzero(mask.ravel())
    if idx.size == 0:
        return {"status": "no_valid_pixels"}
    flat = ts.reshape(len(t), -1)
    rng = np.random.default_rng(seed)
    samp = rng.choice(idx, size=min(n_cv, idx.size), replace=False)
    span_days = float((t[-1] - t[0]) * 365.25)
    lab = label_component(rate_usable, span_days)
    try:
        cv = cv_frac(t, flat[:, samp].T, seed=seed)
    except ValueError as e:
        return {"status": "cv_unscorable", "reason": str(e), "n_dates": len(t), **lab}
    frac = cv["frac_selected"]
    if lab["mode"] == "trend_and_annual" and frac < MIN_FRAC_SEASONAL:
        # owner ruling: force frac >= 0.20 with annual terms; CV optimum kept as diagnostic
        cv["cv_frac_unconstrained"] = frac
        frac = MIN_FRAC_SEASONAL
        cv["frac_selected"] = frac
        cv["note_forced"] = (
            f"frac forced to {MIN_FRAC_SEASONAL} (owner ruling); CV optimum was lower"
        )
    lab = label_component(rate_usable, span_days, frac)
    cpy_info: dict[str, Any] = {"cpy_selected": 0}
    cpy = 0
    if lab["mode"] == "trend_and_annual":
        cpy_info = choose_cpy(t, flat[:, samp].T, frac)
        cpy = cpy_info["cpy_selected"]
    shape = ts.shape[1:]
    amp = np.full(idx.size, np.nan, dtype="float32")
    phase = np.full(idx.size, np.nan, dtype="float32")
    rms = np.full(idx.size, np.nan, dtype="float32")
    net = np.full(idx.size, np.nan, dtype="float32")
    for i, p in enumerate(idx):
        r = decompose_pixel(t, flat[:, p].astype(float), frac, cpy)
        amp[i], phase[i] = r["amp"], r["phase"]
        rms[i] = np.sqrt(np.mean(r["resid"] ** 2))
        net[i] = r["trend"][-1] - r["trend"][0]

    def grid(v):
        g = np.full(flat.shape[1], np.nan, dtype="float32")
        g[idx] = v
        return g.reshape(shape)

    return {
        "status": "computed",
        "products": {
            "annual_amp_m": grid(amp),
            "annual_phase_rad": grid(phase),
            "resid_rms_m": grid(rms),
            "trend_net_change_m": grid(net),
        },
        "provenance": {
            **lab,
            "frac_cv": cv,
            "harmonics": cpy_info,
            "n_dates": len(t),
            "span_days": span_days,
            "n_pixels_decomposed": int(idx.size),
            "n_pixels_cv_sample": int(samp.size),
            "cv_seed": seed,
            "loess": "statsmodels lowess, it=2, frac applied uniformly",
            "no_rate_claims": True,
            "sign_of_product": "UNVERIFIED",
        },
    }
