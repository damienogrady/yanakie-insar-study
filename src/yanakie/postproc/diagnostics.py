"""Diagnostics for unwrapped-phase consistency (S3 pre-inversion checks)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def triplets(pairs: list[tuple[str, str]]) -> list[tuple[int, int, int]]:
    """Indices (ab, bc, ac) of every closed date triplet a<b<c present in ``pairs``."""
    key = {p: i for i, p in enumerate(pairs)}
    dates = sorted({d for p in pairs for d in p})
    out = []
    for ia, a in enumerate(dates):
        for ib in range(ia + 1, len(dates)):
            b = dates[ib]
            if (a, b) not in key:
                continue
            out += [
                (key[(a, b)], key[(b, c)], key[(a, c)])
                for c in dates[ib + 1 :]
                if (b, c) in key and (a, c) in key
            ]
    return out


def _spearman(x: list[float], y: list[float]) -> dict[str, float | None]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return {"rho": None, "p": None, "n": int(ok.sum())}
    r = stats.spearmanr(np.asarray(x)[ok], np.asarray(y)[ok])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum())}


def closure_diagnostics(
    unw: np.ndarray,
    coh: np.ndarray,
    wrap: np.ndarray,
    pairs: list[tuple[str, str]],
    ref_rc: tuple[int, int],
    bt_days: np.ndarray,
    pair_mean_coh: np.ndarray,
    coh_thr: float = 0.5,
) -> dict[str, Any]:
    """Localise unwrapped-closure failures.

    Unwrapped phase (0 = no data) is referenced at ``ref_rc``; a pixel fails a triplet when
    |u_ab+u_bc-u_ac| > pi. Only pixels with coherence > ``coh_thr`` in all three pairs and valid
    data are scored. Returns per-pair, spatial and unw-vs-wrapped consistency summaries.
    """
    r, c = ref_rc
    valid = unw != 0
    u = np.where(valid, unw - unw[:, r : r + 1, c : c + 1], 0.0)
    trip = triplets(pairs)
    n = len(pairs)
    pair_fail = [[] for _ in range(n)]
    fails = np.zeros(unw.shape[1:], np.int32)
    scored = np.zeros(unw.shape[1:], np.int32)
    trip_rows = []
    for i, j, k in trip:
        ok = (
            valid[i]
            & valid[j]
            & valid[k]
            & (np.minimum(np.minimum(coh[i], coh[j]), coh[k]) > coh_thr)
        )
        if ok.sum() < 200:
            continue
        bad = ok & (np.abs(u[i] + u[j] - u[k]) > np.pi)
        f = float(bad.sum() / ok.sum())
        trip_rows.append(f)
        for p in (i, j, k):
            pair_fail[p].append(f)
        fails += bad
        scored += ok
    per_pair = np.array([np.mean(x) if x else np.nan for x in pair_fail])
    tf = np.array(trip_rows)
    pix = scored >= 5
    pix_rate = fails[pix] / scored[pix]
    pix_coh = np.mean(coh, axis=0)[pix]
    bins = [0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
    by_coh = {}
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (pix_coh >= lo) & (pix_coh < hi)
        by_coh[f"{lo:.1f}-{min(hi, 1.0):.1f}"] = (
            {"n_px": int(m.sum()), "mean_fail_rate": float(pix_rate[m].mean())} if m.any() else None
        )
    # unwrapped vs wrapped: should differ by whole 2pi where unwrapping is right
    cm = valid & (coh > coh_thr) & (wrap != 0)
    d = np.angle(np.exp(1j * (unw - wrap)))
    bad_uw = (np.abs(d) > 0.5) & cm
    worst = np.argsort(-np.nan_to_num(per_pair, nan=-1))[:5]
    return {
        "coh_threshold": coh_thr,
        "n_triplets_total": len(trip),
        "n_triplets_scored": len(tf),
        "triplet_fail_frac": {
            "median": float(np.median(tf)) if len(tf) else None,
            "p10": float(np.percentile(tf, 10)) if len(tf) else None,
            "p90": float(np.percentile(tf, 90)) if len(tf) else None,
            "frac_triplets_gt_0.1": float((tf > 0.1).mean()) if len(tf) else None,
        },
        "per_pair_mean_fail_frac": {
            "median": float(np.nanmedian(per_pair)),
            "p10": float(np.nanpercentile(per_pair, 10)),
            "p90": float(np.nanpercentile(per_pair, 90)),
            "n_pairs_with_fail_gt_0.1": int(np.nansum(per_pair > 0.1)),
            "n_pairs": n,
            "worst5": [
                {"pair": "-".join(pairs[w]), "mean_fail_frac": float(per_pair[w])} for w in worst
            ],
        },
        "spearman_pair_fail_vs_temporal_baseline": _spearman(per_pair, bt_days.astype(float)),
        "spearman_pair_fail_vs_pair_mean_coherence": _spearman(per_pair, pair_mean_coh),
        "spatial": {
            "n_px_scored": int(pix.sum()),
            "spearman_pixel_fail_rate_vs_mean_coherence": _spearman(pix_rate, pix_coh),
            "mean_fail_rate_by_mean_coherence": by_coh,
        },
        "unw_minus_wrapped_not_2pi_multiple": {
            "frac_of_coherent_px_gt_0.5rad": float(bad_uw.sum() / max(cm.sum(), 1)),
            "n_px": int(cm.sum()),
        },
    }


def modal_closure(
    unw: np.ndarray,
    coh: np.ndarray,
    pairs: list[tuple[str, str]],
    coh_thr: float = 0.5,
    min_px: int = 200,
) -> dict[str, Any]:
    """Reference-independent closure error: per triplet, share of pixels off the modal cycle.

    k = round((u_ab+u_bc-u_ac)/2pi) per coherent pixel (unwrapped phase, 0 = no data). A global
    integer offset (e.g. a wrong reference-pixel cycle) shifts all k equally, so the pixels off
    the modal k measure genuine spatial unwrapping errors; ``modal_k`` shows the global offset.
    """
    valid = unw != 0
    off, modal, ks = [], [], []
    for i, j, k in triplets(pairs):
        ok = (
            valid[i]
            & valid[j]
            & valid[k]
            & (np.minimum(np.minimum(coh[i], coh[j]), coh[k]) > coh_thr)
        )
        if ok.sum() < min_px:
            continue
        kk = np.rint((unw[i] + unw[j] - unw[k])[ok] / (2 * np.pi)).astype(int)
        vals, cnt = np.unique(kk, return_counts=True)
        m = int(vals[np.argmax(cnt)])
        modal.append(m)
        off.append(float(1 - cnt.max() / cnt.sum()))
        ks.append(int((kk != 0).sum()) / int(ok.sum()))
    if not off:
        return {"n_triplets": 0, "note": "no triplet with enough coherent common pixels"}
    off_a = np.array(off)
    return {
        "n_triplets": len(off),
        "off_modal_frac": {
            "median": float(np.median(off_a)),
            "p10": float(np.percentile(off_a, 10)),
            "p90": float(np.percentile(off_a, 90)),
        },
        "frac_triplets_nonzero_modal_k": float(np.mean([m != 0 for m in modal])),
        "nonzero_k_frac_median": float(np.median(ks)),
    }
