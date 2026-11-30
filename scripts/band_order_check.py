"""Test the band order of the openEO interferogram GeoTIFFs on a seeded sample of local pairs."""

import argparse
import glob
import json
import os
import random

import numpy as np
import rasterio

TWO_PI = 2 * np.pi


def wrap(x):
    """Wrap phase to [-pi, pi)."""
    return (x + np.pi) % TWO_PI - np.pi


def rough(a):
    """Median absolute neighbour difference (wrap-aware) over pixels valid in both."""
    out = []
    for d in (a[:, 1:] - a[:, :-1], a[1:, :] - a[:-1, :]):
        d = d[np.isfinite(d)]
        out.append(np.abs(wrap(d)))
    return float(np.median(np.concatenate(out)))


def check(path):
    """Return metrics for one GeoTIFF."""
    with rasterio.open(path) as r:
        b1, b2, b3 = (r.read(i).astype("float64") for i in (1, 2, 3))
        desc = list(r.descriptions)
        tags = {"dataset": r.tags(), "bands": [r.tags(i) for i in (1, 2, 3)]}
    valid = np.isfinite(b1) & np.isfinite(b2) & (b2 != 0)
    n = int(valid.sum())
    m = {
        "file": path,
        "descriptions": desc,
        "tags": tags,
        "n_valid": n,
        "b1_min": float(np.nanmin(b1)),
        "b1_max": float(np.nanmax(b1)),
        "b2_min": float(np.nanmin(b2)),
        "b2_max": float(np.nanmax(b2)),
        "b3_min": float(np.nanmin(b3)),
        "b3_max": float(np.nanmax(b3)),
    }
    if n:
        d = b2[valid] - b1[valid]
        k = d / TWO_PI
        res = np.abs(wrap(b2[valid] - b1[valid]))
        m["frac_wrap_b2_matches_b1_0p1rad"] = float(np.mean(res < 0.1))
        m["frac_wrap_b2_matches_b1_0p5rad"] = float(np.mean(res < 0.5))
        m["median_abs_wrap_residual_rad"] = float(np.median(res))
        m["frac_integer_k_0p05"] = float(np.mean(np.abs(k - np.round(k)) < 0.05))
        m["frac_b2_outside_pm_pi"] = float(np.mean(np.abs(b2[valid]) > np.pi))
        # mean-removed variant: unwrapping is defined up to a constant offset
        off = np.angle(np.mean(np.exp(1j * (b2[valid] - b1[valid]))))
        res_c = np.abs(wrap(b2[valid] - b1[valid] - off))
        m["offset_rad"] = float(off)
        m["frac_match_after_offset_0p1rad"] = float(np.mean(res_c < 0.1))
        m["rough_b1"] = rough(np.where(valid, b1, np.nan))
        m["rough_wrapped_b2"] = rough(np.where(valid, wrap(b2), np.nan))
        c = b3[valid]
        m["b3_frac_in_0_1"] = float(np.mean((c >= 0) & (c <= 1)))
    return m


def main():
    """Sample pairs per stack with a fixed seed and write the JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--per-stack", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    files = []
    for s in sorted(glob.glob(os.path.join(a.runs, "*", "*", "phase_coh_*.tif"))):
        files.append(s)
    by = {}
    for f in files:
        by.setdefault(f.split(os.sep)[-3] + "/" + f.split(os.sep)[-2].split("_")[0], []).append(f)
    res = []
    for k in sorted(by):
        for f in rng.sample(sorted(by[k]), min(a.per_stack, len(by[k]))):
            try:
                res.append(check(f))
            except Exception as e:  # partial rsync files
                res.append({"file": f, "error": repr(e)})
    ok = [r for r in res if "n_valid" in r]
    keys = [
        "frac_wrap_b2_matches_b1_0p1rad",
        "frac_integer_k_0p05",
        "frac_match_after_offset_0p1rad",
        "frac_b2_outside_pm_pi",
        "rough_b1",
        "rough_wrapped_b2",
    ]
    summ = {
        k: {
            "min": min(r[k] for r in ok if k in r),
            "median": float(np.median([r[k] for r in ok if k in r])),
            "max": max(r[k] for r in ok if k in r),
        }
        for k in keys
    }
    summ.update(
        n_files=len(ok),
        n_errors=len(res) - len(ok),
        b1_global_min=min(r["b1_min"] for r in ok),
        b1_global_max=max(r["b1_max"] for r in ok),
        b2_global_min=min(r["b2_min"] for r in ok),
        b2_global_max=max(r["b2_max"] for r in ok),
        b3_global_min=min(r["b3_min"] for r in ok),
        b3_global_max=max(r["b3_max"] for r in ok),
        descriptions=sorted({tuple(r["descriptions"]) for r in ok}),
    )
    json.dump({"seed": a.seed, "summary": summ, "files": res}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
