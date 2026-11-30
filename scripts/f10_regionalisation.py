"""F10: descriptive regionalisation of desc c0 relative-LOS motion (read-only on v2, zero PU).

Usage: f10_regionalisation.py V2_ROOT FIG_DIR WORK_DIR
Classes on the S7 desc c0 velocity grid (100 m, EPSG:7855): toward (v > +T), away (v < -T),
indeterminate (|v| <= T). T = 2.0 mm/yr is a STATED CHOICE (rounded from the desc c0 withheld-cell
median observed |error| 2.03 mm/yr in f4_ehat_calibration.json), not a calibrated threshold;
T = 1 and 4 mm/yr are sensitivities. Connected regions use 4-connectivity; regions smaller than
MIN_CELLS cells are fragments. Velocities are relative to the stack reference pixel.
Stability: single-pair-drop (worst-K, leave-one-out) and 10% thinning variants are regenerated
with the same code/seed as scripts/c1_unwrap_test.py (validated against c0_asc_unwrap_test.json),
regridded exactly as S7 (cell mean -> NN grid, 300 m gap mask).
Reference dependence: re-referencing a per-point linear velocity is exact subtraction of the new
reference pixel's velocity.
"""

import json
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from pyproj import Transformer
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from yanakie.postproc import grid as g  # noqa: E402

V, FIG, WORK = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WORK.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).parent
FIGJ = FIG / "c0_asc_unwrap_test.json"
SEED = 20261130
T_MAIN, T_SENS = 2.0, (1.0, 4.0)
MIN_CELLS = 10
CELL = 100.0
GAP_M = 300.0
S7D = V / "s7" / "desc_o45_merged__yanakie-desc-o45__comp0"
CODES = {0: "indeterminate", 1: "toward", 2: "away", 3: "fragment"}

# --- reuse the c1_unwrap_test machinery up to the per-pair residual ordering
sys.argv = [
    "c1_unwrap_test.py", str(V), str(WORK / "_c1"),
    "fullpass/desc_o45_merged/yanakie-desc-o45", "comp0",
    "desc_o45_merged__yanakie-desc-o45__comp0", "desc_c0",
]  # fmt: skip
src = (HERE / "c1_unwrap_test.py").read_text()
src = src[: src.index("# (2a) drop worst-K")]
ns: dict = {"__file__": str(HERE / "c1_unwrap_test.py")}
exec(compile(src, "c1_unwrap_test.py[:2a]", "exec"), ns)  # noqa: S102
invert, vel_from, connected = ns["invert"], ns["vel_from"], ns["connected"]
obs_u, allidx, order, rows, n_p = ns["obs_u"], ns["allidx"], ns["order"], ns["rows"], ns["n_p"]
base, pts, v_s6 = ns["base"], ns["pts"], ns["v_s6"]
ry, rx, cd, fp = ns["ry"], ns["rx"], ns["cd"], ns["fp"]

lon, lat = pts["lon"].to_numpy(), pts["lat"].to_numpy()
X, Y = g.lonlat_to_mga55(lon, lat)
DOM = g.make_domain(X, Y, CELL)
XMIN, YMIN, NR, NC, _ = DOM
COL = np.floor((X - XMIN) / CELL).astype(int)
ROW = (NR - np.floor((Y - YMIN) / CELL) - 1).astype(int)
KEY = ROW * NC + COL
with rasterio.open(S7D / "grid_epsg7855.tif") as ds:
    S7V = ds.read(1).astype("float64")
    TF = ds.transform
    assert (ds.height, ds.width) == (NR, NC) and TF.c == XMIN and TF.f == YMIN + NR * CELL


def regrid(v, pt_ok=None):
    """S7 regrid of point velocities: cell means -> NN grid -> 300 m gap mask (as S7)."""
    ok = np.isfinite(v) if pt_ok is None else pt_ok & np.isfinite(v)
    uk, inv = np.unique(KEY[ok], return_inverse=True)
    cz = np.bincount(inv, weights=v[ok]) / np.bincount(inv)
    # S7 passes every point (not cell means) to NNI; replicate that exactly
    nni, _ = g.grid_field(X[ok], Y[ok], v[ok], DOM)
    gap = g.nearest_point_distance(X[ok], Y[ok], DOM)
    return np.where(gap <= GAP_M, nni, np.nan), len(uk), cz


def classify(grid, t):
    """0 indeterminate, 1 toward, 2 away; NaN -> -1 (no data)."""
    c = np.zeros(grid.shape, int)
    c[grid > t] = 1
    c[grid < -t] = 2
    c[~np.isfinite(grid)] = -1
    return c


def regions(cls, min_cells=MIN_CELLS):
    """Label 4-connected regions per class; small ones become fragments (code 3)."""
    out = cls.copy()
    lab = np.zeros(cls.shape, int)
    nxt, info = 1, []
    for k in (0, 1, 2):
        L, n = ndimage.label(cls == k)
        for i in range(1, n + 1):
            m = L == i
            if m.sum() < min_cells:
                out[m] = 3
            else:
                lab[m] = nxt
                info.append(dict(id=nxt, cls=k, mask=m))
                nxt += 1
    return out, lab, info


# --- baseline
base_grid, n_cells_data, _ = regrid(v_s6)
chk = np.nanmax(np.abs(base_grid - S7V))
assert np.array_equal(np.isfinite(base_grid), np.isfinite(S7V)), "valid mask differs from S7"
VALID = np.isfinite(S7V)
n_valid = int(VALID.sum())


def where_txt(m):
    """Compass part of the footprint (thirds of its bounding box) and bbox in lon/lat."""
    rr, cc = np.where(m)
    vr, vc = np.where(VALID)
    fy = (rr.mean() - vr.min()) / (vr.max() - vr.min())
    fx = (cc.mean() - vc.min()) / (vc.max() - vc.min())
    ns_ = "northern" if fy < 1 / 3 else "southern" if fy > 2 / 3 else "central"
    ew = "western" if fx < 1 / 3 else "eastern" if fx > 2 / 3 else "central"
    xs, ys = XMIN + (cc + 0.5) * CELL, YMIN + (NR - rr - 0.5) * CELL
    lo, la = Transformer.from_crs(7855, 4326, always_xy=True).transform(xs, ys)
    part = "central" if ns_ == ew == "central" else f"{ns_} part, {ew} part"
    return dict(
        centroid_part=part,
        bbox_lon_lat=[float(lo.min()), float(la.min()), float(lo.max()), float(la.max())],
        centroid_lon_lat=[float(lo.mean()), float(la.mean())],
    )


def stats(vals):
    """Median, IQR and p5-p95 of grid values."""
    q = np.percentile(vals, [5, 25, 50, 75, 95])
    return dict(
        median=float(q[2]), iqr=[float(q[1]), float(q[3])], p5_p95=[float(q[0]), float(q[4])]
    )


def region_table(grid, t):
    """Per-region and per-class statistics for threshold t."""
    cls = classify(grid, t)
    out, lab, info = regions(cls)
    res = dict(threshold_mm_yr=t, regions=[], classes={})
    for k, name in CODES.items():
        m = out == k
        if m.any():
            res["classes"][name] = dict(
                n_cells=int(m.sum()),
                area_km2=float(m.sum() * CELL**2 / 1e6),
                pct_of_valid=float(100 * m.sum() / n_valid),
                **stats(grid[m]),
            )
    info.sort(key=lambda d: (d["cls"] == 0, -d["mask"].sum()))
    for i, d in enumerate(info):
        m = d["mask"]
        tag = {0: "I", 1: "T", 2: "A"}[d["cls"]]
        d["name"] = f"{tag}{sum(1 for e in info[: i + 1] if e['cls'] == d['cls'])}"
        res["regions"].append(
            dict(
                name=d["name"],
                cls=CODES[d["cls"]],
                n_cells=int(m.sum()),
                area_km2=float(m.sum() * CELL**2 / 1e6),
                pct_of_valid=float(100 * m.sum() / n_valid),
                **stats(grid[m]),
                **where_txt(m),
            )
        )
    nfrag = int((out == 3).sum())
    nfr_reg = len(set(ndimage.label(out == 3)[0].ravel()) - {0})
    res["fragments"] = dict(
        min_cells=MIN_CELLS, n_cells=nfrag, n_components=nfr_reg,
        pct_of_valid=float(100 * nfrag / n_valid),
    )  # fmt: skip
    return res, out, lab, info


tables = {}
main, OUTC, LAB, INFO = region_table(S7V, T_MAIN)
tables[f"T{T_MAIN:g}"] = main
for t in T_SENS:
    tables[f"T{t:g}"] = region_table(S7V, t)[0]

# --- stability variants
variants = {}
for k in (1, 3, 5, 10):
    idx = np.setdiff1d(allidx, order[:k])
    if connected(idx):
        variants[f"drop_worst_{k}"] = vel_from(invert(obs_u, idx))
rng = np.random.default_rng(ns["SEED"])
nd = max(1, round(0.1 * n_p))
for i in range(30):
    idx = np.setdiff1d(allidx, rng.choice(n_p, nd, replace=False))
    if connected(idx):
        variants[f"rand10_{i:02d}"] = vel_from(invert(obs_u, idx))
for k in range(n_p):
    idx = np.setdiff1d(allidx, [k])
    if connected(idx):
        variants[f"loo_{rows[k]['pair']}"] = vel_from(invert(obs_u, idx))
print("variants", len(variants), flush=True)

vgrids = {}
for name, v in variants.items():
    vv = np.where(np.isfinite(v), v, v_s6)  # same fallback as c1_unwrap_test `base`
    vgrids[name] = regrid(vv)[0]
print("regridded", flush=True)


def stability(t):
    """Class agreement of every variant with the baseline at threshold t."""
    c0 = regions(classify(S7V, t))[0]
    recs = []
    keep_frac = np.zeros(S7V.shape)
    for name, gr in vgrids.items():
        cv = regions(classify(gr, t))[0]
        cv = np.where(VALID, cv, -1)
        rec = dict(variant=name, share_cells_class_changed=float((cv[VALID] != c0[VALID]).mean()))
        for k in (0, 1, 2):
            a, b = c0 == k, cv == k
            u = (a | b).sum()
            rec[f"jaccard_{CODES[k]}"] = float((a & b).sum() / u) if u else None
        rec["region_retention"] = {
            d["name"]: float((cv[d["mask"]] == c0[d["mask"]]).mean()) for d in INFO_T[t]
        }
        recs.append(rec)
        keep_frac += (cv == c0) & VALID
    return recs, keep_frac / len(vgrids)


INFO_T = {t: region_table(S7V, t)[3] for t in (T_MAIN, *T_SENS)}
# region_table names regions in table order; attach names consistently
for t in INFO_T:
    tab = region_table(S7V, t)[0]["regions"]
    inf = sorted(INFO_T[t], key=lambda d: (d["cls"] == 0, -d["mask"].sum()))
    for d, r in zip(inf, tab, strict=True):
        d["name"] = r["name"]
stab, KEEPF = {}, {}
for t in (T_MAIN, *T_SENS):
    recs, kf = stability(t)
    KEEPF[t] = kf

    def summ(key, recs=recs):
        """Min/median/max over variants of a per-variant metric."""
        a = np.array([r[key] for r in recs if r[key] is not None])
        return dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max()))

    groups = {
        "drop_worst": [r for r in recs if r["variant"].startswith("drop_worst")],
        "random_10pct_thinning": [r for r in recs if r["variant"].startswith("rand10")],
        "leave_one_pair_out": [r for r in recs if r["variant"].startswith("loo_")],
    }
    stab[f"T{t:g}"] = dict(
        n_variants=len(recs),
        groups={
            gname: dict(
                n=len(gr_),
                share_cells_class_changed={
                    s: float(f(np.array([r["share_cells_class_changed"] for r in gr_])))
                    for s, f in (("min", np.min), ("median", np.median), ("max", np.max))
                },
                **{
                    f"jaccard_{CODES[k]}": {
                        s: float(f(np.array([r[f"jaccard_{CODES[k]}"] for r in gr_])))
                        for s, f in (("min", np.min), ("median", np.median), ("max", np.max))
                    }
                    for k in (0, 1, 2)
                },
            )
            for gname, gr_ in groups.items()
            if gr_
        },
        overall=dict(
            share_cells_class_changed=summ("share_cells_class_changed"),
            **{f"jaccard_{CODES[k]}": summ(f"jaccard_{CODES[k]}") for k in (0, 1, 2)},
        ),
        region_retention_min_over_variants={
            d["name"]: float(min(r["region_retention"][d["name"]] for r in recs)) for d in INFO_T[t]
        },
        region_retention_median_over_variants={
            d["name"]: float(np.median([r["region_retention"][d["name"]] for r in recs]))
            for d in INFO_T[t]
        },
        cells_class_unchanged_in_all_variants_pct=float(100 * (kf[VALID] == 1.0).mean()),
        worst_variant=max(recs, key=lambda r: r["share_cells_class_changed"])["variant"],
        worst_variant_share=max(r["share_cells_class_changed"] for r in recs),
    )

# --- reference pixel dependence
with h5py.File(fp / "geometryGeo.h5") as f:
    rlon, rlat = float(f["longitude"][ry, rx]), float(f["latitude"][ry, rx])
rx7, ry7 = g.lonlat_to_mga55(np.array([rlon]), np.array([rlat]))
rcol = int(np.floor((rx7[0] - XMIN) / CELL))
rrow = int(NR - np.floor((ry7[0] - YMIN) / CELL) - 1)
ref_info = dict(
    ref_y=ry, ref_x=rx, lon=rlon, lat=rlat, easting=float(rx7[0]), northing=float(ry7[0]),
    in_grid=bool(0 <= rrow < NR and 0 <= rcol < NC),
    grid_velocity_at_ref=float(S7V[rrow, rcol]) if 0 <= rrow < NR and 0 <= rcol < NC else None,
)  # fmt: skip

# candidate alternative references: stable-looking S6 points
sig = pts["velocity_sigma_mm_yr"].to_numpy()
from scipy.spatial import cKDTree  # noqa: E402

tree = cKDTree(np.column_stack([X, Y]))
nb = tree.query_ball_point(np.column_stack([X, Y]), 300.0)
loc_sd = np.array([np.std(v_s6[i]) for i in nb])
n_nb = np.array([len(i) for i in nb])
cand = (sig <= np.percentile(sig, 25)) & (loc_sd <= np.percentile(loc_sd, 25)) & (n_nb >= 20)
ci = np.where(cand)[0]
rs = np.random.default_rng(SEED)
chosen = [int(rs.choice(ci))]
for _ in range(4):  # farthest-point sampling among candidates (spread across the AOI)
    d = np.min(np.hypot(X[ci][:, None] - X[chosen][None], Y[ci][:, None] - Y[chosen][None]), axis=1)
    chosen.append(int(ci[np.argmax(d)]))
refs = []
alt_tables = {}
alts = {f"alt{i + 1}": float(v_s6[j]) for i, j in enumerate(chosen)}
alts["footprint_median"] = float(np.nanmedian(S7V))
for i, j in enumerate(chosen):
    refs.append(
        dict(
            name=f"alt{i + 1}", point_id=str(pts["point_id"].iloc[j]), lon=float(lon[j]),
            lat=float(lat[j]), velocity_wrt_current_ref_mm_yr=float(v_s6[j]),
            velocity_sigma_mm_yr=float(sig[j]), local_velocity_sd_300m=float(loc_sd[j]),
            n_points_within_300m=int(n_nb[j]),
        )
    )  # fmt: skip
refs.append(
    dict(name="footprint_median", note="reference = median of the S7 grid footprint",
         velocity_wrt_current_ref_mm_yr=alts["footprint_median"])
)  # fmt: skip
ref_dep = {}
c_main = OUTC
for name, off in alts.items():
    gsh = S7V - off
    tb, out2, _, _ = region_table(gsh, T_MAIN)
    ref_dep[name] = dict(
        offset_mm_yr=off,
        classes={k: dict(pct_of_valid=v["pct_of_valid"], area_km2=v["area_km2"])
                 for k, v in tb["classes"].items()},
        n_regions={c: sum(1 for r in tb["regions"] if r["cls"] == c) for c in CODES.values()},
        share_cells_class_changed_vs_current_ref=float((out2[VALID] != c_main[VALID]).mean()),
        jaccard={
            CODES[k]: float(
                ((out2 == k) & (c_main == k)).sum() / max(((out2 == k) | (c_main == k)).sum(), 1)
            )
            for k in (1, 2)
        },
    )  # fmt: skip

# --- validation vs saved c0 test JSON
sj = json.loads(FIGJ.read_text())["desc_c0"]
val = dict(
    regrid_baseline_vs_s7_max_abs_mm_yr=float(chk),
    valid_mask_equals_s7=True,
    n_valid_cells=n_valid,
    n_data_cells=n_cells_data,
    refit_vs_s6_max_abs_mm_yr=float(np.nanmax(np.abs(ns["v_base"] - v_s6))),
)
for k in ("1", "3", "5", "10"):
    if f"drop_worst_{k}" in variants:
        mine = float(
            np.sqrt(
                np.nanmean(
                    (variants[f"drop_worst_{k}"] - np.where(np.isfinite(base), base, 0)) ** 2
                )
            )
        )
        val[f"drop_worst_{k}_delta_rms_mine_vs_saved"] = [
            mine,
            sj["drop_worst"][k]["delta_rms_mm_yr"],
        ]
val["dropped_k1_pair_saved"] = sj["drop_worst"]["1"]["dropped"]
val["dropped_k1_pair_mine"] = rows[int(order[0])]["pair"]

res = dict(
    provenance="scripts/f10_regionalisation.py on v2 S7 desc_c0 grid_epsg7855.tif, S6 points, "
    "fullpass desc_o45_merged comp0 (c1_unwrap_test machinery); floor from "
    "figures/f4_ehat_calibration.json",
    crs="EPSG:7855 (GDA2020 / MGA zone 55), 100 m cells",
    sign="relative LOS motion toward (+) / away from (-) the satellite; relative to the reference "
    "pixel; sign verified vs LiCSAR convention for desc o45",
    threshold_choice=dict(
        main_mm_yr=T_MAIN,
        sensitivities_mm_yr=list(T_SENS),
        min_cells=MIN_CELLS,
        connectivity=4,
        floor_source=json.loads((FIG / "f4_ehat_calibration.json").read_text())["components"][
            "desc_c0"
        ]["random"]["median_obs_abs_err"],
        note="stated choice, not calibrated; floor = desc c0 withheld-cell random-fold median "
        "observed |error| (block-fold value 2.20); T=1x floor is the main value rounded",
    ),  # fmt: skip
    footprint_valid_definition="S7 grid cells with finite velocity (cell centre <= 300 m from "
    "an S6 point); same cells as F3",
    n_footprint_valid_cells=n_valid,
    reference_pixel=ref_info,
    tables=tables,
    stability=stab,
    stability_variant_definition=dict(
        drop_worst="worst-K pairs by per-pair RMS residual (K=1,3,5,10)",
        random_10pct=f"30 random draws dropping {nd} of {n_p} pairs, seed {ns['SEED']}",
        leave_one_pair_out="each pair dropped once (connected networks only)",
        n_variants=len(variants),
    ),
    alt_references=refs,
    reference_dependence_T2=ref_dep,
    validation=val,
)
(FIG / "f10_regionalisation.json").write_text(json.dumps(res, indent=1))

# --- figure
lim = float(
    np.percentile(
        np.abs(
            np.concatenate(
                [
                    S7V[VALID],
                    (lambda a: a[np.isfinite(a)])(
                        rasterio.open(
                            V / "s7/desc_o45_merged__yanakie-desc-o45__comp1/grid_epsg7855.tif"
                        )
                        .read(1)
                        .astype("float64")
                    ),
                ]
            )
        ),
        98,
    )
)
ext = (XMIN, XMIN + NC * CELL, YMIN, YMIN + NR * CELL)
fig, axs = plt.subplots(1, 3, figsize=(12, 5.4), constrained_layout=True)


def deco(ax, scale_km=1.0):
    """EPSG:7855 km axes, scale bar, north arrow."""
    ys = valid_rows = np.where(VALID.any(axis=1))[0]
    xs = np.where(VALID.any(axis=0))[0]
    x0, x1 = XMIN + xs.min() * CELL - 200, XMIN + (xs.max() + 1) * CELL + 200
    y1, y0 = YMIN + (NR - ys.min()) * CELL + 200, YMIN + (NR - valid_rows.max() - 1) * CELL - 200
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (km), EPSG:7855")
    ax.set_ylabel("Northing (km)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.tick_params(labelsize=7)
    bx, by = x0 + 0.06 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([bx, bx + scale_km * 1000], [by, by], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(bx + scale_km * 500, by + 0.012 * (y1 - y0), f"{scale_km:g} km", ha="center",
            fontsize=7)  # fmt: skip
    axx, ay = x1 - 0.07 * (x1 - x0), y1 - 0.2 * (y1 - y0)
    ax.annotate(
        "N",
        (axx, ay + 0.12 * (y1 - y0)),
        (axx, ay),
        ha="center",
        fontsize=8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2),
    )


def mark_ref(ax):
    """Reference pixel marker."""
    ax.plot(rx7[0], ry7[0], marker="*", ms=12, mfc="yellow", mec="k", mew=0.9, ls="none",
            zorder=6, label="reference pixel")  # fmt: skip


xc = XMIN + (np.arange(NC) + 0.5) * CELL
yc = YMIN + (NR - np.arange(NR) - 0.5) * CELL
ax = axs[0]
im = ax.imshow(np.ma.masked_invalid(S7V), extent=ext, cmap="RdBu_r",
               norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")  # fmt: skip
ax.contour(xc, yc, np.where(VALID, S7V, np.nan), levels=[-T_MAIN, T_MAIN], colors="k",
           linewidths=0.6)  # fmt: skip
deco(ax)
mark_ref(ax)
ax.legend(loc="lower right", fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.75, extend="both",
             label="LOS velocity (mm/yr), + toward satellite")  # fmt: skip
ax.set_title(f"(a) desc c0 velocity (as F3); contours at ±{T_MAIN:g} mm/yr", fontsize=8)

ax = axs[1]
pal = ["#d9d9d9", "#b2182b", "#2166ac", "#ffffff"]  # indeterminate, toward (+), away (-), fragment
disp = np.where(VALID, OUTC, 3)
ax.imshow(np.ma.masked_where(~VALID, disp), extent=ext, cmap=ListedColormap(pal), vmin=0,
          vmax=3, interpolation="nearest")  # fmt: skip
for k, c in ((0, "#444444"), (1, "#67001f"), (2, "#053061")):
    ax.contour(xc, yc, np.where(VALID, (OUTC == k).astype(float), np.nan), levels=[0.5],
               colors=c, linewidths=0.8)  # fmt: skip
for d in INFO:
    rr, cc = np.where(d["mask"])
    if d["mask"].sum() >= 40:
        ax.text(XMIN + (cc.mean() + 0.5) * CELL, YMIN + (NR - rr.mean() - 0.5) * CELL, d["name"],
                fontsize=7, ha="center", va="center", fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))  # fmt: skip
deco(ax)
mark_ref(ax)
cl = main["classes"]
ax.set_title(
    f"(b) classes at T = ±{T_MAIN:g} mm/yr (min {MIN_CELLS} cells)\n"
    f"toward {cl['toward']['pct_of_valid']:.1f}%, away {cl['away']['pct_of_valid']:.1f}%, "
    f"indeterminate {cl['indeterminate']['pct_of_valid']:.1f}% of {n_valid} cells",
    fontsize=8,
)
from matplotlib.patches import Patch  # noqa: E402

ax.legend(handles=[Patch(fc=pal[1], label="toward satellite (v > +T)"),
                   Patch(fc=pal[2], label="away from satellite (v < −T)"),
                   Patch(fc=pal[0], label="indeterminate (|v| ≤ T)")],
          loc="lower right", fontsize=6.5)  # fmt: skip

ax = axs[2]
im2 = ax.imshow(np.ma.masked_where(~VALID, KEEPF[T_MAIN]), extent=ext, cmap="viridis", vmin=0.5,
                vmax=1, interpolation="nearest")  # fmt: skip
deco(ax)
mark_ref(ax)
fig.colorbar(im2, ax=ax, shrink=0.75, label="share of variants keeping the class")
so = stab[f"T{T_MAIN:g}"]
ax.set_title(
    f"(c) class stability, {so['n_variants']} pair-drop/thinning variants\n"
    f"median {100 * so['overall']['share_cells_class_changed']['median']:.1f}% of cells change "
    f"class (max {100 * so['overall']['share_cells_class_changed']['max']:.1f}%)",
    fontsize=8,
)
fig.suptitle(
    "F10  Descriptive regionalisation of desc c0 (2016-01..2019-12) relative LOS motion; "
    "100 m grid, EPSG:7855; relative to the reference pixel; "
    "sign verified vs LiCSAR convention (desc o45); partial coverage; no geophysical claims",
    fontsize=8,
)
for ext_ in ("pdf", "png"):
    fig.savefig(FIG / f"F10_desc_c0_regions.{ext_}", dpi=300, bbox_inches="tight")
plt.close(fig)
print(json.dumps(dict(validation=val, main=main["classes"], stab=so["overall"]), indent=1))
