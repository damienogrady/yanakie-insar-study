"""Paper figures F2-F6 from the v2 outputs (read-only, zero PU).

Usage: make_paper_figures.py V2_ROOT OUT_DIR
Every number printed on a figure is read from the output files (manifests, reports, rasters).
Positive LOS velocity = toward satellite; no geophysical interpretation is labelled.
"""

import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import h5py
import matplotlib
import matplotlib.dates
import matplotlib.ticker

matplotlib.use("Agg")
import fig_style as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import TwoSlopeNorm
from pyproj import Transformer

from yanakie.postproc.decompose import decompose_pixel, years

V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
AOI = [146.15, -38.97, 146.27, -38.79]
CRS_TXT = "EPSG:7855 (GDA2020 / MGA zone 55)"
TO7855 = Transformer.from_crs(4326, 7855, always_xy=True)
st.apply()
OI = st.OI  # Okabe-Ito colour-blind-safe cycle

COMPS = [
    dict(
        key="desc_c0", win="desc_o45_merged", stack="yanakie-desc-o45", comp="0", name="desc o45 c0"
    ),
    dict(
        key="desc_c1", win="desc_o45_merged", stack="yanakie-desc-o45", comp="1", name="desc o45 c1"
    ),
    dict(
        key="asc_c0",
        win="dual_2019_2021",
        stack="yanakie-asc-o126-s1b",
        comp="0",
        name="asc o126 c0",
    ),
]
S6M = json.loads((V / "s6/s6_manifest.json").read_text())["components"]
S7M = json.loads((V / "s7/s7_manifest.json").read_text())["grids"]
for c in COMPS:
    c["fp"] = V / "fullpass" / c["win"] / c["stack"]
    c["cd"] = c["fp"] / f"comp{c['comp']}"
    c["s6"] = V / "s6" / f"{c['win']}__{c['stack']}__comp{c['comp']}"
    c["s7"] = V / "s7" / f"{c['win']}__{c['stack']}__comp{c['comp']}" / "grid_epsg7855.tif"
    rep = json.loads((c["fp"] / "report.json").read_text())["components"][c["comp"]]
    f, last = rep["dates_first_last"]
    c["first"], c["last"] = f"{f[:4]}-{f[4:6]}", f"{last[:4]}-{last[4:6]}"
    c["period"] = f"{c['first']}..{c['last']}"
    c["n_dates"], c["span_days"] = rep["n_dates"], rep["span_days"]
    m = next(
        x
        for x in S6M
        if x["component"] == c["comp"] and x["stack_id"] == c["stack"] and x["status"] == "exported"
    )
    c["flags"] = m["quality_flags"]
    c["cov"] = m["quality_flags"]["coverage_fraction_of_aoi_grid"]
    c["sign"] = m["quality_flags"]["sign_of_product"]
    c["s5"] = json.loads((c["fp"] / "s5_report.json").read_text())[c["comp"]]
    c["s4b"] = json.loads((c["fp"] / "s4b_report.json").read_text())[c["comp"]]
    c["g7"] = next(g for g in S7M if g["component"] == f"{c['win']}/{c['stack']}/comp{c['comp']}")
    c["tag"] = "desc" if c["stack"].startswith("yanakie-desc") else "asc"


def decorate(ax, extent, scale_km=5.0, bar=False):
    """Equal-aspect km axes; scale bar and north arrow only when bar=True (first panel)."""
    x0, x1, y0, y1 = extent
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5000))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5000))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    if not bar:
        return
    bx, by = x0 + 0.06 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([bx, bx + scale_km * 1000], [by, by], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(
        bx + scale_km * 500,
        by + 0.022 * (y1 - y0),
        f"{scale_km:g} km",
        ha="center",
        fontsize=st.FS_NOTE,
    )
    ax_ = x1 - 0.10 * (x1 - x0)
    ax.annotate(
        "",
        (ax_, y1 - 0.09 * (y1 - y0)),
        (ax_, y1 - 0.17 * (y1 - y0)),
        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0),
    )
    ax.text(
        ax_,
        y1 - 0.025 * (y1 - y0),
        "N",
        ha="center",
        va="top",
        fontsize=st.FS_NOTE,
        fontweight="bold",
    )


def date_axis(ax, span_years):  # noqa: D103
    ax.xaxis.set_major_locator(
        matplotlib.dates.AutoDateLocator(minticks=2, maxticks=3 if span_years >= 3 else 2)
    )
    ax.xaxis.set_major_formatter(
        matplotlib.dates.DateFormatter("%Y" if span_years >= 3 else "%m/%y")
    )


def short(c):  # noqa: D103
    return c["name"].replace(" o45", "").replace(" o126", "")


def lonlat_grid(c):  # noqa: D103
    with h5py.File(c["fp"] / "geometryGeo.h5") as g:
        lon, lat = g["longitude"][:], g["latitude"][:]
    x, y = TO7855.transform(lon, lat)
    return x, y


def raster(path):  # noqa: D103
    with rasterio.open(path) as ds:
        arr = ds.read().astype("float64")
        tf = ds.transform
        desc = ds.descriptions
    ext = (tf.c, tf.c + tf.a * ds.width, tf.f + tf.e * ds.height, tf.f)
    return arr, desc, ext


def save(fig, name):  # noqa: D103
    st.save(fig, OUT, name)
    plt.close(fig)


def aoi_extent():  # noqa: D103
    x, y = TO7855.transform([AOI[0], AOI[2]], [AOI[1], AOI[3]])
    return (min(x), max(x), min(y), max(y))


EXT = aoi_extent()
nums = {}

# ---------------- F2: usable fraction and mean coherence ----------------
fig, axs = plt.subplots(2, 3, figsize=(st.W, 6.4), sharex=True, sharey=True, layout="constrained")
for j, c in enumerate(COMPS):
    with h5py.File(c["cd"] / "ifgramStack.h5") as f:
        keep = f["dropIfgram"][:]
        unw = f["unwrapPhase"][:][keep]
        coh = f["coherence"][:][keep]
    ok = np.isfinite(unw) & (unw != 0)
    frac = ok.mean(axis=0)
    mcoh = np.where(ok, coh, np.nan)
    with np.errstate(all="ignore"):
        mcoh = np.nanmean(mcoh, axis=0)
    x, y = lonlat_grid(c)
    for i, (a, _nm, cm, lim, lab) in enumerate(
        [
            (frac, "frac", "viridis", (0, 1), "usable fraction of pairs"),
            (mcoh, "coh", "cividis", (0, 1), "mean coherence"),
        ]
    ):
        ax = axs[i, j]
        pm = ax.pcolormesh(
            x,
            y,
            np.ma.masked_invalid(a),
            cmap=cm,
            vmin=lim[0],
            vmax=lim[1],
            shading="nearest",
            rasterized=True,
        )
        decorate(ax, EXT, bar=(i == 0 and j == 0))
        st.panel_title(
            ax, "abcdef"[i * 3 + j], f"{c['name'].replace(' o45', '').replace(' o126', '')}"
        )
        if j == 2:
            fig.colorbar(pm, ax=axs[i, :], shrink=0.8, aspect=25, label=lab)
    nums[c["key"]] = dict(
        n_pairs=int(keep.sum()),
        coverage=c["cov"],
        s7_coverage_bbox=c["g7"]["coverage_fraction_of_bbox"],
    )
fig.supxlabel("Easting (km, EPSG:7855)", fontsize=st.FS_LABEL)
fig.supylabel("Northing (km)", fontsize=st.FS_LABEL)
save(fig, "F2_coverage_coherence")

# ---------------- F3 / F4: velocity and e-hat on the Etherington grid ----------------
rast = {c["key"]: raster(c["s7"]) for c in COMPS}
desc_vals = np.concatenate(
    [rast[k][0][0][np.isfinite(rast[k][0][0])] for k in ("desc_c0", "desc_c1")]
)
lim_desc = float(np.percentile(np.abs(desc_vals), 98))
lim_by = {"desc_c0": lim_desc, "desc_c1": lim_desc}
a_asc = rast["asc_c0"][0][0]
lim_by["asc_c0"] = float(np.percentile(np.abs(a_asc[np.isfinite(a_asc)]), 98))
fig, axs = plt.subplots(1, 3, figsize=(st.W, 4.3), sharex=True, sharey=True, layout="constrained")
for k, (ax, c) in enumerate(zip(axs, COMPS, strict=True)):
    arr, desc, ext = rast[c["key"]]
    v = np.ma.masked_invalid(arr[0])
    lim = lim_by[c["key"]]
    im = ax.imshow(
        v, extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest"
    )
    decorate(ax, EXT, bar=(k == 0))
    fig.colorbar(
        im,
        ax=ax,
        location="bottom",
        shrink=0.95,
        aspect=14,
        pad=0.02,
        extend="both",
        label="LOS velocity (mm/yr)",
    )
    st.panel_title(ax, "abc"[k], f"{short(c)}\n{c['first']} to {c['last']}")
fig.supxlabel("Easting (km, EPSG:7855)", fontsize=st.FS_LABEL)
fig.supylabel("Northing (km)", fontsize=st.FS_LABEL)
save(fig, "F3_velocity_grids")
nums["F3_desc_colour_limit_mm_yr"] = lim_desc
nums["F3_asc_colour_limit_mm_yr"] = lim_by["asc_c0"]

emax = max(float(np.nanpercentile(rast[c["key"]][0][1], 98)) for c in COMPS)
fig, axs = plt.subplots(1, 3, figsize=(st.W, 4.5), sharex=True, sharey=True, layout="constrained")
fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))
for k, (ax, c) in enumerate(zip(axs, COMPS, strict=True)):
    arr, desc, ext = rast[c["key"]]
    im = ax.imshow(
        np.ma.masked_invalid(arr[1]),
        extent=ext,
        cmap="magma_r",
        vmin=0,
        vmax=emax,
        interpolation="nearest",
    )
    decorate(ax, EXT, bar=(k == 0))
    fig.colorbar(
        im,
        ax=ax,
        location="bottom",
        shrink=0.95,
        aspect=14,
        pad=0.02,
        extend="max",
        label="ê (mm/yr)",
    )
    med = float(np.nanmedian(arr[1]))
    st.panel_title(
        ax, "abc"[k], f"{short(c)}\n{c['first']} to {c['last']}\nmedian ê {med:.2f} mm/yr"
    )
    nums.setdefault("F4_median_ehat_mm_yr", {})[c["key"]] = med
fig.supxlabel("Easting (km, EPSG:7855)", fontsize=st.FS_LABEL)
fig.supylabel("Northing (km)", fontsize=st.FS_LABEL)
save(fig, "F4_ehat_fields")

# ---------------- F5: time-series exemplars ----------------
QC, QV = (0.10, 0.50, 0.90), (0.50, 0.95)
exemplars = {}
for c in COMPS:
    pts = gpd.read_parquet(c["s6"] / "points.geoparquet")
    ts = pd.read_parquet(c["s6"] / "timeseries.parquet")
    with h5py.File(c["cd"] / "temporalCoherence.h5") as f:
        tc = f["temporalCoherence"][:]
    rc = pts.point_id.str.extract(r"_r(\d+)_c(\d+)$").astype(int)
    pts["tcoh"] = tc[rc[0].to_numpy(), rc[1].to_numpy()]
    pts["absv"] = pts.velocity_mm_yr.abs()
    s4 = c["s4b"]
    cpy = s4["harmonics"]["cpy_selected"] if s4["mode"] == "trend_and_annual" else 0
    frac = s4["frac_cv"]["frac_selected"]
    chosen = []
    for qv in QV:
        for qc in QC:
            lo, hi = np.quantile(pts.tcoh, [max(qc - 0.05, 0), min(qc + 0.05, 1)])
            pool = pts[(pts.tcoh >= lo) & (pts.tcoh <= hi) & ~pts.point_id.isin(chosen)]
            target = np.quantile(pool.absv, qv)
            chosen.append(pool.iloc[(pool.absv - target).abs().argmin()].point_id)
    fig, axs = plt.subplots(
        len(QV), len(QC), figsize=(st.W, 3.6), sharex=True, layout="constrained"
    )
    info = []
    for n, (ax, pid, (qv, qc)) in enumerate(
        zip(axs.ravel(), chosen, [(a, b) for a in QV for b in QC], strict=True)
    ):
        p = pts[pts.point_id == pid].iloc[0]
        g = ts[ts.point_id == pid].sort_values("datetime_utc")
        dates = [d.strftime("%Y%m%d") for d in pd.to_datetime(g.datetime_utc)]
        t = years(dates)
        yv = g.displacement_mm.to_numpy(float)
        fit = decompose_pixel(t, yv, frac, cpy)
        model = fit["trend"] + fit["seasonal"]
        sig = float(g.displacement_sigma_mm.iloc[0])
        dt_ = pd.to_datetime(g.datetime_utc)
        ax.errorbar(dt_, yv, yerr=sig, fmt="none", ecolor="0.7", elinewidth=0.5, zorder=2)
        ax.scatter(dt_, yv, s=6, color=OI["blue"], zorder=3, lw=0)
        ax.plot(dt_, model, color=OI["vermillion"], lw=1.2, zorder=4)
        st.panel_title(ax, "abcdef"[n], f"tcoh {p.tcoh:.2f}\nv {p.velocity_mm_yr:+.1f} mm/yr")
        date_axis(ax, c["span_days"] / 365.25)
        if n % len(QC) == 0:
            ax.set_ylabel("LOS displacement (mm)")
        info.append(
            dict(
                point_id=pid,
                tcoh=float(p.tcoh),
                velocity_mm_yr=float(p.velocity_mm_yr),
                sigma_mm=sig,
                q_tcoh=qc,
                q_absv=qv,
            )
        )
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=OI["blue"], ms=4, label="epoch displacement"),
            Line2D([], [], color="0.7", lw=2, label="±σ per point"),
            Line2D(
                [],
                [],
                color=OI["vermillion"],
                lw=1.2,
                label="LOESS" + (" + annual" if cpy else ""),
            ),
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    save(fig, f"F5_timeseries_{c['key']}")
    exemplars[c["key"]] = dict(cpy=cpy, frac=frac, points=info)
nums["F5_exemplars"] = exemplars

# ---------------- F6: ERA5 diagnostic ----------------
fig, axs = plt.subplots(2, 3, figsize=(st.W, 6.0), layout="constrained")
for j, c in enumerate(COMPS):
    with h5py.File(c["cd"] / "timeseries.h5") as f:
        u = f["timeseries"][:].astype("float64") * 1000
        dts = [d.decode() for d in f["date"][:]]
    with h5py.File(c["cd"] / "timeseries_ERA5.h5") as f:
        k = f["timeseries"][:].astype("float64") * 1000
    d = k - u
    prms = np.sqrt(np.nanmean(d**2, axis=0))
    prms[~(np.abs(u).sum(axis=0) > 0)] = np.nan
    x, y = lonlat_grid(c)
    ax = axs[0, j]
    pm = ax.pcolormesh(
        x, y, np.ma.masked_invalid(prms), cmap="cividis", shading="nearest", rasterized=True
    )
    decorate(ax, EXT, bar=(j == 0))
    cb = fig.colorbar(
        pm, ax=ax, location="bottom", shrink=0.95, aspect=14, pad=0.02, label="ERA5 delta RMS (mm)"
    )
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    s5s = c["s5"]["stats"]
    st.panel_title(
        ax,
        "abc"[j],
        f"{short(c)}\n{c['first']} to {c['last']}\ndelta RMS {s5s['delta_rms_mm']:.2f} mm",
    )
    if j == 0:
        ax.set_ylabel("Northing (km)")
        ax.set_xlabel("Easting (km, EPSG:7855)")
    ax = axs[1, j]
    when = pd.to_datetime(dts)
    ax.plot(when, np.nanstd(u, axis=(1, 2)), color=OI["blue"], lw=1.0)
    ax.plot(when, np.nanstd(d, axis=(1, 2)), color=OI["vermillion"], lw=1.0)
    if j == 0:
        ax.set_ylabel("spatial std (mm)")
    date_axis(ax, c["span_days"] / 365.25)
    st.panel_title(
        ax,
        "def"[j],
        "median std (mm):\n"
        f"{s5s['uncorrected_spatial_std_median_mm']:.2f} blue, "
        f"{s5s['delta_spatial_std_median_mm']:.2f} red",
    )
    nums.setdefault("F6", {})[c["key"]] = dict(
        delta_rms_mm=s5s["delta_rms_mm"],
        hour_utc=c["s5"]["hour_utc_used"],
        pyaps3=c["s5"]["pyaps3_version"],
        mintpy=c["s5"]["mintpy_version"],
    )
from matplotlib.lines import Line2D  # noqa: E402

fig.legend(
    handles=[
        Line2D([], [], color=OI["blue"], lw=1.2, label="uncorrected series"),
        Line2D([], [], color=OI["vermillion"], lw=1.2, label="ERA5 delta"),
    ],
    loc="outside lower center",
    ncol=2,
    frameon=False,
)
save(fig, "F6_era5_diagnostic")
(OUT / "figure_numbers.json").write_text(json.dumps(nums, indent=1, default=str))
print(json.dumps({k: v for k, v in nums.items() if k != "F5_exemplars"}, indent=1, default=str))
print(re.sub(r"\s+", " ", json.dumps(exemplars))[:600])
