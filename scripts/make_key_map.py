"""Paper figure F1: key map (location context). Zero PU, read-only.

Usage: make_key_map.py V2_ROOT NE_LAND_GEOJSON OUT_DIR GNSS_DIR
Inputs: data/f1_context.json (burst footprints, place coordinates), GNSS .tenv3 files
(NGL; in the data package under gnss/),
S7 4326 grids (valid-cell outlines), Natural Earth 10m land (public domain).
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Polygon as MplPoly
from matplotlib.patches import Rectangle
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import polygonize, unary_union

V, LAND, OUT, GNSS = (Path(a) for a in sys.argv[1:5])
REPO = Path(__file__).resolve().parents[1]
AOI = [146.15, -38.97, 146.27, -38.79]
OI = {"blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "green": "#009E73"}
plt.rcParams.update({"font.size": 8})
ctx = json.loads((REPO / "data/f1_context.json").read_text())
places = ctx["places"]["items"]


def station(code):
    """Last-row lat/lon of an NGL .tenv3 file (longitude wrapped to -180..180)."""
    p = (GNSS / f"{code}.AU.tenv3").read_text().strip().splitlines()[-1].split()
    lat, lon = float(p[-3]), float(p[-2])
    return lon % 360 if lon % 360 <= 180 else lon % 360 - 360, lat


gnss = {c: station(c) for c in ("YNKI", "YANK")}
land = gpd.read_file(LAND)


def land_clip(w, s, e, n):
    """Land polygons clipped to a lon/lat box."""
    return land.clip(box(w, s, e, n))


def graticule(ax, step):
    """Lon/lat graticule labels (EPSG:4326)."""
    ax.set_xticks(np.arange(np.ceil(ax.get_xlim()[0] / step) * step, ax.get_xlim()[1], step))
    ax.set_yticks(np.arange(np.ceil(ax.get_ylim()[0] / step) * step, ax.get_ylim()[1], step))
    ax.grid(color="0.6", lw=0.3, ls=":")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}°E" if step < 1 else f"{v:g}°E")
    ax.yaxis.set_major_formatter(lambda v, _: f"{-v:.2f}°S" if step < 1 else f"{-v:g}°S")
    ax.tick_params(labelsize=7)


def north_scale(ax, km):
    """North arrow and a scale bar of `km` km (at the panel's mid-latitude)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = 0.5 * (y0 + y1)
    dx = km / (111.32 * np.cos(np.radians(lat)))
    bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([bx, bx + dx], [by, by], "k", lw=2.5, solid_capstyle="butt", zorder=9)
    ax.text(bx + dx / 2, by + 0.015 * (y1 - y0), f"{km:g} km", ha="center", fontsize=7, zorder=9)
    ax_ = x1 - 0.07 * (x1 - x0)
    ay = y1 - 0.2 * (y1 - y0)
    ax.annotate(
        "N",
        (ax_, ay + 0.12 * (y1 - y0)),
        (ax_, ay),
        ha="center",
        fontsize=8,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.2},
        zorder=9,
    )


def osm_land():
    """Land polygons from OSM coastline ways (land lies on the left of way direction)."""
    cl = ctx["osm_coastline"]
    s_, w_, n_, e_ = cl["bbox_swne"]
    frame = box(w_, s_, e_, n_)
    lines = [LineString(ln) for ln in cl["lines"] if len(ln) > 1]
    polys = list(polygonize(unary_union(lines + [frame.boundary])))
    votes = [0] * len(polys)
    for ln in lines:
        c = list(ln.coords)
        for i in range(0, len(c) - 1, 5):
            (x0, y0), (x1, y1) = c[i], c[i + 1]
            d = np.hypot(x1 - x0, y1 - y0)
            if d == 0:
                continue
            nx, ny = -(y1 - y0) / d, (x1 - x0) / d
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            for sgn in (1, -1):
                pt = Point(mx + sgn * 2e-5 * nx, my + sgn * 2e-5 * ny)
                for k, pg in enumerate(polys):
                    if pg.contains(pt):
                        votes[k] += sgn
                        break
    land_polys = {k for k, v in enumerate(votes) if v > 0}
    return [polys[k] for k in land_polys], lines


OSM_LAND, OSM_LINES = osm_land()


def draw_land(ax, w, s, e, n, osm=True):
    """Land fill and coastline: OSM coastline when osm, else Natural Earth."""
    ax.set_facecolor("#D6E6F2")
    if osm:
        for pg in OSM_LAND:
            ax.add_patch(MplPoly(list(pg.exterior.coords), fc="#ECE7DC", ec="none", zorder=1))
        for ln in OSM_LINES:
            ax.plot(*zip(*ln.coords, strict=True), color="0.35", lw=0.5, zorder=2)
    else:
        land_clip(w, s, e, n).plot(
            ax=ax, color="#ECE7DC", edgecolor="0.35", linewidth=0.5, zorder=1
        )


def burst_poly(bid):
    """Burst footprint polygon coordinates from data/f1_context.json."""
    return list(shape(ctx["bursts"][bid]["GeoFootprint"]).exterior.coords)


fig = plt.figure(figsize=(11, 7), constrained_layout=True)
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.5, 1.1], height_ratios=[1, 1])
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[:, 1])
axc = fig.add_subplot(gs[:, 2])

# (a) south-eastern Australia
W, S, E, N = 140.5, -44.0, 154.0, -33.5
draw_land(axa, W, S, E, N, osm=False)
axa.set_xlim(W, E)
axa.set_ylim(S, N)
axa.set_aspect(1 / np.cos(np.radians(38.5)))
bW, bS, bE, bN = 145.5, -39.3, 147.3, -38.0
axa.add_patch(
    Rectangle((bW, bS), bE - bW, bN - bS, fill=False, ec=OI["vermillion"], lw=1.5, zorder=5)
)
graticule(axa, 4)
north_scale(axa, 300)
axa.set_title("(a) South-eastern Australia", fontsize=8.5)

# (b) regional map
draw_land(axb, bW, bS, bE, bN)
axb.set_xlim(bW, bE)
axb.set_ylim(bS, bN)
axb.set_aspect(1 / np.cos(np.radians(38.6)))
for bid, col in (("95822", OI["blue"]), ("270396", OI["orange"])):
    b = ctx["bursts"][bid]
    axb.add_patch(
        MplPoly(burst_poly(bid), closed=True, fc=col, alpha=0.18, ec=col, lw=1.2, zorder=3)
    )
    lab = (
        f"{b['OrbitDirection'].lower()[:3]} o{b['RelativeOrbitNumber']} "
        f"{b['SwathIdentifier']} burst {b['BurstId']}"
    )
    axb.plot([], [], color=col, lw=1.5, label=f"S1 {lab} footprint")
axb.add_patch(
    Rectangle(
        (AOI[0], AOI[1]),
        AOI[2] - AOI[0],
        AOI[3] - AOI[1],
        fill=False,
        ec=OI["vermillion"],
        lw=1.6,
        zorder=6,
    )
)
axb.plot([], [], color=OI["vermillion"], lw=1.6, label="Study AOI (Area E)")
for name, p in places.items():
    if name == "Wilsons Promontory":
        axb.text(
            p["lon"],
            p["lat"] - 0.02,
            "Wilsons\nPromontory",
            fontsize=7,
            style="italic",
            ha="center",
            va="top",
            zorder=7,
        )
        continue
    axb.plot(p["lon"], p["lat"], "o", ms=3.5, color="k", zorder=7)
    axb.text(p["lon"] + 0.02, p["lat"] + 0.015, name, fontsize=7.5, zorder=7)
axb.plot(
    [g[0] for g in gnss.values()],
    [g[1] for g in gnss.values()],
    "^",
    ms=5,
    color=OI["green"],
    mec="k",
    mew=0.4,
    zorder=8,
    label="GNSS YNKI, YANK (NGL)",
)
axb.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.9)
graticule(axb, 0.25)
north_scale(axb, 20)
axb.set_title("(b) South Gippsland / Wilsons Promontory", fontsize=8.5)

# (c) enlarged AOI with F3 valid-cell outlines
pad = 0.01
cW, cS, cE, cN = AOI[0] - pad, AOI[1] - pad, AOI[2] + pad, AOI[3] + pad
draw_land(axc, cW, cS, cE, cN)
axc.set_xlim(cW, cE)
axc.set_ylim(cS, cN + 0.03)  # headroom so the legend sits clear of the outlines
axc.set_aspect(1 / np.cos(np.radians(38.88)))
GR = [
    ("desc o45 c0", "desc_o45_merged__yanakie-desc-o45__comp0", OI["blue"], "-"),
    ("desc o45 c1", "desc_o45_merged__yanakie-desc-o45__comp1", OI["blue"], "--"),
    ("asc o126 c0", "dual_2019_2021__yanakie-asc-o126-s1b__comp0", OI["orange"], "-"),
]
cover = {}
for nm, d, col, ls in GR:
    with rasterio.open(V / "s7" / d / "grid_epsg4326.tif") as ds:
        a = ds.read(1)
        tf = ds.transform
    m = np.isfinite(a).astype(float)
    cover[nm] = float(m.sum())
    xs = tf.c + tf.a * (np.arange(ds.width) + 0.5)
    ys = tf.f + tf.e * (np.arange(ds.height) + 0.5)
    axc.contour(xs, ys, m, levels=[0.5], colors=[col], linestyles=[ls], linewidths=1.2, zorder=4)
    axc.plot([], [], color=col, ls=ls, lw=1.2, label=f"{nm} valid-cell outline (F3)")
for code, (lo, la) in gnss.items():
    axc.plot(lo, la, "^", ms=6, color=OI["green"], mec="k", mew=0.4, zorder=8)
    axc.text(
        lo + (0.004 if code == "YNKI" else -0.004),
        la - 0.012,
        code,
        fontsize=7,
        ha="left" if code == "YNKI" else "right",
        zorder=8,
    )
axc.plot([], [], "^", color=OI["green"], mec="k", mew=0.4, label="GNSS station")
axc.legend(loc="upper left", fontsize=6, frameon=True, framealpha=0.9)
graticule(axc, 0.05)
north_scale(axc, 5)
axc.set_title("(c) Study AOI (Area E)", fontsize=8.5)
fig.suptitle(
    f"F1  Location of the study area; plate carrée, EPSG:4326. AOI [{AOI[0]}, {AOI[1]}, {AOI[2]}, "
    f"{AOI[3]}]. Basemaps: (a) Natural Earth 10m (public domain); "
    "(b,c) OpenStreetMap coastline (ODbL)",
    fontsize=8.5,
)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"F1_key_map.{ext}", dpi=300, bbox_inches="tight")
(OUT / "f1_numbers.json").write_text(
    json.dumps(
        {"gnss_lonlat": gnss, "places": places, "aoi": AOI, "valid_cells_4326": cover}, indent=1
    )
)
print(gnss, cover)
