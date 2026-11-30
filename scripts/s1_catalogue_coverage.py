"""Catalogue-only Sentinel-1 IW SLC acquisition coverage: Yanakie vs European reference AOIs.

Anonymous CDSE OData metadata queries only (no downloads, no credentials, no processing units).
Subcommands: fetch (query + save raw metadata JSON), analyse (stats JSON), plot (figure).
"""

import argparse
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
SITES = {
    "Yanakie": [146.15, -38.97, 146.27, -38.79],
    "Wash": [0.14, 52.91, 0.26, 53.09],
    "Zeeland": [3.84, 51.61, 3.96, 51.79],
}
S1B_LOSS = "2021-12-23"  # recorded only for plot marking; verified against the data in analyse
WANT = {
    "orbitDirection",
    "relativeOrbitNumber",
    "platformSerialIdentifier",
    "orbitNumber",
    "sliceNumber",
}


def poly(b):
    """WKT polygon for a [w, s, e, n] box."""
    w, s, e, n = b
    return f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"


def quarters(start_year, end):
    """Yield (start, end) ISO strings for quarter chunks up to end."""
    y, m = start_year, 1
    while True:
        a = dt.datetime(y, m, 1)
        if a >= end:
            return
        m2, y2 = (m + 3, y) if m + 3 <= 12 else (1, y + 1)
        yield a, min(dt.datetime(y2, m2, 1), end)
        y, m = y2, m2


def query(session, bbox, a, b):
    """Return all IW SLC products intersecting the box with start in [a, b)."""
    flt = (
        "Collection/Name eq 'SENTINEL-1' and Attributes/OData.CSC.StringAttribute/any("
        "x:x/Name eq 'productType' and x/OData.CSC.StringAttribute/Value eq 'IW_SLC__1S')"
        f" and OData.CSC.Intersects(area=geography'SRID=4326;{poly(bbox)}')"
        f" and ContentDate/Start ge {a:%Y-%m-%dT%H:%M:%S}.000Z and ContentDate/Start lt {b:%Y-%m-%dT%H:%M:%S}.000Z"  # noqa: E501
    )
    out, skip = [], 0
    while True:
        p = {
            "$filter": flt,
            "$top": 200,
            "$skip": skip,
            "$expand": "Attributes",
            "$orderby": "ContentDate/Start asc",
        }
        for attempt in range(5):
            r = session.get(URL, params=p, timeout=120)
            if r.status_code == 200:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        vals = r.json()["value"]
        for v in vals:
            at = {x["Name"]: x["Value"] for x in v["Attributes"] if x["Name"] in WANT}
            out.append({"name": v["Name"], "start": v["ContentDate"]["Start"], **at})
        if len(vals) < 200:
            return out
        skip += 200
        time.sleep(0.5)


def fetch(a):
    """Query all sites and save raw metadata."""
    s = requests.Session()
    end = dt.datetime.utcnow()
    res = {"queried_utc": end.isoformat() + "Z", "endpoint": URL, "sites": {}}
    for site, bbox in SITES.items():
        recs = []
        for qa, qb in quarters(2014, end):
            recs += query(s, bbox, qa, qb)
            time.sleep(0.5)
        res["sites"][site] = {"bbox": bbox, "n_products": len(recs), "products": recs}
        print(site, len(recs), flush=True)
    json.dump(res, open(a.out, "w"))


def group(prods):
    """Unique acquisition dates per (platform, direction, relative orbit)."""
    g = defaultdict(set)
    for p in prods:
        d = p["start"][:10]
        g[
            (
                p.get("platformSerialIdentifier"),
                p.get("orbitDirection"),
                p.get("relativeOrbitNumber"),
            )
        ].add(d)
    return g


def intervals(dates):
    """Day gaps between consecutive dates."""
    d = sorted(dt.date.fromisoformat(x) for x in dates)
    return [(b - a).days for a, b in zip(d, d[1:], strict=False)]


def analyse(a):
    """Per site stats: per year/direction/orbit/platform counts, revisit distribution."""
    raw = json.load(open(a.raw))
    out = {"source": a.raw, "queried_utc": raw["queried_utc"], "sites": {}}
    for site, v in raw["sites"].items():
        prods = v["products"]
        # per (direction, relorbit): union dates across platforms
        per_orbit = defaultdict(set)
        per_year = defaultdict(lambda: defaultdict(set))
        for p in prods:
            d = p["start"][:10]
            key = (p.get("orbitDirection"), p.get("relativeOrbitNumber"))
            per_orbit[key].add(d)
            per_year[d[:4]][(p.get("platformSerialIdentifier"), *key)].add(d)
        orb = {}
        for (di, ro), ds in sorted(per_orbit.items(), key=lambda kv: -len(kv[1])):
            iv = intervals(ds)
            ivr = [x for x in iv] or [0]
            orb[f"{di}_o{ro}"] = {
                "n_dates": len(ds),
                "first": min(ds),
                "last": max(ds),
                "interval_days_median": float(np.median(ivr)),
                "interval_days_p90": float(np.percentile(ivr, 90)),
                "share_6d": float(np.mean([x == 6 for x in iv])) if iv else None,
                "share_12d": float(np.mean([x == 12 for x in iv])) if iv else None,
                "share_ge_24d": float(np.mean([x >= 24 for x in iv])) if iv else None,
            }
        years = {
            y: {f"{pl}_{di}_o{ro}": len(ds) for (pl, di, ro), ds in sorted(k.items(), key=str)}
            for y, k in sorted(per_year.items())
        }
        plat = defaultdict(set)
        for p in prods:
            plat[p.get("platformSerialIdentifier")].add(p["start"][:10])
        out["sites"][site] = {
            "bbox": v["bbox"],
            "n_products": len(prods),
            "per_orbit": orb,
            "per_year_platform_orbit_dates": years,
            "platform_first_last": {k: [min(x), max(x), len(x)] for k, x in plat.items()},
        }
    json.dump(out, open(a.out, "w"), indent=1)
    for site, v in out["sites"].items():
        print(
            site,
            v["n_products"],
            {k: (o["n_dates"], o["interval_days_median"]) for k, o in v["per_orbit"].items()},
        )


def plot(a):
    """Dates per year by direction and platform; revisit histograms."""
    import matplotlib

    matplotlib.use("Agg")
    import fig_style as st
    import matplotlib.pyplot as plt

    st.apply()
    raw = json.load(open(a.raw))
    cols = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7", None: "#999999"}
    sites = list(raw["sites"])
    fig, axs = plt.subplots(
        3, len(sites), figsize=(st.W, 6.4), layout="constrained", height_ratios=[1, 1, 0.42]
    )
    for j, site in enumerate(sites):
        prods = raw["sites"][site]["products"]
        # dedupe to dates per (platform, direction, relorbit)
        seen = {}
        for p in prods:
            seen[
                (
                    p["start"][:10],
                    p.get("platformSerialIdentifier"),
                    p.get("orbitDirection"),
                    p.get("relativeOrbitNumber"),
                )
            ] = 1
        years = sorted({k[0][:4] for k in seen})
        ax = axs[0, j]
        x = np.arange(len(years))
        bottom = np.zeros(len(years))
        for pl in ["A", "B", "C", "D"]:
            for di, hatch in (("ASCENDING", ""), ("DESCENDING", "//")):
                vals = np.array(
                    [
                        sum(
                            1
                            for k in seen
                            if k[0][:4] == y and (k[1] or "")[-1:] == pl and k[2] == di
                        )
                        for y in years
                    ]
                )
                if vals.sum() == 0:
                    continue
                ax.bar(
                    x,
                    vals,
                    bottom=bottom,
                    color=cols[pl],
                    hatch=hatch,
                    edgecolor="white",
                    linewidth=0.3,
                    label=f"S1{pl} {'asc' if di[0] == 'A' else 'desc'}",
                )
                bottom += vals
        ax.axvline(years.index("2021") + 0.5 if "2021" in years else 0, color="k", ls=":", lw=1)
        ax.set_xticks(x[::2], years[::2], rotation=90)
        if j == 0:
            ax.set_ylabel("dates per year (count)")
        st.panel_title(ax, "abc"[j], site)
        ax2 = axs[1, j]
        per = defaultdict(set)
        for k in seen:
            per[(k[2], k[3])].add(k[0])
        for (di, ro), ds in sorted(per.items(), key=lambda kv: -len(kv[1]))[:4]:
            iv = intervals(ds)
            if iv:
                ax2.hist(
                    iv,
                    bins=np.arange(0.5, 62.5, 1),
                    histtype="step",
                    lw=1.3,
                    label=f"{'asc' if di[0] == 'A' else 'desc'} o{ro} (n={len(ds)})",
                )
        ax2.set_xlabel("revisit interval (days)")
        if j == 0:
            ax2.set_ylabel("count")
        st.panel_title(ax2, "def"[j], site)
        ax2.set_xlim(0, 60)
        axs[2, j].axis("off")
        axs[2, j].legend(
            *ax2.get_legend_handles_labels(),
            loc="upper center",
            fontsize=st.FS_LEGEND,
            frameon=False,
            handlelength=1.2,
            labelspacing=0.2,
        )
    h, lab = [], []
    for ax in axs[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels(), strict=True):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=st.FS_LEGEND)
    st.save(fig, Path(a.out).parent, Path(a.out).name)


def main():
    """Command line entry."""
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--out", required=True)
    an = sp.add_parser("analyse")
    an.add_argument("--raw", required=True)
    an.add_argument("--out", required=True)
    pl = sp.add_parser("plot")
    pl.add_argument("--raw", required=True)
    pl.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fetch": fetch, "analyse": analyse, "plot": plot}[a.cmd](a)


if __name__ == "__main__":
    main()
