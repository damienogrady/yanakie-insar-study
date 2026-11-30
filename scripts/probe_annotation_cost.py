"""D3 probe: incremental cost of fetching SLC annotation geolocation grids for P1-P3.

Sibling of measure_geometry.py (whose behaviour is untouched). Annotation XML only: no openEO
jobs, no LTA orders. Availability and size come from catalogue + S3 listing/HEAD (no download);
timing comes from a small sample download. Keys from env only (CDSE_S3_ACCESS_KEY /
CDSE_S3_SECRET_KEY); nothing secret is printed or written. Writes data/d3_download_cost_probe.json.
"""

from __future__ import annotations

import glob
import hashlib
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

MAX_BYTES = 500e6  # decision rule (D3 brief step 5)
MAX_SECONDS = 3600.0


def enumerate_granules(inv, windows) -> dict[str, dict]:  # noqa: ANN001
    """Distinct granules used by the proposed pair networks, with roles, windows, orbit."""
    from yanakie.catalogue.pairs import select_stack, window_pairs

    out: dict[str, dict] = {}
    for w in windows:
        if w.window_id.startswith("stradbroke"):
            continue
        plan = window_pairs(inv, w)
        for s in w.stacks:
            sel = select_stack(inv, s, w.aoi.name)
            by_date = defaultdict(list)
            for g, d in zip(sel["granule"], sel["date"], strict=True):
                by_date[str(d)[:10]].append(g)
            roles: dict[str, set[str]] = defaultdict(set)
            for ref, sec in plan[s.stack_id]:
                roles[ref].add("reference")
                roles[sec].add("secondary")
            for date, r in roles.items():
                for g in by_date.get(date, []):
                    e = out.setdefault(
                        g,
                        {
                            "granule_id": g,
                            "date": date,
                            "orbit": f"{s.direction[:4]}-o{s.relative_orbit}",
                            "swath": "iw3" if s.direction == "ASCENDING" else "iw2",
                            "windows": [],
                            "roles": [],
                        },
                    )
                    if w.window_id not in e["windows"]:
                        e["windows"].append(w.window_id)
                    e["roles"] = sorted(set(e["roles"]) | r)
    return out


def grid_spacing(xml_bytes: bytes) -> dict:
    """GeolocationGrid node spacing: degrees (lon/lat) plus approximate metres at the node."""
    import math

    root = ET.fromstring(xml_bytes)
    pts = [
        (
            int(p.findtext("line")),
            int(p.findtext("pixel")),
            float(p.findtext("longitude")),
            float(p.findtext("latitude")),
        )
        for p in root.iter("geolocationGridPoint")
    ]
    lines = sorted({p[0] for p in pts})
    pixels = sorted({p[1] for p in pts})
    row0 = sorted((p for p in pts if p[0] == lines[0]), key=lambda p: p[1])
    col0 = sorted((p for p in pts if p[1] == pixels[0]), key=lambda p: p[0])

    def metres(a, b):  # noqa: ANN001, ANN202
        k = 111_320.0
        return math.hypot((b[2] - a[2]) * k * math.cos(math.radians(a[3])), (b[3] - a[3]) * k)

    return {
        "n_points": len(pts),
        "n_unique_lines": len(lines),
        "n_unique_pixels": len(pixels),
        "line_step_samples": statistics.median(
            b - a for a, b in zip(lines, lines[1:], strict=False)
        ),
        "pixel_step_samples": statistics.median(
            b - a for a, b in zip(pixels, pixels[1:], strict=False)
        ),
        "range_node_spacing_m_approx": round(
            statistics.median(metres(a, b) for a, b in zip(row0, row0[1:], strict=False)), 1
        ),
        "azimuth_node_spacing_m_approx": round(
            statistics.median(metres(a, b) for a, b in zip(col0, col0[1:], strict=False)), 1
        ),
    }


def extrapolate(sizes: list[int], per_file_s: list[float], n_total: int, total_bytes: int) -> dict:
    """Time extrapolation from a small sample; band = min..max per-file time (n is small)."""
    mean = statistics.mean(per_file_s)
    sd = statistics.stdev(per_file_s) if len(per_file_s) > 1 else 0.0
    return {
        "n_sample": len(per_file_s),
        "mean_s_per_file": round(mean, 3),
        "sd_s_per_file": round(sd, 3),
        "mean_bytes_per_file": round(statistics.mean(sizes)),
        "est_total_s_mean": round(mean * n_total, 1),
        "est_total_s_low": round(min(per_file_s) * n_total, 1),
        "est_total_s_high": round(max(per_file_s) * n_total, 1),
        "mean_throughput_MBps": round(sum(sizes) / sum(per_file_s) / 1e6, 3),
        "est_total_bytes_from_sample_mean": round(statistics.mean(sizes) * n_total),
        "n_total": n_total,
        "total_bytes_measured_by_HEAD": total_bytes,
    }


def decide(total_bytes: int, wall_s_high: float, missing: int) -> dict:
    """Apply the D3 rule: per-pixel only if (nearly) all on S3, <=500 MB, <=1 h (high band).

    Totals are over DISTINCT granules (windows share desc o45 epochs).
    """
    tot_b, tot_s = total_bytes, wall_s_high
    ok = missing == 0 and tot_b <= MAX_BYTES and tot_s <= MAX_SECONDS
    return {
        "rule": "s2b if all-or-nearly-all granules on S3 AND total <= 500 MB AND wall <= 1 h",
        "all_on_s3": missing == 0,
        "total_bytes": tot_b,
        "total_bytes_ok": tot_b <= MAX_BYTES,
        "wall_s_high_band_sequential": tot_s,
        "wall_ok": tot_s <= MAX_SECONDS,
        "recommendation": "s2b" if ok else "s2a",
    }


def locate(granule: str, swath: str, s3, requests) -> dict:  # noqa: ANN001
    """Catalogue S3Path -> annotation key and size via HEAD (no body download)."""
    cat = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    name = granule if granule.endswith(".SAFE") else granule + ".SAFE"
    for attempt in range(4):
        try:
            r = requests.get(cat, params={"$filter": f"Name eq '{name}'"}, timeout=60)
            r.raise_for_status()
            hit = r.json()["value"]
            break
        except Exception:  # noqa: BLE001
            time.sleep(2**attempt)
    else:
        return {"on_s3": False, "reason": "catalogue lookup failed"}
    if not hit:
        return {"on_s3": False, "reason": "not in catalogue"}
    s3path = hit[0]["S3Path"]
    prefix = s3path.removeprefix("/eodata/") + "/annotation/"
    keys = [
        o["Key"] for o in s3.list_objects_v2(Bucket="eodata", Prefix=prefix).get("Contents", [])
    ]
    key = next(
        (k for k in keys if f"-{swath}-slc-vv-" in k and k.count("/") == prefix.count("/")), None
    )
    if key is None:
        return {"on_s3": False, "s3path": s3path, "reason": "annotation key not found"}
    size = s3.head_object(Bucket="eodata", Key=key)["ContentLength"]
    return {
        "on_s3": True,
        "s3path": s3path,
        "annotation_path": key,
        "size_bytes": size,
        "online_attr": hit[0].get("Online"),
    }


def timed_get(s3, key: str) -> tuple[bytes, float, int]:  # noqa: ANN001
    """Download one annotation; returns (bytes, wall seconds, retries used)."""
    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            raw = s3.get_object(Bucket="eodata", Key=key)["Body"].read()
            return raw, time.perf_counter() - t0, attempt
        except Exception:  # noqa: BLE001
            time.sleep(2**attempt)
    raise RuntimeError(f"download failed after retries: {key.split('/')[-1]}")


def era(entry: dict) -> str:
    """Track x era bucket for sampling."""
    return f"{entry['orbit']}/{'2016-2021' if entry['date'] < '2022' else '2022+'}"


def main() -> None:
    """Run the probe and write data/d3_download_cost_probe.json."""
    import requests
    from measure_geometry import s3_client

    from yanakie.catalogue.inventory import load_inventory
    from yanakie.config import load_windows

    inv, _ = load_inventory(sorted(glob.glob(str(ROOT / "data/inventory/*_slc_granules.csv"))))
    wins = load_windows(ROOT / "configs")
    grans = enumerate_granules(inv, wins)
    print("distinct granules:", len(grans))
    s3 = s3_client()

    with ThreadPoolExecutor(8) as ex:
        res = list(
            ex.map(lambda e: locate(e["granule_id"], e["swath"], s3, requests), grans.values())
        )
    for e, r in zip(grans.values(), res, strict=True):
        e.update(r)
    prev = json.loads((ROOT / "data/geometry_measured.json").read_text())
    measured = {r["granule"] for v in prev["stacks"].values() for r in v}
    for e in grans.values():
        e["previously_measured_centre_only"] = e["granule_id"] in measured
        e["provenance"] = "catalogue OData Name lookup + S3 list/HEAD (no download)"

    # Sample downloads: 3 per track x era bucket, sequential (per-file latency), then a
    # separate 8-thread batch to measure parallel throughput on a different set.
    buckets: dict[str, list[dict]] = defaultdict(list)
    for e in sorted(grans.values(), key=lambda e: e["date"]):
        if e["on_s3"]:
            buckets[era(e)].append(e)
    sample: list[dict] = []
    for _b, es in sorted(buckets.items()):
        step = max(1, len(es) // 3)
        sample += es[::step][:3]
    timings, grid = [], None
    for e in sample:
        raw, dt, retries = timed_get(s3, e["annotation_path"])
        sha = hashlib.sha256(raw).hexdigest()
        timings.append(
            {
                "granule_id": e["granule_id"],
                "bucket": era(e),
                "bytes": len(raw),
                "head_bytes_match": len(raw) == e["size_bytes"],
                "seconds": round(dt, 3),
                "retries": retries,
                "sha256": sha,
            }
        )
        if grid is None:
            grid = {"granule_id": e["granule_id"], **grid_spacing(raw)}
    print("sequential sample:", len(timings))
    rest = [e for e in grans.values() if e["on_s3"] and e not in sample]
    par = rest[:: max(1, len(rest) // 24)][:24]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as ex:
        pres = list(ex.map(lambda e: timed_get(s3, e["annotation_path"]), par))
    par_s = time.perf_counter() - t0
    par_b = sum(len(p[0]) for p in pres)

    seq = extrapolate(
        [t["bytes"] for t in timings],
        [t["seconds"] for t in timings],
        len(grans),
        sum(e.get("size_bytes", 0) for e in grans.values()),
    )
    per_window: dict[str, dict] = {}
    for wid in sorted({w for e in grans.values() for w in e["windows"]}):
        es = [e for e in grans.values() if wid in e["windows"]]
        n_av = sum(e["on_s3"] for e in es)
        per_window[wid] = {
            "distinct_granules": len(es),
            "on_s3": n_av,
            "not_on_s3": len(es) - n_av,
            "bytes": sum(e.get("size_bytes", 0) for e in es),
            "by_orbit": {
                o: sum(1 for e in es if e["orbit"] == o) for o in sorted({e["orbit"] for e in es})
            },
            "est_s_high_sequential": round(seq["est_total_s_high"] * len(es) / len(grans), 1),
            "not_previously_measured": sum(not e["previously_measured_centre_only"] for e in es),
        }
    out = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": "distinct SLC granules in P1-P3 proposed pair networks (all pairs, both roles); "
        "annotation XML only; stradbroke excluded",
        "n_distinct_granules": len(grans),
        "per_window": per_window,
        "per_window_note": "windows overlap (desc o45); per-window counts do not sum to the "
        "distinct total",
        "availability_matrix": {
            w: {"available_on_s3": v["on_s3"], "not_on_s3": v["not_on_s3"]}
            for w, v in per_window.items()
        },
        "sample_timings_sequential": timings,
        "extrapolation_sequential": seq,
        "parallel_batch_8_threads": {
            "n_files": len(par),
            "bytes": par_b,
            "wall_s": round(par_s, 2),
            "est_total_s_all": round(par_s / len(par) * len(grans), 1),
            "note": "separate sample, different granules from the sequential one",
        },
        "grid_spacing": grid,
        "decision": decide(
            seq["total_bytes_measured_by_HEAD"],
            seq["est_total_s_high"],
            sum(not e["on_s3"] for e in grans.values()),
        ),
        "granules": list(grans.values()),
        "caveats": [
            "Sample n is small; time band is min..max per-file seconds, not a confidence interval.",
            "Sizes for ALL granules come from S3 HEAD ContentLength (exact), not extrapolation.",
            "Earlier measure_geometry runs did not retain the XML, so all must be re-fetched.",
        ],
    }
    (ROOT / "data" / "d3_download_cost_probe.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("per_window", "decision", "grid_spacing")}, indent=1))


if __name__ == "__main__":
    main()
