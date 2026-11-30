"""Write measured geometry and the confirmed Area-E AOI/bursts from data/ records into configs.

Single value when the stack's heading spread is <= 0.02 deg; otherwise per-era values split at
ERA_SPLITS (chosen from the measured heading series: 2016 scatter vs stable later values).
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERA_SPLITS = {"desc_decade/yanakie-desc-o45": ["2016-12-01"]}
BURST = {"ASCENDING": (270396, "IW3"), "DESCENDING": (95822, "IW2")}
BBOX = "[146.15, -38.97, 146.27, -38.79]"
KEYS = ("heading_deg", "incidence_deg", "geometry_source", "geometry_provenance", "era_geometry")


def _date(g: str) -> str:
    d = g[17:25]
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def block(key: str, recs: list[dict], direction: str) -> str:
    """YAML lines for one stack's burst + geometry."""
    bid, sw = BURST[direction]
    out = [f"    burst_id: {bid}", f"    sub_swath: {sw}"]
    hs = [r["heading_deg"] for r in recs]
    prov = f"data/geometry_measured.json#{key}"
    if max(hs) - min(hs) <= 0.02 and key not in ERA_SPLITS:
        h = round(sum(hs) / len(hs), 3)
        i = round(sum(r["incidence_deg"] for r in recs) / len(recs), 3)
        return (
            "\n".join(
                [
                    *out,
                    f"    heading_deg: {h}",
                    f"    incidence_deg: {i}",
                    "    geometry_source: slc_annotation",
                    f'    geometry_provenance: "{prov}"',
                ]
            )
            + "\n"
        )
    cuts = ["0001-01-01", *ERA_SPLITS[key], "9999-12-31"]
    out += ["    geometry_source: slc_annotation", "    era_geometry:"]
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        sub = [r for r in recs if a <= _date(r["granule"]) < b]
        hh = [r["heading_deg"] for r in sub]
        out += [
            f"      - start: {max(a, _date(sub[0]['granule']))}",
            f"        end: {min(b, _date(sub[-1]['granule']))}",
            f"        heading_deg: {round(sum(hh) / len(hh), 3)}",
            f"        incidence_deg: {round(sum(r['incidence_deg'] for r in sub) / len(sub), 3)}",
            f"        n_granules: {len(sub)}",
            f"        heading_range_deg: [{min(hh)}, {max(hh)}]",
            f'        provenance: "{prov}"',
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    """Rewrite the three Yanakie configs."""
    rec = json.loads((ROOT / "data/geometry_measured.json").read_text())["stacks"]
    for f in ("desc_decade", "dual_2019_2021", "dual_2025_present"):
        p = ROOT / "configs" / f"{f}.yaml"
        t = p.read_text()
        t = re.sub(r"  bbox: \[.*\]", f"  bbox: {BBOX}", t)
        t = re.sub(r"  status: .*", "  status: confirmed", t)
        t = re.sub(
            r"  note: .*",
            '  note: "Area-E box (~10x20 km), owner-confirmed 2026-11-25; see BUILD-LOG."',
            t,
        )
        for key in (k for k in rec if k.startswith(f + "/")):
            sid = key.split("/")[1]
            m = re.search(
                rf"(  - stack_id: {re.escape(sid)}\n(?:    .*\n)*?    end: .*\n)((?:    .*\n)*?)(?=  - |\w|\Z)",  # noqa: E501
                t,
            )
            direction = re.search(r"direction: (\w+)", m.group(1)).group(1)
            t = t.replace(m.group(0), m.group(1) + block(key, rec[key], direction))
        p.write_text(t)


if __name__ == "__main__":
    main()
