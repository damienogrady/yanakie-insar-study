"""Read-only: list CDSE burst IDs covering the proposed Area-E box (bbox corners + centre).

Writes data/burst_candidates_areaE.json (public catalogue, no credentials needed).
"""

import json
from pathlib import Path

import requests

BASE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
BBOX = (
    146.15,
    -38.97,
    146.27,
    -38.79,
)  # proposed Area-E box (see BUILD-LOG), not the old search box
DATES = ("2019-08-01T00:00:00.000Z", "2019-08-31T00:00:00.000Z")


def main() -> None:
    """Write data/burst_candidates_areaE.json and print it."""
    w, s, e, n = BBOX
    pts = [(w, s), (e, s), (w, n), (e, n), ((w + e) / 2, (s + n) / 2)]
    out: dict[tuple, set] = {}
    for lon, lat in pts:
        flt = (
            f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') and "
            f"ContentDate/Start gt {DATES[0]} and ContentDate/Start lt {DATES[1]}"
        )
        r = requests.get(BASE, params={"$filter": flt, "$top": 100}, timeout=60)
        r.raise_for_status()
        for b in r.json()["value"]:
            key = (
                b["OrbitDirection"],
                b["RelativeOrbitNumber"],
                b["BurstId"],
                b["SwathIdentifier"],
            )
            out.setdefault(key, set()).add(f"{lon},{lat}")
    rows = [
        dict(
            direction=k[0],
            relative_orbit=k[1],
            burst_id=k[2],
            sub_swath=k[3],
            covers_points=sorted(v),
        )
        for k, v in sorted(out.items())
    ]
    doc = {"source": BASE, "dates": DATES, "bbox": BBOX, "points": pts, "bursts": rows}
    p = Path(__file__).resolve().parents[1] / "data" / "burst_candidates_areaE.json"
    p.write_text(json.dumps(doc, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
