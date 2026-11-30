"""Measure per-stack heading/incidence from S1 SLC annotation XML (owner hard gate).

Source: CDSE eodata S3 (annotation XML only, a few hundred kB each; no processing
credits). Writes data/geometry_measured.json with product/file/sha256 provenance.
Credentials from env only: CDSE_S3_ACCESS_KEY, CDSE_S3_SECRET_KEY.
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator

from yanakie.catalogue.inventory import load_inventory
from yanakie.catalogue.pairs import select_stack
from yanakie.config import load_windows

ROOT = Path(__file__).resolve().parents[1]
_CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
_DL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CENTRE = (146.21, -38.88)  # proposed Area-E box centre
SWATH = {
    "ASCENDING": "iw3",
    "DESCENDING": "iw2",
}  # from burst selection (data/burst_candidates.json)


def s3_client():  # noqa: ANN201
    """CDSE eodata S3 client; keys from env only (CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY)."""
    import boto3

    return boto3.client(
        "s3",
        endpoint_url="https://eodata.dataspace.copernicus.eu",
        aws_access_key_id=os.environ["CDSE_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["CDSE_S3_SECRET_KEY"],
    )


def measure(granule: str, swath: str, s3) -> dict | None:  # noqa: ANN001
    """Heading (platformHeading, deg clockwise from N, 0-360) and incidence at ``CENTRE``."""
    name = granule if granule.endswith(".SAFE") else granule + ".SAFE"
    r = requests.get(_CAT, params={"$filter": f"Name eq '{name}'"}, timeout=60)
    r.raise_for_status()
    hit = r.json()["value"]
    if not hit:
        return None
    prefix = hit[0]["S3Path"].removeprefix("/eodata/") + "/annotation/"  # layout varies by era
    keys = [
        o["Key"] for o in s3.list_objects_v2(Bucket="eodata", Prefix=prefix).get("Contents", [])
    ]
    key = next(
        (k for k in keys if f"-{swath}-slc-vv-" in k and k.count("/") == prefix.count("/")), None
    )
    if key is None:
        return None
    raw = s3.get_object(Bucket="eodata", Key=key)["Body"].read()
    root = ET.fromstring(raw)
    heading = float(next(e.text for e in root.iter("platformHeading"))) % 360.0
    g = [
        (
            float(p.findtext("longitude")),
            float(p.findtext("latitude")),
            float(p.findtext("incidenceAngle")),
        )
        for p in root.iter("geolocationGridPoint")
    ]
    xy = np.array([(a, b) for a, b, _ in g])
    inc = float(LinearNDInterpolator(xy, np.array([c for *_, c in g]))(*CENTRE))
    if not np.isfinite(inc):
        return None
    return {
        "granule": name,
        "annotation": key.split("/")[-1],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "heading_deg": round(heading, 3),
        "incidence_deg": round(inc, 3),
    }


def main() -> None:
    """Measure every selected granule of the Yanakie stacks; write the provenance record."""
    from concurrent.futures import ThreadPoolExecutor

    inv, _ = load_inventory(sorted((ROOT / "data/inventory").glob("*_slc_granules.csv")))
    h = s3_client()
    out: dict = {
        "centre_lonlat": CENTRE,
        "method": "annotation platformHeading + linear-interpolated geolocationGrid "
        "incidenceAngle at the proposed Area-E box centre; every granule in the stack",
        "stacks": {},
    }
    for w in load_windows(ROOT / "configs"):
        if w.window_id.startswith("stradbroke"):
            continue  # different AOI; would need its own centre
        for s in w.stacks:
            sel = select_stack(inv, s, w.aoi.name).sort_values("datetime_utc")
            gl = list(sel["granule"])
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(lambda g, d=s.direction: measure(g, SWATH[d], h), gl))
            out["stacks"][f"{w.window_id}/{s.stack_id}"] = [r for r in res if r]
            print(w.window_id, s.stack_id, len(gl), "measured", sum(r is not None for r in res))
    (ROOT / "data" / "geometry_measured.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
