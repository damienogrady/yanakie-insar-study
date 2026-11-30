"""CDSE connection test + ONE-pair cost probe (DESIGN-A 8.2). Reads creds from env only.

Usage: source ~/.config/insar/cdse.env && uv run python scripts/cdse_probe.py [--run]
Without --run only authenticates, estimates and prints; --run submits ONE one-pair job.
"""

import json
import os
import sys
import time
from pathlib import Path

import openeo

from yanakie.pipeline.openeo_graphs import UDP_NAMESPACE

PAIR = ["2019-08-07", "2019-08-19"]  # adjacent S1A desc o45 epochs from the inventory
ARGS = {
    "InSAR_pairs": [PAIR],
    "burst_id": 95823,
    "sub_swath": "IW2",
    "polarization": "VV",
    "n_rg_looks": 4,
    "n_az_looks": 1,
}
OUT = Path(__file__).resolve().parents[1] / "data" / "cost_probe.json"


def main() -> None:
    """Authenticate, create the probe job, optionally run it."""
    c = openeo.connect("openeo.dataspace.copernicus.eu")
    c.authenticate_oidc_client_credentials(
        client_id=os.environ["CDSE_CLIENT_ID"], client_secret=os.environ["CDSE_CLIENT_SECRET"]
    )
    cube = c.datacube_from_process("sentinel1_sar_interferogram", namespace=UDP_NAMESPACE, **ARGS)
    job = cube.create_job(title="yanakie cost probe (1 pair)", out_format="GTiff")
    rec = {"args": ARGS, "job_id": job.job_id, "estimate": None}
    try:
        rec["estimate"] = job.estimate()
    except Exception as e:  # noqa: BLE001
        rec["estimate_error"] = f"{type(e).__name__}: {e}"[:300]
    print(json.dumps(rec, default=str)[:800])
    if "--run" in sys.argv:
        t0 = time.time()
        job.start()
        while (st := job.status()) not in ("finished", "error", "canceled"):
            time.sleep(30)
        rec.update(status=st, wall_s=round(time.time() - t0))
        info = job.describe()
        rec["usage"] = info.get("usage")
        rec["costs"] = info.get("costs")
        rec["credits_used"] = info.get("costs")
        if st != "finished":
            rec["logs_tail"] = [str(x)[:200] for x in job.logs()[-5:]]
    OUT.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(rec, default=str)[:1500])


if __name__ == "__main__":
    main()
