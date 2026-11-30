"""Zero-PU recovery of finished openEO job results listed in a ledger but absent from runs/.

Read-only on the ledger and on runs/. Downloads to a scratch dir only; never prints URLs/creds.
Usage: uv run python scripts/recover_jobs.py <ledger.json> <runs/window dir>
    <scratch dir> [--download]
Needs CDSE_CLIENT_ID / CDSE_CLIENT_SECRET in the environment (source ~/.config/insar/cdse.env).
"""

import json
import os
import sys
from pathlib import Path

import openeo


def main() -> int:
    """Report retention of each missing job; optionally download into the scratch dir."""
    ledger = json.loads(Path(sys.argv[1]).read_text())
    win_dir, scratch = Path(sys.argv[2]), Path(sys.argv[3])
    dl = "--download" in sys.argv
    c = openeo.connect("openeo.dataspace.copernicus.eu")
    c.authenticate_oidc_client_credentials(
        client_id=os.environ["CDSE_CLIENT_ID"], client_secret=os.environ["CDSE_CLIENT_SECRET"]
    )
    out = {}
    for k, v in sorted(ledger.items()):
        d = win_dir / k.replace("|", "_")
        if v.get("status") != "finished" or (d.exists() and any(d.glob("*.tif"))):
            continue
        try:
            j = c.job(v["job_id"])
            stt = j.status()
            assets = list(j.get_results().get_assets()) if stt == "finished" else []
            out[k] = {"status": stt, "n_assets": len(assets)}
            if dl and assets:
                (scratch / k.replace("|", "_")).mkdir(parents=True, exist_ok=True)
                j.get_results().download_files(str(scratch / k.replace("|", "_")))
                out[k]["downloaded"] = True
        except Exception as exc:  # noqa: BLE001 - messages may embed URLs/tokens
            out[k] = {"error": type(exc).__name__}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
