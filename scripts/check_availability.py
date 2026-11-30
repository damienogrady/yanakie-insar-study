"""Zero-cost check of CDSE online/offline (LTA) status per selected granule (catalogue only)."""

import json
from pathlib import Path

import requests

from yanakie.catalogue.inventory import load_inventory
from yanakie.catalogue.pairs import select_stack
from yanakie.config import load_windows

ROOT = Path(__file__).resolve().parents[1]
_CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def online(names: list[str]) -> dict[str, bool | None]:
    """Map granule -> Online flag (None if the catalogue does not know it)."""
    out: dict[str, bool | None] = {n: None for n in names}
    for i in range(0, len(names), 20):
        part = [n + ".SAFE" for n in names[i : i + 20]]
        flt = " or ".join(f"Name eq '{n}'" for n in part)
        r = requests.get(_CAT, params={"$filter": flt, "$top": 100}, timeout=60)
        r.raise_for_status()
        for p in r.json()["value"]:
            out[p["Name"].removesuffix(".SAFE")] = p.get("Online")
    return out


def main() -> None:
    """Summarise availability per stack (no auth, no processing)."""
    inv, _ = load_inventory(sorted((ROOT / "data/inventory").glob("*_slc_granules.csv")))
    res = {}
    for w in load_windows(ROOT / "configs"):
        for s in w.stacks:
            g = [x.removesuffix(".SAFE") for x in select_stack(inv, s, w.aoi.name)["granule"]]
            o = online(g)
            res[f"{w.window_id}/{s.stack_id}"] = {
                "n": len(g),
                "online": sum(v is True for v in o.values()),
                "offline": sum(v is False for v in o.values()),
                "unknown": sum(v is None for v in o.values()),
            }
            print(w.window_id, s.stack_id, res[f"{w.window_id}/{s.stack_id}"])
    (ROOT / "data" / "availability.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
