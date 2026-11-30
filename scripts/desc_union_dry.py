"""Dry analysis: merge the three descending o45 stacks and run the full pass into a NEW dir.

Never writes to runs/ or to existing fullpass outputs; per-pair caches are hardlinked in.

Usage: desc_union_dry.py RUNS_DIR OUT_DIR FULLPASS_SRC_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from yanakie.config import load_windows
from yanakie.postproc import fullpass
from yanakie.postproc.geometry import AoiCentreProvider, PerPixelProvider

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SRC = Path(sys.argv[3])
CACHE = Path.home() / ".cache/yanakie/annotations"
SIDS = {
    "desc_decade": "yanakie-desc-o45",
    "dual_2019_2021": "yanakie-desc-o45-s1a",
    "dual_2025_present": "yanakie-desc-o45-s1ad",
}

df = pd.read_parquet("data/postproc/catalogue.parquet")
qa = json.loads(Path("data/postproc/qa_records.json").read_text())
df = df[df.pair_id.map(lambda k: qa[k]["decision"] == "pass")]
parts = [df[(df.window == w) & (df.stack_id == s)] for w, s in SIDS.items()]
rows = pd.concat(parts)
dup = rows.duplicated(["date_ref", "date_sec"], keep=False).sum()
rows = rows.sort_values(["date_ref", "date_sec"]).reset_index(drop=True)
(OUT / "pairs").mkdir(parents=True, exist_ok=True)
for w, s in SIDS.items():
    for f in (SRC / w / s / "pairs").glob("*.npz"):
        dst = OUT / "pairs" / f.name
        if not dst.exists():
            os.link(f, dst)
win = {w.window_id: w for w in load_windows("configs")}
bbox = {tuple(win[w].aoi.bbox) for w in SIDS}
assert len(bbox) == 1, bbox
centre = json.loads(Path("data/geometry_measured.json").read_text())["centre_lonlat"]
sid = "yanakie-desc-o45"
sp = {sid: "descending"}
prov = PerPixelProvider(CACHE, Path("data/geometry_measured.json"), sp, fallback=None)
heads = [
    AoiCentreProvider(Path("data/geometry_measured.json"), sp).geometry(sid, d, *centre).heading_deg
    for d in sorted(set(rows.date_ref))
]
rep = fullpass.run_track(
    rows, RUNS, OUT, sid, bbox.pop(), prov, float(np.mean(heads)),
    {"gate": "dry-union", "region": None}, workers=6,
)
print("duplicate (ref,sec) rows:", dup, "n_pairs", rep["n_pairs"])
comps = rep["network"]["component_sizes_dates"]
print(json.dumps({"components": comps, "gate": rep.get("gate_summary")}))
shutil.copy(Path(__file__), OUT / "script_used.py")
