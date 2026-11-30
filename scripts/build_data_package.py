"""Stage the derived-data package and write MANIFEST.csv.

Columns: file, description, provenance, bytes, sha256. Raw Sentinel-1 / openEO GeoTIFFs, SLC
annotation XML and MintPy .h5 stacks are deliberately excluded.

openEO job IDs are removed from the ledgers and from the catalogue parquet while staging.

Usage: build_data_package.py --v2 V2_ROOT --figures FIGURES_DIR --repo REPO --out OUT_DIR
       [--intermediates WORK_ROOT] [--gnss GNSS_DIR]
WORK_ROOT holds c1_unwrap_test/ and c0_asc_unwrap_test/ (small robustness intermediates).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

JOB_ID = re.compile(r"j-26[0-9a-f]{20,}")
LOCAL_PATH = re.compile(
    r"/home/[A-Za-z0-9_.-]+/(?:[A-Za-z0-9_. -]+/)*?(?=insar-work/|yanakie-insar-study|Vault/)"
)
REPO_DATA = [
    (
        "data/postproc/*.json",
        "S0-S2 catalogue/QA/georeferencing/geometry products",
        "repo `yanakie postproc` S0-S2 stages",
    ),
    (
        "data/geometry_measured.json",
        "Per-stack incidence/heading measured from SLC annotation",
        "scripts/measure_geometry.py",
    ),
    (
        "data/ledger/*.json",
        "openEO job ledgers (status, burst, wall time, PU, usage) per window; job IDs removed",
        "pipeline run ledgers",
    ),
]
V2 = [
    (
        "postproc/catalogue.parquet",
        "S0 pair catalogue (504 rows) for the v2 run",
        "yanakie catalogue",
    ),
    ("postproc/qa_records.json", "S1 per-pair QA metrics and exclusion reasons", "yanakie qa"),
    ("postproc/merge_provenance.json", "Descending-track merge provenance", "yanakie merge-stacks"),
    ("s6/s6_manifest.json", "S6 per-component manifest and quality flags", "yanakie s6"),
    ("s6/*/points.geoparquet", "S6 gated per-point velocities (WGS84)", "yanakie s6"),
    ("s6/*/timeseries.parquet", "S6 per-point displacement time series", "yanakie s6"),
    ("s7/s7_manifest.json", "S7 grid manifest and quality flags", "yanakie s7"),
    ("s7/*/grid_epsg7855.tif", "S7 6-band velocity/error grid, EPSG:7855", "yanakie s7"),
    ("s7/*/grid_epsg4326.tif", "S7 6-band velocity/error grid, EPSG:4326", "yanakie s7"),
]
FIG_PATTERNS = ["*.json", "F*.pdf", "F*.png", "FIGURES.md"]


def strip_job_ids(p: Path) -> None:
    """Remove openEO job IDs from a staged JSON or parquet file."""
    if p.suffix == ".json":
        text = p.read_text()

        def drop(o):
            if isinstance(o, dict):
                return {
                    k: drop(v)
                    for k, v in o.items()
                    if not (isinstance(v, str) and JOB_ID.fullmatch(v))
                }
            return [drop(v) for v in o] if isinstance(o, list) else o

        indent = 1 if text.startswith('{\n "') else None
        p.write_text(json.dumps(drop(json.loads(text)), indent=indent))
    elif p.suffix == ".parquet":
        import pandas as pd

        d = pd.read_parquet(p)
        for c in d.columns:
            if d[c].astype(str).str.contains(JOB_ID).any():
                d[c] = None
        d.to_parquet(p, index=False)


def redact_paths(p: Path) -> None:
    """Replace absolute local path prefixes in staged text files by `<local>/`."""
    if p.suffix in {".json", ".md"}:
        text = p.read_text()
        p.write_text(LOCAL_PATH.sub("<local>/", text))


def sha256(p: Path) -> str:
    """Return the hex sha256 of a file."""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """Copy the derived files into OUT_DIR and write MANIFEST.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--intermediates", type=Path)
    ap.add_argument("--gnss", type=Path)
    a = ap.parse_args()
    rows = []

    def stage(src: Path, rel: str, desc: str, prov: str) -> None:
        dst = a.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        strip_job_ids(dst)
        redact_paths(dst)
        rows.append((rel, desc, prov, dst.stat().st_size, sha256(dst)))

    for pat, desc, prov in REPO_DATA:
        for p in sorted(a.repo.glob(pat)):
            stage(p, f"repo_data/{p.relative_to(a.repo / 'data')}", desc, prov)
    for pat, desc, prov in V2:
        for p in sorted(a.v2.glob(pat)):
            stage(p, f"v2/{p.relative_to(a.v2)}", desc, prov)
    for pat in FIG_PATTERNS:
        for p in sorted(a.figures.glob(pat)):
            if p.name.lower().startswith("morwell"):
                continue
            kind = "figure" if p.suffix in {".pdf", ".png"} else "numbers/notes"
            stage(
                p,
                f"figures/{p.name}",
                f"Paper {kind}: {p.stem}",
                "scripts/ in code repo; see FIGURES.md",
            )

    if a.intermediates:
        for sub_dir, prov in (
            ("c1_unwrap_test", "scripts/c1_unwrap_test.py (desc c1)"),
            ("c0_asc_unwrap_test", "scripts/c0_asc_unwrap_test.py (desc c0, asc-s1b c0)"),
        ):
            for p in sorted((a.intermediates / sub_dir).glob("*")):
                kind = (
                    "baseline velocity array (.npy)" if p.suffix == ".npy" else "per-target result"
                )
                stage(
                    p, f"intermediates/{sub_dir}/{p.name}", f"Robustness intermediate: {kind}", prov
                )
    if a.gnss:
        for p in sorted(a.gnss.glob("*.tenv3")):
            stage(
                p,
                f"gnss/{p.name}",
                "NGL GNSS time series (IGS14, .tenv3) used by F1",
                "NGL; see DATA-README.md",
            )

    with (a.out / "MANIFEST.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "description", "provenance", "bytes", "sha256"])
        w.writerows(sorted(set(rows)))
    print(f"{len(rows)} files staged under {a.out}")


if __name__ == "__main__":
    main()
