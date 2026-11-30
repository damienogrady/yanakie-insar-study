"""S0: harvest ``runs/`` + ledgers into an incremental, idempotent processing catalogue.

``runs/`` is strictly read-only here. Files are opened read-only; nothing is written next to
them (GDAL PAM sidecars are disabled). Presigned URLs inside ``job-results.json`` are never
copied: only the job id is taken.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from yanakie.provenance import sha256_file

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

PAIR_DIR_RE = re.compile(r"^(?P<stack>.+)_(?P<d1>\d{4}-\d{2}-\d{2})_(?P<d2>\d{4}-\d{2}-\d{2})$")
LOG_LINE_RE = re.compile(
    r"^(?P<key>[^|\s]+\|\d{4}-\d{2}-\d{2}\|\d{4}-\d{2}-\d{2}): finished PU=(?P<pu>[\d.]+)"
    r"(?: wall=(?P<wall>[\d.]+)s)?"
)
# Planning figure only (PROPOSAL-postprocessing §3a); never presented as a measurement.
PLANNED_PU_PER_PAIR = 10.0
EXPECTED_BANDS = ("Phase_ifg_VV", "Unw_Phase_ifg_VV", "coh_VV")

STATUS_OK = "ok"
STATUS_UNREADABLE = "unreadable"
STATUS_SETTLING = "settling"
STATUS_BAD_BANDS = "unexpected_bands"
STATUS_EMPTY = "empty"


def pair_key(stack_id: str, d1: str, d2: str) -> str:
    """Ledger key for a pair."""
    return f"{stack_id}|{d1}|{d2}"


@dataclass(frozen=True)
class LedgerEntry:
    """One pair's recorded run outcome and where that knowledge came from."""

    status: str | None
    pu: float | None
    job_id: str | None
    burst_id: int | None
    wall_s: float | None
    source: str


def load_ledgers(ledger_dir: Path | None, runs_dir: Path) -> dict[str, LedgerEntry]:
    """Merge ledger JSONs (authoritative) with driver-log ``finished`` lines (fallback).

    The committed ledger can lag the live queue between rsync checkpoints; log-derived
    entries are labelled ``log`` so the lag is visible rather than silently filled.
    """
    out: dict[str, LedgerEntry] = {}
    for log in sorted(runs_dir.glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = LOG_LINE_RE.match(line.strip())
            if m:
                out[m["key"]] = LedgerEntry(
                    "finished",
                    float(m["pu"]),
                    None,
                    None,
                    float(m["wall"]) if m["wall"] else None,
                    f"log:{log.name}",
                )
    if ledger_dir and ledger_dir.is_dir():
        for f in sorted(ledger_dir.glob("*.json")):
            for key, v in json.loads(f.read_text()).items():
                # a stale non-final ledger row must not mask a later 'finished' log line
                if key in out and v.get("status") != "finished":
                    continue
                out[key] = LedgerEntry(
                    v.get("status"),
                    v.get("pu"),
                    v.get("job_id"),
                    v.get("burst_id"),
                    v.get("wall_s"),
                    f"ledger:{f.name}",
                )
    return out


def _read_job_results(path: Path) -> dict[str, Any]:
    """Pick the non-secret fields of ``job-results.json`` (never the presigned hrefs)."""
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"job_results_ok": False}
    proj = {}
    for a in d.get("assets", {}).values():
        proj = {"jr_shape": a.get("proj:shape"), "jr_bands": [b["name"] for b in a["eo:bands"]]}
    graph_args = {}
    for p in d.get("providers", []):
        for node in p.get("processing:expression", {}).get("expression", {}).values():
            if node.get("process_id") == "sentinel1_sar_interferogram":
                graph_args = node["arguments"]
    return {
        "job_results_ok": True,
        "jr_job_id": d.get("id"),
        "jr_status": d.get("openeo:status"),
        "jr_burst_id": graph_args.get("burst_id"),
        "jr_sub_swath": graph_args.get("sub_swath"),
        "jr_looks_rg_az": [graph_args.get("n_rg_looks"), graph_args.get("n_az_looks")],
        **proj,
    }


def inspect_tif(path: Path) -> dict[str, Any]:
    """Read-only structural facts of a product GeoTIFF; failures become a status, not a crash."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            bounds = ds.bounds
            return {
                "tif_status": STATUS_OK if ds.count == 3 else STATUS_BAD_BANDS,
                "bands": list(ds.descriptions),
                "width": ds.width,
                "height": ds.height,
                "dtype": ds.dtypes[0],
                "crs": ds.crs.to_string() if ds.crs else None,
                "origin_lon": ds.transform.c,
                "origin_lat": ds.transform.f,
                "pixel_x": ds.transform.a,
                "pixel_y": ds.transform.e,
                "rotated": bool(ds.transform.b or ds.transform.d),
                "west": bounds.left,
                "south": bounds.bottom,
                "east": bounds.right,
                "north": bounds.top,
            }
    except Exception as exc:  # noqa: BLE001 - any read failure is a reportable partial file
        return {"tif_status": STATUS_UNREADABLE, "tif_error": f"{type(exc).__name__}: {exc}"[:200]}


def harvest(
    runs_dir: Path,
    ledgers: dict[str, LedgerEntry],
    previous: pd.DataFrame | None = None,
    settle_s: float = 120.0,
    now: float | None = None,
) -> pd.DataFrame:
    """One catalogue row per pair directory found under ``runs_dir/<window>/``.

    Rows whose (size, mtime_ns) match ``previous`` reuse the stored checksum and raster
    facts, so re-running after an rsync only reads new or changed files. A TIFF modified
    within ``settle_s`` seconds is flagged ``settling`` (possibly mid-transfer) and is not
    checksummed or cached.
    """
    now = time.time() if now is None else now
    cache = {}
    if previous is not None and len(previous):
        cache = {r["pair_id"]: r for r in previous.to_dict("records")}
    rows: list[dict[str, Any]] = []
    for wdir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        for pdir in sorted(p for p in wdir.iterdir() if p.is_dir()):
            m = PAIR_DIR_RE.match(pdir.name)
            tifs = sorted(pdir.glob("*.tif"))
            key = pair_key(m["stack"], m["d1"], m["d2"]) if m else f"?|{wdir.name}|{pdir.name}"
            row: dict[str, Any] = {
                "pair_id": key,
                "window": wdir.name,
                "stack_id": m["stack"] if m else None,
                "date_ref": m["d1"] if m else None,
                "date_sec": m["d2"] if m else None,
                "dir_name_ok": bool(m),
                "n_tifs": len(tifs),
            }
            if len(tifs) != 1:
                row["tif_status"] = STATUS_EMPTY if not tifs else "multiple_tifs"
                rows.append(_with_ledger(row, ledgers, pdir))
                continue
            tif = tifs[0]
            st = tif.stat()
            row |= {
                "tif_path": str(tif.relative_to(runs_dir)),
                "size_bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }
            old = cache.get(key)
            if (
                old
                and old.get("size_bytes") == st.st_size
                and old.get("mtime_ns") == st.st_mtime_ns
                and old.get("tif_status") == STATUS_OK
            ):
                row |= {k: v for k, v in old.items() if k not in row and k != "tif_error"}
            elif now - st.st_mtime < settle_s or st.st_size == 0:
                row["tif_status"] = STATUS_SETTLING if st.st_size else STATUS_EMPTY
            else:
                row |= inspect_tif(tif)
                if row["tif_status"] == STATUS_OK:
                    row["sha256"] = sha256_file(tif)
            rows.append(_with_ledger(row, ledgers, pdir))
    df = pd.DataFrame(rows)
    return df.sort_values("pair_id").reset_index(drop=True) if len(df) else df


def _with_ledger(
    row: dict[str, Any], ledgers: dict[str, LedgerEntry], pdir: Path
) -> dict[str, Any]:
    led = ledgers.get(row["pair_id"])
    jr_path = pdir / "job-results.json"
    jr = _read_job_results(jr_path) if jr_path.exists() else {"job_results_ok": False}
    row |= {
        "ledger_status": led.status if led else None,
        "ledger_source": led.source if led else None,
        "pu": led.pu if led else None,
        "wall_s": led.wall_s if led else None,
        "job_id": (led.job_id if led and led.job_id else None) or jr.get("jr_job_id"),
        "burst_id": (led.burst_id if led and led.burst_id else None) or jr.get("jr_burst_id"),
    }
    row |= {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in jr.items()}
    if row.get("tif_status") == STATUS_OK and jr.get("jr_shape"):
        row["shape_matches_job_results"] = [row["height"], row["width"]] == list(jr["jr_shape"])
    return row


def expected_pairs(inv: pd.DataFrame, windows: list) -> pd.DataFrame:
    """Planned pairs per window/stack from the repo's pair networks (driver generator)."""
    from yanakie.catalogue.pairs import window_pairs

    rows = []
    for w in windows:
        for sid, prs in window_pairs(inv, w).items():
            for d1, d2 in prs:
                rows.append(
                    {"pair_id": pair_key(sid, d1, d2), "window": w.window_id, "stack_id": sid}
                )
    return pd.DataFrame(rows)


def completeness(
    cat: pd.DataFrame,
    expected: pd.DataFrame,
    ledgers: dict[str, LedgerEntry],
    planned_pu_per_pair: float = PLANNED_PU_PER_PAIR,
) -> dict[str, Any]:
    """Per-window completeness: expected / on disk / missing / orphans / PU, all listed."""
    report: dict[str, Any] = {
        "planned_pu_per_pair": planned_pu_per_pair,
        "planned_pu_basis": "planning figure (PROPOSAL-postprocessing §3a), not a measurement",
        "windows": {},
    }
    ok = cat[cat["tif_status"] == STATUS_OK] if len(cat) else cat
    for window in sorted(set(expected["window"]) | set(cat["window"] if len(cat) else [])):
        exp = set(expected.loc[expected["window"] == window, "pair_id"])
        disk_all = set(cat.loc[cat["window"] == window, "pair_id"]) if len(cat) else set()
        disk_ok = set(ok.loc[ok["window"] == window, "pair_id"]) if len(ok) else set()
        led_fin = {
            k
            for k, v in ledgers.items()
            if v.status == "finished"
            and (k in exp or k in disk_all)
            and (
                k in exp
                or k.split("|")[0] in set(expected.loc[expected["window"] == window, "stack_id"])
            )
        }
        led_running = sorted(
            k for k, v in ledgers.items() if v.status not in (None, "finished") and k in exp
        )
        pu = [ledgers[k].pu for k in disk_ok if k in ledgers and ledgers[k].pu is not None]
        report["windows"][window] = {
            "expected": len(exp),
            "on_disk_any": len(disk_all & exp),
            "on_disk_readable": len(disk_ok & exp),
            "unreadable_or_partial": sorted(disk_all - disk_ok),
            "missing_from_disk": sorted(exp - disk_all),
            "orphans_not_in_expected": sorted(disk_all - exp),
            "readable_but_not_ledger_confirmed": sorted(
                k for k in disk_ok if k not in ledgers or ledgers[k].status != "finished"
            ),
            "ledger_not_finished": led_running,
            "ledger_finished_but_no_readable_file": sorted(led_fin - disk_ok),
            "pu_recorded": float(sum(pu)),
            "pairs_with_pu_recorded": len(pu),
            "pairs_without_pu_recorded": len(disk_ok) - len(pu),
            "pu_planned_for_expected": planned_pu_per_pair * len(exp),
        }
    return report
