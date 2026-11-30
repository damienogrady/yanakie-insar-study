"""``yanakie postproc`` commands: S0 catalogue, S1 QA, S2 georeferencing investigation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from yanakie.catalogue.inventory import load_inventory
from yanakie.config import load_windows
from yanakie.postproc import catalogue as cat
from yanakie.postproc import georef, qa

app = typer.Typer(no_args_is_help=True, help="S0-S2 post-processing (read-only on runs/).")

RunsDir = Annotated[Path, typer.Option(help="Product directory (READ-ONLY), e.g. <checkout>/runs")]
LedgerDir = Annotated[Path, typer.Option(help="Ledger JSON directory")]
OutDir = Annotated[Path, typer.Option(help="Output directory (must not be inside runs/)")]
CfgDir = Annotated[Path, typer.Option(help="Window YAML configs")]
InvDir = Annotated[Path, typer.Option(help="Inventory CSVs")]


def _guard_out(out: Path, runs: Path) -> None:
    if runs.resolve() in (out.resolve(), *out.resolve().parents):
        raise typer.BadParameter("--out must not be inside runs/ (runs/ is read-only)")


def _dump(path: Path, doc: Any) -> None:
    path.write_text(json.dumps(doc, indent=1, default=str, sort_keys=True) + "\n")


@app.command("catalogue")
def catalogue_cmd(
    runs: RunsDir,
    ledger: LedgerDir = Path("data/ledger"),
    out: OutDir = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    inventory: InvDir = Path("data/inventory"),
    settle_s: Annotated[float, typer.Option(help="Flag TIFFs modified this recently")] = 120.0,
) -> None:
    """Harvest runs/ + ledgers into catalogue.parquet and a completeness report (incremental)."""
    _guard_out(out, runs)
    out.mkdir(parents=True, exist_ok=True)
    ledgers = cat.load_ledgers(ledger, runs)
    pq = out / "catalogue.parquet"
    prev = pd.read_parquet(pq) if pq.exists() else None
    df = cat.harvest(runs, ledgers, prev, settle_s)
    df.to_parquet(pq, index=False)
    files = sorted(inventory.glob("*_slc_granules.csv"))
    (inv, _rep) = load_inventory(files)
    exp = cat.expected_pairs(inv, load_windows(configs))
    rep = cat.completeness(df, exp, ledgers)
    rep["status_counts"] = dict(Counter(df["tif_status"].fillna("none")))
    _dump(out / "completeness.json", rep)
    for w, r in rep["windows"].items():
        typer.echo(
            f"{w}: expected={r['expected']} readable={r['on_disk_readable']} "
            f"missing={len(r['missing_from_disk'])} orphans={len(r['orphans_not_in_expected'])} "
            f"unconfirmed_by_ledger={len(r['readable_but_not_ledger_confirmed'])} "
            f"PU_recorded={r['pu_recorded']:.0f} (n={r['pairs_with_pu_recorded']}) "
            f"PU_planned={r['pu_planned_for_expected']:.0f}"
        )
    typer.echo(f"tif status: {rep['status_counts']}")


@app.command("qa")
def qa_cmd(
    runs: RunsDir,
    out: OutDir = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    region: Annotated[str, typer.Option(help="Gate region: aoi | frame")] = "aoi",
    max_nodata: Annotated[float, typer.Option()] = qa.QAThresholds.max_nodata_fraction,
    min_coherence: Annotated[float, typer.Option()] = qa.QAThresholds.min_mean_coherence,
    edge_jump_rad: Annotated[float, typer.Option()] = qa.QAThresholds.edge_jump_rms_rad,
    min_borders: Annotated[int, typer.Option()] = qa.QAThresholds.min_borders_exceeding,
) -> None:
    """Run D6 QA on every readable catalogued pair (re-uses records whose inputs are unchanged)."""
    _guard_out(out, runs)
    t = qa.QAThresholds(
        edge_jump_rms_rad=edge_jump_rad,
        min_borders_exceeding=min_borders,
        min_mean_coherence=min_coherence,
        max_nodata_fraction=max_nodata,
        gate_region=region,
    )
    df = pd.read_parquet(out / "catalogue.parquet")
    wins = {w.window_id: w for w in load_windows(configs)}
    rec_path = out / "qa_records.json"
    old = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    recs: dict[str, Any] = {}
    for r in df[df["tif_status"] == cat.STATUS_OK].to_dict("records"):
        prev = old.get(r["pair_id"])
        pv = (prev or {}).get("provenance", {})
        if pv.get("input_sha256") == r["sha256"] and pv.get("thresholds") == asdict(t):
            recs[r["pair_id"]] = prev
            continue
        bbox = wins[r["window"]].aoi.bbox
        rec = qa.qa_pair(runs / r["tif_path"], bbox, t)
        rec |= {"window": r["window"], "stack_id": r["stack_id"]}
        recs[r["pair_id"]] = rec
    for r in df[df["tif_status"] != cat.STATUS_OK].to_dict("records"):
        recs[r["pair_id"]] = {
            "decision": "not_assessed",
            "reasons": [{"gate": "file_status", "value": r["tif_status"]}],
            "window": r["window"],
            "stack_id": r["stack_id"],
        }
    _footprint_pass(df, runs, wins, recs, t)
    for r in recs.values():
        if r["decision"] == "not_assessed" or "frame" not in r:
            continue
        fp = r.get("aoi_footprint")
        r |= qa.decide(r["frame"], r["aoi"], t, fp["excess_nodata_fraction"] if fp else None)
    _dump(rec_path, recs)
    summary = qa_summary(recs)
    _dump(out / "qa_summary.json", summary)
    typer.echo(json.dumps(summary["by_stack"], indent=1))
    typer.echo(f"totals: {summary['totals']}")


def _footprint_pass(
    df: pd.DataFrame, runs: Path, wins: dict, recs: dict, t: qa.QAThresholds
) -> None:
    """No-data *excess* over each stack's valid footprint (valid in >=50% of its pairs).

    This is the D6 no-data gate basis (owner ruling 26 Nov): sea/outside-burst pixels are
    no-data in every pair of a stack and say nothing about pair quality. Full-AOI no-data
    remains in ``aoi.nodata_fraction``. Recomputed on every run as new pairs arrive.
    """
    import numpy as np
    import rasterio

    for (w, _sid), g in df[df["tif_status"] == cat.STATUS_OK].groupby(["window", "stack_id"]):
        masks: dict[str, Any] = {}
        for r in g.to_dict("records"):
            with rasterio.open(runs / r["tif_path"]) as ds:
                win = qa.aoi_window(ds, wins[w].aoi.bbox)
                if win is None:
                    continue
                # align on geographic origin of the AOI box: shapes can differ by a pixel
                masks[r["pair_id"]] = np.isfinite(ds.read(2, window=win))
        if not masks:
            continue
        h = min(m.shape[0] for m in masks.values())
        wd = min(m.shape[1] for m in masks.values())
        stack = np.stack([m[:h, :wd] for m in masks.values()])
        foot = stack.mean(axis=0) >= 0.5
        for pid, m in masks.items():
            miss = float((foot & ~m[:h, :wd]).sum() / max(1, foot.sum()))
            recs[pid]["aoi_footprint"] = {
                "stack_footprint_px": int(foot.sum()),
                "stack_footprint_frac_of_aoi": float(foot.mean()),
                "excess_nodata_fraction": miss,
                "would_pass_nodata_gate_on_footprint": miss <= t.max_nodata_fraction,
                "note": "basis of the D6 no-data gate",
            }


def qa_summary(recs: dict[str, Any]) -> dict[str, Any]:
    """Counts per stack of pass/exclude, exclusion reasons, and region-independent frame stats."""
    by: dict[str, Any] = {}
    for r in recs.values():
        s = by.setdefault(
            f"{r['window']}/{r['stack_id']}",
            {
                "pass": 0,
                "exclude": 0,
                "not_assessed": 0,
                "reasons": Counter(),
                "mean_coh_aoi": [],
                "nodata_aoi": [],
                "frame_literal_nodata_gt_0.4": 0,
                "borders_exceeding": Counter(),
            },
        )
        s[r["decision"].replace("-", "_")] += 1
        for x in r["reasons"]:
            s["reasons"][x["gate"]] += 1
        if r.get("aoi"):
            s["mean_coh_aoi"].append(r["aoi"]["mean_coherence"])
            s["nodata_aoi"].append(r["aoi"]["nodata_fraction"])
            s["borders_exceeding"][r["aoi"]["edge_jump"]["n_borders_exceeding"]] += 1
        if r.get("aoi_footprint"):
            s.setdefault("footprint_excess_nodata", []).append(
                r["aoi_footprint"]["excess_nodata_fraction"]
            )
        if r.get("frame") and r["frame"]["nodata_fraction"] > 0.4:
            s["frame_literal_nodata_gt_0.4"] += 1
    for s in by.values():
        for k in ("mean_coh_aoi", "nodata_aoi"):
            v = [x for x in s.pop(k) if x is not None]
            s[k + "_min_median_max"] = (
                [round(min(v), 3), round(float(pd.Series(v).median()), 3), round(max(v), 3)]
                if v
                else None
            )
        v = s.pop("footprint_excess_nodata", [])
        s["footprint_excess_nodata_min_median_max"] = (
            [round(min(v), 3), round(float(pd.Series(v).median()), 3), round(max(v), 3)]
            if v
            else None
        )
        s["reasons"] = dict(s["reasons"])
        s["borders_exceeding"] = dict(s["borders_exceeding"])
    tot = Counter(r["decision"] for r in recs.values())
    return {"by_stack": by, "totals": dict(tot)}


@app.command("georef")
def georef_cmd(
    runs: RunsDir,
    out: OutDir = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    land_mask: Annotated[
        Path | None,
        typer.Option(help="Land polygons GeoJSON (e.g. Natural Earth 10m) for the landmark test"),
    ] = None,
    sample_per_stack: Annotated[int, typer.Option()] = 3,
) -> None:
    """Report what georeferencing is recoverable from the products and validate it."""
    _guard_out(out, runs)
    df = pd.read_parquet(out / "catalogue.parquet")
    ok = df[df["tif_status"] == cat.STATUS_OK]
    wins = {w.window_id: w for w in load_windows(configs)}
    report: dict[str, Any] = {
        "recovery_source": "geotiff_tags (CRS + affine transform present in every readable file)",
        "job_results_json": "no usable spatial info: bbox is global [-180,-90,180,90]; gives "
        "proj:shape, bands, burst_id, looks, process graph only",
        "n_readable": int(len(ok)),
        "n_with_crs": int(ok["crs"].notna().sum()),
        "crs_values": dict(Counter(ok["crs"].fillna("none"))),
        "rotated_transforms": int(ok["rotated"].sum()),
        "shape_matches_job_results": dict(Counter(ok["shape_matches_job_results"].astype(str))),
        "stacks": {},
    }
    land = None
    if land_mask:
        import geopandas as gpd

        land = gpd.read_file(land_mask, bbox=(144.5, -40.0, 148.0, -37.5)).geometry.tolist()
    for (w, s), g in ok.groupby(["window", "stack_id"]):
        px = sorted(set(round(float(x), 15) for x in g["pixel_x"]))
        bbox = wins[w].aoi.bbox
        # sub-pixel phase of each grid origin relative to the stack median origin
        ox = (g["origin_lon"] - g["origin_lon"].median()) / abs(g["pixel_x"].iloc[0])
        oy = (g["origin_lat"] - g["origin_lat"].median()) / abs(g["pixel_y"].iloc[0])
        covers = (
            (g["west"] <= bbox[0])
            & (g["east"] >= bbox[2])
            & (g["south"] <= bbox[1])
            & (g["north"] >= bbox[3])
        )
        entry: dict[str, Any] = {
            "n": int(len(g)),
            "pixel_size_deg": px,
            "shapes": {
                f"{a}x{b}": int(c) for (a, b), c in g.groupby(["height", "width"]).size().items()
            },
            "origin_offset_px_lon_min_max": [round(float(ox.min()), 2), round(float(ox.max()), 2)],
            "origin_offset_px_lat_min_max": [round(float(oy.min()), 2), round(float(oy.max()), 2)],
            "union_bounds": [
                float(g["west"].min()),
                float(g["south"].min()),
                float(g["east"].max()),
                float(g["north"].max()),
            ],
            "common_bounds": [
                float(g["west"].max()),
                float(g["south"].max()),
                float(g["east"].min()),
                float(g["north"].min()),
            ],
            "grid_covers_full_aoi_box": f"{int(covers.sum())}/{len(g)}",
        }
        if land is not None:
            picks = g.iloc[:: max(1, len(g) // sample_per_stack)].head(sample_per_stack)
            entry["landmark_test"] = {
                r["pair_id"]: georef.land_shift_score(runs / r["tif_path"], land)
                for r in picks.to_dict("records")
            }
        report["stacks"][f"{w}/{s}"] = entry
    _dump(out / "georef_report.json", report)
    typer.echo(json.dumps(report, indent=1, default=str))


@app.command("fetch-annotations")
def fetch_annotations_cmd(
    cache: Annotated[Path, typer.Option(help="Annotation XML cache dir (outside git)")],
    probe: Annotated[Path, typer.Option()] = Path("data/d3_download_cost_probe.json"),
    threads: Annotated[int, typer.Option()] = 8,
) -> None:
    """Download SLC annotation XMLs (S3 keys from env only) into ``cache``; idempotent."""
    from yanakie.postproc import annotations

    if (Path.cwd() / ".git").exists() and cache.resolve().is_relative_to(Path.cwd().resolve()):
        raise typer.BadParameter("--cache must be outside the repository (XML is not committed)")
    m = annotations.fetch_all(probe, cache, threads)
    typer.echo(f"{len(m)} annotations cached, {sum(v['bytes'] for v in m.values()) / 1e6:.1f} MB")


@app.command("geometry-validate")
def geometry_validate_cmd(
    cache: Annotated[Path, typer.Option(help="Annotation XML cache dir")],
    out: OutDir = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    measured: Annotated[Path, typer.Option()] = Path("data/geometry_measured.json"),
    step_px: Annotated[int, typer.Option(help="AOI sampling step in ~20 m pixels")] = 10,
) -> None:
    """Validate per-pixel incidence vs AOI-centre measurements and an independent method."""
    import hashlib

    import numpy as np

    from yanakie.postproc import annotations

    wins = {w.window_id: w for w in load_windows(configs)}
    doc = json.loads(measured.read_text())
    centre = doc["centre_lonlat"]
    rows: list[dict[str, Any]] = []
    for key, grans in doc["stacks"].items():
        wid = key.split("/", 1)[0]
        bbox = wins[wid].aoi.bbox
        lon, lat = np.meshgrid(
            np.arange(bbox[0], bbox[2], 0.000179663 * step_px),
            np.arange(bbox[1], bbox[3], 0.000179663 * step_px),
        )
        for g in grans:
            path = cache / annotations.cache_name(g["granule"])
            if not path.exists() or g.get("incidence_deg") is None:
                rows.append({"stack": key, "granule": g["granule"], "status": "missing"})
                continue
            raw = path.read_bytes()
            grid = annotations.parse_annotation(raw)
            ic = float(grid.incidence_at(np.array(centre[0]), np.array(centre[1])))
            a, b = grid.incidence_at(lon, lat), grid.incidence_native(lon, lat)
            both = np.isfinite(a) & np.isfinite(b)
            rows.append(
                {
                    "stack": key,
                    "granule": g["granule"],
                    "status": "ok",
                    "sha256_matches_measurement": hashlib.sha256(raw).hexdigest() == g["sha256"],
                    "centre_incidence_diff_deg": ic - g["incidence_deg"],
                    "heading_diff_deg": grid.heading_deg - g["heading_deg"],
                    "aoi_nan_fraction": float(1 - np.isfinite(a).mean()),
                    "lonlat_vs_native_max_abs_diff_deg": float(np.abs(a - b)[both].max()),
                    "aoi_incidence_min_max": [float(np.nanmin(a)), float(np.nanmax(a))],
                }
            )
    ok = [r for r in rows if r["status"] == "ok"]

    def worst(k: str) -> float:
        return max(abs(r[k]) for r in ok) if ok else float("nan")

    summary = {
        "n_granules": len(rows),
        "n_validated": len(ok),
        "n_missing": len(rows) - len(ok),
        "all_sha_match_prior_measurement": all(r["sha256_matches_measurement"] for r in ok),
        "max_abs_centre_incidence_diff_deg": worst("centre_incidence_diff_deg"),
        "max_abs_heading_diff_deg": worst("heading_diff_deg"),
        "max_lonlat_vs_native_diff_deg": worst("lonlat_vs_native_max_abs_diff_deg"),
        "max_aoi_nan_fraction": max((r["aoi_nan_fraction"] for r in ok), default=None),
        "aoi_incidence_range_deg_by_stack": {
            k: [
                min(r["aoi_incidence_min_max"][0] for r in ok if r["stack"] == k),
                max(r["aoi_incidence_min_max"][1] for r in ok if r["stack"] == k),
            ]
            for k in sorted({r["stack"] for r in ok})
        },
        "method": "centre diff vs data/geometry_measured.json (same granule XML, sha-checked); "
        "lon/lat Delaunay-linear vs native (line,pixel) bilinear over the AOI",
    }
    out.mkdir(parents=True, exist_ok=True)
    _dump(out / "geometry_validation.json", {"summary": summary, "granules": rows})
    typer.echo(json.dumps(summary, indent=1))


@app.command("stack")
def stack_cmd(
    runs: RunsDir,
    stack_id: Annotated[str, typer.Option(help="e.g. yanakie-desc-o45-s1a")],
    cache: Annotated[Path, typer.Option(help="Annotation XML cache dir")],
    out: Annotated[Path, typer.Option(help="Output dir for the MintPy inputs (not in runs/)")],
    postproc: Annotated[
        Path, typer.Option(help="Dir with catalogue.parquet/qa_records.json")
    ] = Path("data/postproc"),
    window: str = "dual_2019_2021",
    configs: CfgDir = Path("configs"),
    measured: Annotated[Path, typer.Option()] = Path("data/geometry_measured.json"),
) -> None:
    """S3: write MintPy ifgramStack.h5 + geometryGeo.h5 for one stack's QA-passing pairs."""
    import numpy as np

    from yanakie.postproc import stack as stk
    from yanakie.postproc.geometry import AoiCentreProvider, PerPixelProvider

    _guard_out(out, runs)
    df = pd.read_parquet(postproc / "catalogue.parquet")
    qa_rec = json.loads((postproc / "qa_records.json").read_text())
    passing = {k for k, v in qa_rec.items() if v["decision"] == "pass"}
    rows = df[(df.stack_id == stack_id) & (df.window == window) & df.pair_id.isin(passing)]
    if rows.empty:
        raise typer.BadParameter(f"no QA-passing pairs for {stack_id} / {window}")
    bbox = tuple({w.window_id: w for w in load_windows(configs)}[window].aoi.bbox)
    sp = {stack_id: "ascending" if "-asc-" in stack_id else "descending"}
    prov = PerPixelProvider(cache, measured, sp, fallback=None)
    centre = json.loads(measured.read_text())["centre_lonlat"]
    heads = [
        AoiCentreProvider(measured, sp).geometry(stack_id, d, *centre).heading_deg
        for d in sorted(set(rows.date_ref))
    ]
    rep = stk.build_stack(rows, runs, out, stack_id, bbox, prov, float(np.mean(heads)))
    rep["heading_spread_deg"] = float(np.ptp(heads))
    rep["qa_gate"] = "D6-v2 (qa_records.json)"
    stk.dump(out / "stack_report.json", rep)
    typer.echo(
        json.dumps({k: rep[k] for k in ("n_pairs", "extent_wsen", "reference_point")}, indent=1)
    )


@app.command("era5-probe")
def era5_probe_cmd() -> None:
    """D5: tiny CDS request to see whether ERA5 single-levels is licensed. Prints outcome only."""
    import tempfile

    import cdsapi

    try:
        c = cdsapi.Client(quiet=True, progress=False)
        with tempfile.TemporaryDirectory() as td:
            c.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "variable": "surface_pressure",
                    "year": "2020",
                    "month": "01",
                    "day": "01",
                    "time": "00:00",
                    "area": [-38.5, 146.0, -39.25, 146.5],
                    "data_format": "grib",
                },
                f"{td}/probe.grib",
            )
            size = Path(f"{td}/probe.grib").stat().st_size
        typer.echo(f"OUTCOME: accessible, downloaded {size} bytes (discarded)")
    except Exception as e:  # report class + sanitised message only
        msg = str(e).replace("\n", " ")[:300]
        typer.echo(f"OUTCOME: failed {type(e).__name__}: {msg}")
        raise typer.Exit(1) from e


@app.command("sbas")
def sbas_cmd(
    stack_dir: Annotated[Path, typer.Option(help="Dir with ifgramStack.h5 + stack_report.json")],
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
) -> None:
    """S4 rehearsal on one stack: per connected component, raw vs phase-closure-corrected SBAS."""
    from yanakie.postproc import sbas
    from yanakie.postproc import stack as stk

    rep = json.loads((stack_dir / "stack_report.json").read_text())
    qa_rec = json.loads((postproc / "qa_records.json").read_text())
    import h5py
    import numpy as np

    with h5py.File(stack_dir / "ifgramStack.h5") as f:
        pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
    sid = rep["stack_id"]
    dkey = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"  # noqa: E731
    mcoh = np.array(
        [qa_rec[f"{sid}|{dkey(a)}|{dkey(b)}"]["aoi"]["mean_coherence"] for a, b in pairs]
    )
    ref = (rep["reference_point"]["row"], rep["reference_point"]["col"])
    out: dict[str, Any] = {
        "stack_id": sid,
        "reference_point": rep["reference_point"],
        "components": [],
    }
    for k, comp in enumerate(rep["network"]["components"]):
        cs = set(comp)
        idx = [i for i, (a, b) in enumerate(pairs) if a in cs and b in cs]
        if len(idx) < 3:
            out["components"].append({"dates": comp, "skipped": "fewer than 3 pairs"})
            continue
        r = sbas.run_component(
            stack_dir / "ifgramStack.h5", stack_dir / f"comp{k}", idx, ref, mcoh[idx]
        )
        r["dates"] = [min(comp), max(comp), len(comp)]
        out["components"].append(r)
    stk.dump(stack_dir / "sbas_report.json", out)
    typer.echo(f"wrote {stack_dir / 'sbas_report.json'}")


@app.command("reunwrap")
def reunwrap_cmd(
    stack_dir: Annotated[Path, typer.Option(help="Dir with ifgramStack.h5 + sbas_report.json")],
    components: Annotated[str, typer.Option(help="Comma list of component indices")] = "0",
    workers: Annotated[int, typer.Option()] = 4,
    nlooks: Annotated[float, typer.Option()] = 4.0,
    smooth: Annotated[int, typer.Option(help="Complex boxcar window before SNAPHU (0=off)")] = 0,
    tag: Annotated[str, typer.Option(help="Suffix for output dir/report")] = "",
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
) -> None:
    """Re-unwrap band 1 with SNAPHU per component and compare with band 2 / MintPy-corrected."""
    import h5py
    import numpy as np

    from yanakie.postproc import reunwrap
    from yanakie.postproc import stack as stk

    rep = json.loads((stack_dir / "stack_report.json").read_text())
    qa_rec = json.loads((postproc / "qa_records.json").read_text())
    with h5py.File(stack_dir / "ifgramStack.h5") as f:
        pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
    sid = rep["stack_id"]
    dkey = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"  # noqa: E731
    mcoh = np.array(
        [qa_rec[f"{sid}|{dkey(a)}|{dkey(b)}"]["aoi"]["mean_coherence"] for a, b in pairs]
    )
    ref = (rep["reference_point"]["row"], rep["reference_point"]["col"])
    out: dict[str, Any] = {
        "stack_id": sid,
        "reference_point": rep["reference_point"],
        "components": {},
    }
    for k in (int(c) for c in components.split(",")):
        comp = set(rep["network"]["components"][k])
        idx = [i for i, (a, b) in enumerate(pairs) if a in comp and b in comp]
        out["components"][str(k)] = reunwrap.run_component(
            stack_dir / "ifgramStack.h5",
            stack_dir / f"comp{k}",
            stack_dir / f"reunwrap{tag}_comp{k}",
            idx,
            ref,
            mcoh[idx],
            workers=workers,
            nlooks=nlooks,
            smooth=smooth,
        )
    stk.dump(stack_dir / f"reunwrap{tag}_report.json", out)
    typer.echo(f"wrote reunwrap{tag}_report.json")


@app.command("reconcile")
def reconcile_cmd(
    stack_dir: Annotated[Path, typer.Option(help="Dir with reunwrap*_comp<k> subdirs")],
    component: Annotated[int, typer.Option()] = 0,
    tags: Annotated[
        str, typer.Option(help="Comma list of reunwrap tags ('' = SNAPHU 2-D)")
    ] = ",_b3",
) -> None:
    """Score band 2 and re-unwrapped variants, raw and with temporal integer reconciliation."""
    import h5py

    from yanakie.postproc import reconcile
    from yanakie.postproc import stack as stk
    from yanakie.postproc.sbas import _bt_days

    rep = json.loads((stack_dir / "stack_report.json").read_text())
    ref = (rep["reference_point"]["row"], rep["reference_point"]["col"])
    variants: dict[str, Any] = {}
    for i, t in enumerate(tags.split(",")):
        with h5py.File(stack_dir / f"reunwrap{t}_comp{component}" / "ifgramStack.h5") as f:
            pairs = [tuple(v.decode() for v in r) for r in f["date"][:]]
            if i == 0:
                variants["band2"] = f["unwrapPhase_band2"][:]
                coh, wrap = f["coherence"][:], f["wrapPhase"][:]
            variants[f"snaphu{t or '_2d'}"] = f["unwrapPhase"][:]
    out = reconcile.evaluate(variants, coh, wrap, pairs, ref, _bt_days(pairs))
    stk.dump(stack_dir / f"reconcile_comp{component}.json", out)
    typer.echo(json.dumps(out, indent=1))


@app.command("merge-stacks")
def merge_stacks_cmd(
    out: Annotated[Path, typer.Option(help="New postproc dir (catalogue v2 + provenance)")],
    sources: Annotated[str, typer.Option(help="Comma list of window/stack to merge")],
    new_window: Annotated[str, typer.Option()],
    new_stack: Annotated[str, typer.Option()],
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
) -> None:
    """Merge same-orbit/burst stacks of several windows into one track (new postproc dir)."""
    import shutil

    from yanakie.postproc import merge

    cat_df = pd.read_parquet(postproc / "catalogue.parquet")
    qa_rec = json.loads((postproc / "qa_records.json").read_text())
    srcs = [tuple(x.split("/", 1)) for x in sources.split(",") if x]
    wins = {w.window_id: w for w in load_windows(configs)}
    boxes = {tuple(wins[w].aoi.bbox) for w, _ in srcs}
    if len(boxes) != 1:
        raise typer.BadParameter(f"source windows have different AOI boxes: {sorted(boxes)}")
    stacks = {s.stack_id: s for w in wins.values() for s in w.stacks}
    keys = {(stacks[s].relative_orbit, stacks[s].burst_id) for _, s in srcs}
    if len(keys) != 1:
        raise typer.BadParameter(f"sources differ in relative orbit/burst: {sorted(keys)}")
    out_cat, prov = merge.merge_stacks(cat_df, qa_rec, srcs, new_window, new_stack)  # type: ignore[arg-type]
    prov["bbox"] = list(boxes.pop())
    prov["relative_orbit_burst"] = list(keys.pop())
    prov["satellites_by_source"] = {
        k: list(stacks[k.split("/")[1]].satellites) for k in prov["sources"]
    }
    out.mkdir(parents=True, exist_ok=True)
    out_cat.to_parquet(out / "catalogue.parquet")
    shutil.copy(postproc / "qa_records.json", out / "qa_records.json")
    _dump(out / "merge_provenance.json", prov)
    typer.echo(json.dumps({k: v for k, v in prov.items() if k != "pairs"}, default=str))


@app.command("fullpass")
def fullpass_cmd(
    runs: RunsDir,
    cache: Annotated[Path, typer.Option(help="Annotation XML cache dir")],
    out: Annotated[Path, typer.Option(help="Output root (not in runs/); <out>/<window>/<stack>/")],
    stack_ids: Annotated[
        str, typer.Option(help="Comma list; '' = every stack with QA-pass pairs")
    ] = "",
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    measured: Annotated[Path, typer.Option()] = Path("data/geometry_measured.json"),
    workers: Annotated[int, typer.Option()] = 6,
    block: Annotated[int, typer.Option(help="Pre-multilook / decimation block (px)")] = 5,
    force: Annotated[bool, typer.Option(help="Recompute even if inputs are unchanged")] = False,
) -> None:
    """S3+S4 full pass: 5x5 pre-multilook + SNAPHU 2-D + MintPy SBAS per stack/component."""
    import numpy as np

    from yanakie.postproc import fullpass
    from yanakie.postproc.geometry import AoiCentreProvider, PerPixelProvider

    _guard_out(out, runs)
    df = pd.read_parquet(postproc / "catalogue.parquet")
    qa_rec = json.loads((postproc / "qa_records.json").read_text())
    passing = {k for k, v in qa_rec.items() if v["decision"] == "pass"}
    df = df[df.pair_id.isin(passing)]
    wanted = [s for s in stack_ids.split(",") if s] or sorted(df.stack_id.unique())
    windows = {w.window_id: w for w in load_windows(configs)}
    centre = json.loads(measured.read_text())["centre_lonlat"]
    summary = {}
    for sid in wanted:
        for win in sorted(df[df.stack_id == sid].window.unique()):
            rows = df[(df.stack_id == sid) & (df.window == win)]
            if win in windows:
                bbox = tuple(windows[win].aoi.bbox)
            else:
                bbox = tuple(json.loads((postproc / "merge_provenance.json").read_text())["bbox"])
            sp = {sid: "ascending" if "-asc-" in sid else "descending"}
            prov = PerPixelProvider(cache, measured, sp, fallback=None)
            heads = [
                AoiCentreProvider(measured, sp).geometry(sid, d, *centre).heading_deg
                for d in sorted(set(rows.date_ref))
            ]
            first = qa_rec[rows.pair_id.iloc[0]]
            rep = fullpass.run_track(
                rows,
                runs,
                out / win / sid,
                sid,
                bbox,
                prov,
                float(np.mean(heads)),
                {"gate": first.get("provenance"), "region": first.get("region")},
                workers=workers,
                block=block,
                force=force,
            )
            summary[f"{win}/{sid}"] = {
                "status": rep["status"],
                "n_pairs": rep["n_pairs"],
                "components": rep["network"]["component_sizes_dates"],
                "gate": rep.get("gate_summary"),
                "total_wall_s": rep["total_wall_s"],
            }
            typer.echo(f"{win}/{sid}: {summary[f'{win}/{sid}']}")
    _dump(out / "fullpass_summary.json", summary)


@app.command("s4b")
def s4b_cmd(
    track: Annotated[Path, typer.Option(help="Fullpass stack dir containing report.json")],
    tcoh: Annotated[float, typer.Option(help="Temporal coherence mask threshold")] = 0.7,
    n_cv: Annotated[int, typer.Option(help="Pixels sampled for frac cross-validation")] = 150,
) -> None:
    """S4b prototype: LOESS + annual harmonics per inverted component (diagnostic only)."""
    import h5py

    from yanakie.postproc import decompose

    rep = json.loads((track / "report.json").read_text())
    summary = {}
    for k, comp in sorted(rep["components"].items()):
        cdir = track / f"comp{k}"
        if not comp.get("inverted") or not (cdir / "timeseries.h5").exists():
            summary[k] = {"status": "not_inverted"}
            continue
        with h5py.File(cdir / "timeseries.h5") as f:
            ts = f["timeseries"][:]
            dates = [d.decode() for d in f["date"][:]]
        with h5py.File(cdir / "temporalCoherence.h5") as f:
            mask = f["temporalCoherence"][:] >= tcoh
        res = decompose.run_component(ts, dates, mask, bool(comp["gate"]["rate_usable"]), n_cv=n_cv)
        if res["status"] == "computed":
            with h5py.File(cdir / "s4b_decomposition.h5", "w") as f:
                for name, arr in res["products"].items():
                    f[name] = arr
            res["provenance"]["tcoh_mask_min"] = tcoh
            res["provenance"]["gate_status"] = comp["gate"]["status"]
            summary[k] = res["provenance"]
        else:
            summary[k] = res
        typer.echo(f"comp{k}: {json.dumps(summary[k])[:400]}")
    _dump(track / "s4b_report.json", summary)


@app.command("s5")
def s5_cmd(
    track: Annotated[Path, typer.Option(help="Fullpass stack dir containing report.json")],
    runs: RunsDir,
    weather_dir: Annotated[Path, typer.Option()] = Path("~/.cache/yanakie/era5"),
    dem_cache: Annotated[Path, typer.Option()] = Path("~/.cache/yanakie/dem"),
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
    workers: Annotated[int, typer.Option(help="Concurrent CDS requests")] = 4,
    components: Annotated[str, typer.Option(help="Comma list of component ids; '' = all")] = "",
) -> None:
    """S5: ERA5 tropospheric correction (pyaps3) per inverted component; keeps both series."""
    from yanakie.postproc import tropo

    weather_dir, dem_cache = weather_dir.expanduser(), dem_cache.expanduser()
    _guard_out(track, runs)
    rep = json.loads((track / "report.json").read_text())
    df = pd.read_parquet(postproc / "catalogue.parquet")
    df = df[(df.stack_id == rep["stack_id"]) & (df.window == rep["window"])]
    want = {c for c in components.split(",") if c}
    summary = {}
    for k, comp in sorted(rep["components"].items()):
        if want and k not in want:
            continue
        if not comp.get("inverted"):
            summary[k] = {"status": "not_inverted"}
            continue
        rows = df[df.pair_id.isin(comp["pair_ids"])]
        res = tropo.run_component(track, k, rows, weather_dir, dem_cache, workers=workers)
        if res["status"] == "computed":
            res["quality_flag"] = tropo.quality_flag(res["stats"])
        summary[k] = res
        typer.echo(f"comp{k}: {json.dumps(res)[:500]}")
    _dump(track / "s5_report.json", summary)


@app.command("s6")
def s6_cmd(
    fullpass: Annotated[Path, typer.Option(help="Fullpass output root")],
    runs: RunsDir,
    out: Annotated[Path, typer.Option(help="Export root (outside runs/)")],
    postproc: Annotated[Path, typer.Option()] = Path("data/postproc"),
    configs: CfgDir = Path("configs"),
    min_tcoh: Annotated[float, typer.Option(help="Min temporal coherence for a point")] = 0.7,
    use_tropo: Annotated[
        bool, typer.Option(help="Export the S5-corrected series if present")
    ] = True,
) -> None:
    """S6: DESIGN-00 6.1/6.2 exports per component (rate_usable only) + round-trip via core."""
    from yanakie.postproc import export

    _guard_out(out, runs)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(postproc / "catalogue.parquet")
    sats = {s.stack_id: list(s.satellites) for w in load_windows(configs) for s in w.stacks}
    manifest: dict[str, Any] = {"components": [], "connection_reports": {}}
    for rp in sorted(fullpass.glob("*/*/report.json")):
        rep = json.loads(rp.read_text())
        rows = df[(df.stack_id == rep["stack_id"]) & (df.window == rep["window"])]
        sec = tropo_secs(rows)
        for k, comp in sorted(rep["components"].items()):
            if not comp.get("inverted"):
                manifest["components"].append(
                    {"stack_id": rep["stack_id"], "window": rep["window"], "component": k,
                     "status": "not_exported", "why": "not inverted"}
                )  # fmt: skip
                continue
            res = export.export_component(
                rp.parent, k, out, sec, sats[rep["stack_id"]], min_tcoh, use_tropo
            )
            res["window"] = rep["window"]
            manifest["components"].append(res)
            typer.echo(f"{rep['window']}/{rep['stack_id']}/comp{k}: {res['status']}")
    for w in sorted({m["window"] for m in manifest["components"]}):
        n = sum(m.get("n_points", 0) for m in manifest["components"] if m["window"] == w)
        manifest["connection_reports"][w] = export.connection_report(n)
    _dump(out / "s6_manifest.json", manifest)


def tropo_secs(rows: Any) -> dict[str, float]:
    """Per-date UTC seconds-of-day from burst timestamps (see tropo.acquisition_utc)."""
    from yanakie.postproc import tropo

    return tropo.acquisition_utc(rows)


@app.command("s7")
def s7_cmd(
    s6_dir: Annotated[Path, typer.Option(help="Output root of `s6`")],
    fullpass: Annotated[Path, typer.Option(help="Fullpass output root")],
    runs: RunsDir,
    out: Annotated[Path, typer.Option(help="Grid output root (outside runs/)")],
    cell_m: Annotated[float, typer.Option(help="Grid cell (m, EPSG:7855)")] = 100.0,
    max_gap_m: Annotated[
        float, typer.Option(help="Mask cells farther than this from a point")
    ] = 300.0,
) -> None:
    """S7: asc+desc fusion check (empty-but-loud) and NN gridding with ê for exported components."""
    from yanakie.postproc import grid

    _guard_out(out, runs)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((s6_dir / "s6_manifest.json").read_text())
    comps, results = [], []
    for m in man["components"]:
        pass_dir = "ascending" if "asc" in m["stack_id"] else "descending"
        rep = json.loads((fullpass / m["window"] / m["stack_id"] / "report.json").read_text())
        c = rep["components"][m["component"]]
        first, last = c["dates_first_last"]
        comps.append(
            {"id": f"{m['window']}/{m['stack_id']}/comp{m['component']}",
             "pass_direction": pass_dir, "rate_usable": bool(m.get("rate_usable", False)),
             "first": first, "last": last}
        )  # fmt: skip
        if m["status"] != "exported":
            continue
        res = grid.grid_component(
            Path(m["out_dir"]), fullpass / m["window"] / m["stack_id"], m["component"],
            out / Path(m["out_dir"]).name, cell_m, max_gap_m,
        )  # fmt: skip
        results.append({"component": comps[-1]["id"], **res})
        typer.echo(f"{comps[-1]['id']}: {res['n_cells_valid']}/{res['n_cells']} cells")
    fus = grid.fusion_status(comps)
    typer.echo(f"fusion: {fus['status']} ({fus.get('reason', '')})")
    _dump(out / "s7_manifest.json", {"fusion": fus, "grids": results})
