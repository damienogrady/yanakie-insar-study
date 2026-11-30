"""``yanakie`` command line: catalogue, pairs, process, analyse, report (DESIGN-A §5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from yanakie.catalogue.inventory import load_inventory
from yanakie.catalogue.pairs import window_coverage, window_pairs
from yanakie.config import load_windows
from yanakie.pipeline import orchestrate
from yanakie.pipeline.credentials import CredentialsRequired
from yanakie.postproc.cli import app as postproc_app
from yanakie.provenance import InputRecord, ProvenanceManifest, sha256_file
from yanakie.report.render import render_report
from yanakie.report.values import Registry

app = typer.Typer(no_args_is_help=True, help="Yanakie Isthmus ground-motion study pipeline.")

app.add_typer(postproc_app, name="postproc")

InvDir = Annotated[Path, typer.Option(help="Directory of raw inventory CSVs")]
CfgDir = Annotated[Path, typer.Option(help="Directory of window YAML configs")]
OutDir = Annotated[Path, typer.Option(help="Output directory")]


def _inventory(inv_dir: Path):
    files = sorted(inv_dir.glob("*_slc_granules.csv"))
    if not files:
        raise typer.BadParameter(f"no *_slc_granules.csv in {inv_dir}")
    return load_inventory(list(files)), files


@app.command()
def catalogue(
    inventory: InvDir = Path("data/inventory"),
    configs: CfgDir = Path("configs"),
    out: OutDir = Path("runs/catalogue"),
) -> None:
    """Ingest the inventory and print/write empirical per-window coverage."""
    (inv, rep), files = _inventory(inventory)
    typer.echo(
        f"rows={rep.raw_rows} dup_dropped={rep.duplicates_dropped} "
        f"non_IW_dropped={rep.non_iw_dropped} kept={rep.kept}"
    )
    for n in rep.notes:
        typer.echo(f"note: {n}")
    doc = {}
    for w in load_windows(configs):
        cov = window_coverage(inv, w)
        doc[w.window_id] = [c.__dict__ for c in cov]
        for c in cov:
            typer.echo(
                f"{w.window_id}/{c.stack_id}: granules={c.n_granules} epochs={c.n_epochs} "
                f"{c.first}..{c.last} max_gap_d={c.max_gap_days} sats={c.satellites}"
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(doc, indent=2, default=str) + "\n")
    inv.to_csv(out / "inventory_clean.csv", index=False)
    m = ProvenanceManifest.new("catalogue")
    m.add(
        step="catalogue",
        mode="analysis",
        dataset="s1-inventory",
        processing_version="yanakie.catalogue v0",
        inputs=[InputRecord(name=f.name, path=str(f), sha256=sha256_file(f)) for f in files],
        parameters=rep.__dict__ | {"sources": list(rep.sources)},
    )
    m.save(out / "manifest.json")


@app.command()
def pairs(
    window: Annotated[str, typer.Argument(help="window_id")],
    inventory: InvDir = Path("data/inventory"),
    configs: CfgDir = Path("configs"),
    out: OutDir = Path("runs/pairs"),
) -> None:
    """Propose a pair list for a window. A proposal only: not committed before cost probing."""
    (inv, _), _files = _inventory(inventory)
    w = next((x for x in load_windows(configs) if x.window_id == window), None)
    if w is None:
        raise typer.BadParameter(f"unknown window {window}")
    res = window_pairs(inv, w)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{window}.json").write_text(json.dumps({"committed": False, "pairs": res}, indent=1))
    for sid, p in res.items():
        typer.echo(f"{sid}: {len(p)} proposed pairs (NOT committed)")


@app.command()
def process(
    window: Annotated[str, typer.Argument(help="window_id")],
    inventory: InvDir = Path("data/inventory"),
    configs: CfgDir = Path("configs"),
    out: OutDir = Path("runs/process"),
    live: Annotated[
        bool, typer.Option(help="Submit to CDSE (needs credentials + owner go)")
    ] = False,
    full: Annotated[bool, typer.Option(help="Full network instead of the one-pair probe")] = False,
) -> None:
    """Write openEO process graphs (dry-run, default) or fail clearly if live is requested."""
    (inv, _), _files = _inventory(inventory)
    w = next((x for x in load_windows(configs) if x.window_id == window), None)
    if w is None:
        raise typer.BadParameter(f"unknown window {window}")
    if live:
        try:
            orchestrate.submit_live(w)
        except CredentialsRequired as exc:
            typer.echo(f"BLOCKED: {exc}", err=True)
            raise typer.Exit(3) from exc
        except NotImplementedError as exc:
            typer.echo(f"BLOCKED: {exc}", err=True)
            raise typer.Exit(4) from exc
    m = ProvenanceManifest.new(f"process-{window}")
    written = orchestrate.dry_run(w, inv, out, m, probe=not full, allow_unset_burst=True)
    m.save(out / f"{window}.manifest.json")
    for sid, p in written.items():
        typer.echo(f"{sid}: {p}")


@app.command()
def analyse(
    window: Annotated[str, typer.Argument(help="window_id")],
    products: Annotated[Path, typer.Option(help="Directory of processed products")] = Path(
        "runs/products"
    ),
) -> None:
    """Run frame connection / 2D fusion / gridding on processed products (none exist yet)."""
    d = products / window
    if not d.is_dir():
        typer.echo(
            f"No processed products at {d}. Live openEO/MintPy processing has not been run "
            "(needs CDSE + ERA5 credentials); nothing to analyse. No result fabricated.",
            err=True,
        )
        raise typer.Exit(2)
    typer.echo(f"products found at {d}: analysis driver awaits real product layout (BUILD-LOG)")


@app.command()
def report(
    out: OutDir = Path("reports/build"),
    inventory: InvDir = Path("data/inventory"),
) -> None:
    """Render all figures/tables that have data; results not yet processed show as PENDING."""
    (inv, _), _files = _inventory(inventory)
    m = ProvenanceManifest.new("report")
    st = render_report(out, Registry.with_literature(), inv, m, load_windows(Path("configs")))
    m.save(out / "manifest.json")
    typer.echo(f"rendered: {st.rendered}")
    typer.echo(f"pending: {len(st.pending)} item(s); see {out / 'STATUS.md'}")


if __name__ == "__main__":
    app()
