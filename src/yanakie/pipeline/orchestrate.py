"""Window processing orchestration: dry-run by default, live gated (DESIGN-A §4.3, §8)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from yanakie.catalogue.pairs import select_stack, window_pairs
from yanakie.config import WindowConfig
from yanakie.pipeline.credentials import require_cdse
from yanakie.pipeline.openeo_graphs import (
    UDP_NAMESPACE,
    GraphError,
    build_interferogram_arguments,
    build_probe_arguments,
    build_process_graph,
)
from yanakie.provenance import InputRecord, ProvenanceManifest


def dry_run(
    window: WindowConfig,
    inv: pd.DataFrame,
    out_dir: Path,
    manifest: ProvenanceManifest,
    *,
    probe: bool = True,
    allow_unset_burst: bool = False,
) -> dict[str, Path]:
    """Write process graphs (no network) and log them to the manifest.

    With ``probe`` only the single-pair cost/quality probe graph per stack is written.
    ``allow_unset_burst`` writes a clearly-flagged *template* when burst ids are not yet fixed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = window_pairs(inv, window)
    written: dict[str, Path] = {}
    for stack in window.stacks:
        sp = pairs[stack.stack_id]
        try:
            build = build_probe_arguments if probe else None
            args = (
                build(stack, sp, window)
                if build
                else build_interferogram_arguments(stack, sp, window)
            )
            status = "ready"
        except GraphError as exc:
            if not allow_unset_burst:
                raise
            args = {
                "InSAR_pairs": [list(p) for p in (sp[:1] if probe else sp)],
                "burst_id": None,
                "sub_swath": None,
                "polarization": window.polarization,
            }
            status = f"TEMPLATE-NOT-SUBMITTABLE: {exc}"
        doc = {
            "status": status,
            "window_id": window.window_id,
            "stack_id": stack.stack_id,
            "n_pairs": len(args["InSAR_pairs"]),
            "process_graph": build_process_graph(args),
        }
        p = out_dir / f"{window.window_id}__{stack.stack_id}__{'probe' if probe else 'full'}.json"
        p.write_text(json.dumps(doc, indent=2) + "\n")
        written[stack.stack_id] = p
        manifest.add(
            step="openeo-graph",
            mode="dry-run",
            dataset=f"{window.window_id}/{stack.stack_id}",
            processing_version="sentinel1_sar_interferogram (APEx catalogue UDP)",
            epoch_start=str(stack.start),
            epoch_end=str(stack.end),
            reference_frame="local-relative",
            parameters={
                "probe": probe,
                "status": status,
                "n_epochs_available": int(
                    select_stack(inv, stack, window.aoi.name)["date"].nunique()
                ),
            },
            inputs=[InputRecord(name="udp", source=UDP_NAMESPACE)],
            outputs=[InputRecord(name=p.name, path=str(p))],
            notes="No job submitted.",
        )
    return written


def submit_live(window: WindowConfig, *, env: dict[str, str] | None = None) -> None:
    """Live submission. Gated: needs CDSE credentials AND the owner's go/no-go (§8.3)."""
    require_cdse(env)
    raise NotImplementedError(
        "Live openEO orchestration is intentionally not implemented: DESIGN-A §8.3 reserves the "
        "go/no-go to the owner and requires burst confirmation + cost probe first "
        f"(window {window.window_id})."
    )
