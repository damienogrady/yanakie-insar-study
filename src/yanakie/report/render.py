"""Single ``report`` command: renders every figure/table that has data, flags the rest."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from yanakie.provenance import ProvenanceManifest
from yanakie.report import figures as F
from yanakie.report.tables import gap_structure_table, limitations_table, to_markdown
from yanakie.report.values import Registry, fill, find_bare_numbers

TEMPLATE = Path(__file__).parent / "templates" / "report.md"


@dataclass
class ReportStatus:
    """What rendered and what is pending (DESIGN-A §6.2)."""

    rendered: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)


def render_report(
    out_dir: Path,
    reg: Registry,
    inv: pd.DataFrame | None,
    manifest: ProvenanceManifest,
    windows: list | None = None,
) -> ReportStatus:
    """Render all possible figures, fill the template, write ``report.md`` and a status file."""
    fig_dir = out_dir / "figures"
    st = ReportStatus()
    bare = find_bare_numbers(TEMPLATE.read_text())
    if bare:
        raise ValueError(f"template contains unsourced numbers: {bare}")

    lit = {
        "Subsidence zone (exceeds)": (
            reg.get("ng2015.yanakie_subsidence_los").value,
            "Ng 2015 Area E",
        ),
        "Promontory uplift (up to)": (reg.get("ng2015.prom_uplift").value, "Ng 2015 Area E"),
    }
    F.fig_literature_baseline(
        lit,
        fig_dir / "F2_baseline.png",
        F.Caption(
            "F2 Published baseline.",
            "ALOS PALSAR (L-band)",
            "ascending (Ng 2015)",
            "2006-12 to 2011-02",
            "not stated by source",
            "Source: Ng et al. (2015).",
        ),
    )
    st.rendered.append("F2")
    F.fig_geometry_concept(
        fig_dir / "F3_geometry.png",
        F.Caption(
            "F3 LOS geometry concept.",
            "Sentinel-1 (illustrative)",
            "asc o126 / desc o45",
            "n/a (concept)",
            "n/a",
            "Illustrative geometry; core sign conventions.",
        ),
    )
    st.rendered.append("F3")
    gap_md = "*[PENDING: catalogue not available]*"
    if inv is not None:
        inv = inv[inv["aoi"].str.split(",").map(lambda a: "yanakie_prom" in a)]
    if inv is not None and len(inv):
        F.fig_coverage_timeline(
            inv,
            fig_dir / "F_coverage.png",
            F.Caption(
                "Catalogue coverage.",
                "Sentinel-1 IW SLC",
                "asc o126 / desc o45",
                f"{inv['date'].min()} to {inv['date'].max()}",
                "n/a",
                "Deduplicated, _1SDV_ only (own catalogue).",
            ),
        )
        st.rendered.append("F_coverage")
        if windows:
            F.fig_acquisition_calendar(
                inv,
                windows,
                fig_dir / "F_calendar.png",
                F.Caption(
                    "Acquisition calendar per window and stack.",
                    "Sentinel-1 IW SLC",
                    "asc o126 / desc o45",
                    f"{inv['date'].min()} to {inv['date'].max()}",
                    "n/a",
                    "Own catalogue; gaps shaded.",
                ),
            )
            st.rendered.append("F_calendar")
            gt = to_markdown(gap_structure_table(inv, windows))
            (out_dir / "T1_gap_structure.md").write_text(gt + "\n")
            gap_md = gt
    for f in ("F1", "F4", "F5", "F6", "F7", "F8"):
        st.pending.append(f"{f}: needs processed results/data")

    t1 = to_markdown(limitations_table())
    (out_dir / "T1_limitations.md").write_text(t1 + "\n")
    st.rendered.append("T1")
    text, pend = fill(
        TEMPLATE.read_text().replace("{{table:T1}}", t1).replace("{{table:T1_gaps}}", gap_md), reg
    )
    st.pending += [f"value {k}" for k in pend]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(text)
    (out_dir / "STATUS.md").write_text(
        "# Report status\n\nRendered: "
        + ", ".join(st.rendered)
        + "\n\nPending:\n"
        + "\n".join(f"- {p}" for p in st.pending)
        + "\n"
    )
    manifest.add(
        step="report",
        mode="analysis",
        dataset="report",
        processing_version="template v0",
        parameters={"rendered": st.rendered, "pending": st.pending},
        notes="Literature values from data/literature_values.yaml; results pending.",
    )
    return st
