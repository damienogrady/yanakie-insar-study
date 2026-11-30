"""Table builder: T1 limitations & mitigations (DESIGN-A §3 item 6, §2, §9)."""

from __future__ import annotations

import pandas as pd

from yanakie.catalogue.pairs import window_coverage
from yanakie.config import WindowConfig

T1_ROWS = [
    (
        "Ascending acquisition gap",
        "Hard gap in ascending Sentinel-1 coverage between S1B's end and S1C's start "
        "(extent taken from our catalogue output, see coverage table).",
        "Two separate 2D snapshots bridged by the continuous descending LOS record; "
        "never presented as a seamless dual-geometry record.",
    ),
    (
        "Descending record is not gap-free over the AOI",
        "Our catalogue shows multi-month holes in the descending granules intersecting the "
        "search box; epochs are counted from the catalogue, not assumed 12-day.",
        "Pair networks built only from catalogued epochs; gaps stated in the report.",
    ),
    (
        "Vegetated Wilsons Promontory",
        "Dense forest decorrelates at C-band; the L-band uplift of Ng et al. is probably out of reach.",
        "Coherence triage; report what is measurable and why the rest is not.",
    ),
    (
        "Unwrapping errors at the deformation zone",
        "High rates with 12-day C-band pairs risk phase-unwrapping failure.",
        "Longer-baseline branch network; unwrapping-quality masks inspected before use; "
        "failures reported as findings.",
    ),
    (
        "Seasonal coherence loss on farmland",
        "Wet-season coherence collapse over Yanakie farmland.",
        "Coherence time-series triage before committing any pair network.",
    ),
    (
        "Reference frame",
        "No CORS on the isthmus; connection to a terrestrial frame is only claimed when the "
        "core library's connection report supports it.",
        "Frame label is whatever the connection report allows, otherwise local-relative.",
    ),
    (
        "North component",
        "2D decomposition sets north to zero (about 10% induced error allowed).",
        "Leakage coefficients reported with every 2D product.",
    ),
    (
        "No in-AOI ground truth",
        "No independent validation data exist inside the AOI.",
        "Internal consistency + plausibility checks; the uncertainty budget is the validation headline.",
    ),
    (
        "Atmosphere",
        "ERA5 correction (pyaps3) reduces but does not remove tropospheric noise.",
        "Residual noise estimated on stable terrain and propagated into every rate's sigma.",
    ),
]


def limitations_table() -> pd.DataFrame:
    """T1 as a DataFrame."""
    return pd.DataFrame(T1_ROWS, columns=["Limitation", "What it means", "Mitigation"])


def to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def gap_structure_table(inv: pd.DataFrame, windows: list[WindowConfig]) -> pd.DataFrame:
    """Per-window, per-stack acquisition gap structure, computed from our own catalogue."""
    rows = []
    for w in windows:
        for c in window_coverage(inv, w):
            gaps = "; ".join(f"{d} (+{g} d)" for d, g in c.gaps_over_days) or "none over 24 d"
            rows.append(
                (
                    w.window_id,
                    c.stack_id,
                    c.n_granules,
                    c.n_epochs,
                    c.first,
                    c.last,
                    c.max_gap_days,
                    gaps,
                )
            )
    cols = [
        "Window",
        "Stack",
        "Granules",
        "Epochs",
        "First",
        "Last",
        "Max gap (d)",
        "Gaps over 24 d (resume date, length)",
    ]
    return pd.DataFrame(rows, columns=cols)
