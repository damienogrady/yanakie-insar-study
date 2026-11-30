"""Inventory ingest: dedupe, IW filter, slice-era normalisation (DESIGN-A §4.2, §8.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REQUIRED = (
    "granule",
    "datetime_utc",
    "satellite",
    "orbit_direction",
    "relative_orbit",
    "slice_number",
    "absolute_orbit",
    "aoi",
)
IW_DUAL_POL = "_1SDV_"

# ESA slice numbering for the same ground strip drifted between early (2016) and later
# granules. We never rewrite `slice_number`; we add `slice_era` and `epoch_id` so downstream
# code can group by acquisition epoch without trusting slice indices. Whether e.g. 2016
# slices 10/11/12 map onto the later slice 13/14 frames needs burst-level confirmation.
LEGACY_SLICE_END = pd.Timestamp("2016-12-01", tz="UTC")


@dataclass(frozen=True)
class IngestReport:
    """Row accounting for one ingest; printed with every catalogue claim."""

    sources: tuple[str, ...]
    raw_rows: int
    duplicates_dropped: int
    non_iw_dropped: int
    kept: int
    notes: list[str] = field(default_factory=list)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def load_inventory(paths: list[str | Path]) -> tuple[pd.DataFrame, IngestReport]:
    """Load raw inventory CSVs; dedupe on ``granule`` and keep only ``_1SDV_`` (IW dual-pol).

    Returns a frame with parsed UTC ``datetime_utc``, integer ``slice_number``, and the added
    columns ``date`` (UTC date), ``slice_era`` and ``epoch_id``.
    """
    paths = [Path(p) for p in paths]
    raw = pd.concat([_read(p) for p in paths], ignore_index=True)
    raw_rows = len(raw)
    # The same granule can appear in several AOI files; keep the first, record all AOIs.
    aois = raw.groupby("granule")["aoi"].agg(lambda s: ",".join(sorted(set(s))))
    df = raw.drop_duplicates("granule").copy()
    dups = raw_rows - len(df)
    df["aoi"] = df["granule"].map(aois)
    iw = df["granule"].str.contains(IW_DUAL_POL, regex=False)
    non_iw = int((~iw).sum())
    df = df[iw].copy()
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True, format="ISO8601")
    df["slice_number"] = df["slice_number"].astype(int)
    df["relative_orbit"] = df["relative_orbit"].astype(int)
    df["orbit_direction"] = df["orbit_direction"].str.upper()
    df["date"] = df["datetime_utc"].dt.strftime("%Y-%m-%d")
    df["slice_era"] = (df["datetime_utc"] < LEGACY_SLICE_END).map(
        {True: "legacy", False: "current"}
    )
    df["epoch_id"] = (
        df["orbit_direction"].str[:4] + "-o" + df["relative_orbit"].astype(str) + "-" + df["date"]
    )
    df = df.sort_values("datetime_utc").reset_index(drop=True)
    notes = []
    if (df["slice_era"] == "legacy").any():
        sl = sorted(int(x) for x in df.loc[df["slice_era"] == "legacy", "slice_number"].unique())
        notes.append(f"legacy-era slice numbers {sl}: not renamed; epoch_id groups by date")
    rep = IngestReport(
        sources=tuple(str(p) for p in paths),
        raw_rows=raw_rows,
        duplicates_dropped=dups,
        non_iw_dropped=non_iw,
        kept=len(df),
        notes=notes,
    )
    return df, rep
