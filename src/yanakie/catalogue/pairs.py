"""Window selection, coverage statistics and pair-list generation (DESIGN-A §4.3 step 1)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from yanakie.config import PairNetwork, StackSpec, WindowConfig


def select_stack(inv: pd.DataFrame, stack: StackSpec, aoi: str | None = None) -> pd.DataFrame:
    """Rows belonging to one stack (orbit, direction, satellites, dates), optionally in an AOI."""
    start = pd.Timestamp(stack.start, tz="UTC")
    end = pd.Timestamp(stack.end, tz="UTC") + pd.Timedelta(days=1)
    m = (
        (inv["orbit_direction"] == stack.direction)
        & (inv["relative_orbit"] == stack.relative_orbit)
        & inv["satellite"].isin(stack.satellites)
        & (inv["datetime_utc"] >= start)
        & (inv["datetime_utc"] < end)
    )
    if aoi is not None:
        m &= inv["aoi"].str.split(",").map(lambda a: aoi in a)
    return inv[m]


@dataclass(frozen=True)
class StackCoverage:
    """Empirical coverage of a stack, from our own catalogue (DESIGN-A §6.7)."""

    stack_id: str
    n_granules: int
    n_epochs: int
    first: str | None
    last: str | None
    median_gap_days: float | None
    max_gap_days: float | None
    gaps_over_days: list[tuple[str, int]]
    slices: dict[int, int]
    satellites: dict[str, int]


def coverage(sel: pd.DataFrame, stack_id: str, gap_threshold_days: int = 24) -> StackCoverage:
    """Summarise a stack selection, listing every gap longer than ``gap_threshold_days``."""
    if sel.empty:
        return StackCoverage(stack_id, 0, 0, None, None, None, None, [], {}, {})
    epochs = sorted(pd.to_datetime(sel["date"].unique()))
    gaps = pd.Series(epochs).diff().dt.days.dropna()
    long = [
        (epochs[i + 1].strftime("%Y-%m-%d"), int(g))
        for i, g in enumerate(gaps.tolist())
        if g > gap_threshold_days
    ]
    return StackCoverage(
        stack_id=stack_id,
        n_granules=len(sel),
        n_epochs=len(epochs),
        first=epochs[0].strftime("%Y-%m-%d"),
        last=epochs[-1].strftime("%Y-%m-%d"),
        median_gap_days=float(gaps.median()) if len(gaps) else None,
        max_gap_days=float(gaps.max()) if len(gaps) else None,
        gaps_over_days=long,
        slices={int(k): int(v) for k, v in sel["slice_number"].value_counts().sort_index().items()},
        satellites={str(k): int(v) for k, v in sel["satellite"].value_counts().items()},
    )


def window_coverage(inv: pd.DataFrame, window: WindowConfig) -> list[StackCoverage]:
    """Coverage for every stack of a window."""
    return [coverage(select_stack(inv, s, window.aoi.name), s.stack_id) for s in window.stacks]


def generate_pairs(epochs: list[str], net: PairNetwork) -> list[tuple[str, str]]:
    """Small-baseline pair list over sorted ISO-date epochs.

    Each epoch links to its next ``nearest_neighbours`` epochs within the temporal-baseline
    limit; an optional long-baseline branch adds epoch pairs spanning up to that limit
    (two-step stride) for unwrapping-failure robustness. Truncation to ``max_pairs`` keeps the
    shortest baselines first. Output is a *proposal*: nothing is committed before cost probing.
    """
    ts = [pd.Timestamp(e) for e in sorted(set(epochs))]
    pairs: set[tuple[int, int]] = set()
    for i, ti in enumerate(ts):
        linked = 0
        for j in range(i + 1, len(ts)):
            if (
                ts[j] - ti
            ).days > net.max_temporal_baseline_days or linked >= net.nearest_neighbours:
                break
            pairs.add((i, j))
            linked += 1
        if net.long_baseline_branch_days:
            for j in range(i + 1, len(ts)):
                d = (ts[j] - ti).days
                if d > net.long_baseline_branch_days:
                    break
                if d > net.max_temporal_baseline_days and (j - i) % 4 == 0:
                    pairs.add((i, j))
    ordered = sorted(pairs, key=lambda p: ((ts[p[1]] - ts[p[0]]).days, p))
    if net.max_pairs is not None:
        ordered = ordered[: net.max_pairs]
    ordered.sort()
    return [(ts[i].strftime("%Y-%m-%d"), ts[j].strftime("%Y-%m-%d")) for i, j in ordered]


def window_pairs(inv: pd.DataFrame, window: WindowConfig) -> dict[str, list[tuple[str, str]]]:
    """Proposed pair lists per stack of a window."""
    return {
        s.stack_id: generate_pairs(
            select_stack(inv, s, window.aoi.name)["date"].unique().tolist(), window.pairs
        )
        for s in window.stacks
    }


def dual_geometry_coincidence(
    asc: pd.DataFrame, desc: pd.DataFrame, max_days: int = 6
) -> list[tuple[str, str, int]]:
    """Ascending/descending epoch pairs closer than ``max_days`` (2D decomposition support)."""
    out = []
    d_ts = [pd.Timestamp(x) for x in sorted(desc["date"].unique())]
    for a in sorted(asc["date"].unique()):
        ta = pd.Timestamp(a)
        best = min(d_ts, key=lambda t: abs((t - ta).days), default=None)
        if best is not None and abs((best - ta).days) <= max_days:
            out.append((a, best.strftime("%Y-%m-%d"), abs((best - ta).days)))
    return out
