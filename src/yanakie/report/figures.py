"""Figure factory F1-F8 (matplotlib, colourblind-safe). Captions carry sensor/track/epoch/frame.

Figures that need processed results refuse to render without data (``NoDataError``); demo
renders from synthetic inputs carry an unmissable SYNTHETIC watermark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from insar_geodesy_core.geometry import los_unit_vector  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from yanakie.analysis.grids import MapGrid  # noqa: E402

CB = {"desc": "#0072B2", "asc": "#D55E00", "grey": "#666666", "green": "#009E73"}
DIVERGING = "RdBu"  # colourblind-safe diverging map


class NoDataError(RuntimeError):
    """The figure needs processed results that do not exist yet."""


@dataclass(frozen=True)
class Caption:
    """Every caption states sensor, track, epoch and reference frame (DESIGN-A §3)."""

    title: str
    sensor: str
    track: str
    epoch: str
    reference_frame: str
    provenance: str = ""

    def text(self) -> str:
        """Single-line caption."""
        return (
            f"{self.title} Sensor: {self.sensor}; track: {self.track}; epoch: {self.epoch}; "
            f"frame: {self.reference_frame}. {self.provenance}".strip()
        )


def _watermark(ax: plt.Axes, synthetic: bool) -> None:
    if synthetic:
        ax.text(
            0.5,
            0.5,
            "SYNTHETIC — NOT RESULTS",
            transform=ax.transAxes,
            ha="center",
            va="center",
            rotation=30,
            fontsize=22,
            color="red",
            alpha=0.35,
            weight="bold",
        )


def _save(fig: plt.Figure, out: Path, cap: Caption) -> Path:
    fig.text(0.01, 0.005, cap.text(), fontsize=6, ha="left", va="bottom", wrap=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out.with_suffix(".caption.txt").write_text(cap.text() + "\n")
    return out


def fig_rate_map(
    grid: MapGrid | None,
    out: Path,
    cap: Caption,
    *,
    label: str = "Rate (mm/yr)",
    synthetic: bool = False,
    vlim: float | None = None,
) -> Path:
    """F1/F4/F5-style rate map with an uncertainty panel (hatching where sigma is large)."""
    if grid is None:
        raise NoDataError("rate map needs a MapGrid from a processed window")
    v = vlim or float(np.nanmax(np.abs(grid.value)))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    ext = (grid.lon.min(), grid.lon.max(), grid.lat.min(), grid.lat.max())
    im = axs[0].imshow(grid.value, origin="lower", extent=ext, cmap=DIVERGING, vmin=-v, vmax=v)
    fig.colorbar(im, ax=axs[0], label=label)
    im2 = axs[1].imshow(grid.interp_sigma, origin="lower", extent=ext, cmap="viridis")
    fig.colorbar(im2, ax=axs[1], label="NN interpolation 1σ (mm/yr)")
    thr = np.nanpercentile(grid.interp_sigma, 90)
    axs[0].contourf(
        grid.lon, grid.lat, grid.interp_sigma, levels=[thr, np.inf], colors="none", hatches=["///"]
    )
    axs[0].set_title("Rate (hatched: highest-uncertainty decile)")
    axs[1].set_title("Interpolation uncertainty")
    for ax in axs:
        ax.set_xlabel("Longitude (°E)")
        _watermark(ax, synthetic)
    axs[0].set_ylabel("Latitude (°)")
    return _save(fig, out, cap)


def fig_timeseries(
    t: NDArray, disp: NDArray, sigma: NDArray, out: Path, cap: Caption, *, synthetic: bool = False
) -> Path:
    """F7-style LOS time series with a 1σ band (positive = toward satellite)."""
    if len(t) == 0:
        raise NoDataError("no time series")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.fill_between(t, disp - sigma, disp + sigma, color=CB["desc"], alpha=0.25, label="1σ")
    ax.plot(t, disp, ".-", color=CB["desc"], label="LOS displacement")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("LOS displacement (mm; + toward satellite)")
    ax.legend()
    _watermark(ax, synthetic)
    return _save(fig, out, cap)


def fig_uncertainty_budget(
    components: dict[str, float], out: Path, cap: Caption, *, synthetic: bool = False
) -> Path:
    """F6-style uncertainty budget: bar of each 1σ component and their quadrature total."""
    if not components:
        raise NoDataError("no budget components")
    total = float(np.sqrt(sum(v**2 for v in components.values())))
    names = [*components, "total (quadrature)"]
    vals = [*components.values(), total]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(names, vals, color=[CB["grey"]] * len(components) + [CB["asc"]])
    ax.set_xlabel("1σ (mm/yr)")
    ax.invert_yaxis()
    _watermark(ax, synthetic)
    return _save(fig, out, cap)


def fig_coverage_timeline(inv: pd.DataFrame, out: Path, cap: Caption) -> Path:
    """Catalogue coverage timeline per geometry (from our own catalogue, DESIGN-A §6.7)."""
    fig, ax = plt.subplots(figsize=(10, 3))
    rows = {"DESCENDING": 1, "ASCENDING": 0}
    for (dirn, sat), g in inv.groupby(["orbit_direction", "satellite"]):
        ax.scatter(
            g["datetime_utc"],
            [rows[dirn]] * len(g),
            s=14,
            color=CB["desc"] if dirn == "DESCENDING" else CB["asc"],
            marker="|",
            label=f"{sat} {dirn[:4].lower()}",
        )
        ax.annotate(sat, (g["datetime_utc"].median(), rows[dirn] + 0.12), fontsize=7, ha="center")
    ax.set_yticks([0, 1], ["Ascending o126", "Descending o45"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlabel("Acquisition date (UTC)")
    return _save(fig, out, cap)


def fig_acquisition_calendar(
    inv: pd.DataFrame, windows: list, out: Path, cap: Caption, gap_days: int = 24
) -> Path:
    """Per-window acquisition calendar: one row per stack, epochs as ticks, gaps shaded."""
    from yanakie.catalogue.pairs import select_stack

    rows = [(w, s) for w in windows for s in w.stacks]
    if not rows:
        raise NoDataError("no windows configured")
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.4))
    for i, (w, s) in enumerate(rows):
        y = len(rows) - 1 - i
        d = pd.to_datetime(sorted(select_stack(inv, s, w.aoi.name)["date"].unique()))
        col = CB["desc"] if s.direction == "DESCENDING" else CB["asc"]
        ax.plot(d, [y] * len(d), "|", color=col, ms=9)
        for a, b in zip(d[:-1], d[1:], strict=True):
            if (b - a).days > gap_days:
                ax.axvspan(
                    a,
                    b,
                    ymin=(y + 0.1) / len(rows),
                    ymax=(y + 0.9) / len(rows),
                    color=CB["grey"],
                    alpha=0.25,
                    lw=0,
                )
    ax.set_yticks(
        range(len(rows)), [f"{w.window_id}\n{s.stack_id}" for w, s in rows][::-1], fontsize=7
    )
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(f"Acquisition date (UTC); grey = gap > {gap_days} d")
    return _save(fig, out, cap)


def fig_geometry_concept(
    out: Path,
    cap: Caption,
    heading_asc: float = 347.0,
    heading_desc: float = 193.0,
    incidence: float = 40.0,
) -> Path:
    """F3 concept diagram: LOS unit vectors (core convention) for ascending vs descending.

    Headings/incidence here are *illustrative* conventions only and are labelled as such.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, h, col in (
        ("Ascending", heading_asc, CB["asc"]),
        ("Descending", heading_desc, CB["desc"]),
    ):
        e, _, u = los_unit_vector(h, incidence)
        ax.annotate(
            "", xy=(e, u), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": col, "lw": 2}
        )
        ax.text(
            e * 1.08,
            u * 1.05,
            f"{name}\n(E={e:+.2f}, U={u:+.2f})",
            color=col,
            ha="center",
            fontsize=8,
        )
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.set_xlabel("East component of LOS unit vector")
    ax.set_ylabel("Up component")
    ax.set_title("Same E–W motion, opposite LOS sign by geometry")
    ax.text(
        0.02, 0.02, "ILLUSTRATIVE geometry (not stack-measured)", transform=ax.transAxes, fontsize=7
    )
    return _save(fig, out, cap)


def fig_literature_baseline(values: dict[str, tuple[float, str]], out: Path, cap: Caption) -> Path:
    """F2: Ng et al. (2015) Area E claims as a labelled baseline (values from the registry)."""
    fig, ax = plt.subplots(figsize=(7, 3))
    names = list(values)
    xs = [values[k][0] for k in names]
    ax.barh(names, xs, color=[CB["desc"] if x < 0 else CB["green"] for x in xs])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("LOS rate (mm/yr), ascending ALOS 2007–2011 (threshold values, not point values)")
    for i, k in enumerate(names):
        ax.text(0, i, "  " + values[k][1], va="center", fontsize=7)
    return _save(fig, out, cap)
