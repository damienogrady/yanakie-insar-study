"""Pydantic-validated, YAML-driven study configuration (DESIGN-A §5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Direction = Literal["ASCENDING", "DESCENDING"]


class Aoi(BaseModel):
    """Area of interest in EPSG:4326 (lon/lat)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    bbox: tuple[float, float, float, float] = Field(
        description="lon_min, lat_min, lon_max, lat_max"
    )
    status: Literal["provisional", "proposed", "confirmed"] = "provisional"
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> Aoi:
        x0, y0, x1, y1 = self.bbox
        if not (-180 <= x0 < x1 <= 180 and -90 <= y0 < y1 <= 90):
            raise ValueError(f"invalid bbox {self.bbox}")
        return self


class EraGeometry(BaseModel):
    """Measured geometry for one acquisition era of a stack (per-era, never a blended mean)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: date
    end: date
    heading_deg: float
    incidence_deg: float
    n_granules: int = Field(ge=1)
    heading_range_deg: tuple[float, float]
    provenance: str


class StackSpec(BaseModel):
    """One geometry stack: satellites on a single relative orbit and direction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stack_id: str
    direction: Direction
    relative_orbit: int
    satellites: tuple[str, ...]
    start: date
    end: date
    # Burst id is only known after the burst-footprint confirmation (DESIGN-A §8.1).
    burst_id: int | None = None
    sub_swath: str | None = None
    # Measured per-stack geometry; nominal values are never silently assumed.
    heading_deg: float | None = None
    incidence_deg: float | None = None
    # Owner ruling: geometry must be measured from SLC annotations; null + "unmeasured" is a
    # hard stop for consumers. Nominal or borrowed (e.g. Johnston 2023) values are not inputs.
    geometry_source: Literal["unmeasured", "slc_annotation", "synthetic"] = "unmeasured"
    era_geometry: tuple[EraGeometry, ...] = ()
    geometry_provenance: str | None = Field(
        default=None, description="Pointer to the measurement record (granule/annotation/sha256)"
    )

    @model_validator(mode="after")
    def _geometry_needs_measured_source(self) -> StackSpec:
        has = self.heading_deg is not None or self.incidence_deg is not None
        if self.era_geometry and has:
            raise ValueError(
                f"{self.stack_id}: use either era_geometry or a single heading/incidence"
            )
        if self.era_geometry and self.geometry_source != "slc_annotation":
            raise ValueError(
                f"{self.stack_id}: era_geometry requires geometry_source slc_annotation"
            )
        if has and self.geometry_source == "unmeasured":
            raise ValueError(
                f"{self.stack_id}: heading/incidence set but geometry_source is "
                f"{self.geometry_source!r}; use 'slc_annotation' or 'synthetic'"
            )
        if (
            self.geometry_source == "slc_annotation"
            and not self.era_geometry
            and not self.geometry_provenance
        ):
            raise ValueError(f"{self.stack_id}: slc_annotation geometry needs geometry_provenance")
        return self

    def for_era(self, i: int) -> StackSpec:
        """Copy of the stack carrying era ``i``'s measured geometry (for per-era analysis)."""
        e = self.era_geometry[i]
        return self.model_copy(
            update={
                "heading_deg": e.heading_deg,
                "incidence_deg": e.incidence_deg,
                "era_geometry": (),
                "start": max(self.start, e.start),
                "end": min(self.end, e.end),
            }
        )


class PairNetwork(BaseModel):
    """Small-baseline network parameters. Not committed before cost probing (§4.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nearest_neighbours: int = Field(default=3, ge=1)
    max_temporal_baseline_days: int = Field(default=48, ge=6)
    long_baseline_branch_days: int | None = Field(
        default=None, description="Optional extra long-baseline branch for unwrapping failures"
    )
    max_pairs: int | None = Field(default=None, ge=1, description="Credit-budget ceiling")


class WindowConfig(BaseModel):
    """One processing window (config per DESIGN-A §5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_id: str
    kind: Literal["los_timeseries", "dual_geometry"]
    description: str
    aoi: Aoi
    stacks: tuple[StackSpec, ...]
    pairs: PairNetwork = PairNetwork()
    reference_frame_policy: Literal["local-relative", "connect-if-supported"] = (
        "connect-if-supported"
    )
    polarization: str = "VV"
    coherence_threshold: float = Field(default=0.3, ge=0, le=1)
    stable_terrain_noise_target_mm_yr: float = 2.5
    priority: int = Field(default=1, description="Staged build order (§9): lower runs first")
    # Run gate: a window may only be loaded for execution once the owner has approved it.
    approval: Literal["approved", "proposed-unapproved"] = "approved"
    m2_approval: str | None = Field(
        default=None, description="Owner approval record (date + BUILD-LOG ref) for paid runs"
    )

    @model_validator(mode="after")
    def _check(self) -> WindowConfig:
        dirs = {s.direction for s in self.stacks}
        if self.kind == "dual_geometry" and dirs != {"ASCENDING", "DESCENDING"}:
            raise ValueError("dual_geometry window needs one ascending and one descending stack")
        if self.kind == "los_timeseries" and len(self.stacks) != 1:
            raise ValueError("los_timeseries window takes exactly one stack")
        if self.approval == "proposed-unapproved" and self.m2_approval:
            raise ValueError(f"{self.window_id}: unapproved window must not carry m2_approval")
        return self


class WindowNotApprovedError(RuntimeError):
    """Raised when an unapproved (proposal-only) window is requested for execution."""


def load_window(path: str | Path) -> WindowConfig:
    """Load and validate a window YAML file."""
    with open(path) as fh:
        return WindowConfig.model_validate(yaml.safe_load(fh))


def load_windows(directory: str | Path) -> list[WindowConfig]:
    """Load every ``*.yaml`` window in a directory, ordered by priority then id."""
    wins = [load_window(p) for p in sorted(Path(directory).glob("*.yaml"))]
    blocked = [w.window_id for w in wins if w.approval != "approved"]
    if blocked:
        raise WindowNotApprovedError(f"windows not approved for execution: {blocked}")
    return sorted(wins, key=lambda w: (w.priority, w.window_id))
