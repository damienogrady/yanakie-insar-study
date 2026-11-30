"""Provenance manifest: every number is traceable to a run, script version and input (§4.5)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_describe(repo: str | Path = ".") -> str:
    """Short commit hash (plus ``-dirty``), or ``unknown`` outside a git checkout."""
    try:
        h = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _pkg(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


class InputRecord(BaseModel):
    """One input dataset (catalogue CSV, config, UDP definition, product...)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    path: str | None = None
    sha256: str | None = None
    source: str | None = Field(default=None, description="URL / catalogue / citation")


class ProvenanceEntry(BaseModel):
    """One processing step or derived product."""

    model_config = ConfigDict(extra="forbid")

    step: str
    mode: str = Field(description="dry-run | mock | live | synthetic | analysis")
    dataset: str
    processing_version: str
    epoch_start: str | None = None
    epoch_end: str | None = None
    reference_frame: str | None = None
    created_utc: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: list[InputRecord] = Field(default_factory=list)
    outputs: list[InputRecord] = Field(default_factory=list)
    notes: str = ""


class ProvenanceManifest(BaseModel):
    """Append-only manifest of a processing run, serialised as JSON."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    created_utc: str
    code_version: str
    environment: dict[str, str]
    entries: list[ProvenanceEntry] = Field(default_factory=list)

    @classmethod
    def new(cls, run_id: str, repo: str | Path = ".") -> ProvenanceManifest:
        """Start a manifest capturing code commit and key package versions."""
        return cls(
            run_id=run_id,
            created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            code_version=git_describe(repo),
            environment={
                "yanakie-insar-study": _pkg("yanakie-insar-study"),
                "insar-geodesy-core": _pkg("insar-geodesy-core"),
            },
        )

    def add(self, **kw: Any) -> ProvenanceEntry:
        """Append an entry (``created_utc`` is stamped automatically)."""
        entry = ProvenanceEntry(created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **kw)
        self.entries.append(entry)
        return entry

    def save(self, path: str | Path) -> Path:
        """Write the manifest as indented JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(), indent=2, sort_keys=True) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path) -> ProvenanceManifest:
        """Read and validate a manifest."""
        return cls.model_validate_json(Path(path).read_text())


class SourcedValue(BaseModel):
    """A number that may enter the report: value, unit and where it came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    value: float | str
    unit: str = ""
    sigma: float | None = None
    source: str = Field(min_length=3, description="Citation, notes-file location or run_id")
    kind: str = Field(description="literature | catalogue | result")
