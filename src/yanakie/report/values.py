"""Sourced-value registry: no number reaches the report without provenance (DESIGN-00 §4.3)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from yanakie.provenance import SourcedValue

LIT_PATH = Path(__file__).resolve().parents[3] / "data" / "literature_values.yaml"
_PLACEHOLDER = re.compile(r"\{\{\s*(lit|result|catalogue):([A-Za-z0-9_.\-]+)\s*\}\}")


class UnsourcedNumberError(ValueError):
    """Text contains a number with no registered source."""


class Registry:
    """Lookup of :class:`SourcedValue` by key; results/catalogue values are added at run time."""

    def __init__(self, values: list[SourcedValue] | None = None) -> None:
        """Create a registry from optional initial values."""
        self._v: dict[str, SourcedValue] = {}
        for v in values or []:
            self.add(v)

    def add(self, v: SourcedValue) -> None:
        """Register a value; duplicate keys are rejected."""
        if v.key in self._v:
            raise ValueError(f"duplicate key {v.key}")
        self._v[v.key] = v

    def get(self, key: str) -> SourcedValue:
        """Return a value or raise ``KeyError``."""
        return self._v[key]

    def __contains__(self, key: str) -> bool:
        """Membership by key."""
        return key in self._v

    @classmethod
    def with_literature(cls, path: Path = LIT_PATH) -> Registry:
        """Registry preloaded with the literature table."""
        raw = yaml.safe_load(path.read_text())
        return cls([SourcedValue(**{k: v for k, v in r.items() if k != "qualifier"}) for r in raw])


def fmt(v: SourcedValue) -> str:
    """Render a value with unit, 1-sigma if present, and (source) marker."""
    num = f"{v.value:g}" if isinstance(v.value, float | int) else str(v.value)
    sig = f" ± {v.sigma:g}" if v.sigma is not None else ""
    unit = f" {v.unit}" if v.unit else ""
    return f"{num}{sig}{unit}"


def fill(template: str, reg: Registry, *, pending_ok: bool = True) -> tuple[str, list[str]]:
    """Substitute ``{{kind:key}}``. Missing ``result:`` keys render as PENDING (never a number).

    Returns (text, list of pending keys). Missing literature/catalogue keys always raise.
    """
    pending: list[str] = []

    def sub(m: re.Match[str]) -> str:
        kind, key = m.groups()
        if key in reg:
            return fmt(reg.get(key))
        if kind == "result" and pending_ok:
            pending.append(key)
            return f"**[PENDING: {key}]**"
        raise UnsourcedNumberError(f"{kind}:{key} has no registered source")

    return _PLACEHOLDER.sub(sub, template), pending


_BARE_NUMBER = re.compile(r"(?<![\w.{:/-])[-−+]?\d+(?:\.\d+)?\s*(?:mm/yr|mm/m|mm|km|m)\b")


def find_bare_numbers(template: str) -> list[str]:
    """Numbers-with-units written directly in a template instead of via a placeholder."""
    stripped = _PLACEHOLDER.sub("", template)
    return _BARE_NUMBER.findall(stripped)
