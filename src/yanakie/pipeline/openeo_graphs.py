"""openEO process-graph definitions for ``sentinel1_sar_interferogram`` (dry-run capable).

Parameter names are validated against the vendored public UDP definition
(``data/udp/sentinel1_sar_interferogram.json``); nothing here talks to CDSE.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yanakie.config import StackSpec, WindowConfig

UDP_NAMESPACE = (
    "https://raw.githubusercontent.com/ESA-APEx/apex_algorithms/refs/heads/main/"
    "algorithm_catalog/eurac/sentinel1_sar_interferogram/openeo_udp/"
    "sentinel1_sar_interferogram.json"
)
UDP_PATH = Path(__file__).resolve().parents[3] / "data" / "udp" / "sentinel1_sar_interferogram.json"


class GraphError(ValueError):
    """Invalid or unresolvable process-graph request."""


def load_udp(path: Path = UDP_PATH) -> dict[str, Any]:
    """Load the vendored UDP definition."""
    return json.loads(path.read_text())


def udp_parameters(udp: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Map parameter name -> definition (``default`` / ``optional`` as published)."""
    udp = udp or load_udp()
    return {p["name"]: p for p in udp["parameters"]}


def build_interferogram_arguments(
    stack: StackSpec,
    pairs: list[tuple[str, str]],
    window: WindowConfig,
    *,
    n_rg_looks: int = 4,
    n_az_looks: int = 1,
) -> dict[str, Any]:
    """UDP arguments for one stack. Requires ``burst_id``/``sub_swath`` (DESIGN-A §8.1 gate)."""
    if stack.burst_id is None or stack.sub_swath is None:
        raise GraphError(
            f"{stack.stack_id}: burst_id/sub_swath unset. Burst-footprint confirmation "
            "(DESIGN-A 8.1) must fix them in the config first."
        )
    if not pairs:
        raise GraphError(f"{stack.stack_id}: empty pair list")
    args = {
        "InSAR_pairs": [list(p) for p in pairs],
        "burst_id": stack.burst_id,
        "sub_swath": stack.sub_swath,
        "polarization": window.polarization,
        "n_rg_looks": n_rg_looks,
        "n_az_looks": n_az_looks,
    }
    unknown = set(args) - set(udp_parameters())
    if unknown:
        raise GraphError(f"arguments not in UDP definition: {sorted(unknown)}")
    return args


def build_process_graph(arguments: dict[str, Any]) -> dict[str, Any]:
    """Process graph calling the UDP by namespace, equivalent to ``datacube_from_process``."""
    return {
        "insar1": {
            "process_id": "sentinel1_sar_interferogram",
            "namespace": UDP_NAMESPACE,
            "arguments": arguments,
            "result": True,
        }
    }


def build_probe_arguments(
    stack: StackSpec, pairs: list[tuple[str, str]], window: WindowConfig
) -> dict[str, Any]:
    """Arguments for the ONE-job cost/quality probe (DESIGN-A §8.2): a single pair."""
    return build_interferogram_arguments(stack, pairs[:1], window)
