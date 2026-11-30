"""MintPy ``smallbaselineApp`` config generation (text only; MintPy is not run here)."""

from __future__ import annotations

from yanakie.config import WindowConfig


def mintpy_config_text(window: WindowConfig, stack_id: str, product_dir: str) -> str:
    """Render a smallbaselineApp.cfg for one stack, with ERA5 correction via pyaps3.

    The ``load`` section names depend on the actual openEO output layout, which is unverified
    until the cost/quality probe returns real products (DESIGN-A §8.2); they are marked TODO.
    """
    if stack_id not in {s.stack_id for s in window.stacks}:
        raise ValueError(f"unknown stack {stack_id!r} in window {window.window_id}")
    return "\n".join(
        [
            f"## yanakie-insar-study window={window.window_id} stack={stack_id}",
            "## TODO(probe): mintpy.load.* patterns unverified until a real openEO product exists",
            f"mintpy.load.processor = auto  # TODO(probe); products under {product_dir}",
            "mintpy.troposphericDelay.method = pyaps",
            "mintpy.troposphericDelay.weatherModel = ERA5",
            "mintpy.network.coherenceBased = yes",
            f"mintpy.network.minCoherence = {window.coherence_threshold}",
            "mintpy.reference.lalo = auto  # relative; frame connection happens in analysis",
            "",
        ]
    )
