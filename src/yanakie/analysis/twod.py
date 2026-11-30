"""2D (east + up) fusion of paired ascending/descending LOS rates via insar-geodesy-core."""

from __future__ import annotations

import numpy as np
import pandas as pd
from insar_geodesy_core import geometry

from yanakie.config import StackSpec


def fuse_pair(
    asc: StackSpec,
    desc: StackSpec,
    los_asc: np.ndarray,
    sigma_asc: np.ndarray,
    los_desc: np.ndarray,
    sigma_desc: np.ndarray,
) -> pd.DataFrame:
    """East/up rates with 1-sigma and e-u correlation for co-located LOS pairs (never local maths).

    Returns a frame with ``east_mm_yr``, ``up_mm_yr``, ``sigma_*`` and ``corr_eu``, with the
    core provenance and the north-assumption note in ``attrs``.
    """
    for s in (asc, desc):
        if s.heading_deg is None or s.incidence_deg is None:
            raise ValueError(f"{s.stack_id}: heading/incidence unset")
    res = geometry.los_to_enu_two_geom(
        {
            "los_mm_yr": los_asc,
            "sigma_mm_yr": sigma_asc,
            "heading_deg": asc.heading_deg,
            "incidence_deg": asc.incidence_deg,
            "pass_direction": "ascending",
        },
        {
            "los_mm_yr": los_desc,
            "sigma_mm_yr": sigma_desc,
            "heading_deg": desc.heading_deg,
            "incidence_deg": desc.incidence_deg,
            "pass_direction": "descending",
        },
    )
    df = pd.DataFrame(
        {
            "east_mm_yr": res.east,
            "up_mm_yr": res.up,
            "sigma_east_mm_yr": res.sigma_east,
            "sigma_up_mm_yr": res.sigma_up,
            "corr_eu": res.correlation_eu,
        }
    )
    df.attrs.update(
        provenance=list(res.provenance),
        notes=list(res.notes),
        condition_number=res.condition_number,
        north_leakage_east=res.north_leakage_east,
        north_leakage_up=res.north_leakage_up,
    )
    return df
