"""Natural-neighbour map grids with derived error, via insar-geodesy-core (DESIGN-A §4.3.6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from insar_geodesy_core import interp
from numpy.typing import NDArray


@dataclass
class MapGrid:
    """Gridded rate and its interpolation error (lon/lat axes, rows = lat)."""

    lon: NDArray[np.float64]
    lat: NDArray[np.float64]
    value: NDArray[np.float64]
    interp_sigma: NDArray[np.float64]
    provenance: tuple[str, ...]


def nn_grid(
    lon: NDArray, lat: NDArray, value: NDArray, *, step_arcsec: float = interp.DEFAULT_GRID_ARCSEC
) -> MapGrid:
    """Sibson NN interpolation onto a ~6 arcsec grid plus roundtrip-SD derived error."""
    lon0, lat0 = float(np.mean(lon)), float(np.mean(lat))
    glon, glat = interp.lonlat_grid((lon.min(), lon.max()), (lat.min(), lat.max()), step_arcsec)
    xy = interp.to_local_metres(lon, lat, lon0, lat0)
    mesh_lon, mesh_lat = np.meshgrid(glon, glat)
    q = interp.to_local_metres(mesh_lon.ravel(), mesh_lat.ravel(), lon0, lat0)
    vals, prov = interp.natural_neighbour(xy, value, q)
    de = interp.derived_error(xy, value)
    sig = de.sigma_at(q, xy)
    shape = mesh_lon.shape
    return MapGrid(glon, glat, vals.reshape(shape), sig.reshape(shape), (prov, de.provenance))
