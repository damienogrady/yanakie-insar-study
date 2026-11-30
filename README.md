# yanakie-insar-study

Code for a Sentinel-1 InSAR relative line-of-sight (LOS) motion study of the Yanakie / Wilsons Promontory
isthmus (AOI `[146.15, -38.97, 146.27, -38.79]`, EPSG:4326). It catalogues and quality-screens
openEO/CDSE interferogram pairs, recovers georeferencing and per-pixel geometry, runs SBAS time-series
inversion (MintPy), applies ERA5 tropospheric correction, gates points, and grids the results with
natural-neighbour interpolation. All velocities are **relative LOS motion** (positive = toward the satellite)
relative to a reference pixel; no geophysical interpretation is made. Sign convention is verified against
LiCSAR for descending orbit 45 only; ascending is unverified.

> What reproduces from this repository plus the derived-data package, and what does not, is recorded in
> `docs/REPRODUCIBILITY-GAPS.md`.

## Install

Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra sbas                # core + MintPy / snaphu / statsmodels (S3-S7)
uv sync --extra sbas --extra live   # adds openeo, boto3, cdsapi for live data acquisition
uv run pytest && uv run ruff check .
```

Versions used for the paper results (resolved environment, `uv.lock`): Python 3.11, MintPy 1.6.4,
snaphu 0.4.1, pyaps3 0.3.7 (pulled in by MintPy), openeo 0.47.0, numpy 2.4.6, scipy 1.17.1,
rasterio 1.4.4, geopandas 1.2.0, statsmodels 0.15.0, matplotlib 3.11.2.

The package depends on the companion library
[`insar-geodesy-core`](https://github.com/damienogrady/insar-geodesy-core), pinned to tag `v0.1.0` in
`pyproject.toml` / `uv.lock`.

## Pipeline (CLI: `uv run yanakie --help`)

| Stage | Command | Output |
|---|---|---|
| S0 catalogue | `yanakie catalogue` | `catalogue.parquet` |
| S1 QA | `yanakie qa` | `qa_records.json`, `qa_summary.json` |
| S2 georeferencing / geometry | `yanakie georef`, `fetch-annotations`, `geometry-validate` | `georef_report.json`, `geometry_validation.json` |
| S3 stack / SBAS | `yanakie stack`, `reunwrap`, `reconcile`, `merge-stacks`, `sbas`, `fullpass` | MintPy stacks (not shipped) |
| S4b-S5 | `yanakie s4b`, `era5-probe`, `s5` | ERA5-corrected series |
| S6 points | `yanakie s6` | `points.geoparquet`, `timeseries.parquet` |
| S7 grids | `yanakie s7` | `grid_epsg7855.tif`, `grid_epsg4326.tif` |

Raw interferograms come from the ESA APEx `sentinel1_sar_interferogram` openEO UDP on CDSE
(`data/udp/`), 4x1 looks, 3 bands; query details are in `data/ledger/*.json` and `configs/`.
Re-obtaining them needs CDSE credentials (`CDSE_CLIENT_ID`, `CDSE_CLIENT_SECRET`), S3 keys for annotation
XML, and a CDS key (`~/.cdsapirc`) for ERA5. Credentials are read from the environment only.

## Reproducing figures and numbers

Scripts take their inputs as arguments (see each script's header). Inputs are the derived-data package
(Zenodo, doi:10.5281/zenodo.24670297) unpacked to a directory providing `v2/s6`, `v2/s7`, `v2/postproc`.

| Item | Script | Main inputs | Reruns from the data package alone? |
|---|---|---|---|
| F1 key map | `scripts/make_key_map.py` | Natural Earth land GeoJSON (external), GNSS `.tenv3`, `data/f1_context.json` | Yes (verified) |
| F4 / F4b calibration | `scripts/f4_ehat_calibration.py`, `..._plot.py` | v2 S6/S7 | Yes (verified) |
| F9 catalogue coverage | `scripts/s1_catalogue_coverage.py` | `figures/s1_catalogue_raw.json` (or CDSE OData, anonymous) | Yes (verified) |
| F2-F6 | `scripts/make_paper_figures.py` | v2 S6/S7, fullpass reports, MintPy `.h5` | No: inputs not shipped |
| Coherent fraction | `scripts/coherent_fraction.py` | MintPy `.h5` | No: inputs not shipped |
| Velocity statistics | `scripts/velocity_stats.py` | MintPy `.h5` | No: inputs not shipped |
| c1 / c0+asc robustness | `scripts/c1_unwrap_test.py`, `scripts/c0_asc_unwrap_test.py` | MintPy `.h5` | No: inputs not shipped |
| F10 regionalisation | `scripts/f10_regionalisation.py` | MintPy `.h5`, c0 robustness outputs | No: inputs not shipped |
| Band-order check | `scripts/band_order_check.py` | raw GeoTIFFs | No |
| LiCSAR sign check | `scripts/licsar_sign_check.py`, `licsar_ts_check.py` | LiCSAR products | No |

Figure scripts use the shared `scripts/fig_style.py` (ASR journal styling; v1.0.1). Items answering "No" reproduced exactly with the author's full local inputs (except where
`docs/REPRODUCIBILITY-GAPS.md` says otherwise); archived outputs are in the data package.

## Licence and attribution

MIT (see `LICENSE`). Vendored `src/yanakie/vendor/etherington2020/` is MIT, (c) 2020 Landcare Research
New Zealand Ltd (see `NOTICE`). Contains modified Copernicus Sentinel data 2016-2022, 2025. The results
contain modified Copernicus Climate Change Service information 2025; neither the European Commission nor
ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
