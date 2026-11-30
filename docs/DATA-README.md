# yanakie-insar-derived-data

Derived data for the Yanakie (Gippsland, Victoria) Sentinel-1 InSAR study (Advances in Space Research submission).
Licence: **CC-BY 4.0**. Companion code (MIT): `yanakie-insar-study` (github.com/damienogrady/yanakie-insar-study).
DOI: 10.5281/zenodo.24670297
Code archive (Zenodo concept DOI, always the latest version): 10.5281/zenodo.24669187. Companion library `insar-geodesy-core` v0.1.0: 10.5281/zenodo.24669104.

## Contents
`MANIFEST.csv` lists every file with description, provenance, size in bytes and sha256.
- `repo_data/` : S0-S2 QA/georeferencing/geometry JSONs, measured geometry, run ledgers (openEO job IDs removed).
- `v2/postproc/` : pair catalogue (504 rows; job-ID columns emptied), per-pair QA records, descending merge provenance.
- `v2/s6/` : gated per-point velocities (`points.geoparquet`) and time series (`timeseries.parquet`) per stack/component.
- `v2/s7/` : 6-band velocity/error grids (EPSG:7855 and EPSG:4326) and manifest.
- `figures/` : paper figures, final restyled versions (vector PDF + 300 dpi PNG), numbers JSONs, `FIGURES.md` (captions, sources, caveats).
- `gnss/` : four NGL `.tenv3` series used for the sign check (see Acknowledgements).
- `intermediates/` : small OUTPUT files of the unwrap tests (`c1_unwrap_test/`, `c0_asc_unwrap_test/`: JSON and
  `.npy` baseline velocity arrays). They are provided for comparison; they are not inputs to any script.

All values are **relative LOS motion** (positive toward the satellite) relative to a reference pixel. Sign verified
against LiCSAR for descending o45 only; ascending UNVERIFIED. Quality flags in the manifests (`partial_coverage`,
`level_pair_sensitive`, `no_geophysical_claims`) must travel with any reuse. Local absolute paths were redacted
(`<local>/`) and openEO job IDs removed.

## What reruns from this package alone (verified in a clean clone)
Reproduced against the archived numbers: F1 key map (`f1_numbers.json`), F4 calibration and F4b plot, F9 catalogue
coverage (differs only in a `source` path string).

## What does NOT rerun from this package
F2-F6 (`make_paper_figures.py`), `velocity_stats.py`, `coherent_fraction.py`, `c1_unwrap_test.py`,
`c0_asc_unwrap_test.py` and `f10_regionalisation.py` need MintPy `.h5` stacks (~416 MB) and fullpass report JSONs that
are not shipped. Run from the author's full local inputs, they reproduced the archived JSONs exactly (see the code
repo's `docs/REPRODUCIBILITY-GAPS.md`). Their archived outputs are included here.

## Excluded raw inputs: how to re-obtain
- Interferograms: ESA APEx openEO UDP `sentinel1_sar_interferogram` (`data/udp/` in the code repo) on CDSE (3-band
  GeoTIFFs, 4x1 looks). Dates and bursts per pair: `v2/postproc/catalogue.parquet`.
- S1 annotation XML: CDSE S3 (credentials required). ERA5: Copernicus CDS (key required). DSM source: UNCONFIRMED.
- Catalogue coverage (F9): anonymous CDSE OData queries, saved as `figures/s1_catalogue_raw.json`.

## Acknowledgements
Contains modified Copernicus Sentinel data 2016-2022, 2025. The results contain modified Copernicus Climate Change
Service information 2025. Neither the European Commission nor ECMWF is responsible for any use that may be made of the
Copernicus information or data it contains. ERA5: Hersbach et al., doi:10.24381/cds.adbb2d47. GNSS: Nevada Geodetic
Laboratory. Map context: (c) OpenStreetMap contributors (ODbL); Geoscience Australia data as noted in `FIGURES.md`.
