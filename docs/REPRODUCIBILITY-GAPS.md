# Reproducibility status (what reruns, what does not)

v1.0.1 adds the restyled figure scripts (`fig_style.py`); numbers are unchanged (verified by the figure restyle work); the data package ships the restyled figures. Tested 30 Nov 2026 on Linux, Python 3.11, in a fresh clone + fresh venv (`uv sync --frozen --extra sbas`), with the
derived-data package unpacked. Numbers compared with the archived JSONs (relative tolerance 1e-9).

## Reproduced from the derived-data package alone
- F1 key map (`make_key_map.py`): `f1_numbers.json` identical. Needs a Natural Earth 10 m land GeoJSON (external).
- F4 calibration (`f4_ehat_calibration.py`): identical. F4b plot (`f4_ehat_calibration_plot.py`): runs.
- F9 catalogue coverage (`s1_catalogue_coverage.py analyse/plot`): identical except the `source` path string.

## Do NOT rerun from the package (inputs not shipped)
`make_paper_figures.py` (F2-F6), `velocity_stats.py`, `coherent_fraction.py`, `c1_unwrap_test.py`,
`c0_asc_unwrap_test.py`, `f10_regionalisation.py`. They need MintPy `.h5` stacks (~416 MB) and fullpass
`report.json`/`s4b_report.json`/`s5_report.json`. The shipped `intermediates/*.npy` are OUTPUTS of the unwrap tests,
not inputs, so they allow comparison only.
With the author's full local inputs these reproduced the archived JSONs exactly: figure numbers (F2-F6), velocity
stats, coherent fraction, c1 and c0 unwrap tests (and the three `.npy` baselines array-equal), and F10 regionalisation (0 differences; ~38 min runtime; needs the c0 outputs plus `f4_ehat_calibration.json` in the working directory).
Owner decision pending: ship the ~416 MB `.h5` subset so these rerun, or keep them "numbers only".

## Other items
1. `insar-geodesy-core` is public and pinned by tag `v0.1.0` (`pyproject.toml`, `uv.lock`). Verified install in a clean venv
   against a local copy of that tag (the GitHub URL resolves only once the tag is pushed).
2. Raw inputs (openEO interferogram GeoTIFFs, S1 annotation XML, ERA5) are not shipped; S0-S5 cannot be rerun without
   CDSE/CDS credentials and processing units.
3. ERA5 tropospheric step needs a DSM; its source is UNCONFIRMED (velocity_stats mentions Copernicus GLO-30).
4. MintPy/PyAPS3 are GPL-3.0-or-later and not redistributed; `pyaps3` is not a direct dependency (recommend adding a pin).
5. Tests: 82 passed, 0 skipped. `ruff check .` passes; `ruff format --check` flags 3 pre-existing files.
6. Bit-identical SBAS/ERA5 re-runs on other platforms: UNCONFIRMED.
7. Parked Morwell material, VM ops scripts and openEO job IDs are excluded/removed from this release.
