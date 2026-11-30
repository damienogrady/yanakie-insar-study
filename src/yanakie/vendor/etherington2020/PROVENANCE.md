# Etherington 2020 discrete natural neighbour interpolation (vendored, unmodified)

- Source: supplementary material S1 of Etherington, T.R. (2020), PeerJ Computer Science 6:e282,
  doi:10.7717/peerj-cs.282 (fetched via Europe PMC PMC7924714 supplementary package).
- Provenance tag: `etherington2020:supplementary`
- Licence: MIT, Copyright (c) 2020 Landcare Research New Zealand Ltd (`LICENSE.txt`, and the header
  of the source file, retained).
- File `discreteNaturalNeighbourInterpolation.py` sha256:
  223588589bb4f7cfd566cf7568b447cbfc1e8acc221325e5973dce996edd5cef (unmodified; other supplement
  files not vendored). LICENSE.txt sha256:
  c58f0c3033811be5e7186a1a51e3a54b2fc94bd87fa52a633cdd2c7ead979a14.
- Complexity is O(cells^2); use only on small grids or tiles. Must pass the synthetic test in
  `tests/test_vendor_etherington.py` before any production use.
