# IGRF-14 coefficients

`igrf14coeffs.txt` is the 14th generation International Geomagnetic Reference
Field, the official table of IAGA Working Group V-MOD, unmodified.

- Source: <https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt> (NOAA
  NCEI), downloaded 2026-12-11, server date 2024-11-18, 42,411 bytes.
- SHA-256: `8f8d88403028fc4ee92c4f38d97b46e0a87e2cfc496045b43c9e26c1d6b0903c`.
- The same bytes are published as DOI
  [10.5281/zenodo.14218973](https://doi.org/10.5281/zenodo.14218973) under the
  Creative Commons Attribution 4.0 licence.

`radiosim.core.jones.geomagnetic` reads the file and refuses it when the hash
differs.
