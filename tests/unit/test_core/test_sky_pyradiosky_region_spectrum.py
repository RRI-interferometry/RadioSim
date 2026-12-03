"""Region filtering of per-channel point spectra in the pyradiosky loader."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.operations.region import SkyRegion

pyradiosky = pytest.importorskip("pyradiosky")


def _write_full_spectrum_skyh5(path, n_sources: int, n_freq: int) -> np.ndarray:
    """Write a point skyh5 whose first half of sources sits near RA=10 deg."""
    ra_deg = np.where(np.arange(n_sources) < n_sources // 2, 10.0, 200.0)
    ra_deg = ra_deg + 0.01 * np.arange(n_sources)
    dec_deg = np.full(n_sources, -30.0)
    freqs = np.linspace(100e6, 200e6, n_freq)
    # Distinct per-source, per-channel values so any mis-masking is visible.
    flux = 1.0 + np.arange(n_sources)[None, :] + 0.001 * np.arange(n_freq)[:, None]
    stokes = np.zeros((4, n_freq, n_sources))
    stokes[0] = flux
    sky = pyradiosky.SkyModel(
        name=[f"src{i}" for i in range(n_sources)],
        ra=Longitude(ra_deg * u.deg),
        dec=Latitude(dec_deg * u.deg),
        stokes=stokes * u.Jy,
        spectral_type="full",
        freq_array=freqs * u.Hz,
        frame="icrs",
    )
    sky.write_skyh5(str(path))
    return flux


@pytest.mark.parametrize(
    ("n_sources", "n_freq"),
    [(10, 3), (4, 8)],
    ids=["more_sources_than_channels", "fewer_sources_than_channels"],
)
def test_region_masks_point_spectrum_like_scalar_columns(tmp_path, n_sources, n_freq):
    path = tmp_path / "full.skyh5"
    flux = _write_full_spectrum_skyh5(path, n_sources, n_freq)
    region = SkyRegion.sky_circle(ra_deg=10.0, dec_deg=-30.0, radius_deg=2.0)

    sky = load_pyradiosky_file(
        str(path), region=region, precision=PrecisionConfig.standard()
    )

    expected = np.arange(n_sources) < n_sources // 2
    assert sky.point is not None
    assert sky.point.n_sources == int(expected.sum())
    assert sky.point.spectrum is not None
    np.testing.assert_array_equal(sky.point.spectrum.flux, flux[:, expected])
    np.testing.assert_allclose(sky.point.flux, sky.point.spectrum.flux[0])
