"""NEST-ordered HEALPix models survive pyradiosky export and skyh5 round trips."""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5, to_pyradiosky
from radiosim.core.sky.operations.region import SkyRegion

pytest.importorskip("pyradiosky")

NSIDE = 8
FREQS = np.array([100e6, 150e6], dtype=np.float64)


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.precise()


def _nest_model(precision: PrecisionConfig, hpx_inds: np.ndarray | None) -> SkyModel:
    n_stored = hp.nside2npix(NSIDE) if hpx_inds is None else len(hpx_inds)
    dtype = precision.sky_model.get_dtype("healpix_maps")
    # Pixel- and channel-distinct values so any reordering shows up.
    maps = (
        10.0 + np.arange(n_stored)[None, :] + 1000.0 * np.arange(len(FREQS))[:, None]
    ).astype(dtype)
    healpix = HealpixData(
        maps=maps,
        nside=NSIDE,
        frequencies=FREQS,
        ordering="nest",
        hpx_inds=hpx_inds,
    )
    return SkyModel(
        healpix=healpix,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    )


SPARSE_NEST_INDS = np.array([3, 7, 64, 65, 300, 767], dtype=np.int64)


@pytest.mark.parametrize("hpx_inds", [None, SPARSE_NEST_INDS], ids=["dense", "sparse"])
def test_to_pyradiosky_writes_nested_order(precision, hpx_inds):
    sky = _nest_model(precision, hpx_inds)

    psky = to_pyradiosky(sky)

    assert psky.hpx_order == "nested"
    expected_inds = np.arange(hp.nside2npix(NSIDE)) if hpx_inds is None else hpx_inds
    np.testing.assert_array_equal(psky.hpx_inds, expected_inds)
    np.testing.assert_array_equal(psky.stokes[0].value, sky.healpix.maps)


@pytest.mark.parametrize("hpx_inds", [None, SPARSE_NEST_INDS], ids=["dense", "sparse"])
def test_skyh5_round_trip_preserves_nest(precision, tmp_path, hpx_inds):
    sky = _nest_model(precision, hpx_inds)
    path = tmp_path / "nest.skyh5"

    save_skyh5(sky, str(path))
    loaded = load_skyh5(str(path), precision=precision)

    assert loaded.healpix is not None
    assert loaded.healpix.ordering == "nest"
    if hpx_inds is None:
        assert loaded.healpix.hpx_inds is None
    else:
        np.testing.assert_array_equal(loaded.healpix.hpx_inds, hpx_inds)
    np.testing.assert_array_equal(loaded.healpix.frequencies, FREQS)
    np.testing.assert_array_equal(loaded.healpix.maps, sky.healpix.maps)


def test_skyh5_nest_region_load_selects_nest_pixels(precision, tmp_path):
    sky = _nest_model(precision, None)
    path = tmp_path / "nest.skyh5"
    save_skyh5(sky, str(path))
    region = SkyRegion.cone(ra_deg=45.0, dec_deg=30.0, radius_deg=20.0)

    loaded = load_skyh5(str(path), precision=precision, region=region)

    expected = np.flatnonzero(
        region.healpix_mask(NSIDE, coordinate_frame="icrs", nest=True)
    )
    assert loaded.healpix.ordering == "nest"
    np.testing.assert_array_equal(loaded.healpix.hpx_inds, expected)
    np.testing.assert_array_equal(loaded.healpix.maps, sky.healpix.maps[:, expected])
