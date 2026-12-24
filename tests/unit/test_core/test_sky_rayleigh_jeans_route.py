"""Every Rayleigh-Jeans conversion multiplies by one factor rounded once.

The oracle is mpmath at 200 bits with the exact SI (CODATA 2018) c and k_B, the
jansky as 1e-26 W m^-2 Hz^-1 and mpmath's own pi. For each frequency it gives
the exact factor; ``float()`` of it is the correctly rounded factor, and a
conversion site must return ``values * that float`` bit for bit. The same value
then converts to the same bits at every site, whichever unit it was stored in.

Sample: 1000 frequencies ``10**uniform(7, 11)`` Hz from ``default_rng(105)``;
192 values ``lognormal(0, 4)`` times a random sign from ``default_rng(1050)``.
"""

from __future__ import annotations

from pathlib import Path

import healpy as hp
import mpmath
import numpy as np
import pytest
from astropy.io import fits

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.constants import (
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
)
from radiosim.core.sky.containers.healpix import HealpixData
from radiosim.core.sky.loaders.fits import load_fits_image
from radiosim.core.sky.operations.convert import (
    HealpixConversionConfig,
    PointSourceHealpixInputs,
    point_sources_to_healpix_maps,
)
from radiosim.core.sky.support.brightness import (
    healpix_flux_row_to_brightness_temp,
    skyh5_stokes_slice_to_kelvin,
)
from radiosim.core.sky.support.healpix_geometry import pixel_solid_angle

_PRECISION_BITS = 200
_FREQUENCIES_HZ = 10 ** np.random.default_rng(105).uniform(7, 11, 1000)
_SIGNS = np.random.default_rng(1050)
_VALUES = _SIGNS.lognormal(0, 4, 192) * _SIGNS.choice([-1.0, 1.0], 192)
_PIXEL_SR = pixel_solid_angle(64)


def _kelvin_per_jansky(freq_hz: float, solid_angle: float, scale: str = "1") -> float:
    """Correctly rounded ``scale * 1e-26 * c^2 / (2 k_B nu^2 Omega)``.

    ``scale`` is an expression in ``pi`` and ``mpf``, evaluated at 200 bits.
    """
    with mpmath.workprec(_PRECISION_BITS):
        speed_of_light = mpmath.mpf(299792458)
        boltzmann = mpmath.mpf("1.380649e-23")
        exact = (
            mpmath.mpf(eval(scale, {"pi": mpmath.pi, "mpf": mpmath.mpf}))
            * mpmath.mpf("1e-26")
            * speed_of_light**2
            / (2 * boltzmann * mpmath.mpf(freq_hz) ** 2 * mpmath.mpf(solid_angle))
        )
        return float(exact)


def _jansky_per_kelvin(freq_hz: float, solid_angle: float) -> float:
    """Correctly rounded ``2 k_B nu^2 Omega / (c^2 * 1e-26)``."""
    with mpmath.workprec(_PRECISION_BITS):
        exact = (
            2
            * mpmath.mpf("1.380649e-23")
            * mpmath.mpf(freq_hz) ** 2
            * mpmath.mpf(solid_angle)
            / (mpmath.mpf(299792458) ** 2 * mpmath.mpf("1e-26"))
        )
        return float(exact)


def _assert_bit_identical(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(actual, expected)
    assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize("solid_angle", [1.0, _PIXEL_SR], ids=["per-sr", "nside64"])
def test_flux_density_to_brightness_temp_rounds_its_factor_once(
    solid_angle: float,
) -> None:
    for freq_hz in _FREQUENCIES_HZ:
        kelvin = flux_density_to_brightness_temp(_VALUES, float(freq_hz), solid_angle)
        factor = _kelvin_per_jansky(float(freq_hz), solid_angle)
        _assert_bit_identical(kelvin, _VALUES * factor)


@pytest.mark.parametrize("solid_angle", [1.0, _PIXEL_SR], ids=["per-sr", "nside64"])
def test_kelvin_to_jansky_rounds_its_factor_once(solid_angle: float) -> None:
    for freq_hz in _FREQUENCIES_HZ:
        factor = _jansky_per_kelvin(float(freq_hz), solid_angle)
        assert (
            rayleigh_jeans_factor(float(freq_hz), solid_angle, dtype=np.float64)
            == factor
        )
        jansky = brightness_temp_to_flux_density(_VALUES, float(freq_hz), solid_angle)
        _assert_bit_identical(jansky, _VALUES * factor)


@pytest.mark.parametrize("is_stokes_i", [True, False], ids=["I", "QUV"])
def test_fits_rows_use_the_shared_factor(is_stokes_i: bool) -> None:
    for freq_hz in _FREQUENCIES_HZ[::10]:
        kelvin = healpix_flux_row_to_brightness_temp(
            _VALUES,
            freq_hz=float(freq_hz),
            omega_pixel=_PIXEL_SR,
            is_stokes_i=is_stokes_i,
            is_flux_unit=True,
            brightness_conversion="rayleigh-jeans",
        )
        _assert_bit_identical(kelvin, _VALUES * _kelvin_per_jansky(float(freq_hz), 1.0))


def test_healpix_data_jy_per_sr_maps_use_the_shared_factor() -> None:
    nside = 4
    frequencies = _FREQUENCIES_HZ[:4]
    maps = np.resize(_VALUES, (4, hp.nside2npix(nside)))
    healpix = HealpixData(
        maps=maps, nside=nside, frequencies=frequencies, i_unit="Jy/sr"
    )
    expected = np.stack(
        [
            maps[index] * _kelvin_per_jansky(float(freq_hz), 1.0)
            for index, freq_hz in enumerate(frequencies)
        ]
    )
    _assert_bit_identical(np.asarray(healpix.maps), expected)


def test_binned_point_flux_uses_the_shared_factors() -> None:
    # One source per pixel at its reference frequency (spectral index 0), so
    # each pixel holds the source's flux exactly before the conversion.
    nside = 8
    pixels = np.arange(0, hp.nside2npix(nside), 4)
    theta, phi = hp.pix2ang(nside, pixels)
    flux = np.abs(np.resize(_VALUES, pixels.size))
    stokes_q = np.resize(_VALUES, pixels.size)[::-1].copy()
    frequencies = _FREQUENCIES_HZ[:3]
    i_maps, q_maps, *_ = point_sources_to_healpix_maps(
        PointSourceHealpixInputs(
            ra_rad=phi,
            dec_rad=np.pi / 2 - theta,
            flux=flux,
            spectral_index=np.zeros(pixels.size),
            spectral_coeffs=None,
            stokes_q=stokes_q,
            stokes_u=np.zeros(pixels.size),
            stokes_v=np.zeros(pixels.size),
            rotation_measure=None,
            ref_frequency=float(frequencies[0]),
        ),
        HealpixConversionConfig(
            nside=nside,
            frequencies=frequencies,
            brightness_conversion="rayleigh-jeans",
            output_dtype=np.float64,
        ),
    )
    assert q_maps is not None
    omega = pixel_solid_angle(nside)
    for index, freq_hz in enumerate(frequencies):
        factor = _kelvin_per_jansky(float(freq_hz), omega)
        _assert_bit_identical(i_maps[index, pixels], flux * factor)
        _assert_bit_identical(q_maps[index, pixels], stokes_q * factor)


#: Units whose scale is not a power of ten, with that scale exactly.
_EXACT_SCALES = {
    "Jy/deg2": "(180/pi)**2",
    "mJy/deg2": "(180/pi)**2 / 1000",
    "MJy/deg2": "(180/pi)**2 * 10**6",
    "Jy/arcsec2": "(648000/pi)**2",
    "mJy/arcsec2": "(648000/pi)**2 / 1000",
    "Jy/arcmin2": "(10800/pi)**2",
    "kJy/arcmin2": "(10800/pi)**2 * 1000",
    "Jy/mas2": "(648000000/pi)**2",
    "0.3 Jy/sr": "mpf(3)/10",
    "3 mJy/sr": "mpf(3)/1000",
    "kJy/sr": "1000",
    "W/(m2 Hz sr)": "mpf(10)**26",
}


#: kJy/sr and W/(m2 Hz sr) are powers of ten, already exact in the skyh5 helper
#: before this change; ``test_sky_skyh5_multifile.py`` pins them there.
_NOT_POWERS_OF_TEN = [
    unit for unit in _EXACT_SCALES if unit not in {"kJy/sr", "W/(m2 Hz sr)"}
]


@pytest.mark.parametrize("unit", _NOT_POWERS_OF_TEN)
def test_skyh5_scale_enters_the_factor_exactly(unit: str) -> None:
    for freq_hz in _FREQUENCIES_HZ[::10]:
        kelvin = skyh5_stokes_slice_to_kelvin(
            _VALUES, unit=unit, freq_hz=float(freq_hz)
        )
        factor = _kelvin_per_jansky(float(freq_hz), 1.0, scale=_EXACT_SCALES[unit])
        _assert_bit_identical(kelvin, _VALUES * factor)


def _write_fits(path: Path, bunit: str, data: np.ndarray) -> str:
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CRPIX1"] = 8.0
    header["CRPIX2"] = 8.0
    header["CDELT1"] = -2.0
    header["CDELT2"] = 2.0
    header["RESTFRQ"] = 1.5e8
    header["BUNIT"] = bunit
    hdu.writeto(path)
    return str(path)


@pytest.mark.parametrize("unit", ["kJy/sr", "Jy/deg2", "kJy/arcmin2"])
def test_fits_scale_enters_the_factor_exactly(tmp_path: Path, unit: str) -> None:
    # The same image read as kelvin gives the reprojected stored values, which
    # the Rayleigh-Jeans load must multiply by the correctly rounded factor.
    data = np.abs(np.resize(_VALUES, (16, 16)))
    precision = PrecisionConfig.double()
    as_stored = load_fits_image(
        _write_fits(tmp_path / "stored.fits", "K", data),
        nside=16,
        representation="healpix_map",
        resampling="interpolate",
        resolution_limit=1e-3,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    ).healpix
    converted = load_fits_image(
        _write_fits(tmp_path / "converted.fits", unit, data),
        nside=16,
        representation="healpix_map",
        resampling="interpolate",
        resolution_limit=1e-3,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    ).healpix
    factor = _kelvin_per_jansky(1.5e8, 1.0, scale=_EXACT_SCALES[unit])
    stored = np.asarray(as_stored.maps[0])
    assert np.count_nonzero(stored) > 10
    _assert_bit_identical(np.asarray(converted.maps[0]), stored * factor)


def test_combined_point_flux_uses_the_shared_factor() -> None:
    # One source per pixel at its reference frequency, combined into a
    # Rayleigh-Jeans HEALPix map: the kelvin of a pixel is its jansky times the
    # factor, not divided by ``rayleigh_jeans_factor``.
    from radiosim.core.sky.combine.healpix import combine_healpix
    from radiosim.core.sky.operations.factories import create_from_arrays

    nside = 8
    pixels = np.arange(0, hp.nside2npix(nside), 4)
    theta, phi = hp.pix2ang(nside, pixels)
    flux = np.abs(np.resize(_VALUES, pixels.size))
    stokes_q = np.resize(_VALUES, pixels.size)[::-1].copy()
    frequencies = _FREQUENCIES_HZ[:3]
    precision = PrecisionConfig.double()
    points = create_from_arrays(
        ra_rad=phi,
        dec_rad=np.pi / 2 - theta,
        flux=flux,
        spectral_index=np.zeros(pixels.size),
        stokes_q=stokes_q,
        stokes_u=np.zeros(pixels.size),
        stokes_v=np.zeros(pixels.size),
        ref_freq=np.full(pixels.size, float(frequencies[0])),
        precision=precision,
    )
    combined = combine_healpix(
        [points],
        ref_nside=nside,
        ref_freqs=frequencies,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    )
    omega = pixel_solid_angle(nside)
    q_maps = combined["healpix_q_maps"]
    assert q_maps is not None
    for index, freq_hz in enumerate(frequencies):
        factor = _kelvin_per_jansky(float(freq_hz), omega)
        _assert_bit_identical(combined["healpix_maps"][index, pixels], flux * factor)
        _assert_bit_identical(q_maps[index, pixels], stokes_q * factor)


@pytest.mark.parametrize("direction", ["jansky_to_kelvin", "kelvin_to_jansky"])
def test_float32_conversions_round_the_float64_product_once(direction: str) -> None:
    # With ``dtype=float32`` the value is cast to float32 and multiplied by the
    # float64 factor in float64; only that product is rounded to float32.
    values = _VALUES.astype(np.float32)
    for freq_hz in _FREQUENCIES_HZ[::10]:
        if direction == "jansky_to_kelvin":
            converted = flux_density_to_brightness_temp(
                values, float(freq_hz), _PIXEL_SR, dtype=np.float32
            )
            factor = _kelvin_per_jansky(float(freq_hz), _PIXEL_SR)
        else:
            converted = brightness_temp_to_flux_density(
                values, float(freq_hz), _PIXEL_SR, dtype=np.float32
            )
            factor = _jansky_per_kelvin(float(freq_hz), _PIXEL_SR)
        assert converted.dtype == np.float32
        _assert_bit_identical(
            converted, (values.astype(np.float64) * factor).astype(np.float32)
        )


@pytest.mark.parametrize(
    "call",
    [
        lambda: rayleigh_jeans_factor(0.0, 1.0, dtype=np.float64),
        lambda: rayleigh_jeans_factor(1e8, 0.0, dtype=np.float64),
        lambda: rayleigh_jeans_factor(-1e8, 1.0, dtype=np.float64),
        lambda: rayleigh_jeans_factor(1e8, -1.0, dtype=np.float64),
        lambda: rayleigh_jeans_factor(float("nan"), 1.0, dtype=np.float64),
        lambda: rayleigh_jeans_factor(float("inf"), 1.0, dtype=np.float64),
        lambda: brightness_temp_to_flux_density(np.ones(2), 0.0, 1.0),
        lambda: brightness_temp_to_flux_density(np.ones(2), 1e8, 0.0),
        lambda: flux_density_to_brightness_temp(np.ones(2), 0.0, 1.0),
        lambda: flux_density_to_brightness_temp(np.ones(2), 1e8, float("inf")),
        lambda: flux_density_to_brightness_temp(np.ones(2), -1e8, 1.0),
    ],
    ids=[
        "factor-zero-frequency",
        "factor-zero-solid-angle",
        "factor-negative-frequency",
        "factor-negative-solid-angle",
        "factor-nan-frequency",
        "factor-inf-frequency",
        "k-to-jy-zero-frequency",
        "k-to-jy-zero-solid-angle",
        "jy-to-k-zero-frequency",
        "jy-to-k-inf-solid-angle",
        "jy-to-k-negative-frequency",
    ],
)
def test_rayleigh_jeans_rejects_a_frequency_or_solid_angle_out_of_range(
    call: object,
) -> None:
    # Before, these returned 0, inf, nan, or the value at |nu| or -Omega.
    with pytest.raises(ValueError, match="must be finite and positive"):
        call()  # type: ignore[operator]


def test_fits_planck_row_applies_the_prefix(tmp_path: Path) -> None:
    # A Planck Stokes-I row is scaled before reprojection: a kJy/sr image loads
    # exactly as the same image times 1000 stored in Jy/sr.
    data = np.abs(np.resize(_VALUES, (16, 16))) + 1.0
    precision = PrecisionConfig.double()
    prefixed = load_fits_image(
        _write_fits(tmp_path / "prefixed.fits", "kJy/sr", data),
        nside=16,
        representation="healpix_map",
        resampling="interpolate",
        resolution_limit=1e-3,
        brightness_conversion="planck",
        precision=precision,
    ).healpix
    unprefixed = load_fits_image(
        _write_fits(tmp_path / "unprefixed.fits", "Jy/sr", data * 1000.0),
        nside=16,
        representation="healpix_map",
        resampling="interpolate",
        resolution_limit=1e-3,
        brightness_conversion="planck",
        precision=precision,
    ).healpix
    assert np.count_nonzero(np.asarray(unprefixed.maps[0])) > 10
    _assert_bit_identical(np.asarray(prefixed.maps[0]), np.asarray(unprefixed.maps[0]))


def test_unit_scale_that_disagrees_with_astropy_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import radiosim.core.sky.support.brightness as brightness

    original = brightness._expand_unit  # pyright: ignore[reportPrivateUsage]

    def off_by_a_part_per_million(unit: object):  # type: ignore[no-untyped-def]
        expanded = original(unit)
        if expanded is None or str(unit) != "Jy / deg2":
            return expanded
        rational, pi_power, bases = expanded
        return rational * (1 + brightness.Fraction(1, 10**6)), pi_power, bases

    monkeypatch.setattr(brightness, "_expand_unit", off_by_a_part_per_million)
    with pytest.warns(UserWarning, match="disagrees with astropy"):
        parsed = brightness.parse_brightness_unit("Jy/deg2", allowed=("Jy/sr",))
    assert parsed.scale == 3282.8063500117437


def test_healpix_data_reports_a_bad_frequency_before_converting() -> None:
    # Guards this change's own first version, where the Jy/sr conversion
    # raised the Rayleigh-Jeans message before the frequency validator ran.
    with pytest.raises(ValueError, match="frequencies"):
        HealpixData(
            maps=np.ones((1, hp.nside2npix(4))),
            nside=4,
            frequencies=np.array([0.0]),
            i_unit="Jy/sr",
        )
