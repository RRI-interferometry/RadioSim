"""Brightness-unit parsing in the HEALPix file loaders (FITS, pyradiosky, skyh5).

Every expected Kelvin value here is computed independently of the loaders:
SI prefixes through :mod:`astropy.units`, and flux-to-temperature through the
first-principles Rayleigh-Jeans law ``T = I_nu c^2 / (2 k_B nu^2)`` with
:mod:`astropy.constants` (``I_nu`` is the surface brightness, i.e. the flux
density divided by the solid angle it occupies). Beam and pixel solid angles
come from the Gaussian-beam formula ``pi BMAJ BMIN / (4 ln 2)`` and the TAN
reference-pixel area ``|CDELT1 CDELT2|``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy import constants as const
from astropy.io import fits

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.fits import load_fits_image
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.support.brightness import (
    parse_brightness_unit,
    scale_by_unit,
)

pytest.importorskip("reproject")

FREQ_HZ = 150e6
CDELT_DEG = 2.0
BMAJ_DEG = 3.0
BMIN_DEG = 2.0
NSIDE = 16


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.extended()


def _rj_kelvin_from_surface_brightness(
    surface_brightness: u.Quantity, freq_hz: float
) -> float:
    """First-principles Rayleigh-Jeans temperature of a surface brightness."""
    intensity = surface_brightness.to(u.W / (u.m**2 * u.Hz * u.sr))
    nu = freq_hz * u.Hz
    temperature = intensity * u.sr * const.c**2 / (2 * const.k_B * nu**2)
    return float(temperature.to_value(u.K))


def _gaussian_beam_sr() -> float:
    bmaj = math.radians(BMAJ_DEG)
    bmin = math.radians(BMIN_DEG)
    return math.pi * bmaj * bmin / (4.0 * math.log(2.0))


def _tan_pixel_sr() -> float:
    return math.radians(CDELT_DEG) ** 2


def _tan_pixel_areas(n: int = 16, crpix: float = 8.0) -> np.ndarray:
    """Exact solid angles of the TAN image's pixels (independent oracle).

    The gnomonic area element is ``dx dy / (1 + x^2 + y^2)^(3/2)``; its
    x-integral is closed form, the y-integral 40-point Gauss-Legendre.
    """
    c = math.radians(CDELT_DEG)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    x1 = c * (xx + 1 - crpix - 0.5)
    x2 = x1 + c
    y1 = c * (yy + 1 - crpix - 0.5)
    y2 = y1 + c
    total = np.zeros((n, n))
    for node, weight in zip(nodes, weights, strict=True):
        y = 0.5 * (y1 + y2) + 0.5 * (y2 - y1) * node
        a2 = 1.0 + y * y
        inner = x2 / (a2 * np.sqrt(a2 + x2 * x2)) - x1 / (a2 * np.sqrt(a2 + x1 * x1))
        total += 0.5 * (y2 - y1) * weight * inner
    return total


def _expected_kelvin(value: float, oracle_unit: str, freq_hz: float) -> float:
    """Independent oracle for one uniform FITS pixel value in ``oracle_unit``.

    ``oracle_unit`` is the astropy spelling of the unit the FITS BUNIT means
    (``JY/BEAM`` means ``Jy/beam``; ``K_RJ`` means ``K``).
    """
    quantity = value * u.Unit(oracle_unit)
    if quantity.unit.is_equivalent(u.K):
        return float(quantity.to_value(u.K))
    if quantity.unit.is_equivalent(u.Jy / u.sr):
        return _rj_kelvin_from_surface_brightness(quantity, freq_hz)
    if quantity.unit.is_equivalent(u.Jy / u.beam):
        flux_jy = quantity.to_value(u.Jy / u.beam)
        return _rj_kelvin_from_surface_brightness(
            flux_jy / _gaussian_beam_sr() * u.Jy / u.sr, freq_hz
        )
    if quantity.unit.is_equivalent(u.Jy / u.pix):
        flux_jy = quantity.to_value(u.Jy / u.pix)
        return _rj_kelvin_from_surface_brightness(
            flux_jy / _tan_pixel_sr() * u.Jy / u.sr, freq_hz
        )
    raise AssertionError(f"oracle does not cover {oracle_unit!r}")


def _celestial_header(header: fits.Header) -> None:
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = 30.0
    header["CRVAL2"] = -20.0
    header["CRPIX1"] = 8.0
    header["CRPIX2"] = 8.0
    header["CDELT1"] = -CDELT_DEG
    header["CDELT2"] = CDELT_DEG
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"


def _write_uniform_image(
    tmp_path: Path,
    *,
    bunit: str | None,
    value: float,
    stem: str,
    pixel_weights: np.ndarray | None = None,
) -> str:
    data = np.full((16, 16), value, dtype=np.float64)
    if pixel_weights is not None:
        data = data * pixel_weights
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    _celestial_header(header)
    header["RESTFRQ"] = FREQ_HZ
    if bunit is not None:
        header["BUNIT"] = bunit
    header["BMAJ"] = BMAJ_DEG
    header["BMIN"] = BMIN_DEG
    path = tmp_path / f"{stem}.fits"
    hdu.writeto(path)
    return str(path)


def _covered_values(row: np.ndarray) -> np.ndarray:
    covered = row[row != 0]
    assert covered.size > 20
    return covered


def _is_jy_beam(path: str) -> bool:
    """Whether the file's BUNIT parses as Jy/beam (needs beam_convolved)."""
    try:
        unit = parse_brightness_unit(fits.getheader(path).get("BUNIT"), source=path)
    except ValueError:
        return False
    return unit.kind == "Jy/beam"


def _load(path: str, precision: PrecisionConfig):
    return load_fits_image(
        path,
        representation="healpix_map",
        nside=NSIDE,
        resampling="interpolate",
        resolution_limit=1e-3,
        beam_convolved=True if _is_jy_beam(path) else None,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    )


def _assert_family(
    tmp_path: Path,
    precision: PrecisionConfig,
    cases: list[tuple[str, float, str]],
    *,
    per_pixel_flux: bool = False,
) -> None:
    """Each case is ``(BUNIT written to the file, pixel value, oracle unit)``.

    ``per_pixel_flux`` writes a flux per pixel (Jy/pixel) as ``value`` times
    the pixel's exact solid angle over ``_tan_pixel_sr()``, so the sky's
    surface brightness is the same everywhere: ``value / _tan_pixel_sr()``.
    """
    weights = _tan_pixel_areas() / _tan_pixel_sr() if per_pixel_flux else None
    for index, (bunit, value, oracle_unit) in enumerate(cases):
        path = _write_uniform_image(
            tmp_path,
            bunit=bunit,
            value=value,
            stem=f"image_{index}",
            pixel_weights=weights,
        )
        sky = _load(path, precision)
        assert sky.healpix is not None
        covered = _covered_values(np.asarray(sky.healpix.maps[0], dtype=np.float64))
        expected = _expected_kelvin(value, oracle_unit, FREQ_HZ)
        np.testing.assert_allclose(
            covered,
            expected,
            rtol=1e-9,
            err_msg=f"BUNIT={bunit!r}",
        )


# --------------------------------------------------------------------------- #
# FITS BUNIT
# --------------------------------------------------------------------------- #


def test_fits_temperature_bunits_scale_si_prefixes(tmp_path, precision):
    _assert_family(
        tmp_path,
        precision,
        [
            ("K", 2.5, "K"),
            ("mK", 2.5, "mK"),
            ("uK", 2.5, "uK"),
            ("K_RJ", 4.0, "K"),
        ],
    )


def test_fits_jy_per_beam_bunits_scale_si_prefixes(tmp_path, precision):
    _assert_family(
        tmp_path,
        precision,
        [
            ("Jy/beam", 2.5, "Jy/beam"),
            ("JY/BEAM", 2.5, "Jy/beam"),
            ("mJy/beam", 2.5, "mJy/beam"),
            ("uJy/beam", 2.5, "uJy/beam"),
        ],
    )


def test_fits_jy_per_sr_bunits_scale_si_prefixes(tmp_path, precision):
    _assert_family(
        tmp_path,
        precision,
        [
            ("Jy/sr", 7.0, "Jy/sr"),
            ("MJy/sr", 7.0, "MJy/sr"),
            ("mJy/sr", 7.0, "mJy/sr"),
        ],
    )


def test_fits_jy_per_pixel_bunits_scale_si_prefixes(tmp_path, precision):
    _assert_family(
        tmp_path,
        precision,
        [
            ("Jy/pixel", 2.5, "Jy/pixel"),
            ("JY/PIXEL", 2.5, "Jy/pixel"),
            ("mJy/pixel", 2.5, "mJy/pixel"),
        ],
        per_pixel_flux=True,
    )


@pytest.mark.parametrize(
    "bunit",
    ["mK", "mJy/beam"],
)
def test_fits_frequency_cube_scales_si_prefixes_per_channel(tmp_path, precision, bunit):
    freqs_hz = np.array([120e6, 180e6])
    values = np.array([3.0, 5.0])
    data = np.empty((2, 16, 16), dtype=np.float64)
    data[0] = values[0]
    data[1] = values[1]
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    _celestial_header(header)
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = freqs_hz[0]
    header["CRPIX3"] = 1.0
    header["CDELT3"] = freqs_hz[1] - freqs_hz[0]
    header["CUNIT3"] = "Hz"
    header["BUNIT"] = bunit
    header["BMAJ"] = BMAJ_DEG
    header["BMIN"] = BMIN_DEG
    path = tmp_path / "cube.fits"
    hdu.writeto(path)

    sky = _load(str(path), precision)
    assert sky.healpix is not None
    np.testing.assert_allclose(sky.healpix.frequencies, freqs_hz)
    for channel in range(2):
        covered = _covered_values(
            np.asarray(sky.healpix.maps[channel], dtype=np.float64)
        )
        expected = _expected_kelvin(values[channel], bunit, freqs_hz[channel])
        np.testing.assert_allclose(covered, expected, rtol=1e-9)


@pytest.mark.parametrize(
    ("cunit", "scale"),
    [
        (None, 1.0),
        ("Hz", 1.0),
        ("kHz", 1e3),
        ("MHz", 1e6),
        ("GHZ", 1e9),
        ("THz", 1e12),
    ],
)
def test_fits_frequency_axis_cunit_scales_onto_hz(tmp_path, precision, cunit, scale):
    data = np.full((1, 16, 16), 1.0, dtype=np.float64)
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    _celestial_header(header)
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = 150e6 / scale
    header["CRPIX3"] = 1.0
    header["CDELT3"] = 1e6 / scale
    if cunit is not None:
        header["CUNIT3"] = cunit
    header["BUNIT"] = "K"
    path = tmp_path / "cube.fits"
    hdu.writeto(path)

    sky = _load(str(path), precision)
    assert sky.healpix is not None
    np.testing.assert_allclose(sky.healpix.frequencies, [150e6], rtol=1e-12)


@pytest.mark.parametrize("cunit", ["furlongs", "Hertz"])
def test_fits_unrecognised_frequency_cunit_raises(tmp_path, precision, cunit):
    data = np.full((1, 16, 16), 1.0, dtype=np.float64)
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    _celestial_header(header)
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = 150.0
    header["CRPIX3"] = 1.0
    header["CDELT3"] = 1.0
    header["CUNIT3"] = cunit
    header["BUNIT"] = "K"
    path = tmp_path / "bad_cunit.fits"
    hdu.writeto(path)

    # WCSLIB or the loader rejects it; either way it is never read as Hz.
    with pytest.raises(ValueError):
        _load(str(path), precision)


def test_fits_missing_bunit_raises(tmp_path, precision):
    path = _write_uniform_image(tmp_path, bunit=None, value=1.0, stem="no_bunit")
    with pytest.raises(ValueError, match=r"BUNIT.*never assumed to be Kelvin"):
        _load(path, precision)


def test_fits_empty_bunit_raises(tmp_path, precision):
    path = _write_uniform_image(tmp_path, bunit="", value=1.0, stem="empty_bunit")
    with pytest.raises(ValueError, match=r"BUNIT.*empty.*Accepted units"):
        _load(path, precision)


@pytest.mark.parametrize("bunit", ["furlongs", "Jy", "MJY/SR", "K_CMB"])
def test_fits_unrecognised_bunit_raises_naming_value_and_accepted_units(
    tmp_path, precision, bunit
):
    path = _write_uniform_image(tmp_path, bunit=bunit, value=1.0, stem="bad_bunit")
    with pytest.raises(ValueError) as excinfo:
        _load(path, precision)
    message = str(excinfo.value)
    assert repr(bunit) in message
    assert "BUNIT" in message
    assert "Accepted units" in message
    assert "mJy/beam" in message


@pytest.mark.parametrize("bunit", ["dex(K)", "mag(K)", "dB(K)", "dex(Jy/beam)"])
def test_fits_logarithmic_bunit_is_refused(tmp_path, precision, bunit):
    # astropy reads dex(K) as a unit whose value 1 converts to 10 K; a stored
    # 2.0 was loaded as 20 K, not as 10**2 K, and not refused.
    path = _write_uniform_image(tmp_path, bunit=bunit, value=2.0, stem="log_bunit")
    with pytest.raises(ValueError) as excinfo:
        _load(path, precision)
    message = str(excinfo.value)
    assert "BUNIT" in message
    assert repr(bunit) in message
    assert "is a logarithmic or structured unit" in message


@pytest.mark.parametrize(
    "unit", ["dex(K)", "mag(K)", "dB(K)", "dex(Jy/sr)", "dex(Jy/beam)", "(K, mK)"]
)
def test_parser_refuses_logarithmic_and_structured_units(unit):
    with pytest.raises(ValueError, match="is a logarithmic or structured unit"):
        parse_brightness_unit(unit)


#: Every SI prefix astropy knows, smallest to largest.
_SI_PREFIXES = "qryzafpnum kMGTPEZYRQ".replace(" ", "")


def _prefix_test_values() -> np.ndarray:
    """5,000 signed values across the float64 range, plus edge values."""
    rng = np.random.default_rng(20261202)
    spread = rng.standard_normal(5000) * 10.0 ** rng.uniform(-300, 300, 5000)
    edges = [0.0, -0.0, 5e-324, -5e-324, 2.2e-308, 1.0, 1.7e308, -1.7e308]
    return np.concatenate([spread, edges])


def _correctly_rounded(value: float, scale: Fraction) -> float:
    try:
        result = float(Fraction(value) * scale)
    except OverflowError:
        return math.copysign(math.inf, value)
    return math.copysign(result, value) if result == 0 else result


@pytest.mark.parametrize("prefix", list(_SI_PREFIXES))
def test_every_si_prefix_is_applied_exactly(prefix):
    unit = u.Unit(f"{prefix}K")
    exponent = round(math.log10(unit.to(u.K)))
    scale = Fraction(10) ** exponent
    assert prefix in "qryYRQ" or abs(exponent) <= 21
    values = _prefix_test_values()

    scaled = scale_by_unit(values, unit.to(u.K))

    expected = np.array([_correctly_rounded(v, scale) for v in values.tolist()])
    # Bit for bit: the sign of zero and infinities included.
    np.testing.assert_array_equal(scaled.view(np.int64), expected.view(np.int64))


@pytest.mark.parametrize("prefix", ["q", "Q"])
def test_outer_prefixes_keep_shape_nan_and_infinities(prefix):
    scale = u.Unit(f"{prefix}K").to(u.K)
    values = np.array([[np.nan, np.inf], [-np.inf, 3.0]], dtype=np.float32)

    scaled = scale_by_unit(values, scale)

    assert scaled.dtype == np.float64
    assert scaled.shape == (2, 2)
    assert np.isnan(scaled[0, 0])
    assert scaled[0, 1] == np.inf
    assert scaled[1, 0] == -np.inf
    assert scaled[1, 1] == float(3 * Fraction(10) ** round(math.log10(scale)))


# --------------------------------------------------------------------------- #
# pyradiosky HEALPix files
# --------------------------------------------------------------------------- #

PSKY_NSIDE = 4
PSKY_NPIX = 12 * PSKY_NSIDE**2


def _pixel_values() -> np.ndarray:
    return 1.0 + np.arange(PSKY_NPIX, dtype=np.float64) / PSKY_NPIX


def _write_psky_healpix(path: Path, unit: u.UnitBase, freq_hz: float) -> np.ndarray:
    from pyradiosky import SkyModel as PyRadioSkyModel

    values = _pixel_values()
    stokes = np.zeros((4, 1, PSKY_NPIX), dtype=np.float64)
    stokes[0, 0, :] = values
    stokes[1, 0, :] = 0.1 * values
    stokes[2, 0, :] = -0.2 * values
    sky = PyRadioSkyModel(
        component_type="healpix",
        nside=PSKY_NSIDE,
        hpx_order="ring",
        hpx_inds=np.arange(PSKY_NPIX),
        spectral_type="full",
        freq_array=np.array([freq_hz]) * u.Hz,
        stokes=stokes * unit,
        frame="icrs",
    )
    sky.write_skyh5(str(path), clobber=True)
    return stokes[:, 0, :]


def _independent_kelvin(values: np.ndarray, unit: u.UnitBase, freq_hz: float):
    quantity = values * unit
    if quantity.unit.is_equivalent(u.K):
        return quantity.to_value(u.K)
    intensity = quantity.to(u.W / (u.m**2 * u.Hz * u.sr))
    nu = freq_hz * u.Hz
    return (intensity * u.sr * const.c**2 / (2 * const.k_B * nu**2)).to_value(u.K)


def _assert_psky_family(tmp_path, precision, units):
    for index, unit in enumerate(units):
        path = tmp_path / f"psky_{index}.skyh5"
        stokes = _write_psky_healpix(path, unit, FREQ_HZ)
        sky = load_pyradiosky_file(str(path), precision=precision)
        assert sky.healpix is not None
        np.testing.assert_allclose(
            sky.healpix.maps[0],
            _independent_kelvin(stokes[0], unit, FREQ_HZ),
            rtol=1e-9,
            err_msg=f"unit={unit}",
        )
        assert sky.healpix.q_maps is not None
        np.testing.assert_allclose(
            sky.healpix.q_maps[0],
            _independent_kelvin(stokes[1], unit, FREQ_HZ),
            rtol=1e-9,
            err_msg=f"unit={unit}",
        )


def test_pyradiosky_temperature_units_convert_exactly_to_kelvin(tmp_path, precision):
    _assert_psky_family(tmp_path, precision, [u.K, u.mK, u.uK])


def test_pyradiosky_jy_per_sr_units_scale_prefix_before_rj(tmp_path, precision):
    _assert_psky_family(tmp_path, precision, [u.Jy / u.sr, u.mJy / u.sr, u.MJy / u.sr])


# --------------------------------------------------------------------------- #
# skyh5_multifile HEALPix stacks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "unit",
    [u.mK, u.mJy / u.sr],
    ids=["mK", "mJy_per_sr"],
)
def test_skyh5_multifile_scales_si_prefixes(tmp_path, precision, unit):
    freqs_hz = [100e6, 160e6]
    written = []
    paths = []
    for freq_hz in freqs_hz:
        path = tmp_path / f"chan_{int(freq_hz)}.skyh5"
        written.append(_write_psky_healpix(path, unit, freq_hz))
        paths.append(str(path))

    sky = load_skyh5_multifile(filenames=paths, precision=precision)
    assert sky.healpix is not None
    for channel, freq_hz in enumerate(freqs_hz):
        np.testing.assert_allclose(
            sky.healpix.maps[channel],
            _independent_kelvin(written[channel][0], unit, freq_hz),
            rtol=1e-9,
        )
        assert sky.healpix.u_maps is not None
        np.testing.assert_allclose(
            sky.healpix.u_maps[channel],
            _independent_kelvin(written[channel][2], unit, freq_hz),
            rtol=1e-9,
        )


@pytest.mark.parametrize("bad_unit", ["", "furlongs", "Jy / beam"])
def test_skyh5_multifile_rejects_undeclared_or_unsupported_unit(
    tmp_path, precision, bad_unit
):
    path = tmp_path / "chan.skyh5"
    _write_psky_healpix(path, u.K, FREQ_HZ)
    with h5py.File(path, "r+") as handle:
        handle["Data/stokes"].attrs["unit"] = bad_unit
    with pytest.raises(ValueError, match=r"Data/stokes unit.*Accepted units"):
        load_skyh5_multifile(filenames=[str(path)], precision=precision)
