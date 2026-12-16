"""Stokes-I brightness convention: Rayleigh-Jeans by default, strict Planck.

Radio sky maps written in kelvin are Rayleigh-Jeans brightness temperatures,
``T_RJ = c^2 I / (2 k nu^2)``, so the default ``brightness_conversion`` is
``"rayleigh-jeans"`` everywhere a default exists. The conversion is linear and
sign-preserving: zero-mean (mean-subtracted, interferometric) maps keep their
negative pixels. ``"planck"`` is an explicit opt-in for thermodynamic
temperatures and rejects every Stokes-I pixel with ``T <= 0`` or a non-finite
value rather than zeroing it.

Every oracle here is written from first principles with ``scipy.constants``:

* Rayleigh-Jeans intensity ``I = 2 k T nu^2 / c^2``;
* Planck intensity ``B_nu(T) = 2 h nu^3 / c^2 / (exp(h nu / k T) - 1)``.

The visibility oracle is the *point-source* direct-sum solver (a different
code path, with no brightness conversion at all): a HEALPix pixel of intensity
``I`` is a point source of flux ``I * Omega_pix`` at the pixel centre, so the
HEALPix run must equal a point-source run whose fluxes the test computes from
those formulae.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy import constants as sc

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    SourceSubtractionStatus,
    brightness_temp_to_flux_density,
    create_from_arrays,
    flux_density_to_brightness_temp,
    prepare_sky_model,
    subtract_bright_sources,
)
from radiosim.core.sky.combine.healpix import combine_healpix
from radiosim.core.sky.containers.constants import BrightnessConversion
from radiosim.core.sky.loaders.fits import load_fits_image
from radiosim.core.sky.operations import factories
from radiosim.core.sky.registry import loader_registry
from radiosim.io.config import SkyModelConfig
from tests.fixtures.configs import valid_config_mapping, visibility_section

#: Coarse grid: the oracle is exact at any ``nside``; small keeps runs fast.
NSIDE = 16
OMEGA_PIX = 4.0 * np.pi / (12 * NSIDE**2)
JY = 1e-26  # W m^-2 Hz^-1
NEAR_TRANSIT_START = "2025-01-01T15:50:00"


def _rj_intensity_jy_sr(temperature_k: np.ndarray, freq_hz: float) -> np.ndarray:
    """Rayleigh-Jeans surface brightness in Jy/sr, ``2 k T nu^2 / c^2``."""
    return 2.0 * sc.k * np.asarray(temperature_k) * freq_hz**2 / sc.c**2 / JY


def _planck_intensity_jy_sr(temperature_k: np.ndarray, freq_hz: float) -> np.ndarray:
    """Planck surface brightness in Jy/sr, ``2 h nu^3 / c^2 / (e^x - 1)``."""
    x = sc.h * freq_hz / (sc.k * np.asarray(temperature_k))
    return 2.0 * sc.h * freq_hz**3 / sc.c**2 / np.expm1(x) / JY


# --------------------------------------------------------------------------- #
# File writers (inputs only; neither is code under test)
# --------------------------------------------------------------------------- #


def _write_full_sky_fits(path: Path, image_k: np.ndarray) -> None:
    """Write an all-sky plate-carree image in kelvin (1 deg pixels)."""
    header = fits.PrimaryHDU(image_k).header
    header["CTYPE1"] = "RA---CAR"
    header["CTYPE2"] = "DEC--CAR"
    header["CRPIX1"] = 181.0
    header["CRPIX2"] = 91.0
    header["CRVAL1"] = 180.0
    header["CRVAL2"] = 0.0
    header["CDELT1"] = -1.0
    header["CDELT2"] = 1.0
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["BUNIT"] = "K"
    fits.PrimaryHDU(image_k, header=header).writeto(path, overwrite=True)


def _uniform_image(temperature_k: float) -> np.ndarray:
    return np.full((181, 361), temperature_k, dtype=np.float64)


def _zero_mean_image() -> np.ndarray:
    """A mean-subtracted large-scale pattern with negative and positive pixels."""
    ra = np.radians(np.linspace(360.0, 0.0, 361))
    dec = np.radians(np.linspace(-90.0, 90.0, 181))
    ra_grid, dec_grid = np.meshgrid(ra, dec)
    pattern = 0.04 * np.cos(dec_grid) * np.cos(2.0 * ra_grid) + 0.01 * np.sin(
        3.0 * dec_grid
    )
    return pattern - pattern.mean()


def _write_point_skyh5(path: Path, pixels: np.ndarray, flux_jy: np.ndarray) -> None:
    """Point sources at HEALPix pixel centres (ICRS, RING), flat spectrum."""
    from pyradiosky import SkyModel as PyRadioSkyModel

    theta, phi = hp.pix2ang(NSIDE, pixels)
    stokes = np.zeros((4, 1, pixels.size), dtype=np.float64)
    stokes[0, 0] = flux_jy
    PyRadioSkyModel(
        name=[f"pix{int(p)}" for p in pixels],
        skycoord=SkyCoord(
            ra=phi * u.rad, dec=(np.pi / 2.0 - theta) * u.rad, frame="icrs"
        ),
        spectral_type="flat",
        stokes=stokes * u.Jy,
    ).write_skyh5(str(path), clobber=True)


# --------------------------------------------------------------------------- #
# Simulator harness
# --------------------------------------------------------------------------- #


def _run(
    directory: Path,
    source: dict[str, Any],
    *,
    freq_hz: float,
    representation: str,
    sky_model_extra: dict[str, Any] | None = None,
) -> np.ndarray:
    """Run the public Simulator and return its visibility cube."""
    directory.mkdir(parents=True, exist_ok=True)
    sky_model: dict[str, Any] = {"sources": [source]}
    if sky_model_extra:
        sky_model.update(sky_model_extra)
    mapping = valid_config_mapping(
        directory,
        obs_time={
            "start_time": NEAR_TRANSIT_START,
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [freq_hz],
            "channel_widths_hz": [1e6],
        },
        baseline_selection={"correlations": "all"},
        sky_model=sky_model,
        visibility=visibility_section(representation),
        # Float64 maps and output so the oracle comparison resolves 1e-10.
        execution={
            "precision": {"preset": None, "sky_model": {"healpix_maps": "float64"}}
        },
    )
    simulator = Simulator.from_mapping(mapping, base_dir=directory)
    return simulator.run(progress=False).visibilities


def _fits_source(path: Path) -> dict[str, Any]:
    return {
        "kind": "fits_image",
        "filename": str(path),
        "representation": "healpix_map",
        "nside": NSIDE,
        "resampling": "interpolate",
        "resolution_limit": 1e-3,
    }


def _point_oracle(
    directory: Path, flux_jy: np.ndarray, *, freq_hz: float
) -> np.ndarray:
    """Point-source visibilities of per-pixel fluxes ``flux_jy`` (any sign).

    The direct sum is linear in the source fluxes, so positive and negative
    pixels run as two positive-flux catalogues and are subtracted.
    """
    pixels = np.arange(flux_jy.size)
    total: np.ndarray | None = None
    for sign, name in ((1.0, "positive"), (-1.0, "negative")):
        selected = pixels[sign * flux_jy > 0.0]
        if selected.size == 0:
            continue
        path = directory / f"{name}.skyh5"
        directory.mkdir(parents=True, exist_ok=True)
        _write_point_skyh5(path, selected, sign * flux_jy[selected])
        vis = _run(
            directory / name,
            {
                "kind": "pyradiosky_file",
                "filename": str(path),
                "reference_frequency_hz": freq_hz,
            },
            freq_hz=freq_hz,
            representation="point_sources",
        )
        total = sign * vis if total is None else total + sign * vis
    assert total is not None
    return total


#: The precision the Simulator harness runs at (float64 HEALPix maps).
FLOAT64_MAPS = PrecisionConfig.double().with_overrides(
    sky_model={"healpix_maps": "float64"}
)


def _loaded_map(path: Path, freq_hz: float, **kwargs: Any) -> SkyModel:
    """Load ``path`` exactly as the Simulator harness's ``fits_image`` does."""
    return load_fits_image(
        str(path),
        representation="healpix_map",
        nside=NSIDE,
        resampling="interpolate",
        resolution_limit=1e-3,
        frequencies=np.array([freq_hz]),
        precision=FLOAT64_MAPS,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# 1. Independent Rayleigh-Jeans oracle for a uniform sky
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("temperature_k", "freq_hz"),
    [(5e-3, 120e6), (100.0, 150e6)],
    ids=["5mK-120MHz", "100K-150MHz"],
)
def test_uniform_sky_default_convention_is_rayleigh_jeans(
    tmp_path: Path, temperature_k: float, freq_hz: float
) -> None:
    expected_jy_sr = float(_rj_intensity_jy_sr(temperature_k, freq_hz))

    # The conversion itself, through the public helper's default convention.
    converted = brightness_temp_to_flux_density(np.array([temperature_k]), freq_hz, 1.0)
    np.testing.assert_allclose(converted, expected_jy_sr, rtol=1e-10, atol=0.0)

    # The public loader labels the map Rayleigh-Jeans and stores it unchanged.
    image = tmp_path / "uniform.fits"
    _write_full_sky_fits(image, _uniform_image(temperature_k))
    sky = _loaded_map(image, freq_hz)
    assert sky.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS
    assert sky.healpix is not None
    # (bilinear reprojection of a constant image is exact up to rounding)
    np.testing.assert_allclose(sky.healpix.maps[0], temperature_k, rtol=1e-14)

    # The Simulator's HEALPix solver against the point-source oracle whose
    # every pixel carries flux 2 k T nu^2 / c^2 * Omega_pix.
    healpix_vis = _run(
        tmp_path / "healpix",
        _fits_source(image),
        freq_hz=freq_hz,
        representation="healpix_map",
    )
    oracle_vis = _point_oracle(
        tmp_path / "oracle",
        np.full(12 * NSIDE**2, expected_jy_sr * OMEGA_PIX),
        freq_hz=freq_hz,
    )
    assert np.any(oracle_vis != 0)
    np.testing.assert_allclose(healpix_vis, oracle_vis, rtol=1e-10, atol=0.0)


# --------------------------------------------------------------------------- #
# 2. Mean-subtracted maps keep their negative pixels
# --------------------------------------------------------------------------- #


def test_mean_subtracted_map_keeps_negative_pixels(tmp_path: Path) -> None:
    freq_hz = 120e6
    image = tmp_path / "zero_mean.fits"
    _write_full_sky_fits(image, _zero_mean_image())

    sky = _loaded_map(image, freq_hz)
    assert sky.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS
    assert sky.healpix is not None
    temperatures = np.asarray(sky.healpix.maps[0], dtype=np.float64)
    negative = temperatures < 0.0
    assert negative.sum() > temperatures.size // 4
    assert (temperatures > 0.0).sum() > temperatures.size // 4

    # Pixel by pixel, negatives included, through the default convention.
    expected = _rj_intensity_jy_sr(temperatures, freq_hz) * OMEGA_PIX
    converted = brightness_temp_to_flux_density(temperatures, freq_hz, OMEGA_PIX)
    np.testing.assert_allclose(converted, expected, rtol=1e-12, atol=0.0)
    assert np.all(converted[negative] < 0.0)

    # Through the Simulator with default settings: the HEALPix run equals the
    # point oracle carrying each pixel's signed Rayleigh-Jeans flux.
    healpix_vis = _run(
        tmp_path / "healpix",
        _fits_source(image),
        freq_hz=freq_hz,
        representation="healpix_map",
    )
    oracle_vis = _point_oracle(tmp_path / "oracle", expected, freq_hz=freq_hz)
    scale = np.abs(oracle_vis).max()
    assert scale > 0.0
    np.testing.assert_allclose(healpix_vis, oracle_vis, rtol=1e-9, atol=1e-12 * scale)


# --------------------------------------------------------------------------- #
# 3. Explicit Planck: rejects T <= 0, matches B_nu(T) otherwise
# --------------------------------------------------------------------------- #


def test_explicit_planck_rejects_non_positive_and_matches_planck_law(
    tmp_path: Path,
) -> None:
    freq_hz = 120e6
    planck = {"brightness_conversion": "planck"}

    # A map with negative pixels under Planck raises through the Simulator ...
    zero_mean = tmp_path / "zero_mean.fits"
    _write_full_sky_fits(zero_mean, _zero_mean_image())
    with pytest.raises(ValueError, match=r"brightness_conversion='planck'.*T <= 0"):
        _run(
            tmp_path / "planck_negative",
            _fits_source(zero_mean),
            freq_hz=freq_hz,
            representation="healpix_map",
            sky_model_extra=planck,
        )

    # ... an exactly-zero patch raises as well, naming the pixel count ...
    zero_pixel = _uniform_image(10.0)
    zero_pixel[80:101, 170:191] = 0.0
    zero_path = tmp_path / "zero_pixel.fits"
    _write_full_sky_fits(zero_path, zero_pixel)
    zero_sky = _loaded_map(zero_path, freq_hz, brightness_conversion="planck")
    assert zero_sky.healpix is not None
    n_zero = int(np.count_nonzero(zero_sky.healpix.maps[0] <= 0.0))
    assert n_zero >= 1
    with pytest.raises(ValueError, match=rf"for {n_zero} of"):
        _run(
            tmp_path / "planck_zero",
            _fits_source(zero_path),
            freq_hz=freq_hz,
            representation="healpix_map",
            sky_model_extra=planck,
        )

    # ... and so does HEALPix combination, which used to zero those pixels.
    negative_sky = _loaded_map(zero_mean, freq_hz, brightness_conversion="planck")
    assert negative_sky.healpix is not None
    with pytest.raises(ValueError, match=r"brightness_conversion='planck'"):
        combine_healpix(
            [negative_sky, negative_sky.replace(model_name="copy")],
            ref_nside=NSIDE,
            ref_freqs=negative_sky.healpix.frequencies,
            brightness_conversion="planck",
            precision=PrecisionConfig.double(),
        )

    # A non-finite temperature is outside the Planck domain too.
    with pytest.raises(ValueError, match=r"1 non-finite"):
        brightness_temp_to_flux_density(
            np.array([10.0, np.nan]), freq_hz, 1.0, method="planck"
        )

    # With every pixel strictly positive, Planck equals B_nu(T) written here.
    temperature_k = 5e-3
    expected_jy_sr = float(_planck_intensity_jy_sr(temperature_k, freq_hz))
    np.testing.assert_allclose(
        brightness_temp_to_flux_density(
            np.array([temperature_k]), freq_hz, 1.0, method="planck"
        ),
        expected_jy_sr,
        rtol=1e-10,
        atol=0.0,
    )
    uniform = tmp_path / "uniform.fits"
    _write_full_sky_fits(uniform, _uniform_image(temperature_k))
    healpix_vis = _run(
        tmp_path / "planck_healpix",
        _fits_source(uniform),
        freq_hz=freq_hz,
        representation="healpix_map",
        sky_model_extra=planck,
    )
    oracle_vis = _point_oracle(
        tmp_path / "planck_oracle",
        np.full(12 * NSIDE**2, expected_jy_sr * OMEGA_PIX),
        freq_hz=freq_hz,
    )
    np.testing.assert_allclose(healpix_vis, oracle_vis, rtol=1e-10, atol=0.0)
    # Not the Rayleigh-Jeans value: at 5 mK and 120 MHz they differ by ~2x.
    rj_jy_sr = float(_rj_intensity_jy_sr(temperature_k, freq_hz))
    assert expected_jy_sr / rj_jy_sr == pytest.approx(0.6, abs=0.1)


def test_explicit_planck_inverse_rejects_negative_flux() -> None:
    # Negative intensity has no Planck temperature; empty (0 Jy) pixels map to
    # exactly 0 K only when the caller declares them empty.
    flux = np.array([1.0, 0.0, -1.0])
    with pytest.raises(ValueError, match=r"brightness_conversion='planck'"):
        flux_density_to_brightness_temp(
            flux, 150e6, 1e-4, method="planck", zero_flux_is_empty=True
        )
    out = flux_density_to_brightness_temp(
        flux[:2], 150e6, 1e-4, method="planck", zero_flux_is_empty=True
    )
    assert out[1] == 0.0
    i_nu = flux[0] * JY / 1e-4
    expected = sc.h * 150e6 / (sc.k * np.log1p(2 * sc.h * 150e6**3 / (sc.c**2 * i_nu)))
    np.testing.assert_allclose(out[0], expected, rtol=1e-12)


# --------------------------------------------------------------------------- #
# 4. subtract_bright_sources keeps negative pixels under Rayleigh-Jeans
# --------------------------------------------------------------------------- #


def _signed_background_with_source(
    convention: str,
) -> tuple[SkyModel, np.ndarray]:
    nside = 32
    npix = hp.nside2npix(nside)
    frequencies = np.array([150e6, 160e6])
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    background = 0.2 * np.sin(theta) * np.cos(3.0 * phi)
    maps = np.repeat(background[None, :], frequencies.size, axis=0)

    # One bright Gaussian source, 20 Jy, written in K_RJ from first principles.
    src_ra, src_dec = 1.0, 0.2
    sigma = 1.5 * hp.nside2resol(nside) / 2.355
    pixel_sr = 4.0 * np.pi / npix
    patch = hp.query_disc(nside, hp.ang2vec(np.pi / 2 - src_dec, src_ra), 5 * sigma)
    p_theta, p_phi = hp.pix2ang(nside, patch)
    cos_d = np.sin(p_theta) * np.cos(src_dec) * np.cos(p_phi - src_ra) + np.cos(
        p_theta
    ) * np.sin(src_dec)
    dist = np.arccos(np.clip(cos_d, -1.0, 1.0))
    for fi, freq in enumerate(frequencies):
        flux = 20.0 / (2 * np.pi * sigma**2) * np.exp(-0.5 * dist**2 / sigma**2)
        maps[fi, patch] += (
            flux * pixel_sr * JY / (2 * sc.k * freq**2 / sc.c**2) / (pixel_sr)
        )

    far = np.arccos(
        np.clip(
            np.sin(theta) * np.cos(src_dec) * np.cos(phi - src_ra)
            + np.cos(theta) * np.sin(src_dec),
            -1.0,
            1.0,
        )
    ) > 20 * hp.nside2resol(nside)
    sky = SkyModel(
        healpix=HealpixData(maps=maps, nside=nside, frequencies=frequencies),
        brightness_conversion=convention,
        provenance=SkyProvenance(
            angular_resolution_rad=(hp.nside2resol(nside), np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=PrecisionConfig.double(),
    )
    return sky, far


def test_subtract_bright_sources_keeps_negative_pixels_under_rayleigh_jeans() -> None:
    sky, far = _signed_background_with_source("rayleigh-jeans")
    assert sky.healpix is not None
    before = np.asarray(sky.healpix.maps)
    assert np.count_nonzero(before[:, far] < 0.0) > 1000

    result = subtract_bright_sources(
        sky,
        flux_limit_jy=5.0,
        frequency_hz=150e6,
        gate_mode="reference",
        flux_left_radius_sigma=5.0,
        inpaint_method="minimum_curvature",
    )
    assert result.healpix is not None
    after = np.asarray(result.healpix.maps)
    # The source is removed ...
    assert after.max() < 0.5 * before.max()
    # ... and every pixel away from it, negative ones included, is unchanged.
    np.testing.assert_array_equal(after[:, far], before[:, far])
    # The source sits where the background 0.2 sin(theta) cos(3 phi) is about
    # -0.19 K, so the pixels the fit changed must return to (signed) background
    # rather than being clipped at zero: most stay negative, none drops below it.
    changed = np.any(after != before, axis=0)
    assert np.count_nonzero(changed) > 10
    theta, phi = hp.pix2ang(sky.healpix.nside, np.flatnonzero(changed))
    background = 0.2 * np.sin(theta) * np.cos(3.0 * phi)
    assert np.all(background < 0.0)
    near = after[:, changed]
    assert np.count_nonzero(near < 0.0) > 0.75 * near.size
    assert np.all(near >= background - 1e-3)


def test_subtract_bright_sources_under_planck_rejects_non_positive_map() -> None:
    sky, _ = _signed_background_with_source("planck")
    with pytest.raises(ValueError, match=r"brightness_conversion='planck'"):
        subtract_bright_sources(
            sky,
            flux_limit_jy=5.0,
            frequency_hz=150e6,
            gate_mode="reference",
            flux_left_radius_sigma=5.0,
            inpaint_method="minimum_curvature",
        )


# --------------------------------------------------------------------------- #
# 5. Every public default is Rayleigh-Jeans
# --------------------------------------------------------------------------- #


def _registered_loaders_with_convention() -> list[tuple[str, Any]]:
    entries = []
    for name in sorted(loader_registry.names()):
        loader = loader_registry.loader(name)
        if "brightness_conversion" in inspect.signature(loader).parameters:
            entries.append((name, loader))
    return entries


_LOADERS = _registered_loaders_with_convention()

_PUBLIC_FUNCTIONS = [
    ("brightness_temp_to_flux_density", brightness_temp_to_flux_density, "method"),
    ("flux_density_to_brightness_temp", flux_density_to_brightness_temp, "method"),
    ("combine_healpix", combine_healpix, "brightness_conversion"),
    ("create_empty", factories.create_empty, "brightness_conversion"),
    ("create_from_arrays", create_from_arrays, "brightness_conversion"),
    (
        "create_from_freq_dict_maps",
        factories.create_from_freq_dict_maps,
        "brightness_conversion",
    ),
    ("create_test_sources", factories.create_test_sources, "brightness_conversion"),
    *((f"loader:{name}", fn, "brightness_conversion") for name, fn in _LOADERS),
]


def test_every_registered_healpix_loader_is_covered() -> None:
    names = {name for name, _ in _LOADERS}
    for expected in ("fits_image", "pyradiosky_file", "skyh5_multifile", "bbs"):
        assert expected in names


@pytest.mark.parametrize(
    ("label", "function", "parameter"),
    _PUBLIC_FUNCTIONS,
    ids=[label for label, _, _ in _PUBLIC_FUNCTIONS],
)
def test_public_default_is_rayleigh_jeans(
    label: str, function: Any, parameter: str
) -> None:
    default = inspect.signature(function).parameters[parameter].default
    assert default == "rayleigh-jeans", f"{label} defaults to {default!r}"


def test_container_and_config_defaults_are_rayleigh_jeans() -> None:
    sky = SkyModel(
        healpix=HealpixData(
            maps=np.ones((1, 12)), nside=1, frequencies=np.array([100e6])
        ),
        precision=PrecisionConfig.double(),
    )
    assert sky.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS
    assert sky.healpix is not None
    assert sky.healpix.i_brightness_conversion == "rayleigh-jeans"
    config = SkyModelConfig.model_validate(
        {"sources": [{"kind": "test_sources", "num_sources": 1}]}
    )
    assert config.brightness_conversion == "rayleigh-jeans"
    # Combining models that never declared a convention keeps Rayleigh-Jeans.
    combined = prepare_sky_model(
        [sky, sky.replace(model_name="b")], mixed_model_policy="allow"
    )
    assert combined.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS
