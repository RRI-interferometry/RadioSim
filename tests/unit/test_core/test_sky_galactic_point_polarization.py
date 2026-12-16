"""Independent tangent-direction oracles for raw Galactic map conversion."""

from __future__ import annotations

import warnings

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.constants import c, h, k_B
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel, materialize_point_sources_model
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import TangentPolarizationFrame
from radiosim.core.sky.operations.convert import healpix_map_to_point_arrays

NSIDE = 8
RING_PIXELS = np.array([3, 42, 137, 383, 650, 767])
FREQUENCIES_HZ = np.array([100e6, 150e6, 220e6])
CHANNEL = 2


def _precision(dtype: str) -> PrecisionConfig:
    return PrecisionConfig.double().with_overrides(
        sky_model={
            "flux": dtype,
            "spectral_index": dtype,
            "healpix_maps": "float64",
        }
    )


def _map_sky(
    component: str, ordering: str, dtype: str = "float64", frame: str = "galactic"
) -> SkyModel:
    npix = hp.nside2npix(NSIDE)
    pixels = hp.ring2nest(NSIDE, RING_PIXELS) if ordering == "nest" else RING_PIXELS
    maps = np.zeros((3, npix))
    maps[:, pixels] = np.arange(3.0, 9.0)
    q_maps = np.zeros_like(maps) if component in {"q", "mixed"} else None
    u_maps = np.zeros_like(maps) if component in {"u", "mixed"} else None
    v_maps = np.zeros_like(maps)
    for channel, scale in enumerate((0.25, -0.5, 1.0)):
        if q_maps is not None:
            q_maps[channel, pixels] = scale * np.array([0.3, -0.5, 0.7, -0.2, 0.4, 0.6])
        if u_maps is not None:
            u_maps[channel, pixels] = scale * np.array([-0.4, 0.2, 0.1, 0.5, -0.7, 0.3])
        v_maps[channel, pixels] = scale * np.array([0.2, -0.3, 0.1, -0.4, 0.5, -0.6])
    return SkyModel(
        healpix=HealpixData(
            maps=maps,
            q_maps=q_maps,
            u_maps=u_maps,
            v_maps=v_maps,
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ.copy(),
            coordinate_frame=frame,
            ordering=ordering,
        ),
        reference_frequency=FREQUENCIES_HZ[0],
        precision=_precision(dtype),
    )


def _physical_flux_factor() -> float:
    omega_sr = 4 * np.pi / (12 * NSIDE**2)
    return 2 * k_B.value * FREQUENCIES_HZ[CHANNEL] ** 2 * omega_sr / c.value**2 / 1e-26


def _oracle(sky: SkyModel) -> tuple[SkyCoord, np.ndarray, np.ndarray, np.ndarray]:
    """Transform a physical polarization direction, independently of a spin matrix.

    Represent the actual native polarization direction by a point one degree
    along its great circle. A static frame rotation preserves that great
    circle, so its ICRS position angle gives the transformed polarization
    direction directly, without using a north-pole angle or spin matrix.
    """
    owner = sky.healpix
    assert owner is not None
    pixels = np.flatnonzero(owner.maps[CHANNEL] > 0)
    theta, longitude = hp.pix2ang(NSIDE, pixels, nest=owner.is_nested)
    galactic = SkyCoord(
        l=longitude * u.rad, b=(np.pi / 2 - theta) * u.rad, frame="galactic"
    )
    icrs = galactic.icrs
    factor = _physical_flux_factor()
    q = (
        np.zeros(len(pixels))
        if owner.q_maps is None
        else owner.q_maps[CHANNEL, pixels] * factor
    )
    stokes_u = (
        np.zeros(len(pixels))
        if owner.u_maps is None
        else owner.u_maps[CHANNEL, pixels] * factor
    )
    amplitude = np.hypot(q, stokes_u)
    native_angle = 0.5 * np.arctan2(stokes_u, q)
    polarization_endpoint = galactic.directional_offset_by(
        native_angle * u.rad, 1 * u.deg
    ).icrs
    angle = icrs.position_angle(polarization_endpoint).rad
    return icrs, amplitude * np.cos(2 * angle), amplitude * np.sin(2 * angle), amplitude


def _convert(sky: SkyModel, route: str) -> dict[str, np.ndarray]:
    owner = sky.healpix
    assert owner is not None
    frequency = FREQUENCIES_HZ[CHANNEL]
    if route == "raw":
        return healpix_map_to_point_arrays(
            owner.maps[CHANNEL],
            frequency,
            "rayleigh-jeans",
            healpix_q_maps=owner.q_maps,
            healpix_u_maps=owner.u_maps,
            healpix_v_maps=owner.v_maps,
            observation_frequencies=owner.frequencies,
            freq_index=CHANNEL,
            healpix_maps=owner.maps,
            coordinate_frame=owner.coordinate_frame,
            nest=owner.is_nested,
            precision=sky.precision,
            warn=False,
        )
    with pytest.warns(UserWarning, match="HEALPix-to-point-source conversion is lossy"):
        converted = materialize_point_sources_model(
            sky, frequency=frequency, lossy=True
        )
    assert converted.point is not None and converted.healpix is None
    return converted.point.as_source_arrays()


@pytest.mark.parametrize("route", ["raw", "materialize"])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("component", ["q", "u", "mixed"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_galactic_linear_polarization_follows_transformed_direction(
    route: str, ordering: str, component: str, dtype: str
) -> None:
    sky = _map_sky(component, ordering, dtype)
    expected_position, expected_q, expected_u, amplitude = _oracle(sky)
    arrays = _convert(sky, route)
    assert arrays["stokes_q"].dtype == np.dtype(dtype)
    assert arrays["stokes_u"].dtype == np.dtype(dtype)
    position_tolerance = 3e-7 if dtype == "float32" else 3e-14
    np.testing.assert_allclose(
        arrays["ra_rad"], expected_position.ra.rad, rtol=0, atol=position_tolerance
    )
    np.testing.assert_allclose(
        arrays["dec_rad"], expected_position.dec.rad, rtol=0, atol=position_tolerance
    )
    tolerance = 5e-7 if dtype == "float32" else 3e-11
    for key, expected in (("stokes_q", expected_q), ("stokes_u", expected_u)):
        np.testing.assert_allclose(
            arrays[key], expected, rtol=tolerance, atol=tolerance * amplitude.max()
        )
    # A proper tangent-basis rotation preserves linear polarized amplitude.
    np.testing.assert_allclose(
        np.hypot(arrays["stokes_q"], arrays["stokes_u"]),
        amplitude,
        rtol=5e-7 if dtype == "float32" else 2e-14,
    )
    owner = sky.healpix
    assert owner is not None and owner.v_maps is not None
    pixels = np.flatnonzero(owner.maps[CHANNEL] > 0)
    for key, expected in (
        ("flux", owner.maps[CHANNEL, pixels] * _physical_flux_factor()),
        ("stokes_v", owner.v_maps[CHANNEL, pixels] * _physical_flux_factor()),
    ):
        np.testing.assert_allclose(
            arrays[key], expected, rtol=5e-7 if dtype == "float32" else 2e-14
        )
    # Every channel is carried, Q/U by the rotation of the reference channel.
    scale = (
        np.array([0.25, -0.5, 1.0])[:, None]
        * ((FREQUENCIES_HZ / FREQUENCIES_HZ[CHANNEL]) ** 2)[:, None]
    )
    i_scale = ((FREQUENCIES_HZ / FREQUENCIES_HZ[CHANNEL]) ** 2)[:, None]
    np.testing.assert_array_equal(arrays["channel_frequencies"], FREQUENCIES_HZ)
    np.testing.assert_allclose(
        arrays["per_channel_flux"],
        i_scale * owner.maps[CHANNEL, pixels] * _physical_flux_factor(),
        rtol=5e-7 if dtype == "float32" else 2e-14,
    )
    for key, expected in (
        ("per_channel_stokes_q", expected_q),
        ("per_channel_stokes_u", expected_u),
    ):
        np.testing.assert_allclose(
            arrays[key],
            scale * expected,
            rtol=tolerance,
            atol=tolerance * amplitude.max(),
        )
    np.testing.assert_array_equal(
        arrays["ref_freq"], np.full(len(pixels), FREQUENCIES_HZ[CHANNEL], dtype=dtype)
    )


@pytest.mark.parametrize("route", ["raw", "materialize"])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
def test_icrs_input_does_not_rotate_linear_polarization(
    route: str, ordering: str
) -> None:
    sky = _map_sky("mixed", ordering, frame="icrs")
    arrays = _convert(sky, route)
    owner = sky.healpix
    assert owner is not None
    pixels = np.flatnonzero(owner.maps[CHANNEL] > 0)
    for key, maps in (
        ("stokes_q", owner.q_maps),
        ("stokes_u", owner.u_maps),
        ("stokes_v", owner.v_maps),
    ):
        assert maps is not None
        np.testing.assert_allclose(
            arrays[key], maps[CHANNEL, pixels] * _physical_flux_factor(), rtol=2e-14
        )


@pytest.mark.parametrize("route", ["raw", "materialize"])
def test_galactic_stokes_v_only_creates_no_linear_polarization(route: str) -> None:
    sky = _map_sky("v", "ring")
    arrays = _convert(sky, route)
    np.testing.assert_array_equal(arrays["stokes_q"], np.zeros(len(RING_PIXELS)))
    np.testing.assert_array_equal(arrays["stokes_u"], np.zeros(len(RING_PIXELS)))
    owner = sky.healpix
    assert owner is not None and owner.v_maps is not None
    pixels = np.flatnonzero(owner.maps[CHANNEL] > 0)
    np.testing.assert_allclose(
        arrays["stokes_v"],
        owner.v_maps[CHANNEL, pixels] * _physical_flux_factor(),
        rtol=2e-14,
    )


def test_native_attached_galactic_map_conversion_remains_protected() -> None:
    sky = complete_model_native_identity(
        _map_sky("mixed", "ring"),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("galactic"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="native materialization"):
            materialize_point_sources_model(
                sky, frequency=FREQUENCIES_HZ[CHANNEL], lossy=True
            )


def test_planck_component_conversion_precedes_tangent_rotation() -> None:
    nside = 1
    npix = hp.nside2npix(nside)
    frequency = 2e9
    i_kelvin = np.linspace(1.0, 2.0, npix)
    q_kelvin = np.linspace(0.02, 0.1, npix)
    u_kelvin = np.linspace(0.05, 0.2, npix)
    v_kelvin = np.linspace(0.03, 0.08, npix)
    omega_sr = 4 * np.pi / npix

    def planck_flux(temperature: np.ndarray) -> np.ndarray:
        exponent = h.value * frequency / (k_B.value * temperature)
        radiance = 2 * h.value * frequency**3 / c.value**2 / np.expm1(exponent)
        return radiance * omega_sr * 1e26

    theta, longitude = hp.pix2ang(nside, np.arange(npix))
    galactic = SkyCoord(
        l=longitude * u.rad, b=(np.pi / 2 - theta) * u.rad, frame="galactic"
    )
    q_flux, u_flux = planck_flux(q_kelvin), planck_flux(u_kelvin)
    native_angle = 0.5 * np.arctan2(u_flux, q_flux)
    endpoint = galactic.directional_offset_by(native_angle * u.rad, 1 * u.deg).icrs
    output_angle = galactic.icrs.position_angle(endpoint).rad
    amplitude = np.hypot(q_flux, u_flux)
    expected_q = amplitude * np.cos(2 * output_angle)
    expected_u = amplitude * np.sin(2 * output_angle)
    assert np.any(expected_q < 0) and np.any(expected_u < 0)

    arrays = healpix_map_to_point_arrays(
        i_kelvin,
        frequency,
        "planck",
        healpix_q_maps=q_kelvin[None, :],
        healpix_u_maps=u_kelvin[None, :],
        healpix_v_maps=v_kelvin[None, :],
        freq_index=0,
        coordinate_frame="galactic",
        polarization_brightness_conversion="planck",
        warn=False,
    )
    np.testing.assert_allclose(
        arrays["stokes_q"], expected_q, rtol=3e-11, atol=3e-11 * amplitude.max()
    )
    np.testing.assert_allclose(
        arrays["stokes_u"], expected_u, rtol=3e-11, atol=3e-11 * amplitude.max()
    )
    np.testing.assert_allclose(arrays["flux"], planck_flux(i_kelvin), rtol=2e-14)
    np.testing.assert_allclose(arrays["stokes_v"], planck_flux(v_kelvin), rtol=2e-14)
