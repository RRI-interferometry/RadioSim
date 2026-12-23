"""Independent direction oracles for ICRS-point to Galactic-map polarization."""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.constants import c, h, k_B
from astropy.coordinates import SkyCoord

from radiosim.backends import get_backend
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    PointSourceData,
    PointSpectrum,
    SkyModel,
    prepare_sky_model,
)
from radiosim.core.sky.combine import healpix as combine_module
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import (
    PointPolarization,
    TangentPolarizationFrame,
)
from radiosim.core.sky.operations.convert import (
    HealpixConversionConfig,
    PointSourceHealpixInputs,
    healpix_map_to_point_arrays,
    point_sources_to_healpix_maps,
)
from tests.support.great_circle import moved_polarization

NSIDE = 8
RING_PIXELS = np.array([3, 42, 137, 383, 650, 767])
FREQUENCIES_HZ = np.array([100e6, 150e6, 220e6])


def _precision(dtype: str = "float64") -> PrecisionConfig:
    return PrecisionConfig.double().with_overrides(
        sky_model={
            "flux": "float64",
            "spectral_index": "float64",
            "healpix_maps": dtype,
        }
    )


def _pixel_centres() -> SkyCoord:
    theta, longitude = hp.pix2ang(NSIDE, RING_PIXELS)
    return SkyCoord(
        l=longitude * u.rad, b=(np.pi / 2 - theta) * u.rad, frame="galactic"
    ).icrs


def _point_sky(
    component: str = "mixed",
    *,
    dtype: str = "float64",
    spectral: str = "flat",
    coordinates: SkyCoord | None = None,
) -> SkyModel:
    coordinates = _pixel_centres() if coordinates is None else coordinates
    n = len(coordinates)
    intensity = np.arange(3.0, 3.0 + n)
    q = np.array([0.3, -0.5, 0.7, -0.2, 0.4, 0.6])[:n]
    stokes_u = np.array([-0.4, 0.2, 0.1, 0.5, -0.7, 0.3])[:n]
    v = np.array([0.2, -0.3, 0.1, -0.4, 0.5, -0.6])[:n]
    if component not in {"q", "mixed"}:
        q = np.zeros(n)
    if component not in {"u", "mixed"}:
        stokes_u = np.zeros(n)
    if component == "none":
        v = np.zeros(n)
    alpha = np.zeros(n)
    ref_freq = np.full(n, FREQUENCIES_HZ[0])
    polarization = None
    spectrum = None
    if spectral == "faraday":
        alpha = np.linspace(-0.8, 0.3, n)
        ref_freq = np.linspace(110e6, 170e6, n)
        polarization = PointPolarization(rotation_measure=np.linspace(-0.7, 0.8, n))
    elif spectral in {"sampled", "sampled_fallback"}:
        scales = np.array([0.0, -0.5, 1.3])[:, None]
        spectrum = PointSpectrum(
            flux=np.array([1.0, 1.5, 2.2])[:, None] * intensity,
            frequencies=FREQUENCIES_HZ.copy(),
            stokes_q=scales * q if spectral == "sampled" else None,
            stokes_u=-scales * stokes_u if spectral == "sampled" else None,
            stokes_v=scales * v,
            # D24: reference Q/U missing from the table follow it at a constant
            # polarized fraction; the statement is required.
            polarization_from_reference=(
                "fractional" if spectral == "sampled_fallback" else None
            ),
        )
        if spectral == "sampled":
            # Reference Q/U can be exactly zero while sampled channels are not.
            q, stokes_u = np.zeros(n), np.zeros(n)
        v = np.zeros(n)
    return SkyModel(
        point=PointSourceData(
            ra_rad=coordinates.ra.rad.copy(),
            dec_rad=coordinates.dec.rad.copy(),
            flux=intensity,
            spectral_index=alpha,
            stokes_q=q,
            stokes_u=stokes_u,
            stokes_v=v,
            ref_freq=ref_freq,
            polarization=polarization,
            spectrum=spectrum,
        ),
        reference_frequency=FREQUENCIES_HZ[0],
        precision=_precision(dtype),
    )


def _empty_map(
    sky: SkyModel, ordering: str, frame: str, *, polarized: bool = False
) -> SkyModel:
    maps = np.zeros((len(FREQUENCIES_HZ), hp.nside2npix(NSIDE)))
    return SkyModel(
        healpix=HealpixData(
            maps=maps,
            q_maps=np.full_like(maps, 0.2) if polarized else None,
            u_maps=np.full_like(maps, -0.1) if polarized else None,
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ.copy(),
            coordinate_frame=frame,
            ordering=ordering,
        ),
        reference_frequency=FREQUENCIES_HZ[0],
        precision=sky.precision,
    )


def _convert(
    sky: SkyModel,
    route: str,
    *,
    ordering: str = "ring",
    frame: str = "galactic",
    backend=None,
    scratch: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    point = sky.point
    assert point is not None
    if route == "raw":
        # The raw conversion takes explicit tables (a 'fractional' statement
        # is resolved by the container before any consumer reads it).
        statement = getattr(point.spectrum, "polarization_from_reference", None)
        if statement is not None:
            point = point.with_explicit_polarization()
        spectrum = point.spectrum
        cubes = point_sources_to_healpix_maps(
            PointSourceHealpixInputs(
                ra_rad=point.ra_rad,
                dec_rad=point.dec_rad,
                flux=point.flux,
                spectral_index=point.spectral_index,
                spectral_coeffs=point.spectral_coeffs,
                stokes_q=point.stokes_q,
                stokes_u=point.stokes_u,
                stokes_v=point.stokes_v,
                rotation_measure=(
                    None
                    if point.polarization is None
                    else point.polarization.rotation_measure
                ),
                ref_frequency=point.ref_freq,
                per_channel_flux=None if spectrum is None else spectrum.flux,
                per_channel_stokes_q=None if spectrum is None else spectrum.stokes_q,
                per_channel_stokes_u=None if spectrum is None else spectrum.stokes_u,
                per_channel_stokes_v=None if spectrum is None else spectrum.stokes_v,
                channel_frequencies=None if spectrum is None else spectrum.frequencies,
            ),
            HealpixConversionConfig(
                nside=NSIDE,
                frequencies=FREQUENCIES_HZ,
                brightness_conversion="rayleigh-jeans",
                coordinate_frame=frame,
                ordering=ordering,
                output_dtype=sky.precision.sky_model.get_dtype("healpix_maps"),
                memmap_path=None if scratch is None else str(scratch),
            ),
            backend=backend,
        )
        return cubes[:4]
    combined = prepare_sky_model(
        [sky, _empty_map(sky, ordering, frame)],
        representation="healpix_map",
        mixed_model_policy="allow",
        backend=backend,
        memmap_path=None if scratch is None else str(scratch),
    )
    assert combined.healpix is not None
    assert combined.healpix.coordinate_frame == frame
    assert combined.healpix.ordering == ordering
    assert combined.healpix.polarization_materialization is None
    return (
        combined.healpix.maps,
        combined.healpix.q_maps,
        combined.healpix.u_maps,
        combined.healpix.v_maps,
    )


def _native_fluxes(sky: SkyModel) -> tuple[np.ndarray, ...]:
    """Evaluate the fixture's spectra with physical formulae, not package helpers."""
    point = sky.point
    assert point is not None
    if point.spectrum is not None:
        spectrum = point.spectrum
        q = spectrum.stokes_q
        stokes_u = spectrum.stokes_u
        if q is None or stokes_u is None:
            # 'fractional': constant polarized fraction against the table I at
            # the reference channel (no rotation measure in this fixture).
            reference = np.argmin(
                np.abs(spectrum.frequencies[:, None] - point.ref_freq), axis=0
            )
            fraction = (
                spectrum.flux / spectrum.flux[reference, np.arange(point.n_sources)]
            )
            q = point.stokes_q * fraction
            stokes_u = point.stokes_u * fraction
        v = spectrum.stokes_v
        if v is None:
            v = np.broadcast_to(point.stokes_v, spectrum.flux.shape)
        return spectrum.flux, q, stokes_u, v
    scale = (FREQUENCIES_HZ[:, None] / point.ref_freq) ** point.spectral_index
    linear = scale * (point.stokes_q + 1j * point.stokes_u)
    if point.polarization is not None:
        delta_lambda_squared = (c.value / FREQUENCIES_HZ[:, None]) ** 2 - (
            c.value / point.ref_freq
        ) ** 2
        linear *= np.exp(
            2j * point.polarization.rotation_measure * delta_lambda_squared
        )
    return point.flux * scale, linear.real, linear.imag, point.stokes_v * scale


def _direction_oracle(
    sky: SkyModel, *, frame: str = "galactic", ordering: str = "ring"
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Transform each actual polarization direction, then accumulate explicitly.

    The direction is then carried along the great circle to the pixel centre.
    The endpoint one degree along the polarization great circle determines its
    position angle in Galactic coordinates. This oracle uses neither the
    production tangent calculation nor a copied spin-rotation matrix.
    """
    point = sky.point
    assert point is not None
    coordinates = SkyCoord(ra=point.ra_rad * u.rad, dec=point.dec_rad * u.rad)
    target = coordinates.galactic if frame == "galactic" else coordinates
    longitude = target.l.rad if frame == "galactic" else target.ra.rad
    latitude = target.b.rad if frame == "galactic" else target.dec.rad
    pixels = hp.ang2pix(NSIDE, np.pi / 2 - latitude, longitude, nest=ordering == "nest")
    i_flux, q_flux, u_flux, v_flux = _native_fluxes(sky)
    amplitude = np.hypot(q_flux, u_flux)
    if frame == "galactic":
        transformed_q = np.empty_like(q_flux)
        transformed_u = np.empty_like(u_flux)
        for channel in range(len(FREQUENCIES_HZ)):
            direction = 0.5 * np.arctan2(u_flux[channel], q_flux[channel])
            endpoint = coordinates.directional_offset_by(direction * u.rad, 1 * u.deg)
            angle = target.position_angle(endpoint.galactic).rad
            transformed_q[channel] = amplitude[channel] * np.cos(2 * angle)
            transformed_u[channel] = amplitude[channel] * np.sin(2 * angle)
        q_flux, u_flux = transformed_q, transformed_u
    # The map's Q/U are written in the basis of each pixel's centre.
    theta, phi = hp.pix2ang(NSIDE, pixels, nest=ordering == "nest")
    centred = moved_polarization(
        q_flux + 1j * u_flux, longitude, latitude, phi, np.pi / 2 - theta
    )
    q_flux, u_flux = centred.real, centred.imag
    omega_sr = 4 * np.pi / hp.nside2npix(NSIDE)
    kelvin_per_jy = c.value**2 * 1e-26 / (2 * k_B.value * FREQUENCIES_HZ**2 * omega_sr)
    expected = tuple(
        np.zeros((len(FREQUENCIES_HZ), hp.nside2npix(NSIDE))) for _ in range(4)
    )
    for output, flux in zip(expected, (i_flux, q_flux, u_flux, v_flux), strict=True):
        for channel in range(len(FREQUENCIES_HZ)):
            for source, pixel in enumerate(pixels):
                output[channel, pixel] += flux[channel, source] * kelvin_per_jy[channel]
    return expected, pixels, amplitude * kelvin_per_jy[:, None]


def _assert_oracle(
    sky: SkyModel,
    actual: tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None],
    *,
    frame: str = "galactic",
    ordering: str = "ring",
    collisions: bool = False,
) -> None:
    expected, pixels, amplitude = _direction_oracle(sky, frame=frame, ordering=ordering)
    dtype = sky.precision.sky_model.get_dtype("healpix_maps")
    tolerance = 6e-7 if dtype == np.dtype("float32") else 3e-11
    for output, oracle in zip(actual, expected, strict=True):
        assert output is not None
        assert output.dtype == dtype
        np.testing.assert_allclose(
            output, oracle, rtol=tolerance, atol=tolerance * np.abs(oracle).max()
        )
    if not collisions:
        assert actual[1] is not None and actual[2] is not None
        np.testing.assert_allclose(
            np.hypot(actual[1][:, pixels], actual[2][:, pixels]),
            amplitude,
            rtol=6e-7 if dtype == np.dtype("float32") else 3e-14,
            atol=1e-15,
        )


@pytest.mark.parametrize("route", ["raw", "combine"])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("component", ["q", "u", "mixed"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_icrs_linear_polarization_follows_its_direction_in_galactic_maps(
    route: str, ordering: str, component: str, dtype: str
) -> None:
    sky = _point_sky(component, dtype=dtype)
    actual = _convert(sky, route, ordering=ordering)
    _assert_oracle(sky, actual, ordering=ordering)


@pytest.mark.parametrize("route", ["raw", "combine"])
@pytest.mark.parametrize("spectral", ["sampled", "sampled_fallback", "faraday"])
def test_channel_evaluation_precedes_galactic_basis_rotation(
    route: str, spectral: str
) -> None:
    sky = _point_sky(spectral=spectral)
    _assert_oracle(sky, _convert(sky, route))


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_icrs_target_keeps_native_linear_components(route: str) -> None:
    sky = _point_sky(spectral="faraday")
    _assert_oracle(sky, _convert(sky, route, frame="icrs"), frame="icrs")


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_v_only_galactic_target_has_no_linear_polarization(route: str) -> None:
    sky = _point_sky("v")
    _assert_oracle(sky, _convert(sky, route))


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_unpolarized_galactic_target_allocates_no_stokes_maps(route: str) -> None:
    actual = _convert(_point_sky("none"), route)
    assert all(component is None for component in actual[1:])


@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_pixel_centred_icrs_galactic_icrs_roundtrip_preserves_stokes(
    ordering: str, dtype: str
) -> None:
    sky = _point_sky(dtype=dtype)
    cubes = _convert(sky, "raw", ordering=ordering)
    point = sky.point
    assert point is not None
    pixels = hp.ring2nest(NSIDE, RING_PIXELS) if ordering == "nest" else RING_PIXELS
    source_order = np.argsort(pixels)
    for channel, frequency in enumerate(FREQUENCIES_HZ):
        converted = healpix_map_to_point_arrays(
            cubes[0][channel],
            frequency,
            "rayleigh-jeans",
            healpix_q_maps=cubes[1],
            healpix_u_maps=cubes[2],
            healpix_v_maps=cubes[3],
            observation_frequencies=FREQUENCIES_HZ,
            freq_index=channel,
            coordinate_frame="galactic",
            nest=ordering == "nest",
            precision=sky.precision,
            warn=False,
        )
        for key, original in (
            ("flux", point.flux),
            ("stokes_q", point.stokes_q),
            ("stokes_u", point.stokes_u),
            ("stokes_v", point.stokes_v),
        ):
            np.testing.assert_allclose(
                converted[key],
                original[source_order],
                rtol=8e-7 if dtype == "float32" else 3e-13,
            )


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_colliding_sources_rotate_individually_before_accumulation(route: str) -> None:
    centre = _pixel_centres()[1].galactic
    nearby = centre.directional_offset_by(
        np.array([60.0, -120.0]) * u.deg, np.array([0.5, 0.3]) * u.deg
    ).icrs
    sky = _point_sky(coordinates=nearby)
    _, pixels, _ = _direction_oracle(sky)
    assert pixels[0] == pixels[1]
    _assert_oracle(sky, _convert(sky, route), collisions=True)


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_exact_icrs_poles_retain_the_ra_defined_polarization_basis(route: str) -> None:
    coordinates = SkyCoord(
        ra=np.array([0.2, 2.4]) * u.rad,
        dec=np.array([90.0, -90.0]) * u.deg,
    )
    sky = _point_sky(coordinates=coordinates)
    _assert_oracle(sky, _convert(sky, route))


@pytest.mark.parametrize("route", ["raw", "combine"])
@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_sampled_galactic_rotation_uses_the_selected_backend(
    route: str, backend_name: str
) -> None:
    sky = _point_sky(spectral="sampled")
    options = {"chunks": "whole_array"} if backend_name == "dask" else {"device": "cpu"}
    backend = get_backend(backend_name, mode="cpu", precision=sky.precision, **options)
    _assert_oracle(sky, _convert(sky, route, backend=backend))


@pytest.mark.parametrize("route", ["raw", "combine"])
def test_rotated_galactic_maps_reopen_as_readonly_memmaps(
    route: str, tmp_path: Path
) -> None:
    sky = _point_sky(spectral="sampled")
    actual = _convert(sky, route, scratch=tmp_path / route)
    _assert_oracle(sky, actual)
    for cube in actual:
        assert isinstance(cube, np.memmap)
        assert not cube.flags.writeable


@pytest.mark.parametrize("spectral", ["flat", "sampled"])
def test_attached_galactic_evidence_still_rejects_linear_point_binning(
    spectral: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sky = _point_sky(spectral=spectral)
    diffuse = complete_model_native_identity(
        _empty_map(sky, "ring", "galactic", polarized=True),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("galactic"),
    )
    assert diffuse.healpix is not None
    evidence = diffuse.healpix.polarization_materialization

    def forbidden(*args, **kwargs):
        pytest.fail("Native-evidence rejection must precede pixel binning")

    monkeypatch.setattr(combine_module, "_point_source_healpix_indices", forbidden)
    scratch = tmp_path / "uncreated"
    with pytest.raises(ValueError, match="Cannot bin linearly polarized point sources"):
        prepare_sky_model(
            [sky, diffuse],
            representation="healpix_map",
            mixed_model_policy="allow",
            memmap_path=str(scratch),
        )
    assert not scratch.exists()
    assert diffuse.healpix.polarization_materialization is evidence


def test_galactic_rotation_precedes_nonlinear_planck_conversion() -> None:
    nside = 1
    npix = hp.nside2npix(nside)
    frequency = 2e9
    theta, longitude = hp.pix2ang(nside, np.arange(npix))
    galactic = SkyCoord(
        l=longitude * u.rad, b=(np.pi / 2 - theta) * u.rad, frame="galactic"
    )
    icrs = galactic.icrs
    i_flux = np.linspace(3e4, 6e4, npix)
    q_flux = np.linspace(1e3, 2e3, npix)
    u_flux = np.linspace(0.5e3, 2.5e3, npix)
    v_flux = np.linspace(0.3e3, 1.2e3, npix)

    # Construct the ICRS inputs by transforming physical polarization
    # directions, independently of the production tangent/rotation helpers.
    galactic_angle = 0.5 * np.arctan2(u_flux, q_flux)
    endpoint = galactic.directional_offset_by(galactic_angle * u.rad, 1 * u.deg)
    icrs_angle = icrs.position_angle(endpoint.icrs).rad
    amplitude = np.hypot(q_flux, u_flux)
    q_icrs = amplitude * np.cos(2 * icrs_angle)
    u_icrs = amplitude * np.sin(2 * icrs_angle)
    assert np.any(q_icrs < 0) and np.any(u_icrs < 0)

    cubes = point_sources_to_healpix_maps(
        PointSourceHealpixInputs(
            ra_rad=icrs.ra.rad,
            dec_rad=icrs.dec.rad,
            flux=i_flux,
            spectral_index=np.zeros(npix),
            spectral_coeffs=None,
            stokes_q=q_icrs,
            stokes_u=u_icrs,
            stokes_v=v_flux,
            rotation_measure=None,
            ref_frequency=frequency,
        ),
        HealpixConversionConfig(
            nside=nside,
            frequencies=np.array([frequency]),
            brightness_conversion="planck",
            coordinate_frame="galactic",
            polarization_brightness_conversion="planck",
            output_dtype=np.float64,
        ),
    )
    omega_sr = 4 * np.pi / npix

    def planck_kelvin(flux_jy: np.ndarray) -> np.ndarray:
        radiance = flux_jy * 1e-26 / omega_sr
        return (h.value * frequency / k_B.value) / np.log1p(
            2 * h.value * frequency**3 / (c.value**2 * radiance)
        )

    for cube, expected_flux in zip(
        cubes[:4], (i_flux, q_flux, u_flux, v_flux), strict=True
    ):
        assert cube is not None and cube.dtype == np.dtype("float64")
        np.testing.assert_allclose(cube[0], planck_kelvin(expected_flux), rtol=3e-11)
