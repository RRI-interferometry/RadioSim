"""What a HEALPix pixel keeps when aberration moves it (queue row 55).

``catalogue_flux`` keeps the pixel's flux, ``apparent_brightness`` its
brightness. The two differ by the Jacobian of the ICRS to AltAz map, which is
checked here against a finite difference of Astropy's own transform and against
the special-relativistic closed form ``1 / (gamma^2 (1 + n.beta)^2)`` with the
observer velocity from Astropy's ephemeris. Neither shares code with
``apparent_solid_angle_ratio``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.constants as const
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import (
    AltAz,
    SkyCoord,
    get_body_barycentric_posvel,
    get_sun,
)
from astropy.time import Time

from radiosim import Simulator
from radiosim.backends import get_backend
from radiosim.cli.main import run_simulate_mode
from radiosim.core.apparent_tangents import (
    apparent_solid_angle_ratio,
    spherical_tangent_basis,
)
from radiosim.core.beam import BeamSystem
from radiosim.core.hybrid import solve_sky
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.sky.support.healpy import lazy_healpy
from radiosim.core.solver_partition import SERIAL_SOLVER_EXECUTION
from radiosim.core.time_grid import build_observation_time_grid
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from radiosim.io.config_resolution import ConfigSemanticError
from tests.fixtures.configs import valid_config_mapping
from tests.unit.test_core.test_visibility_accumulation import (
    LOCATION,
    _solver_components,
)

EPOCHS = ("2025-01-01T00:00:00", "2025-07-01T06:00:00")
FREQUENCY_HZ = 150e6
K_BOLTZMANN = 1.380649e-23
C_M_PER_S = 299_792_458.0


def _enu(coordinates: SkyCoord, frame: AltAz) -> np.ndarray:
    horizontal = coordinates.transform_to(frame)
    alt, az = horizontal.alt.rad, horizontal.az.rad
    return np.stack(
        (np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)), axis=-1
    )


def _finite_difference_ratio(coordinates: SkyCoord, epoch: str) -> np.ndarray:
    """Area ratio of a small tangent square, from Astropy directions alone."""
    step = 1e-5
    frame = AltAz(obstime=Time(epoch), location=LOCATION, pressure=0 * u.hPa)
    icrs = coordinates.icrs
    centre, east, north = spherical_tangent_basis(icrs.ra.rad, icrs.dec.rad)

    def moved(direction: np.ndarray, sign: float) -> np.ndarray:
        vector = centre + sign * step * direction
        return _enu(
            SkyCoord(
                x=vector[:, 0],
                y=vector[:, 1],
                z=vector[:, 2],
                representation_type="cartesian",
                frame="icrs",
            ),
            frame,
        )

    images = [
        (moved(axis, 1.0) - moved(axis, -1.0)) / (2.0 * step) for axis in (east, north)
    ]
    return np.linalg.norm(np.cross(images[0], images[1]), axis=-1)


def _random_directions(count: int) -> SkyCoord:
    rng = np.random.default_rng(55)
    return SkyCoord(
        ra=rng.uniform(0.0, 360.0, count) * u.deg,
        dec=np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, count))) * u.deg,
    )


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("frame", ["icrs", "galactic"])
def test_the_ratio_is_the_derivative_of_the_astropy_transform(
    epoch: str, frame: str
) -> None:
    coordinates = _random_directions(500).transform_to(frame)
    with pinned_earth_orientation():
        ratio = apparent_solid_angle_ratio(coordinates, Time(epoch), LOCATION)
        oracle = _finite_difference_ratio(coordinates, epoch)
    # Measured 2.3e-10 over 2000 directions: rounding of the difference, 1e-16/1e-5.
    np.testing.assert_allclose(ratio, oracle, rtol=0.0, atol=2e-9)
    assert 1.8e-4 < float(np.max(np.abs(ratio - 1.0))) < 2.2e-4


@pytest.mark.parametrize("epoch", EPOCHS)
def test_the_ratio_is_the_aberration_closed_form(epoch: str) -> None:
    coordinates = _random_directions(500)
    when = Time(epoch)
    with pinned_earth_orientation():
        ratio = apparent_solid_angle_ratio(coordinates, when, LOCATION)
        earth = get_body_barycentric_posvel("earth", when)[1].xyz
        site = LOCATION.get_gcrs_posvel(when)[1].xyz
        sun = get_sun(when)
    beta = ((earth + site) / const.c).to_value(u.one)
    directions = coordinates.cartesian.xyz.value.T
    aberration = (1.0 - beta @ beta) / (1.0 + directions @ beta) ** 2
    # Light deflection by the Sun shrinks every solid angle by the same factor
    # 1 - 2GM/(c^2 r) to first order.
    deflection = 1.0 - (2.0 * const.GM_sun / (const.c**2 * sun.distance)).to_value(
        u.one
    )
    far = coordinates.separation(SkyCoord(sun.ra, sun.dec)).deg > 10.0
    np.testing.assert_allclose(
        ratio[far], (aberration * deflection)[far], rtol=0.0, atol=2e-10
    )


def test_the_ratio_averages_to_one_over_the_sphere() -> None:
    """The map covers the sphere once, so apparent areas still sum to 4 pi."""
    nside = 32
    theta, phi = lazy_healpy.pix2ang(nside, np.arange(12 * nside**2))
    pixels = SkyCoord(ra=phi * u.rad, dec=(0.5 * np.pi - theta) * u.rad)
    with pinned_earth_orientation():
        ratio = apparent_solid_angle_ratio(pixels, Time(EPOCHS[0]), LOCATION)
    # Deflection moves 2e-8 of the area into the Sun's disc, which no pixel
    # centre samples.
    assert abs(float(np.mean(ratio)) - 1.0) < 3e-8


# -- the solver -------------------------------------------------------------


@pytest.fixture(scope="module")
def components(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Any]:
    return _solver_components(tmp_path_factory.mktemp("row55"))


def _solve(
    components: tuple[Any, Any, Any],
    sky: SkyModel,
    measure: str,
    *,
    epoch: str = EPOCHS[0],
    backend: str = "numpy",
    units: str = "Jy",
    polarized: bool = False,
) -> np.ndarray:
    instrument, beam, receptors = components
    required: dict[str, str] = {}
    if backend == "dask":
        required = {"chunks": "whole_array"}
    elif backend == "jax":
        required = {"device": "cpu"}
    selected = get_backend(backend, **required)
    return np.asarray(
        selected.to_numpy(
            calculate_visibility_healpix(
                sky,
                instrument=instrument,
                beam_system=beam,
                location=LOCATION,
                time_grid=build_observation_time_grid(
                    start_time=epoch,
                    duration_seconds=1.0,
                    cadence_seconds=1.0,
                    exposure_rule="full_cadence",
                ),
                frequencies=np.array([FREQUENCY_HZ]),
                backend=selected,
                receptors=receptors,
                include_polarization=polarized,
                output_units=units,
                pixel_measure=measure,
            )
        )
    )


def _sky(nside: int, *, label: str = "rayleigh-jeans", seed: int | None) -> SkyModel:
    """An isotropic 100 K map, or random positive I/Q/U/V maps."""
    npix = 12 * nside**2
    pol: dict[str, np.ndarray] = {}
    if seed is None:
        maps = np.full((1, npix), 100.0)
    else:
        rng = np.random.default_rng(seed)
        maps = rng.uniform(50.0, 200.0, (1, npix))
        pol = {name: rng.uniform(1.0, 9.0, (1, npix)) for name in "quv"}
    return SkyModel(
        healpix=HealpixData(
            maps=maps,
            nside=nside,
            frequencies=np.array([FREQUENCY_HZ]),
            coordinate_frame="icrs",
            **{f"{name}_maps": value for name, value in pol.items()},
        ),
        model_name="row55",
        brightness_conversion=label,
        polarization_brightness_conversion=label,
        precision=PrecisionConfig.double(),
    )


def _beta_up(when: Time) -> float:
    """Vertical component of the observer's barycentric velocity, over c."""
    with pinned_earth_orientation():
        velocity = (
            get_body_barycentric_posvel("earth", when)[1].xyz
            + LOCATION.get_gcrs_posvel(when)[1].xyz
        )
        zenith = SkyCoord(
            alt=90 * u.deg,
            az=0 * u.deg,
            frame=AltAz(obstime=when, location=LOCATION, pressure=0 * u.hPa),
        ).icrs.cartesian.xyz.value
    return float((velocity / const.c).to_value(u.one) @ zenith)


def test_an_isotropic_sky_is_isotropic_only_as_a_brightness_field(
    components, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A uniform brightness seen through ``sin(alt)^4`` per antenna.

    As a brightness field its autocorrelation is ``(k T / lambda^2) *
    integral sin^8(alt) dOmega = (k T / lambda^2) 2 pi / 9`` per hand, at every
    epoch. As fluxes on moving points it is brighter towards the apex by
    ``1/J``, which adds ``2 beta_up * (9/10)`` to first order, ``beta_up`` the
    vertical component of the observer velocity.
    """
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: (
            np.sin(np.asarray(kw["altitude_rad"]))[:, None, None] ** 4 * np.eye(2)
        ),
    )
    sky = _sky(64, seed=None)
    wavelength = C_M_PER_S / FREQUENCY_HZ
    expected = 1e26 * K_BOLTZMANN * 100.0 / wavelength**2 * 2.0 * np.pi / 9.0
    autos: dict[str, list[float]] = {"apparent_brightness": [], "catalogue_flux": []}
    beta_up: list[float] = []
    for epoch in EPOCHS:
        grid_time = build_observation_time_grid(
            start_time=epoch,
            duration_seconds=1.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        ).as_astropy()[0]
        beta_up.append(_beta_up(grid_time))
        for measure, values in autos.items():
            # Baseline 0 is the autocorrelation of antenna 0.
            cube = _solve(components, sky, measure, epoch=epoch)
            values.append(float(np.real(cube[0, 0, 0, 0, 0])))
    brightness = np.array(autos["apparent_brightness"])
    flux = np.array(autos["catalogue_flux"])
    # The pixel-centre quadrature of sin^8 at nside 64 is off by 1.7e-5,
    # the same at both epochs; the epoch itself moves nothing above 1e-7.
    np.testing.assert_allclose(brightness, expected, rtol=3e-5, atol=0.0)
    assert abs(brightness[1] / brightness[0] - 1.0) < 3e-7
    assert max(abs(value) for value in beta_up) > 2e-5
    np.testing.assert_allclose(
        flux / brightness - 1.0, 1.8 * np.array(beta_up), rtol=0.0, atol=3e-7
    )


@pytest.mark.parametrize("label", ["rayleigh-jeans", "planck"])
@pytest.mark.parametrize("polarized", [False, True])
def test_apparent_brightness_scales_every_stokes_flux_by_the_ratio(
    components, label: str, polarized: bool
) -> None:
    """Against a map whose fluxes carry a finite-difference ratio already."""
    sky = _sky(4, label=label, seed=3)
    assert sky.healpix is not None
    grid_time = str(
        build_observation_time_grid(
            start_time=EPOCHS[0],
            duration_seconds=1.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        )
        .as_astropy()[0]
        .isot
    )
    with pinned_earth_orientation():
        ratio = _finite_difference_ratio(sky.healpix.pixel_coords, grid_time)

    def scaled(values: np.ndarray) -> np.ndarray:
        if label == "rayleigh-jeans":
            return values * ratio
        # B(T') = J B(T), solved for T'.
        x = 6.62607015e-34 * FREQUENCY_HZ / K_BOLTZMANN
        return x / np.log1p(np.expm1(x / values) / ratio)

    payload = sky.healpix
    scaled_sky = sky.replace(
        healpix=payload.replace(
            **{
                name: scaled(np.asarray(getattr(payload, name)))
                for name in ("maps", "q_maps", "u_maps", "v_maps")
            }
        )
    )
    actual = _solve(components, sky, "apparent_brightness", polarized=polarized)
    expected = _solve(components, scaled_sky, "catalogue_flux", polarized=polarized)
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-9 * scale)
    other = _solve(components, sky, "catalogue_flux", polarized=polarized)
    assert 1e-5 * scale < float(np.max(np.abs(actual - other))) < 3e-4 * scale


def test_k_sr_output_uses_the_same_area(components) -> None:
    sky = _sky(4, seed=3)
    jy = _solve(components, sky, "apparent_brightness")
    ksr = _solve(components, sky, "apparent_brightness", units="K.sr")
    factor = 2.0 * 1e26 * K_BOLTZMANN * FREQUENCY_HZ**2 / C_M_PER_S**2
    np.testing.assert_allclose(jy, ksr * factor, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("backend", ["dask", "jax"])
@pytest.mark.parametrize("polarized", [False, True])
def test_backend_parity(components, backend: str, polarized: bool) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    sky = _sky(4, seed=3)
    reference = _solve(components, sky, "apparent_brightness", polarized=polarized)
    other = _solve(
        components, sky, "apparent_brightness", polarized=polarized, backend=backend
    )
    if backend == "dask":
        np.testing.assert_array_equal(other, reference)
    else:
        np.testing.assert_allclose(
            other, reference, rtol=0.0, atol=1e-12 * np.max(np.abs(reference))
        )


def test_the_solver_has_no_default_reading(components) -> None:
    sky = _sky(1, seed=3)
    with pytest.raises(ValueError, match="pixel_measure must be one of"):
        _solve(components, sky, "flux")
    instrument, beam, receptors = components
    with pytest.raises(ValueError, match="healpix_pixel_measure is required"):
        solve_sky(
            sky_representation="healpix_map",
            sky_model=sky,
            source_arrays=None,
            point_solver=None,  # type: ignore[arg-type]
            backend=get_backend("numpy"),
            instrument=instrument,
            beam_system=beam,
            location=LOCATION,
            time_grid=build_observation_time_grid(
                start_time=EPOCHS[0],
                duration_seconds=1.0,
                cadence_seconds=1.0,
                exposure_rule="full_cadence",
            ),
            frequencies=np.array([FREQUENCY_HZ]),
            receptors=receptors,
            solver_execution=SERIAL_SOLVER_EXECUTION,
        )


# -- the document -----------------------------------------------------------


def _mapping(tmp_path: Path, measure: str | None, representation: str = "healpix_map"):
    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "test_sources",
                "representation": "healpix_map",
                "nside": 4,
                "num_sources": 30,
                "distribution": "random",
                "seed": 11,
                "dec_deg": -35.0,
                "dec_range_deg": 25.0,
            }
        ],
    )
    mapping["visibility"] = {
        "sky_representation": representation,
        "pixel_sum_accuracy": 0.01,
    }
    if measure is not None:
        mapping["visibility"]["healpix_pixel_measure"] = measure
    return mapping


def _issue_codes(mapping: dict[str, Any], base: Path) -> set[str]:
    with pytest.raises(ConfigSemanticError) as caught:
        Simulator.from_mapping(mapping, base_dir=base)
    return {issue.code for issue in caught.value.issues}


@pytest.mark.parametrize("representation", ["healpix_map", "hybrid"])
def test_a_rime_document_must_state_the_measure(tmp_path, representation) -> None:
    assert _issue_codes(_mapping(tmp_path, None, representation), tmp_path) == {
        "healpix_pixel_measure_required"
    }


def test_the_measure_is_refused_where_no_pixel_is_solved(tmp_path) -> None:
    mapping = valid_config_mapping(
        tmp_path, visibility={"healpix_pixel_measure": "catalogue_flux"}
    )
    assert _issue_codes(mapping, tmp_path) == {"healpix_pixel_measure_unused"}


@pytest.mark.parametrize("representation", ["healpix_map", "hybrid"])
def test_an_mmode_document_must_state_the_measure_too(tmp_path, representation) -> None:
    """No silent ``catalogue_flux``: the message names both readings and says
    which one m-mode computes."""
    mapping = _mapping(tmp_path, None, representation)
    mapping["execution"]["simulator"] = "mmode"
    with pytest.raises(ConfigSemanticError) as caught:
        Simulator.from_mapping(mapping, base_dir=tmp_path)
    (issue,) = [
        issue
        for issue in caught.value.issues
        if issue.path == "visibility.healpix_pixel_measure"
    ]
    assert issue.code == "healpix_pixel_measure_required"
    assert "'catalogue_flux'" in issue.message
    assert "'apparent_brightness'" in issue.message
    assert "supports only 'catalogue_flux'" in issue.message


def test_mmode_refuses_the_reading_it_does_not_compute(tmp_path) -> None:
    mapping = _mapping(tmp_path, "apparent_brightness")
    mapping["execution"]["simulator"] = "mmode"
    assert "healpix_pixel_measure_mmode" in _issue_codes(mapping, tmp_path)
    mapping["visibility"]["healpix_pixel_measure"] = "catalogue_flux"
    assert "healpix_pixel_measure_mmode" not in _issue_codes(mapping, tmp_path)


def test_a_run_records_and_applies_the_stated_measure(tmp_path) -> None:
    results = {
        measure: Simulator.from_mapping(
            _mapping(tmp_path, measure), base_dir=tmp_path
        ).run(progress=False)
        for measure in ("catalogue_flux", "apparent_brightness")
    }
    for measure, result in results.items():
        visibility = result.resolved_config["visibility"]
        assert visibility["healpix_pixel_measure"] == measure
    flux, brightness = (np.asarray(r.visibilities) for r in results.values())
    change = float(np.max(np.abs(flux - brightness)) / np.max(np.abs(flux)))
    assert 1e-5 < change < 3e-4
    assert len({result.scientific_sha256 for result in results.values()}) == 2
    assert len({result.provenance_sha256 for result in results.values()}) == 2


def test_a_document_without_pixels_does_not_mention_the_measure(tmp_path) -> None:
    result = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)
    assert "healpix_pixel_measure" not in result.resolved_config["visibility"]


def test_the_command_line_asks_for_the_measure(tmp_path, caplog) -> None:
    shared: dict[str, Any] = {
        "antenna_layout": str(tmp_path / "antennas.txt"),
        "telescope_name": "T",
        "default_diameter_m": 14.0,
        "correlations": "all",
        "frequencies": "100",
        "channel_widths_mhz": "1",
        "output": str(tmp_path / "out.h5"),
        "output_format": "hdf5",
        "backend": "numpy",
        "latitude": -30.7,
        "longitude": 21.4,
        "height": 1051.69,
        "start_time": EPOCHS[0],
        "exposure_rule": "full_cadence",
    }
    assert run_simulate_mode(sky_model="gsm", output_frame="icrs", **shared) == 1
    assert "--healpix-pixel-measure is required" in caplog.text
    assert (
        run_simulate_mode(
            sky_model="test_sources", healpix_pixel_measure="catalogue_flux", **shared
        )
        == 1
    )
    assert "--healpix-pixel-measure applies only" in caplog.text
