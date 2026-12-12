"""Tapered circular apertures are the exact transforms of their illumination.

A circular aperture of diameter ``D`` with radial voltage illumination
``f(rho)``, ``rho = 2r/D`` in ``[0, 1]``, radiates the far-field voltage

.. math::

    E(u) = \\frac{\\int_0^1 f(\\rho) J_0(\\pi u \\rho) \\rho\\,d\\rho}
                {\\int_0^1 f(\\rho) \\rho\\,d\\rho},
    \\qquad u = D \\sin\\theta / \\lambda .

Every oracle in this module is that integral, evaluated *in the test body* by
a dense composite Gauss-Legendre rule (cross-checked against
``scipy.integrate.quad``) from the documented illumination:

* ``gaussian``: ``f = exp(-alpha rho^2)``, ``alpha = T ln(10) / 20``;
* ``parabolic`` / ``parabolic_squared``: ``f = C + (1 - C)(1 - rho^2)^n``,
  ``C = 10^(-T/20)``;
* ``cosine``: ``f = cos(pi rho / 2)`` (fixed profile, zero edge);
* ``uniform``: ``f = 1``;

so the realized edge illumination ``f(1)/f(0)`` is exactly ``10^(-T/20)``.
No oracle calls the code under test. The published anchors are the uniform
Airy half-power width ``1.029 lambda/D`` and first null ``1.2197 lambda/D``
(the first zero of ``J_1`` over ``pi``).

The pre-fix evaluator failed every tapered case here: it used the aperture
exponent ``alpha`` as a far-field Gaussian width, ``p = 10^(-T/20)`` as a
far-field mixture weight (so a 10 dB parabolic request realized 14.5 dB), and
the one-dimensional cosine line-source pattern ``cos(pi u/2)/(1 - u^2)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.utils import iers
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import j0, j1

from radiosim import Simulator
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.instrument import AntennaId
from radiosim.core.jones.beam.analytic import (
    cosine_taper,
    gaussian_taper_pattern,
    parabolic_squared_taper,
    parabolic_taper,
    uniform_taper,
)
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import valid_config_mapping

_SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
_DIAMETER_M = 14.0

Illumination = Callable[[np.ndarray], np.ndarray]


# --- the independent forward model ---------------------------------------------


def _edge_ratio(edge_taper_db: float) -> float:
    return 10.0 ** (-edge_taper_db / 20.0)


def gaussian_illumination(edge_taper_db: float) -> Illumination:
    alpha = edge_taper_db * math.log(10.0) / 20.0
    return lambda rho: np.exp(-alpha * rho * rho)


def pedestal_illumination(edge_taper_db: float, power: int) -> Illumination:
    pedestal = _edge_ratio(edge_taper_db)
    return lambda rho: pedestal + (1.0 - pedestal) * (1.0 - rho * rho) ** power


def cosine_illumination() -> Illumination:
    return lambda rho: np.cos(0.5 * np.pi * rho)


def uniform_illumination() -> Illumination:
    return lambda rho: np.ones_like(rho)


def _composite_legendre(panels: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, 1.0, panels + 1)
    half = 0.5 * np.diff(edges)
    rho = (half[:, None] * (nodes[None, :] + 1.0) + edges[:-1, None]).ravel()
    return rho, (half[:, None] * weights[None, :]).ravel()


def hankel_pattern(
    illumination: Illumination,
    u_values: np.ndarray,
    *,
    panels: int = 200,
    order: int = 32,
) -> np.ndarray:
    """Return the normalized far field by dense composite Gauss-Legendre.

    ``panels * order`` nodes resolve ``J_0(pi u rho)`` to far below ``1e-13``
    for every ``u`` used below (each panel spans well under one oscillation).
    """
    rho, weights = _composite_legendre(panels, order)
    measure = illumination(rho) * rho * weights
    normalization = float(np.sum(measure))
    values = np.empty(np.size(u_values), dtype=np.float64)
    flat = np.asarray(u_values, dtype=np.float64).ravel()
    for start in range(0, flat.size, 512):
        block = flat[start : start + 512]
        values[start : start + 512] = (
            j0(np.pi * block[:, None] * rho[None, :]) @ measure
        ) / normalization
    return values


def quad_pattern(illumination: Illumination, u_value: float) -> float:
    """The same transform by adaptive quadrature, to validate the oracle."""

    def scalar(rho: float) -> float:
        return float(illumination(np.array([rho]))[0])

    normalization = integrate.quad(lambda rho: scalar(rho) * rho, 0.0, 1.0)[0]
    x = math.pi * u_value
    numerator = integrate.quad(
        lambda rho: scalar(rho) * float(j0(x * rho)) * rho,
        0.0,
        1.0,
        limit=400,
        epsabs=1e-14,
        epsrel=1e-13,
    )[0]
    return numerator / normalization


def half_power_width(pattern: Callable[[np.ndarray], np.ndarray]) -> float:
    """Full width of ``|E|^2 = 1/2`` in units of ``lambda / D``."""
    return 2.0 * brentq(
        lambda value: float(pattern(np.array([value]))[0]) ** 2 - 0.5,
        0.05,
        1.5,
        xtol=1e-14,
    )


CASES: list[tuple[str, Callable[[np.ndarray], np.ndarray], Illumination]] = [
    *[
        (
            f"gaussian-{taper:g}dB",
            lambda value, taper=taper: gaussian_taper_pattern(value, taper),
            gaussian_illumination(taper),
        )
        for taper in (10.0, 20.0, 30.0)
    ],
    *[
        (
            f"parabolic-{taper:g}dB",
            lambda value, taper=taper: parabolic_taper(value, taper),
            pedestal_illumination(taper, 1),
        )
        for taper in (10.0, 20.0)
    ],
    *[
        (
            f"parabolic_squared-{taper:g}dB",
            lambda value, taper=taper: parabolic_squared_taper(value, taper),
            pedestal_illumination(taper, 2),
        )
        for taper in (10.0, 20.0)
    ],
    ("cosine", cosine_taper, cosine_illumination()),
    ("uniform", uniform_taper, uniform_illumination()),
]
CASE_IDS = [case[0] for case in CASES]

#: Main lobe, first nulls and many sidelobes, including the old cosine pole.
U_GRID = np.unique(
    np.concatenate(
        [
            np.linspace(0.0, 50.0, 2001),
            np.array([0.5, 1.0, 1.0 + 1e-9, 1.2197, 2.2331, 17.3, 49.99]),
        ]
    )
)


# --- (a) the production pattern is the independent transform -------------------


def test_the_oracle_agrees_with_adaptive_quadrature() -> None:
    """The dense rule itself is checked against ``scipy.integrate.quad``."""
    for illumination in (
        gaussian_illumination(20.0),
        pedestal_illumination(10.0, 2),
        cosine_illumination(),
    ):
        for u_value in (0.0, 0.7, 1.3, 6.1, 23.4, 49.5):
            dense = hankel_pattern(illumination, np.array([u_value]))[0]
            assert abs(dense - quad_pattern(illumination, u_value)) <= 1e-11


@pytest.mark.parametrize(("label", "production", "illumination"), CASES, ids=CASE_IDS)
def test_production_pattern_matches_the_independent_transform(
    label: str,
    production: Callable[[np.ndarray], np.ndarray],
    illumination: Illumination,
) -> None:
    expected = hankel_pattern(illumination, U_GRID)
    observed = np.asarray(production(U_GRID), dtype=np.float64)
    assert observed.shape == U_GRID.shape
    assert observed[0] == 1.0
    assert float(np.max(np.abs(observed - expected))) <= 1e-9, label


@pytest.mark.parametrize(
    ("label", "production", "illumination"),
    [
        CASES[0],
        CASES[2],
        CASES[6],
        CASES[7],
    ],
    ids=["gaussian-10dB", "gaussian-30dB", "parabolic_squared-20dB", "cosine"],
)
def test_production_pattern_is_exact_over_the_visible_range_of_a_large_dish(
    label: str,
    production: Callable[[np.ndarray], np.ndarray],
    illumination: Illumination,
) -> None:
    """``D / lambda = 200``: the whole visible range ``u <= 200`` to 1e-10."""
    u_values = np.linspace(0.0, 200.0, 1601)
    expected = hankel_pattern(illumination, u_values, panels=800, order=32)
    observed = np.asarray(production(u_values), dtype=np.float64)
    assert float(np.max(np.abs(observed - expected))) <= 1e-10, label


# --- (b) published and closed-form anchors -------------------------------------


def test_uniform_aperture_reproduces_the_published_airy_widths() -> None:
    assert half_power_width(uniform_taper) == pytest.approx(1.029, abs=5e-4)
    null = brentq(lambda value: float(uniform_taper(np.array([value]))[0]), 1.0, 1.4)
    # First zero of J_1 is 3.831705970...; the null sits at that over pi.
    assert null == pytest.approx(3.8317059702075125 / math.pi, abs=1e-12)
    assert null == pytest.approx(1.2197, abs=1e-4)


def test_gaussian_half_power_width_grows_with_the_edge_taper() -> None:
    published = {10.0: 1.149, 20.0: 1.297, 30.0: 1.464}
    widths = []
    for taper, anchor in published.items():
        produced = half_power_width(
            lambda value, taper=taper: gaussian_taper_pattern(value, taper)
        )
        independent = half_power_width(
            lambda value, taper=taper: hankel_pattern(
                gaussian_illumination(taper), value
            )
        )
        assert produced == pytest.approx(independent, abs=1e-9)
        assert produced == pytest.approx(anchor, abs=1e-3)
        widths.append(produced)
    uniform = half_power_width(uniform_taper)
    assert uniform < widths[0] < widths[1] < widths[2]


def test_circular_cosine_half_power_width_is_the_aperture_value() -> None:
    produced = half_power_width(cosine_taper)
    independent = half_power_width(
        lambda value: hankel_pattern(cosine_illumination(), value)
    )
    assert produced == pytest.approx(independent, abs=1e-9)
    assert produced == pytest.approx(1.297, abs=1e-3)
    # The line-source pattern cos(pi u/2)/(1-u^2) has a 2.38 lambda/D width.
    assert produced < 1.5


# --- (c) the realized edge illumination ----------------------------------------


@pytest.mark.parametrize(
    ("label", "production", "family"),
    [
        (
            "gaussian",
            gaussian_taper_pattern,
            gaussian_illumination,
        ),
        (
            "parabolic",
            parabolic_taper,
            lambda taper: pedestal_illumination(taper, 1),
        ),
        (
            "parabolic_squared",
            parabolic_squared_taper,
            lambda taper: pedestal_illumination(taper, 2),
        ),
    ],
)
@pytest.mark.parametrize("edge_taper_db", [10.0, 20.0])
def test_requested_edge_taper_is_the_realized_edge(
    label: str,
    production: Callable[[np.ndarray, float], np.ndarray],
    family: Callable[[float], Illumination],
    edge_taper_db: float,
) -> None:
    """Production equals the illumination whose edge is exactly ``10^(-T/20)``,
    and is resolvably different from an illumination one dB away."""
    illumination = family(edge_taper_db)
    edge = illumination(np.array([0.0, 1.0]))
    assert edge[1] / edge[0] == pytest.approx(_edge_ratio(edge_taper_db), rel=1e-14)

    u_values = np.linspace(0.0, 3.0, 301)
    observed = np.asarray(production(u_values, edge_taper_db), dtype=np.float64)
    assert np.max(np.abs(observed - hankel_pattern(illumination, u_values))) <= 1e-12
    for neighbour in (edge_taper_db - 1.0, edge_taper_db + 1.0):
        other = hankel_pattern(family(neighbour), u_values)
        assert np.max(np.abs(observed - other)) > 1e-3, (label, neighbour)


@pytest.mark.parametrize(
    ("profile_kind", "power"), [("parabolic", 1), ("parabolic_squared", 2)]
)
def test_aperture_physics_pupil_realizes_the_requested_edge(
    profile_kind: str,
    power: int,
) -> None:
    """The aperture-physics pupil is the same realized-edge pedestal."""
    from radiosim.core.beam import aperture

    edge_taper_db = 12.0
    spec = aperture.build_aperture_specification(
        None,
        diameter_m=_DIAMETER_M,
        profile_kind=profile_kind,  # pyright: ignore[reportArgumentType]
        edge_taper_db=edge_taper_db,
    )
    rho = np.linspace(0.0, 1.0, 11)
    profile = aperture._profile(  # pyright: ignore[reportPrivateUsage]
        spec, rho, np.dtype(np.float64)
    )
    expected = pedestal_illumination(edge_taper_db, power)(rho)
    assert profile[-1] / profile[0] == pytest.approx(
        _edge_ratio(edge_taper_db), rel=1e-14
    )
    np.testing.assert_allclose(profile / profile[0], expected, rtol=0, atol=1e-15)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    radius = 0.5 * (nodes + 1.0)
    mean = aperture._profile(  # pyright: ignore[reportPrivateUsage]
        spec, radius, np.dtype(np.float64)
    )
    # Each of the rule's terms carries a rounding of up to eps times its value and
    # they sum to 0.5, so the sum is good to nodes * eps * 0.5 (4.4e-15): it came
    # out 1.05e-15 low on linux-64 with scipy 1.16.1 and 1.18.0.
    rounding = nodes.size * np.finfo(np.float64).eps * 0.5
    assert float(np.sum(0.5 * weights * mean * radius)) == pytest.approx(
        0.5, abs=rounding
    )


def test_out_of_range_gaussian_edge_taper_is_rejected_at_load(tmp_path: Path) -> None:
    from radiosim.core.beam import BeamSamplingDerivationError

    simulator = Simulator.from_mapping(
        valid_config_mapping(
            tmp_path,
            beams={
                "mode": "analytic",
                "model": {
                    "kind": "circular_aperture",
                    "taper": {"kind": "gaussian", "edge_taper_db": 5000.0},
                },
            },
        ),
        base_dir=tmp_path,
    )
    with pytest.raises(BeamSamplingDerivationError, match="supported range"):
        simulator.setup()


def test_negative_gaussian_edge_taper_is_rejected_by_the_series() -> None:
    from radiosim.core.beam import BeamSamplingDerivationError
    from radiosim.core.beam.analytic import _gaussian_lambda_weights

    with pytest.raises(BeamSamplingDerivationError, match="non-negative"):
        _gaussian_lambda_weights(-5.0, real_dtype=np.dtype(np.float64))


# --- (d) the public path ---------------------------------------------------------


def _single_channel_mapping(
    tmp_path: Path,
    beams: dict[str, Any],
    *,
    preset: str = "double",
) -> dict[str, Any]:
    return valid_config_mapping(
        tmp_path,
        beams=beams,
        execution={
            "backend": "numpy",
            "precision": {"preset": preset},
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [150e6],
            "channel_widths_hz": [1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "auto"},
    )


def _u_beam(zenith_angle_rad: np.ndarray, frequency_hz: float) -> np.ndarray:
    wavelength = _SPEED_OF_LIGHT_M_PER_S / frequency_hz
    return _DIAMETER_M * np.sin(zenith_angle_rad) / wavelength


def _beam_voltage(
    simulator: Simulator,
    zenith_angle_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    frequency_hz: float,
) -> np.ndarray:
    antenna_id = simulator.beam_state.resolved.assignments[0].antenna_id
    assert type(antenna_id) is AntennaId
    jones = simulator.beam_system.evaluate_jones(
        antenna_id,
        altitude_rad=np.pi / 2.0 - zenith_angle_rad,
        azimuth_rad=azimuth_rad,
        frequency_hz=frequency_hz,
        time_mjd=60_000.0,
    )
    assert np.all(jones[:, 0, 1] == 0.0) and np.all(jones[:, 1, 0] == 0.0)
    np.testing.assert_array_equal(jones[:, 0, 0], jones[:, 1, 1])
    return np.asarray(jones[:, 0, 0])


ZENITH_ANGLES_DEG = np.array([0.0, 4.0, 9.0, 14.0, 22.0, 37.0, 61.0])


def test_default_beam_config_resolves_to_the_exact_gaussian_transform(
    tmp_path: Path,
) -> None:
    """An omitted model is the 10 dB truncated Gaussian, evaluated exactly."""
    simulator = Simulator.from_mapping(
        _single_channel_mapping(tmp_path, {"mode": "analytic"}),
        base_dir=tmp_path,
    )
    simulator.setup()
    zenith = np.radians(ZENITH_ANGLES_DEG)
    voltage = _beam_voltage(
        simulator, zenith, np.linspace(0.1, 5.0, zenith.size), 150e6
    )
    expected = hankel_pattern(gaussian_illumination(10.0), _u_beam(zenith, 150e6))
    assert voltage.dtype == np.dtype(np.complex128)
    np.testing.assert_array_equal(voltage.imag, 0.0)
    assert float(np.max(np.abs(voltage.real - expected))) <= 1e-12


def _altaz_frame(simulator: Simulator) -> AltAz:
    (time,) = simulator.config.observation.time_grid.as_astropy()
    simulator._ensure_instrument_state()  # pyright: ignore[reportPrivateUsage]
    location = simulator.instrument.location
    site = EarthLocation.from_geodetic(
        location.longitude_deg * u.deg,
        location.latitude_deg * u.deg,
        location.height_m * u.m,
    )
    return AltAz(obstime=time, location=site, pressure=0 * u.hPa)


def test_default_beam_run_attenuates_an_off_axis_source_by_the_exact_transform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``XX + YY`` of an unpolarized source is ``I E(theta)^2`` in a full run."""
    simulator = Simulator.from_mapping(
        _single_channel_mapping(tmp_path, {"mode": "analytic"}),
        base_dir=tmp_path,
    )
    frame = _altaz_frame(simulator)
    zenith_deg = 5.0
    # The frame uses the solver's own Earth-orientation table.  Astropy's default
    # one replaces the measured rows by IERS-B, which moved this source by enough
    # to change the total by 1.2e-9 under astropy-iers-data 0.2026.7.13.
    with pinned_earth_orientation():
        coordinates = SkyCoord(
            alt=(90.0 - zenith_deg) * u.deg, az=63.0 * u.deg, frame=frame
        ).transform_to("icrs")
    flux = 2.5
    sky = create_from_arrays(
        ra_rad=np.atleast_1d(np.asarray(coordinates.ra.rad, dtype=np.float64)),
        dec_rad=np.atleast_1d(np.asarray(coordinates.dec.rad, dtype=np.float64)),
        flux=np.array([flux]),
        spectral_index=np.zeros(1),
        reference_frequency=150e6,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    with iers.conf.set_temp("auto_download", False):
        result = simulator.run(progress=False)
    visibilities = np.asarray(result.visibilities)[0, :, 0, :]
    correlations = result.correlations
    total = (
        visibilities[:, correlations.index("XX")]
        + visibilities[:, correlations.index("YY")]
    )
    beam = hankel_pattern(
        gaussian_illumination(10.0),
        _u_beam(np.array([math.radians(zenith_deg)]), 150e6),
    )[0]
    np.testing.assert_allclose(total, flux * beam**2, rtol=1e-9, atol=0.0)
    # Control: the pre-fix closed form p*Airy(u) + (1 - p) exp(-alpha u^2),
    # written out here, is resolvably different at this angle.
    u_value = float(_u_beam(np.array([math.radians(zenith_deg)]), 150e6)[0])
    pedestal = _edge_ratio(10.0)
    alpha = 10.0 * math.log(10.0) / 20.0
    x = math.pi * u_value
    airy = 2.0 * float(j1(x)) / x
    previous = pedestal * airy + (1.0 - pedestal) * math.exp(-alpha * u_value**2)
    assert abs(previous - beam) > 3e-2


# --- (e) the illumination-derived taper ------------------------------------------


@pytest.mark.parametrize("pattern", ["feed", "aperture"])
@pytest.mark.parametrize(
    ("profile", "family"),
    [
        ("gaussian", gaussian_illumination),
        ("parabolic", lambda taper: pedestal_illumination(taper, 1)),
        ("parabolic_squared", lambda taper: pedestal_illumination(taper, 2)),
    ],
)
def test_derived_edge_taper_is_the_realized_edge(
    tmp_path: Path,
    profile: str,
    family: Callable[[float], Illumination],
    pattern: str,
) -> None:
    """A corrugated horn ``cos^q`` at the prime-focus edge angle sets the edge.

    The edge angle of a prime-focus paraboloid is ``2 atan(1 / (4 F))``.  Read
    as the dish field (``pattern: aperture``) the voltage edge taper is
    ``-20 log10(cos(theta_e)^q)``; read as the pattern radiated from the focus
    (``pattern: feed``) the dish field also carries the paraboloid space
    attenuation ``(1 + cos(theta_e))/2``.
    """
    focal_ratio = 0.4
    q = 1.6
    beams = {
        "mode": "analytic",
        "model": {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": pattern,
                "focal_ratio": focal_ratio,
                "q": q,
            },
            "taper_profile": {"kind": profile},
            "reflector": {"kind": "prime_focus"},
        },
    }
    simulator = Simulator.from_mapping(
        _single_channel_mapping(tmp_path, beams), base_dir=tmp_path
    )
    simulator.setup()
    edge_angle = 2.0 * math.atan(1.0 / (4.0 * focal_ratio))
    edge_field = math.cos(edge_angle) ** q
    if pattern == "feed":
        edge_field *= (1.0 + math.cos(edge_angle)) / 2.0
    derived_db = -20.0 * math.log10(edge_field)
    assert 9.0 < derived_db < 20.0

    zenith = np.radians(ZENITH_ANGLES_DEG)
    voltage = _beam_voltage(simulator, zenith, np.zeros(zenith.size), 150e6)
    u_values = _u_beam(zenith, 150e6)
    expected = hankel_pattern(family(derived_db), u_values)
    assert float(np.max(np.abs(voltage.real - expected))) <= 1e-12
    # Using the derived taper as a far-field mixture weight is resolvably wrong.
    for neighbour in (derived_db - 1.0, derived_db + 1.0):
        other = hankel_pattern(family(neighbour), u_values)
        assert float(np.max(np.abs(voltage.real - other))) > 1e-3


# --- (f) precision ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("taper", "illumination"),
    [
        ({"kind": "gaussian", "edge_taper_db": 10.0}, gaussian_illumination(10.0)),
        (
            {"kind": "parabolic_squared", "edge_taper_db": 20.0},
            pedestal_illumination(20.0, 2),
        ),
        ({"kind": "cosine"}, cosine_illumination()),
    ],
    ids=["gaussian", "parabolic_squared", "cosine"],
)
def test_float32_beam_precision_returns_float32_within_its_tolerance(
    tmp_path: Path,
    taper: dict[str, Any],
    illumination: Illumination,
) -> None:
    beams = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": taper},
    }
    simulator = Simulator.from_mapping(
        _single_channel_mapping(tmp_path, beams, preset="mixed"),
        base_dir=tmp_path,
    )
    simulator.setup()
    zenith = np.radians(ZENITH_ANGLES_DEG)
    voltage = _beam_voltage(simulator, zenith, np.zeros(zenith.size), 150e6)
    assert voltage.dtype == np.dtype(np.complex64)
    assert voltage.real.dtype == np.dtype(np.float32)
    # The directions themselves are float32, so compare against the oracle at
    # the float32-rounded zenith angles.
    zenith32 = np.pi / 2.0 - np.asarray(
        np.float32(np.pi / 2.0) - zenith.astype(np.float32), dtype=np.float64
    )
    expected = hankel_pattern(illumination, _u_beam(zenith32, 150e6))
    assert float(np.max(np.abs(voltage.real - expected))) <= 2e-6


def test_extended_precision_algorithm_matches_the_independent_transform() -> None:
    """The ``float128`` route (mpmath start values, downward recurrence).

    Platforms whose ``longdouble`` is binary64 cannot request a ``float128``
    beam, so the algorithm itself is exercised here at binary64 width.
    """
    pytest.importorskip("mpmath")
    from radiosim.core.beam import analytic

    real_dtype = np.dtype(np.float64)
    u_values = np.linspace(0.0, 30.0, 61)
    for weights, illumination in (
        (
            analytic._gaussian_lambda_weights(  # pyright: ignore[reportPrivateUsage]
                20.0, real_dtype=real_dtype
            ),
            gaussian_illumination(20.0),
        ),
        (
            analytic._cosine_lambda_weights(  # pyright: ignore[reportPrivateUsage]
                real_dtype=real_dtype
            ),
            cosine_illumination(),
        ),
    ):
        observed = analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
            np.pi * u_values, weights, real_dtype=real_dtype
        )
        expected = hankel_pattern(illumination, u_values)
        assert float(np.max(np.abs(observed - expected))) <= 1e-12
