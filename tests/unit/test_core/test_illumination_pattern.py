"""Illumination ``pattern``, dipole normalization, bounds, Cassegrain shadow, gap.

Owner decision D17 (audit queue row 98).  Every oracle here is written in the
test body from the documented physics and never calls the code under test:

* the dish field of a formula ``P(psi)`` (normalized to ``P(0) = 1``) is
  ``P(psi) (1 + cos psi)/2`` under ``pattern: feed`` and ``P(psi)`` under
  ``pattern: aperture``, with ``psi = 2 atan(r / (4 M f/D))`` at the
  fractional radius ``r`` (``M = 1`` for prime focus);
* a beam is the normalized Hankel transform of its lit aperture, evaluated by
  dense composite Gauss-Legendre quadrature and normalized by the *unblocked*
  aperture integral;
* the equivalent-paraboloid mapping of a Cassegrain pair is checked against a
  vector ray trace through an explicit hyperboloid and paraboloid.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError
from scipy.optimize import brentq
from scipy.special import j0, j1

from radiosim import Simulator
from radiosim.core.beam.errors import (
    BeamSamplingDerivationError,
    InvalidBeamGeometryError,
)
from radiosim.core.instrument import AntennaId
from tests.fixtures.configs import valid_config_mapping

_C_M_PER_S = 299_792_458.0
_DIAMETER_M = 14.0
_FREQUENCY_HZ = 150e6
ZENITH_ANGLES_DEG = np.array([0.0, 3.0, 7.0, 11.0, 16.0, 24.0, 40.0])

Profile = Callable[[np.ndarray], np.ndarray]


# --- independent oracles ---------------------------------------------------------


def _edge_angle(effective_focal_ratio: float, radius: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan(np.asarray(radius) / (4.0 * effective_focal_ratio))


def _horn(q: float) -> Profile:
    return lambda psi: np.cos(psi) ** q


def _dipole(height: float) -> Profile:
    phase = 2.0 * math.pi * height
    return lambda psi: np.cos(psi) * np.sin(phase * np.cos(psi)) / math.sin(phase)


def _dish_field(formula: Profile, pattern: str, effective_ratio: float) -> Profile:
    def field(radius: np.ndarray) -> np.ndarray:
        psi = _edge_angle(effective_ratio, radius)
        value = formula(psi)
        if pattern == "feed":
            value = value * (1.0 + np.cos(psi)) / 2.0
        return value

    return field


def _gaussian(edge_taper_db: float) -> Profile:
    alpha = edge_taper_db * math.log(10.0) / 20.0
    return lambda r: np.exp(-alpha * r * r)


def _pedestal(edge_taper_db: float, power: int) -> Profile:
    pedestal = 10.0 ** (-edge_taper_db / 20.0)
    return lambda r: pedestal + (1.0 - pedestal) * (1.0 - r * r) ** power


def _legendre(lower: float, panels: int = 64, order: int = 32) -> tuple[Any, Any]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(lower, 1.0, panels + 1)
    half = 0.5 * np.diff(edges)
    radius = (half[:, None] * (nodes[None, :] + 1.0) + edges[:-1, None]).ravel()
    return radius, (half[:, None] * weights[None, :]).ravel()


def ring_pattern(profile: Profile, u_values: np.ndarray, inner: float = 0.0) -> Any:
    """``int_inner^1 f J0(pi u r) r dr / int_0^1 f r dr`` by dense quadrature."""
    disk_r, disk_w = _legendre(0.0)
    normalization = float(np.sum(profile(disk_r) * disk_r * disk_w))
    ring_r, ring_w = _legendre(inner)
    measure = profile(ring_r) * ring_r * ring_w
    u = np.asarray(u_values, dtype=np.float64).ravel()
    return (j0(np.pi * u[:, None] * ring_r[None, :]) @ measure) / normalization


def half_power_width(pattern: Callable[[np.ndarray], np.ndarray]) -> float:
    boresight = float(pattern(np.array([0.0]))[0]) ** 2
    root = brentq(
        lambda value: float(pattern(np.array([value]))[0]) ** 2 - 0.5 * boresight,
        0.05,
        1.5,
        xtol=1e-14,
    )
    return 2.0 * root


# --- configuration helpers -------------------------------------------------------


def _mapping(tmp_path: Path, beams: dict[str, Any]) -> dict[str, Any]:
    return valid_config_mapping(
        tmp_path,
        beams=beams,
        execution={
            "backend": "numpy",
            "precision": {"preset": "double"},
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [_FREQUENCY_HZ],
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


def _setup(tmp_path: Path, model: dict[str, Any], **extra: Any) -> Simulator:
    tmp_path.mkdir(parents=True, exist_ok=True)
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, {"mode": "analytic", "model": model, **extra}),
        base_dir=tmp_path,
    )
    simulator.setup()
    return simulator


def _voltage(simulator: Simulator, zenith_rad: np.ndarray) -> np.ndarray:
    antenna_id = simulator.beam_state.resolved.assignments[0].antenna_id
    assert type(antenna_id) is AntennaId
    jones = simulator.beam_system.evaluate_jones(
        antenna_id,
        altitude_rad=np.pi / 2.0 - zenith_rad,
        azimuth_rad=np.zeros(zenith_rad.size),
        frequency_hz=_FREQUENCY_HZ,
        time_mjd=60_000.0,
    )
    return np.asarray(jones[:, 0, 0])


def _u(zenith_rad: np.ndarray) -> np.ndarray:
    return _DIAMETER_M * np.sin(zenith_rad) * _FREQUENCY_HZ / _C_M_PER_S


def _model_adapter() -> TypeAdapter[Any]:
    from radiosim.io.beam_config import AnalyticBeamModelConfig

    return TypeAdapter(AnalyticBeamModelConfig)


# --- (a) configuration -------------------------------------------------------------


@pytest.mark.parametrize("kind", ["analytical_illumination", "numerical_illumination"])
@pytest.mark.parametrize(
    "illumination",
    [
        {"kind": "corrugated_horn"},
        {"kind": "open_waveguide", "form": "geometric_mean_te10_v1"},
        {"kind": "dipole_ground_plane", "form": "e_plane_element_v1"},
    ],
)
def test_pattern_is_required_with_no_default(kind, illumination):
    adapter = _model_adapter()
    with pytest.raises(ValidationError, match="pattern"):
        adapter.validate_python({"kind": kind, "illumination": illumination})
    with pytest.raises(ValidationError, match="pattern"):
        adapter.validate_python(
            {"kind": kind, "illumination": {**illumination, "pattern": "dish"}}
        )
    for pattern in ("feed", "aperture"):
        value = adapter.validate_python(
            {"kind": kind, "illumination": {**illumination, "pattern": pattern}}
        )
        assert value.illumination.pattern == pattern


@pytest.mark.parametrize("kind", ["analytical_illumination", "numerical_illumination"])
@pytest.mark.parametrize("height", [0.5, 0.75, 1.0])
def test_dipole_height_of_half_a_wavelength_or_more_is_rejected(kind, height):
    with pytest.raises(ValidationError, match="height_wavelengths"):
        _model_adapter().validate_python(
            {
                "kind": kind,
                "illumination": {
                    "kind": "dipole_ground_plane",
                    "form": "e_plane_element_v1",
                    "pattern": "feed",
                    "height_wavelengths": height,
                },
            }
        )


@pytest.mark.parametrize("kind", ["analytical_illumination", "numerical_illumination"])
@pytest.mark.parametrize(
    ("focal_ratio", "reflector", "accepted"),
    [
        (0.25, {"kind": "prime_focus"}, False),
        (0.2, {"kind": "prime_focus"}, False),
        (0.2500001, {"kind": "prime_focus"}, True),
        # A deep Cassegrain primary with a shallow equivalent paraboloid.
        (
            0.2,
            {"kind": "cassegrain", "magnification": 2.0, "secondary_diameter_m": 1.4},
            True,
        ),
        (
            0.1,
            {"kind": "cassegrain", "magnification": 2.5, "secondary_diameter_m": 1.4},
            False,
        ),
    ],
)
def test_effective_edge_angle_must_lie_below_90_degrees(
    kind, focal_ratio, reflector, accepted
):
    data = {
        "kind": kind,
        "illumination": {
            "kind": "corrugated_horn",
            "pattern": "aperture",
            "focal_ratio": focal_ratio,
        },
        "reflector": reflector,
    }
    if accepted:
        _model_adapter().validate_python(data)
    else:
        with pytest.raises(ValidationError, match="effective focal ratio"):
            _model_adapter().validate_python(data)


def test_cassegrain_requires_the_second_mirror_diameter():
    from radiosim.io.beam_config import CassegrainReflectorConfig

    with pytest.raises(ValidationError, match="secondary_diameter_m"):
        CassegrainReflectorConfig.model_validate({"magnification": 2.0})
    for value in (0.0, -1.0, math.inf):
        with pytest.raises(ValidationError):
            CassegrainReflectorConfig.model_validate(
                {"magnification": 2.0, "secondary_diameter_m": value}
            )


def test_a_second_mirror_as_wide_as_the_dish_is_rejected(tmp_path: Path):
    with pytest.raises(InvalidBeamGeometryError, match="secondary_diameter_m"):
        _setup(
            tmp_path,
            {
                "kind": "numerical_illumination",
                "illumination": {"kind": "corrugated_horn", "pattern": "feed"},
                "reflector": {
                    "kind": "cassegrain",
                    "magnification": 2.0,
                    "secondary_diameter_m": _DIAMETER_M,
                },
            },
        )


# --- (b) dish-field physics ---------------------------------------------------------


@pytest.mark.parametrize("height", [0.1, 0.3, 0.4])
def test_dipole_edge_taper_is_measured_from_the_on_axis_field(
    tmp_path: Path, height: float
):
    """``T = -20 log10(F(psi_e)/F(0))``; the parent omitted ``/ F(0)``.

    At ``f/D = 0.4`` the parent realized 18.48 dB at ``h = 0.1`` and 8.16 dB at
    ``h = 0.4`` where the on-axis-normalized edge is 13.86 dB and 3.55 dB.
    """
    focal_ratio = 0.4
    simulator = _setup(
        tmp_path,
        {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "dipole_ground_plane",
                "form": "e_plane_element_v1",
                "pattern": "aperture",
                "focal_ratio": focal_ratio,
                "height_wavelengths": height,
            },
            "taper_profile": {"kind": "gaussian"},
        },
    )
    edge = float(_edge_angle(focal_ratio, np.array([1.0]))[0])
    phase = 2.0 * math.pi * height
    edge_db = -20.0 * math.log10(
        math.cos(edge) * math.sin(phase * math.cos(edge)) / math.sin(phase)
    )
    zenith = np.radians(ZENITH_ANGLES_DEG)
    expected = ring_pattern(_gaussian(edge_db), _u(zenith))
    assert float(np.max(np.abs(_voltage(simulator, zenith).real - expected))) <= 1e-12


def test_space_attenuation_reproduces_ulich_at_focal_ratio_043(tmp_path: Path):
    """Ulich (1976): the space attenuation is -2.5 dB at ``f/D`` about 0.43.

    ``pattern: feed`` and ``pattern: aperture`` of the same horn differ in edge
    taper by exactly ``-20 log10((1 + cos psi_e)/2)``, 2.53 dB here.
    """
    focal_ratio = 0.43
    q = 1.15
    edge = float(_edge_angle(focal_ratio, np.array([1.0]))[0])
    attenuation_db = -20.0 * math.log10((1.0 + math.cos(edge)) / 2.0)
    assert attenuation_db == pytest.approx(2.5, abs=0.05)
    zenith = np.radians(ZENITH_ANGLES_DEG)
    horn_db = -20.0 * math.log10(math.cos(edge) ** q)
    for pattern, edge_db in (
        ("aperture", horn_db),
        ("feed", horn_db + attenuation_db),
    ):
        simulator = _setup(
            tmp_path / pattern,
            {
                "kind": "analytical_illumination",
                "illumination": {
                    "kind": "corrugated_horn",
                    "pattern": pattern,
                    "focal_ratio": focal_ratio,
                    "q": q,
                },
                "taper_profile": {"kind": "parabolic"},
            },
        )
        expected = ring_pattern(_pedestal(edge_db, 1), _u(zenith))
        observed = _voltage(simulator, zenith).real
        assert float(np.max(np.abs(observed - expected))) <= 1e-12, pattern


@pytest.mark.parametrize("pattern", ["feed", "aperture"])
def test_numerical_beam_is_the_transform_of_the_dish_field(
    tmp_path: Path, pattern: str
):
    """The converged quadrature against the dense transform of the field.

    Row 62 replaced the 256-node trapezoidal rule, whose own error set the old
    2e-5 tolerance, so the tolerance is now the quadrature's stated accuracy;
    the parent's missing ``(1 + cos psi)/2`` under ``feed`` is 0.038.
    """
    focal_ratio = 0.4
    q = 1.15
    simulator = _setup(
        tmp_path,
        {
            "kind": "numerical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": pattern,
                "focal_ratio": focal_ratio,
                "q": q,
            },
        },
    )
    zenith = np.radians(ZENITH_ANGLES_DEG)
    expected = ring_pattern(_dish_field(_horn(q), pattern, focal_ratio), _u(zenith))
    assert float(np.max(np.abs(_voltage(simulator, zenith).real - expected))) <= 1e-13


def test_analytical_rejects_a_rim_not_dimmer_than_the_centre(tmp_path: Path):
    """A dipole 0.45 wavelengths high lights the rim 2.55 dB above the centre."""
    illumination = {
        "kind": "dipole_ground_plane",
        "form": "e_plane_element_v1",
        "pattern": "aperture",
        "focal_ratio": 0.4,
        "height_wavelengths": 0.45,
    }
    with pytest.raises(BeamSamplingDerivationError, match="numerical_illumination"):
        _setup(
            tmp_path / "analytical",
            {"kind": "analytical_illumination", "illumination": illumination},
        )
    simulator = _setup(
        tmp_path / "numerical",
        {"kind": "numerical_illumination", "illumination": illumination},
    )
    zenith = np.radians(ZENITH_ANGLES_DEG)
    expected = ring_pattern(_dish_field(_dipole(0.45), "aperture", 0.4), _u(zenith))
    assert float(np.max(np.abs(_voltage(simulator, zenith).real - expected))) <= 1e-13


# --- (c) the Cassegrain second-mirror shadow --------------------------------------


def test_lambda_ring_is_the_exact_uniformly_lit_ring():
    """``2[J1(x) - eps J1(eps x)]/x`` (NASA TM X-63186), boresight ``1 - eps^2``."""
    from radiosim.core.beam.analytic import (  # pyright: ignore[reportPrivateUsage]
        _evaluate_taper,
        _taper_transform_for,
    )

    u_values = np.linspace(0.0, 40.0, 4001)
    x = np.pi * u_values
    safe = np.where(x == 0.0, 1.0, x)
    for inner in (0.05, 0.1, 0.3, 0.6):
        exact = np.where(
            x == 0.0,
            1.0 - inner * inner,
            2.0 * (j1(safe) - inner * j1(inner * safe)) / safe,
        )
        for kind in ("gaussian", "parabolic", "parabolic_squared"):
            transform = _taper_transform_for(
                kind, 0.0, inner, real_dtype=np.dtype(np.float64)
            )
            observed = _evaluate_taper(
                transform, u_values, real_dtype=np.dtype(np.float64)
            )
            assert float(np.max(np.abs(observed - exact))) <= 1e-14, (kind, inner)


@pytest.mark.parametrize("profile", ["gaussian", "parabolic", "parabolic_squared"])
def test_cassegrain_analytical_beam_is_the_ring_transform(tmp_path: Path, profile: str):
    focal_ratio = 0.3
    magnification = 2.5
    secondary_m = 1.6
    q = 1.15
    simulator = _setup(
        tmp_path,
        {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": "feed",
                "focal_ratio": focal_ratio,
                "q": q,
            },
            "taper_profile": {"kind": profile},
            "reflector": {
                "kind": "cassegrain",
                "magnification": magnification,
                "secondary_diameter_m": secondary_m,
            },
        },
    )
    edge = float(_edge_angle(magnification * focal_ratio, np.array([1.0]))[0])
    edge_db = -20.0 * math.log10(math.cos(edge) ** q * (1.0 + math.cos(edge)) / 2.0)
    assumed = (
        _gaussian(edge_db)
        if profile == "gaussian"
        else _pedestal(edge_db, 1 if profile == "parabolic" else 2)
    )
    zenith = np.radians(ZENITH_ANGLES_DEG)
    expected = ring_pattern(assumed, _u(zenith), secondary_m / _DIAMETER_M)
    observed = _voltage(simulator, zenith).real
    assert observed[0] < 1.0
    assert float(np.max(np.abs(observed - expected))) <= 1e-13


def test_cassegrain_numerical_beam_is_the_ring_transform(tmp_path: Path):
    focal_ratio = 0.3
    magnification = 2.5
    secondary_m = 1.6
    q = 1.15
    simulator = _setup(
        tmp_path,
        {
            "kind": "numerical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": "feed",
                "focal_ratio": focal_ratio,
                "q": q,
            },
            "reflector": {
                "kind": "cassegrain",
                "magnification": magnification,
                "secondary_diameter_m": secondary_m,
            },
        },
    )
    zenith = np.radians(ZENITH_ANGLES_DEG)
    field = _dish_field(_horn(q), "feed", magnification * focal_ratio)
    expected = ring_pattern(field, _u(zenith), secondary_m / _DIAMETER_M)
    observed = _voltage(simulator, zenith).real
    assert float(np.max(np.abs(observed - expected))) <= 1e-13


@pytest.mark.parametrize(("authored_ratio", "shadow_ratio"), [(0.05, 0.1), (0.2, 0.2)])
def test_aperture_physics_shadow_is_the_union_with_the_second_mirror(
    tmp_path: Path, authored_ratio: float, shadow_ratio: float
):
    """Two concentric shadow disks combine by set union: the larger one."""
    focal_ratio = 0.35
    magnification = 2.0
    q = 1.15
    simulator = _setup(
        tmp_path,
        {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": "feed",
                "focal_ratio": focal_ratio,
                "q": q,
            },
            "taper_profile": {"kind": "parabolic_squared"},
            "reflector": {
                "kind": "cassegrain",
                "magnification": magnification,
                "secondary_diameter_m": 0.1 * _DIAMETER_M,
            },
        },
        aperture_physics={
            "normalization": "unmodified_ideal_aperture_v1",
            "blockage": {"central_diameter_ratio": authored_ratio},
        },
    )
    edge = float(_edge_angle(magnification * focal_ratio, np.array([1.0]))[0])
    edge_db = -20.0 * math.log10(math.cos(edge) ** q * (1.0 + math.cos(edge)) / 2.0)
    zenith = np.radians(ZENITH_ANGLES_DEG)
    expected = ring_pattern(_pedestal(edge_db, 2), _u(zenith), shadow_ratio)
    observed = _voltage(simulator, zenith)
    assert float(np.max(np.abs(observed - expected))) <= 1e-13


def _trace_cassegrain(
    feed_angle: float, *, focal_length: float, c: float, a: float
) -> float:
    """Return the primary radius a ray from the second focus lands on.

    Primary ``z = rho^2/(4F) - F`` (focus at the origin).  Hyperboloid with
    foci ``F1 = (0, 0)`` and ``F2 = (0, -2c)``; the second mirror is the branch
    ``|P - F2| - |P - F1| = 2a``.  The ray leaves ``F2`` at ``feed_angle`` from
    ``+z``, reflects about the surface normal, and runs on to the primary.
    """
    f1 = np.array([0.0, 0.0])
    f2 = np.array([0.0, -2.0 * c])
    direction = np.array([math.sin(feed_angle), math.cos(feed_angle)])

    def residual(t: float) -> float:
        point = f2 + t * direction
        return t - float(np.linalg.norm(point - f1)) - 2.0 * a

    t_hit = brentq(residual, 0.0, 1e3 * (a + c), xtol=1e-15, rtol=1e-15)
    point = f2 + t_hit * direction
    to_f2 = (point - f2) / np.linalg.norm(point - f2)
    to_f1 = (point - f1) / np.linalg.norm(point - f1)
    normal = to_f2 - to_f1
    normal /= np.linalg.norm(normal)
    reflected = direction - 2.0 * float(direction @ normal) * normal
    # The reflected ray appears to come from F1: the hyperbola's focal property.
    assert float(np.max(np.abs(reflected - to_f1))) <= 1e-12
    # Intersect x(s)^2 / (4F) - F - z(s) = 0 along the reflected ray.
    qa = reflected[0] ** 2 / (4.0 * focal_length)
    qb = 2.0 * point[0] * reflected[0] / (4.0 * focal_length) - reflected[1]
    qc = point[0] ** 2 / (4.0 * focal_length) - focal_length - point[1]
    roots = np.roots([qa, qb, qc])
    s = float(min(root.real for root in roots if root.real > 0.0))
    return abs(point[0] + s * reflected[0])


def test_equivalent_paraboloid_mapping_matches_a_ray_trace():
    """``psi = 2 atan(rho / (2 M F))`` with ``M = (e + 1)/(e - 1)``, ray-traced.

    Also the ray-tube power balance ``|A|^2 rho drho = |P|^2 sin psi dpsi``
    gives the dish field ``P (1 + cos psi)/2`` of ``pattern: feed``.
    """
    from radiosim.core.beam import analytic, models
    from radiosim.core.jones.beam.analytic import (
        cassegrain_angle,
        paraboloid_space_attenuation,
    )

    focal_length = 4.9
    for c, a in ((2.0, 1.0), (1.5, 1.2), (2.2, 0.7)):
        eccentricity = c / a
        magnification = (eccentricity + 1.0) / (eccentricity - 1.0)
        diameter = 14.0
        model = models.ResolvedNumericalIlluminationBeamModel(
            "numerical_illumination",
            models.ResolvedCorrugatedHornIllumination(
                "corrugated_horn", focal_length / diameter, 1.15, "feed"
            ),
            models.ResolvedCassegrainReflector("cassegrain", magnification, 1.0),
        )
        edge = 2.0 * math.atan(diameter / (4.0 * magnification * focal_length))
        feed_angles = np.linspace(1e-3, edge, 41)
        radii = np.array(
            [
                _trace_cassegrain(angle, focal_length=focal_length, c=c, a=a)
                for angle in feed_angles
            ]
        )
        mapped = analytic._illumination_edge_angles(  # pyright: ignore[reportPrivateUsage]
            model, radii, diameter, real_dtype=np.dtype(np.float64)
        )
        assert float(np.max(np.abs(mapped - feed_angles))) <= 1e-12
        reference = cassegrain_angle(radii, focal_length, magnification)
        assert float(np.max(np.abs(reference - feed_angles))) <= 1e-12

        step = 1e-5
        angles = np.linspace(0.05, edge - 2 * step, 15)
        slope = np.array(
            [
                (
                    _trace_cassegrain(angle + step, focal_length=focal_length, c=c, a=a)
                    - _trace_cassegrain(
                        angle - step, focal_length=focal_length, c=c, a=a
                    )
                )
                / (2.0 * step)
                for angle in angles
            ]
        )
        radius = np.array(
            [
                _trace_cassegrain(angle, focal_length=focal_length, c=c, a=a)
                for angle in angles
            ]
        )
        tube = np.sqrt(np.sin(angles) / (radius * slope))
        tiny = 1e-4
        axis = math.sqrt(
            math.sin(tiny)
            / (
                _trace_cassegrain(tiny, focal_length=focal_length, c=c, a=a)
                * (
                    _trace_cassegrain(tiny + step, focal_length=focal_length, c=c, a=a)
                    - _trace_cassegrain(
                        tiny - step, focal_length=focal_length, c=c, a=a
                    )
                )
                / (2.0 * step)
            )
        )
        assert (
            float(np.max(np.abs(tube / axis - paraboloid_space_attenuation(angles))))
            <= 1e-7
        )
        field = analytic._dish_field(  # pyright: ignore[reportPrivateUsage]
            model.illumination, angles, real_dtype=np.dtype(np.float64)
        )
        assert (
            float(np.max(np.abs(field - np.cos(angles) ** 1.15 * tube / axis))) <= 1e-7
        )


# --- (d) the analytical model reports its gap ----------------------------------------


def test_analytical_handler_reports_its_gap_to_the_true_dish_field(tmp_path: Path):
    focal_ratio = 0.4
    q = 1.15
    simulator = _setup(
        tmp_path,
        {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "corrugated_horn",
                "pattern": "feed",
                "focal_ratio": focal_ratio,
                "q": q,
            },
            "taper_profile": {"kind": "gaussian"},
        },
    )
    (handler,) = simulator.beam_state.handlers
    gap = handler.illumination_gap
    assert gap is not None

    field = _dish_field(_horn(q), "feed", focal_ratio)
    edge_db = -20.0 * math.log10(float(field(np.array([1.0]))[0]))
    assumed = _gaussian(edge_db)
    radius = np.linspace(0.0, 1.0, 200_001)
    assert gap.max_dish_field_difference == pytest.approx(
        float(np.max(np.abs(field(radius) - assumed(radius)))), abs=1e-8
    )
    true_width = half_power_width(lambda u: ring_pattern(field, u))
    assumed_width = half_power_width(lambda u: ring_pattern(assumed, u))
    assert gap.half_power_width_true == pytest.approx(true_width, abs=1e-10)
    assert gap.half_power_width_assumed == pytest.approx(assumed_width, abs=1e-10)
    assert gap.half_power_width_relative_difference == pytest.approx(
        assumed_width / true_width - 1.0, abs=1e-9
    )

    snapshot = simulator.beam_state.to_snapshot()
    (handler_snapshot,) = snapshot["handlers"]
    assert handler_snapshot["illumination_gap"]["max_dish_field_difference"] == (
        gap.max_dish_field_difference
    )


def test_only_analytical_illumination_handlers_carry_a_gap(tmp_path: Path):
    numerical = _setup(
        tmp_path / "numerical",
        {
            "kind": "numerical_illumination",
            "illumination": {"kind": "corrugated_horn", "pattern": "feed"},
        },
    )
    circular = _setup(tmp_path / "circular", {"kind": "circular_aperture"})
    for simulator in (numerical, circular):
        (handler,) = simulator.beam_state.handlers
        assert handler.illumination_gap is None
        (snapshot,) = simulator.beam_state.to_snapshot()["handlers"]
        assert "illumination_gap" not in snapshot


# --- (e) the two copies of the formulas agree ----------------------------------------


@pytest.mark.parametrize("height", [0.05, 0.25, 0.4, 0.49])
def test_public_and_runtime_formulas_agree_with_the_closed_form(height: float):
    from radiosim.core.beam import analytic
    from radiosim.core.jones.beam.analytic import (
        dipole_ground_plane_illumination,
        paraboloid_space_attenuation,
    )

    angles = np.linspace(0.0, 1.5, 31)
    phase = 2.0 * math.pi * height
    closed = np.cos(angles) * np.sin(phase * np.cos(angles)) / math.sin(phase)
    runtime = analytic._dipole_ground_plane(  # pyright: ignore[reportPrivateUsage]
        angles, height, real_dtype=np.dtype(np.float64)
    )
    public = dipole_ground_plane_illumination(angles, height)
    assert public[0] == 1.0 or abs(public[0] - 1.0) <= 2e-16
    np.testing.assert_allclose(runtime, closed, rtol=0, atol=1e-15)
    np.testing.assert_allclose(public, closed, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        paraboloid_space_attenuation(angles), (1.0 + np.cos(angles)) / 2.0, atol=0
    )
    with pytest.raises(ValueError, match="height_wavelengths"):
        dipole_ground_plane_illumination(angles, 0.5)
