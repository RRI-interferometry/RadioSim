"""The offset dual-reflector beam (owner decision D17, row 30).

``beams.model.kind: offset_dual_reflector`` traces a feed through an offset
Gregorian or Cassegrain pair in geometrical optics, conic or shaped, and
transforms the aperture field.

Oracles, all built in this module and none imported from the code under test:

* a ray trace in plain vectors (focal definition of the conic, reflection
  ``2 (n.e) n - e``), with the aperture field's amplitude from a numerical
  ray-tube Jacobian and a brute-force transform with phase ``exp(+i k x.s)``;
* for a shaped pair, normals differentiated numerically from the published
  surface points, against which the law of reflection, the path length, the
  ray-tube power and the polarization are checked;
* the exact beam of a Gaussian-tapered circular aperture by adaptive
  quadrature;
* a published compensated design (B-Machine, arXiv:1311.1879, table 2.1).
"""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import fsolve
from scipy.special import j0

from radiosim.core.instrument import AntennaId
from tests.unit.test_core.test_offset_reflector import _cube, _run
from tests.unit.test_core.test_sci005_beam_squint import (
    _analytic_beams,
    _beam_system,
    _resolve,
)

_C = 299792458.0
ANT0 = AntennaId(0, "ANT0")
DIAMETER_M = 14.0  # the shipped two-antenna fixture
FOCAL_M = 5.6
CENTRE_M = 7.2
CONE_DEG = 50.0
TWO_C_M = 1.2


# --- the independent vector oracle -------------------------------------------


def _feed_frame(beta: float, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    turn = beta - alpha
    axis = np.array([math.sin(turn), 0.0, math.cos(turn)])
    y = np.array([0.0, 1.0, 0.0])
    return np.cross(y, axis), y, axis


def _reflect(vector: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return 2.0 * np.sum(vector * normal, axis=1)[:, None] * normal - vector


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector, axis=-1)[..., None]


def _ludwig3(
    w: np.ndarray, frame: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Ray directions and the Huygens feed's field for its in-plane port."""
    fx, fy, axis = frame
    psi, chi = 2.0 * np.arctan(np.abs(w)), np.angle(w)
    cp, sp, cc, sc = np.cos(psi), np.sin(psi), np.cos(chi), np.sin(chi)
    ray = (sp * cc)[:, None] * fx + (sp * sc)[:, None] * fy + cp[:, None] * axis
    theta = (cp * cc)[:, None] * fx + (cp * sc)[:, None] * fy - sp[:, None] * axis
    phi = -sc[:, None] * fx + cc[:, None] * fy
    return ray, cc[:, None] * theta - sc[:, None] * phi


def _vector_trace(
    w: np.ndarray, *, focal: float, e: float, two_c: float, beta: float, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return subreflector points, main points and the aperture polarization."""
    frame = _feed_frame(beta, alpha)
    ray, field = _ludwig3(w, frame)
    feed = two_c * np.array([-math.sin(beta), 0.0, -math.cos(beta)])
    two_a = two_c / e
    # |P - feed| +/- |P| = 2a squares to one linear equation in the ray length.
    length = (two_a**2 - two_c**2) / (2.0 * two_a + 2.0 * (ray @ feed))
    sub = feed + length[:, None] * ray
    onward = _unit(sub) * (-1.0 if e < 1.0 else 1.0)
    first = _reflect(field, _unit(onward - ray))
    main = (2.0 * focal / (1.0 - onward[:, 2]))[:, None] * onward
    up = np.array([0.0, 0.0, 1.0])
    return sub, main, _reflect(first, _unit(up - onward))


def _centre_ray(focal: float, e: float, beta: float, alpha: float) -> float:
    _, main, _ = _vector_trace(
        np.array([0j]), focal=focal, e=e, two_c=1.0, beta=beta, alpha=alpha
    )
    return float(main[0, 0])


def _compensating(e: float, beta: float) -> float:
    return 2.0 * math.atan((1.0 + e) / (1.0 - e) * math.tan(beta / 2.0))


def _design(focal: float, diameter: float, centre: float, cone_deg: float) -> Any:
    """A compensated Gregorian whose feed cone fills the rim, ``(e, beta, alpha)``."""
    wanted = diameter / (4.0 * math.tan(math.radians(cone_deg) / 2.0))

    def mismatch(v: np.ndarray) -> list[float]:
        e, beta = v
        edge = math.tan(math.radians(cone_deg) / 2.0)
        alpha = _compensating(e, beta)
        sides = [
            _vector_trace(
                np.array([s * edge + 0j]),
                focal=focal,
                e=e,
                two_c=1.0,
                beta=beta,
                alpha=alpha,
            )[1][0, 0]
            for s in (1.0, -1.0)
        ]
        return [
            abs(sides[0] - sides[1]) / (4.0 * edge) - wanted,
            _centre_ray(focal, e, beta, alpha) - centre,
        ]

    e, beta = (float(v) for v in fsolve(mismatch, [0.35, 0.9], xtol=1e-14))
    assert max(abs(v) for v in mismatch(np.array([e, beta]))) < 1e-11
    return e, beta, _compensating(e, beta)


E_GREG, BETA, ALPHA = _design(FOCAL_M, DIAMETER_M, CENTRE_M, CONE_DEG)


def _model(**changes: Any) -> dict[str, Any]:
    model: dict[str, Any] = {
        "kind": "offset_dual_reflector",
        "convention": "geometrical_optics_aperture_field_v1",
        "system": "gregorian",
        "main_focal_length_m": FOCAL_M,
        "aperture_centre_offset_m": CENTRE_M,
        "offset_direction_position_angle_deg": 30.0,
        "subreflector_eccentricity": E_GREG,
        "interfocal_distance_m": TWO_C_M,
        "subreflector_axis_angle_deg": math.degrees(BETA),
        "feed_axis_angle_deg": math.degrees(ALPHA),
        "subreflector_half_angle_deg": CONE_DEG,
        "feed": {"kind": "gaussian", "edge_taper_db": 12.0},
        "compensation": {"kind": "not_claimed"},
        "shaping": {"kind": "conic"},
    }
    model.update(changes)
    return model


def _beams(**changes: Any) -> dict[str, Any]:
    return _analytic_beams(model=_model(**changes))


def _resolved(tmp_path: Path, **changes: Any) -> Any:
    return _resolve(tmp_path, _beams(**changes)).runtime.beams.model.model


def _optics(tmp_path: Path, diameter: float = DIAMETER_M, **changes: Any) -> Any:
    from radiosim.core.beam.dual_reflector import DualReflectorOptics

    return DualReflectorOptics(
        _resolved(tmp_path, **changes), diameter_m=diameter, identity="test"
    )


def _evaluate(
    loaded: Any, altitude: np.ndarray, azimuth: np.ndarray, frequency: float
) -> np.ndarray:
    return np.asarray(
        loaded[0].evaluate_jones(
            ANT0,
            altitude_rad=altitude,
            azimuth_rad=azimuth,
            frequency_hz=frequency,
            time_mjd=60000.0,
        )
    )


def _cone_points(count: int, cone_deg: float = CONE_DEG) -> np.ndarray:
    rng = np.random.default_rng(30)
    return (
        math.tan(math.radians(cone_deg) / 2.0)
        * np.sqrt(rng.uniform(0, 1, count))
        * np.exp(2j * np.pi * rng.uniform(0, 1, count))
    )


_PAIRS = {
    "compensated_gregorian": {},
    "tilted_gregorian": {
        "feed_axis_angle_deg": math.degrees(ALPHA) - 8.0,
        "subreflector_half_angle_deg": 40.0,
    },
    "cassegrain": {
        "system": "cassegrain",
        "main_focal_length_m": 9.0,
        "aperture_centre_offset_m": 12.0,
        "subreflector_eccentricity": 2.2,
        "interfocal_distance_m": 8.0,
        "subreflector_axis_angle_deg": 4.0,
        "feed_axis_angle_deg": -20.0,
        "subreflector_half_angle_deg": 8.0,
    },
}


def _vector_arguments(changes: dict[str, Any]) -> dict[str, float]:
    model = _model(**changes)
    return {
        "focal": model["main_focal_length_m"],
        "e": model["subreflector_eccentricity"],
        "two_c": model["interfocal_distance_m"],
        "beta": math.radians(model["subreflector_axis_angle_deg"]),
        "alpha": math.radians(model["feed_axis_angle_deg"]),
    }


# --- conic pairs ---------------------------------------------------------------


@pytest.mark.parametrize("pair", list(_PAIRS))
def test_the_closed_form_rays_are_the_vector_ray_trace(
    tmp_path: Path, pair: str
) -> None:
    changes = _PAIRS[pair]
    optics = _optics(tmp_path, **changes)
    w = _cone_points(300, _model(**changes)["subreflector_half_angle_deg"])
    sub, main, field = _vector_trace(w, **_vector_arguments(changes))
    rays = optics.trace(w)
    assert np.max(np.abs(rays.subreflector - sub)) < 1e-12
    assert np.max(np.abs(rays.aperture - (main[:, 0] + 1j * main[:, 1]))) < 1e-11
    assert np.max(np.abs(field[:, 2])) < 1e-13
    turned = (field[:, 0] + 1j * field[:, 1]) * np.conj(rays.rotation)
    assert np.max(np.abs(turned - turned[0])) < 1e-12
    assert min(abs(turned[0] - 1), abs(turned[0] + 1)) < 1e-12


def test_a_published_compensated_design_meets_the_condition() -> None:
    """B-Machine (arXiv:1311.1879, table 2.1): e = 0.2714, 2 beta = 35.4 deg and
    a feed angle 2 alpha = 58.2 deg, printed to 0.1 deg."""
    from radiosim.core.beam.dual_reflector import DualReflectorOptics
    from radiosim.core.beam.models import (
        ResolvedConicSurfaces,
        ResolvedGaussianFeed,
        ResolvedOffsetDualReflectorBeamModel,
        ResolvedOpticsCompensation,
    )

    beta = math.radians(35.4)
    centre = _centre_ray(1.25, 0.2714, beta, _compensating(0.2714, beta))
    optics = DualReflectorOptics(
        ResolvedOffsetDualReflectorBeamModel(
            "offset_dual_reflector",
            "geometrical_optics_aperture_field_v1",
            "gregorian",
            1.25,
            centre,
            0.0,
            0.2714,
            2 * 0.2407,  # the ellipsoid's focal length is half the interfocal line
            35.4,
            58.2,
            10.0,
            ResolvedGaussianFeed("gaussian", 10.0),
            ResolvedOpticsCompensation("mizuguchi_dragone", 0.05),
            ResolvedConicSurfaces("conic"),
        ),
        diameter_m=0.6,
        identity="b-machine",
    )
    assert optics.compensating_feed_angle_deg == pytest.approx(58.2, abs=0.05)


def test_a_compensated_pair_has_no_geometric_cross_polarization(
    tmp_path: Path,
) -> None:
    system = _beam_system(tmp_path, _beams(), receptors=_LINEAR)
    rng = np.random.default_rng(1)
    altitude = np.pi / 2 - rng.uniform(0, 1.5, 60)
    azimuth = rng.uniform(-np.pi, np.pi, 60)
    jones = _evaluate(system, altitude, azimuth, 1.5e8)
    assert np.max(np.abs(jones[:, 0, 1])) < 1e-13
    np.testing.assert_array_equal(jones[:, 0, 0], jones[:, 1, 1])


def test_a_compensated_pair_is_its_equivalent_on_axis_paraboloid(
    tmp_path: Path,
) -> None:
    """Rusch's equivalence as a beam identity: with the feed cone filling the
    rim, the pair equals a prime-focus dish of focal ratio ``F_eq / D``, whose
    beam the unrelated Hankel path integrates."""
    horn = 1.5
    ratio = 1.0 / (4.0 * math.tan(math.radians(CONE_DEG) / 2.0))
    pair = _beam_system(
        tmp_path / "pair",
        _beams(feed={"kind": "cosine_power", "exponent": horn}),
        receptors=_LINEAR,
    )
    single = _beam_system(
        tmp_path / "single",
        _analytic_beams(
            model={
                "kind": "numerical_illumination",
                "illumination": {
                    "kind": "corrugated_horn",
                    "pattern": "feed",
                    "focal_ratio": ratio,
                    "q": horn,
                },
            }
        ),
        receptors=_LINEAR,
    )
    rng = np.random.default_rng(2)
    altitude = np.pi / 2 - np.concatenate(([0.0], rng.uniform(0, 1.5, 80)))
    azimuth = rng.uniform(-np.pi, np.pi, altitude.size)
    for frequency in (1.5e8, 2.0e8):
        np.testing.assert_allclose(
            _evaluate(pair, altitude, azimuth, frequency)[:, 0, 0],
            _evaluate(single, altitude, azimuth, frequency)[:, 0, 0],
            atol=5e-12,
            rtol=0,
        )


def _brute_force(
    changes: dict[str, Any], altitude: np.ndarray, azimuth: np.ndarray, frequency: float
) -> tuple[np.ndarray, np.ndarray]:
    """The in-plane port's two field components in the reflector frame."""
    model = _model(**changes)
    arguments = _vector_arguments(changes)
    edge = math.tan(math.radians(model["subreflector_half_angle_deg"]) / 2.0)
    nodes, weights = np.polynomial.legendre.leggauss(90)
    rho = 0.5 * edge * (nodes + 1.0)
    chi = 2.0 * np.pi * np.arange(180) / 180
    w = (rho[:, None] * np.exp(1j * chi)).reshape(-1)
    area = np.repeat(0.5 * edge * weights * rho * 2.0 * np.pi / 180, 180)
    step = 1e-4

    def xy(points: np.ndarray) -> np.ndarray:
        main = _vector_trace(points, **arguments)[1]
        return main[:, 0] + 1j * main[:, 1]

    def slope(unit: complex) -> np.ndarray:
        near = xy(w + step * unit) - xy(w - step * unit)
        far = xy(w + 2 * step * unit) - xy(w - 2 * step * unit)
        return (8 * near - far) / (12 * step)

    jacobian = np.abs((np.conj(slope(1.0)) * slope(1j)).imag)
    psi = 2.0 * np.arctan(np.abs(w))
    taper = model["feed"]["edge_taper_db"]
    cone = math.radians(model["subreflector_half_angle_deg"])
    feed = 10.0 ** (-taper / 20.0 * (psi / cone) ** 2)
    amplitude = feed * 2.0 / (1.0 + np.abs(w) ** 2) / np.sqrt(jacobian)
    field = _vector_trace(w, **arguments)[2]
    field = field * np.sign(field[0, 0])
    aperture = xy(w)
    weight = amplitude * jacobian * area
    away = azimuth - math.radians(model["offset_direction_position_angle_deg"])
    k = 2.0 * np.pi * frequency / _C
    phase = np.exp(
        1j
        * k
        * np.cos(altitude)[:, None]
        * (
            np.cos(away)[:, None] * (aperture.real - model["aperture_centre_offset_m"])
            - np.sin(away)[:, None] * aperture.imag
        )
    )
    total = weight.sum()
    return phase @ (weight * field[:, 0]) / total, phase @ (
        weight * field[:, 1]
    ) / total


def test_a_tilted_feed_reproduces_the_vector_aperture_integration(
    tmp_path: Path,
) -> None:
    """Co-polar, cross-polar and the sign of both hands.

    The in-plane port is the receptor along the offset direction ``u``; the
    aperture ``y`` axis is 90 degrees from it toward decreasing position angle.
    """
    changes = _PAIRS["tilted_gregorian"]
    system = _beam_system(tmp_path, _beams(**changes), receptors=_LINEAR)
    rng = np.random.default_rng(4)
    altitude = np.pi / 2 - rng.uniform(0, 1.0, 50)
    azimuth = rng.uniform(-np.pi, np.pi, 50)
    frequency = 2.0e8
    co, cross = _brute_force(changes, altitude, azimuth, frequency)
    jones = _evaluate(system, altitude, azimuth, frequency)
    phi = math.radians(30.0)
    u = np.array([math.cos(phi), math.sin(phi)])
    y = np.array([math.sin(phi), -math.cos(phi)])
    np.testing.assert_allclose(u @ jones @ u, co, atol=2e-11)
    np.testing.assert_allclose(u @ jones @ y, cross, atol=2e-11)
    assert np.max(np.abs(cross)) > 5e-3


def test_the_cross_polar_term_vanishes_in_the_plane_of_symmetry(
    tmp_path: Path,
) -> None:
    system = _beam_system(
        tmp_path, _beams(**_PAIRS["tilted_gregorian"]), receptors=_LINEAR
    )
    theta = np.array([0.05, 0.2, 0.5])
    phi = math.radians(30.0)
    for angle in (phi, phi + np.pi):
        jones = _evaluate(system, np.pi / 2 - theta, np.full(3, angle), 2.0e8)
        assert np.max(np.abs(jones[:, 0, 1])) < 1e-16
    left = _evaluate(system, np.pi / 2 - theta, np.full(3, phi + np.pi / 2), 2.0e8)
    right = _evaluate(system, np.pi / 2 - theta, np.full(3, phi - np.pi / 2), 2.0e8)
    np.testing.assert_allclose(left[:, 0, 1], -right[:, 0, 1], atol=1e-14)


def test_a_small_tilt_approaches_the_squint_closed_form(tmp_path: Path) -> None:
    """``t ~ kappa y`` with ``kappa = sin(theta_0)/(2 F_eq)`` (row 29's model):
    the aperture-averaged slope of the traced rotation, at a 1 degree tilt."""
    optics = _optics(tmp_path, feed_axis_angle_deg=math.degrees(ALPHA) - 1.0)
    assert optics.equivalent_tilt_deg == pytest.approx(1.0, abs=1e-9)
    step = 1e-4
    rays = optics.trace(np.array([step * 1j, -step * 1j]))
    slope = (
        np.angle(rays.rotation[0] * np.conj(rays.rotation[1]))
        / (rays.aperture[0] - rays.aperture[1]).imag
    )
    kappa = math.sin(math.radians(1.0)) / (2.0 * optics.equivalent_focal_length_m)
    assert abs(slope) == pytest.approx(kappa, rel=1e-3)


def test_a_cone_wider_than_the_rim_lights_the_rim_only(tmp_path: Path) -> None:
    """The rim's preimage clips the cone: a wider cone with the same feed pattern
    in angle gives the same aperture field."""
    horn = {"kind": "cosine_power", "exponent": 2.0}
    altitude = np.pi / 2 - np.array([0.0, 0.1, 0.4, 0.9])
    azimuth = np.array([0.3, 1.0, -2.0, 2.5])
    cubes = [
        _evaluate(
            _beam_system(
                tmp_path / str(cone),
                _beams(
                    feed=horn,
                    subreflector_half_angle_deg=cone,
                    aperture_centre_offset_m=CENTRE_M + 0.2,
                ),
                receptors=_LINEAR,
            ),
            altitude,
            azimuth,
            2.0e8,
        )
        for cone in (52.0, 53.0)
    ]
    np.testing.assert_allclose(cubes[0], cubes[1], atol=1e-11)


# --- shaped pairs ----------------------------------------------------------------

_SHAPINGS: dict[str, tuple[dict[str, Any], float]] = {
    "uniform": ({"kind": "uniform"}, 1e-6),
    "gaussian": (
        {
            "kind": "uniform_gaussian",
            "edge_taper_db": 9.0,
            "uniform_radius_fraction": 0.0,
        },
        1e-6,
    ),
    "hybrid": (
        {
            "kind": "uniform_gaussian",
            "edge_taper_db": 12.0,
            "uniform_radius_fraction": 0.5,
        },
        1e-3,
    ),
}
_FEED_16 = {"kind": "gaussian", "edge_taper_db": 16.0}


@pytest.mark.parametrize("name", list(_SHAPINGS))
def test_shaped_surfaces_obey_optics_and_the_prescription(
    tmp_path: Path, name: str
) -> None:
    """Everything is measured on the surface points alone: numerical normals on
    both mirrors, Snell's law at each, equal paths, and the ray-tube power
    against the prescription normalized by its own integral."""
    shaping, density_bound = _SHAPINGS[name]
    optics = _optics(tmp_path, feed=_FEED_16, shaping=shaping)
    assert optics.shaping_density_error < density_bound
    edge = math.tan(math.radians(CONE_DEG) / 2.0)
    w = 0.97 * _cone_points(200)
    frame = _feed_frame(BETA, ALPHA)
    feed = TWO_C_M * np.array([-math.sin(BETA), 0.0, -math.cos(BETA)])

    def onward(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Subreflector points, numerical normals and reflected directions."""
        step = 1e-4
        ray, _ = _ludwig3(points, frame)

        def tangent(unit: complex) -> np.ndarray:
            plus = optics.trace(points + step * unit).subreflector
            return plus - optics.trace(points - step * unit).subreflector

        normal = _unit(np.cross(tangent(1.0), tangent(1j)))
        return optics.trace(points).subreflector, normal, -_reflect(ray, normal)

    def main_points(points: np.ndarray) -> np.ndarray:
        sub, _, direction = onward(points)
        rays = optics.trace(points)
        return sub + rays.main_distance[:, None] * direction

    sub, normal, direction = onward(w)
    main = main_points(w)
    rays = optics.trace(w)
    assert np.max(np.abs(main[:, 0] + 1j * main[:, 1] - rays.aperture)) < 2e-6
    path = (
        np.linalg.norm(sub - feed, axis=1)
        + np.linalg.norm(main - sub, axis=1)
        - main[:, 2]
    )
    assert np.ptp(path) < 2e-6
    step = 1e-3
    along = main_points(w + step) - main_points(w - step)
    across = main_points(w + 1j * step) - main_points(w - 1j * step)
    main_normal = _unit(np.cross(along, across))
    up = -_reflect(direction, main_normal)
    assert np.max(np.abs(up - np.array([0.0, 0.0, 1.0]))) < 2e-4
    # Polarization through the two numerical normals.
    _, field = _ludwig3(w, frame)
    final = _reflect(_reflect(field, normal), main_normal)
    turned = (final[:, 0] + 1j * final[:, 1]) * np.conj(rays.rotation)
    assert np.max(np.abs(turned - turned[0])) < 5e-4
    # Power through growing cones against the prescription's own integral.
    h = 1e-4
    d_x = (optics.trace(w + h).aperture - optics.trace(w - h).aperture) / (2 * h)
    d_y = (optics.trace(w + 1j * h).aperture - optics.trace(w - 1j * h).aperture) / (
        2 * h
    )
    tube = np.abs((np.conj(d_x) * d_y).imag)
    psi = 2.0 * np.arctan(np.abs(w))
    power = (
        10.0 ** (-1.6 * (psi / math.radians(CONE_DEG)) ** 2)
        * 4.0
        / (1.0 + np.abs(w) ** 2) ** 2
    )
    q = np.abs(rays.aperture - CENTRE_M) / (DIAMETER_M / 2.0)

    def density(x: Any) -> Any:
        if name == "uniform":
            return np.ones_like(np.asarray(x, dtype=float))
        inner = shaping["uniform_radius_fraction"]
        scaled = np.maximum(np.asarray(x, dtype=float) - inner, 0.0) / (1.0 - inner)
        return 10.0 ** (-shaping["edge_taper_db"] / 10.0 * scaled**2)

    sent = quad(
        lambda a: 10.0 ** (-1.6 * (a / math.radians(CONE_DEG)) ** 2) * math.sin(a),
        0.0,
        math.radians(CONE_DEG),
    )[0]
    received = sum(
        quad(lambda x: float(density(x)) * x, low, high)[0]
        for low, high in pairwise((0.0, 0.5, 1.0))
    )
    constant = sent / (received * (DIAMETER_M / 2.0) ** 2)
    ratio = power / (tube * constant * density(q))
    assert math.sqrt(np.mean((ratio - 1.0) ** 2)) < max(5 * density_bound, 5e-6)
    rim = optics.trace(edge * np.exp(2j * np.pi * np.arange(90) / 90)).aperture
    assert np.max(np.abs(np.abs(rim - CENTRE_M) / (DIAMETER_M / 2) - 1.0)) < 1e-6


def test_a_gaussian_prescription_lights_the_aperture_as_a_gaussian_taper(
    tmp_path: Path,
) -> None:
    """The amplitude of the shaped aperture, transformed without its rotation,
    is the beam of a Gaussian-tapered disk."""
    optics = _optics(tmp_path, feed=_FEED_16, shaping=_SHAPINGS["gaussian"][0])
    x, y, _, _, amplitude = optics.aperture_nodes(80, 120, np.dtype(np.float64))
    norm = quad(lambda q: 10 ** (-9 / 20 * q * q) * q, 0, 1)[0]
    for u, angle in ((0.0, 0.0), (0.8, 0.4), (2.3, 1.9), (5.1, -2.2)):
        exact = (
            quad(
                lambda q, u=u: 10 ** (-9 / 20 * q * q) * j0(np.pi * u * q) * q,
                0,
                1,
                epsabs=1e-13,
            )[0]
            / norm
        )
        k = 2.0 * np.pi * u / DIAMETER_M
        phase = np.cos(k * y * math.sin(angle)) * np.exp(1j * k * x * math.cos(angle))
        assert abs(phase @ amplitude / amplitude.sum() - exact) < 1e-6


def test_shaping_a_compensated_pair_brings_geometric_cross_polarization_back(
    tmp_path: Path,
) -> None:
    """The equal-path surfaces of an axisymmetric prescription are not conics, so
    the compensation of the generating pair is lost in part."""
    conic = _optics(tmp_path / "conic", feed=_FEED_16).summary()
    shaped = _optics(
        tmp_path / "shaped", feed=_FEED_16, shaping=_SHAPINGS["uniform"][0]
    ).summary()
    assert conic.max_polarization_rotation_deg < 1e-10
    assert 1.0 < shaped.max_polarization_rotation_deg < 10.0


# --- the voltage operator ceiling ----------------------------------------------


_CEILING_PAIRS: dict[str, dict[str, Any]] = {
    **_PAIRS,
    "shaped_uniform": {"feed": _FEED_16, "shaping": _SHAPINGS["uniform"][0]},
}


@pytest.mark.parametrize("pair", list(_CEILING_PAIRS))
def test_the_voltage_operator_ceiling_bounds_every_sampled_response(
    tmp_path: Path, pair: str
) -> None:
    """``BeamSystem.voltage_operator_ceiling`` is ``1`` and no singular value of
    ``E`` on a dense grid of the visible hemisphere exceeds it.

    The oracle is the singular values from ``numpy.linalg.svd`` of every
    evaluated matrix, not the structure ``a I - c J`` the bound is derived
    from.  On boresight a compensated pair has ``t = 0`` and attains ``1``, so
    the ceiling is not loose there.
    """
    system = _beam_system(tmp_path, _beams(**_CEILING_PAIRS[pair]), receptors=_LINEAR)
    altitude = np.linspace(0.0, np.pi / 2, 31)
    azimuth = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    alt, az = (grid.reshape(-1) for grid in np.meshgrid(altitude, azimuth))
    eps = float(np.finfo(np.float64).eps)
    for frequency in (1.0e8, 3.0e8):
        ceiling = system[0].voltage_operator_ceiling(ANT0, frequency_hz=frequency)
        assert ceiling == 1.0
        jones = _evaluate(system, alt, az, frequency)
        largest = np.linalg.svd(jones, compute_uv=False)[:, 0]
        assert np.all(np.isfinite(largest))
        assert float(np.max(largest)) <= ceiling * (1.0 + 64.0 * eps)
        if pair == "compensated_gregorian":
            boresight = _evaluate(
                system, np.array([np.pi / 2]), np.array([0.0]), frequency
            )
            top = np.linalg.svd(boresight, compute_uv=False)[0, 0]
            assert top == pytest.approx(1.0, abs=1e-12)


# --- refusals ------------------------------------------------------------------


def test_every_field_is_required(tmp_path: Path) -> None:
    for name in [key for key in _model() if key != "kind"]:
        model = _model()
        del model[name]
        with pytest.raises(Exception, match=name):
            _resolve(tmp_path / name, _analytic_beams(model=model))


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"system": "cassegrain"}, "subreflector_eccentricity must be below 1"),
        ({"subreflector_eccentricity": 1.0}, "subreflector_eccentricity"),
        ({"subreflector_half_angle_deg": 90.0}, "subreflector_half_angle_deg"),
        ({"feed_axis_angle_deg": 180.0}, "feed_axis_angle_deg"),
        ({"convention": "physical_optics"}, "geometrical_optics_aperture_field_v1"),
        ({"compensation": {"kind": "mizuguchi_dragone"}}, "max_equivalent_tilt_deg"),
        ({"feed": {"kind": "gaussian"}}, "edge_taper_db"),
        (
            {"shaping": {"kind": "uniform_gaussian", "edge_taper_db": 6.0}},
            "uniform_radius_fraction",
        ),
    ],
)
def test_the_document_rejects_malformed_optics(
    tmp_path: Path, changes: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(Exception, match=fragment):
        _resolve(tmp_path, _beams(**changes))


_CLAIM = {"kind": "mizuguchi_dragone", "max_equivalent_tilt_deg": 0.05}


def test_a_false_compensation_claim_is_refused_with_the_right_angle(
    tmp_path: Path,
) -> None:
    from radiosim.core.beam import DualReflectorError

    _beam_system(tmp_path / "true", _beams(compensation=_CLAIM), receptors=_LINEAR)
    off = math.degrees(ALPHA) + 0.5
    with pytest.raises(DualReflectorError, match="Mizuguchi-Dragone") as caught:
        _beam_system(
            tmp_path / "false",
            _beams(compensation=_CLAIM, feed_axis_angle_deg=off),
            receptors=_LINEAR,
        )
    assert f"{math.degrees(ALPHA):.6f}"[:8] in str(caught.value)


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"aperture_centre_offset_m": 3.0}, "in front of the main aperture"),
        ({"aperture_centre_offset_m": 40.0}, "does not reach the main reflector"),
        (
            {
                "feed": {"kind": "gaussian", "edge_taper_db": 0.0},
                "shaping": {
                    "kind": "uniform_gaussian",
                    "edge_taper_db": 60.0,
                    "uniform_radius_fraction": 0.9,
                },
            },
            "shaping prescription could not be met",
        ),
    ],
)
def test_geometries_outside_the_model_are_refused_at_load(
    tmp_path: Path, changes: dict[str, Any], fragment: str
) -> None:
    from radiosim.core.beam import DualReflectorError

    with pytest.raises(DualReflectorError, match=fragment):
        _beam_system(tmp_path, _beams(**changes), receptors=_LINEAR)


def test_squint_and_aperture_physics_are_refused(tmp_path: Path) -> None:
    from radiosim.core.beam import DualReflectorError

    beams = _beams()
    beams["squint"] = {
        "default": {
            "convention": "cotton_uson_exact_v1",
            "reference_frequency_hz": 1.5e8,
            "per_feed_offset_deg_at_reference": 0.5,
            "mechanical_feed_position_angle_deg": 0.0,
            "positive_native_feed": "r",
        }
    }
    circular = {"default": {"basis": "circular", "feed_rotation_deg": 0.0}}
    with pytest.raises(DualReflectorError, match=r"beams\.squint"):
        _beam_system(tmp_path / "squint", beams, receptors=circular)
    blocked = _beams()
    blocked["aperture_physics"] = {
        "normalization": "unmodified_ideal_aperture_v1",
        "blockage": {"central_diameter_ratio": 0.1},
    }
    with pytest.raises(Exception, match="offset_dual_reflector"):
        _resolve(tmp_path / "blocked", blocked)


def test_the_mmode_solver_refuses_the_model(tmp_path: Path) -> None:
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument
    from radiosim.simulator.mmode import (
        MMODE_OFFSET_DUAL_REFLECTOR_CODE,
        static_public_capability_issues,
    )

    bundle = _resolve(tmp_path, _beams())
    state = resolve_beam_assignments(
        bundle.runtime.beams, resolve_instrument(bundle.runtime.instrument)
    )
    issues = static_public_capability_issues(
        sky_representation="point_sources", jones=None, beam_assignments=state
    )
    assert MMODE_OFFSET_DUAL_REFLECTOR_CODE in [issue.code for issue in issues]


# --- solver level ----------------------------------------------------------------

_LINEAR = {"default": {"basis": "linear", "feed_rotation_deg": 0.0}}
_TURNED = {"default": {"basis": "linear", "feed_rotation_deg": 23.0}}


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_backend_parity(tmp_path: Path, backend_name: str) -> None:
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    assert_backend_parity(
        _run(tmp_path, _beams(**_PAIRS["tilted_gregorian"]), _TURNED),
        backend_name=backend_name,
    )


def test_the_optics_change_the_visibilities(tmp_path: Path) -> None:
    """An unpolarized sky has ``XY - YX = 0`` through the compensated conic pair
    and gains it through the tilted one and through the shaped one; all three
    differ in Stokes I."""
    cubes = {
        name: _cube(tmp_path / name, _beams(**changes), _LINEAR)
        for name, changes in (
            ("conic", {}),
            ("tilted", _PAIRS["tilted_gregorian"]),
            ("shaped", {"feed": _FEED_16, "shaping": _SHAPINGS["uniform"][0]}),
        )
    }
    scale = np.max(np.abs(cubes["conic"][..., 0, 0]))
    leak = {
        name: np.max(np.abs(cube[..., 0, 1] - cube[..., 1, 0])) / scale
        for name, cube in cubes.items()
    }
    assert leak["conic"] < 1e-13
    assert leak["tilted"] > 1e-5
    assert leak["shaped"] > 1e-5
    for name in ("tilted", "shaped"):
        change = np.max(np.abs(cubes[name][..., 0, 0] - cubes["conic"][..., 0, 0]))
        assert change > 1e-4 * scale
