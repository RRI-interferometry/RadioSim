"""The offset-paraboloid cross-polarization model (owner decision D18, L3).

``beams.model.offset_reflector`` composes, around the authored scalar pattern
``P``, the squint-equivalent response of an offset paraboloid with a balanced
feed::

    sin(delta) = lambda sin(theta_0) / (4 pi F),
    E = C_c^H diag(P(R(-delta; a) n), P(R(+delta; a) n)) C_c,

with ``a`` the horizontal axis that moves the beam toward position angle
``phi_off + 90 deg`` (the R hand) and ``C_c = (1/sqrt 2)[[1, i], [1, -i]]``.

Oracles, all built in this module and none imported from the code under test:

* the uniform circular aperture's closed-form Airy voltage ``2 J1(x)/x``;
* Rodrigues rotations in the right-handed ``(East, North, Up)`` triad;
* a geometric-optics + physical-optics integration of the exact aperture field
  of an offset paraboloid fed by a tilted Huygens source (vector reflection
  ``2 (n.e) n - e``, receive phase ``exp(+i k x.s)``), which fixes the
  magnitude *and the direction* of the circular squint independently of the
  closed form.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import jv

from radiosim.core.instrument import AntennaId
from tests.unit.test_core.test_sci005_beam_squint import (
    _analytic_beams,
    _beam_system,
    _resolve,
)

_C = 299792458.0
ANT0 = AntennaId(0, "ANT0")
DIAMETER_M = 14.0  # the shipped two-antenna fixture
FREQUENCY_HZ = 1.5e8
ATOL = 1e-12

#: A geometry inside the validity range: F/D = 1, clearance 0.1 D, feed aimed
#: at the rim bisector.
FOCAL_M = 14.0
CENTRE_OFFSET_M = 8.4
PHI_OFF_DEG = 30.0


def _bisector_tilt_deg(focal_m: float, centre_m: float, diameter_m: float) -> float:
    upper = 2.0 * math.atan((centre_m + diameter_m / 2.0) / (2.0 * focal_m))
    lower = 2.0 * math.atan((centre_m - diameter_m / 2.0) / (2.0 * focal_m))
    return math.degrees(0.5 * (upper + lower))


TILT_DEG = _bisector_tilt_deg(FOCAL_M, CENTRE_OFFSET_M, DIAMETER_M)


def _offset_block(**changes: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "convention": "adatia_rudge_squint_equivalent_v1",
        "system": "single_offset",
        "focal_length_m": FOCAL_M,
        "feed_tilt_deg": TILT_DEG,
        "aperture_centre_offset_m": CENTRE_OFFSET_M,
        "offset_direction_position_angle_deg": PHI_OFF_DEG,
    }
    block.update(changes)
    return block


def _uniform_model(offset: dict[str, Any] | None) -> dict[str, Any]:
    model: dict[str, Any] = {"kind": "circular_aperture", "taper": {"kind": "uniform"}}
    if offset is not None:
        model["offset_reflector"] = offset
    return model


def _offset_beams(**changes: Any) -> dict[str, Any]:
    return _analytic_beams(model=_uniform_model(_offset_block(**changes)))


def _evaluate(system: Any, altitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    return np.asarray(
        system.evaluate_jones(
            ANT0,
            altitude_rad=altitude,
            azimuth_rad=azimuth,
            frequency_hz=FREQUENCY_HZ,
            time_mjd=60000.0,
        )
    )


# --- independent closed-form oracle -------------------------------------------

_C_CIRC = np.array([[1.0, 1.0j], [1.0, -1.0j]]) / math.sqrt(2.0)


def _enu(altitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            np.cos(altitude) * np.sin(azimuth),
            np.cos(altitude) * np.cos(azimuth),
            np.sin(altitude),
        ),
        axis=-1,
    )


def _rotate(vectors: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    return (
        vectors * math.cos(angle)
        + np.cross(axis, vectors) * math.sin(angle)
        + axis * (vectors @ axis)[:, None] * (1.0 - math.cos(angle))
    )


def _airy(vectors: np.ndarray, wavelength: float) -> np.ndarray:
    sin_theta = np.hypot(vectors[:, 0], vectors[:, 1])
    x = math.pi * DIAMETER_M * sin_theta / wavelength
    out = np.ones_like(x)
    nonzero = x != 0.0
    out[nonzero] = 2.0 * jv(1, x[nonzero]) / x[nonzero]
    return out


def _expected_e(altitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    wavelength = _C / FREQUENCY_HZ
    delta = math.asin(
        wavelength * math.sin(math.radians(TILT_DEG)) / (4.0 * math.pi * FOCAL_M)
    )
    beta = math.radians(PHI_OFF_DEG) + math.pi / 2.0
    # Rotating the zenith by +angle about this axis moves it toward beta.
    axis = np.array([-math.cos(beta), math.sin(beta), 0.0])
    n = _enu(altitude, azimuth)
    p_r = _airy(_rotate(n, axis, -delta), wavelength)
    p_l = _airy(_rotate(n, axis, +delta), wavelength)
    diag = np.zeros((n.shape[0], 2, 2), dtype=complex)
    diag[:, 0, 0] = p_r
    diag[:, 1, 1] = p_l
    return _C_CIRC.conj().T @ diag @ _C_CIRC


def _delta_rad() -> float:
    wavelength = _C / FREQUENCY_HZ
    return math.asin(
        wavelength * math.sin(math.radians(TILT_DEG)) / (4.0 * math.pi * FOCAL_M)
    )


_PROBE_ZA = np.array([0.0, 0.01, 0.03, 0.05, 0.08, 0.12])
_PROBE_AZ = np.array([0.0, 0.7, 2.0, 3.3, 4.1, 5.9])


# --- the analytic invariants ---------------------------------------------------


def test_the_response_is_the_circular_squint_composition_of_the_airy_pattern(
    tmp_path: Path,
) -> None:
    system, *_ = _beam_system(tmp_path, _offset_beams())
    altitude = np.pi / 2.0 - _PROBE_ZA
    actual = _evaluate(system, altitude, _PROBE_AZ)
    np.testing.assert_allclose(actual, _expected_e(altitude, _PROBE_AZ), atol=ATOL)
    # The block is not the identity: the cross term is a visible fraction.
    assert np.max(np.abs(actual[:, 0, 1])) > 1e-3


def test_the_response_commutes_with_every_rotation_of_the_tangent_pair(
    tmp_path: Path,
) -> None:
    """``E = a I + b J``: the same matrix in every receptor frame, so it
    commutes with ``P`` and needs no mount restriction."""
    system, *_ = _beam_system(tmp_path, _offset_beams())
    altitude = np.pi / 2.0 - _PROBE_ZA
    e = _evaluate(system, altitude, _PROBE_AZ)
    np.testing.assert_array_equal(e[:, 0, 0], e[:, 1, 1])
    np.testing.assert_array_equal(e[:, 0, 1], -e[:, 1, 0])
    for chi in (0.3, 1.1, -2.4):
        rotation = np.array(
            [[math.cos(chi), math.sin(chi)], [-math.sin(chi), math.cos(chi)]]
        )
        np.testing.assert_allclose(rotation @ e @ rotation.T, e, atol=1e-15)


def test_each_hand_peaks_delta_from_boresight_on_opposite_sides(
    tmp_path: Path,
) -> None:
    """R peaks toward ``phi_off + 90 deg`` and L toward ``phi_off - 90 deg``,
    at the Adatia-Rudge angle, where each samples the Airy peak exactly."""
    system, *_ = _beam_system(tmp_path, _offset_beams())
    delta = _delta_rad()
    phi = math.radians(PHI_OFF_DEG)
    altitude = np.full(2, np.pi / 2.0 - delta)
    azimuth = np.array([phi + np.pi / 2.0, phi - np.pi / 2.0])
    e = _evaluate(system, altitude, azimuth)
    hands = _C_CIRC @ e @ _C_CIRC.conj().T
    assert abs(hands[0, 0, 0] - 1.0) < 1e-12  # R at its own peak
    assert abs(hands[1, 1, 1] - 1.0) < 1e-12  # L at its own peak
    assert abs(hands[0, 1, 1]) < 0.999  # L is off its peak there
    np.testing.assert_allclose(hands[:, 0, 1], 0.0, atol=1e-15)


def test_cross_polarization_vanishes_in_the_symmetry_plane_and_flips_across_it(
    tmp_path: Path,
) -> None:
    system, *_ = _beam_system(tmp_path, _offset_beams())
    phi = math.radians(PHI_OFF_DEG)
    za = np.array([0.02, 0.05, 0.09])
    in_plane = _evaluate(
        system,
        np.concatenate([np.pi / 2.0 - za] * 2),
        np.concatenate([np.full(3, phi), np.full(3, phi + np.pi)]),
    )
    assert np.max(np.abs(in_plane[:, 0, 1])) < 1e-15
    plus = _evaluate(system, np.pi / 2.0 - za, np.full(3, phi + np.pi / 2.0))
    minus = _evaluate(system, np.pi / 2.0 - za, np.full(3, phi - np.pi / 2.0))
    assert np.min(np.abs(plus[:, 0, 1])) > 1e-3
    np.testing.assert_allclose(plus[:, 0, 1], -minus[:, 0, 1], atol=1e-15)
    # In quadrature with the real co-polar beam.
    assert np.max(np.abs(plus[:, 0, 1].real)) < 1e-15


# --- identity, domain and validity ----------------------------------------------


def test_a_document_without_the_block_has_the_scalar_definition(
    tmp_path: Path,
) -> None:
    """The absent block is omitted from the dump and from every fingerprint, so
    the scalar handler is the one a document without the key always had."""
    from radiosim.io.beam_config import CircularApertureBeamModelConfig

    plain = CircularApertureBeamModelConfig.model_validate(_uniform_model(None))
    assert "offset_reflector" not in plain.model_dump()
    # Nor does the resolved-config echo that enters provenance_sha256 carry it.
    echo = _resolve(tmp_path / "echo", _analytic_beams()).runtime.to_json_safe()
    assert "offset_reflector" not in str(echo)
    assert "offset_reflector" in str(
        _resolve(tmp_path / "echo2", _offset_beams()).runtime.to_json_safe()
    )
    with_block, *_ = _beam_system(tmp_path / "a", _offset_beams())
    without, *_ = _beam_system(tmp_path / "b", _analytic_beams())
    assert with_block.response_key(ANT0) != without.response_key(ANT0)
    e = _evaluate(without, np.pi / 2.0 - _PROBE_ZA, _PROBE_AZ)
    np.testing.assert_array_equal(e[:, 0, 1], 0.0)
    np.testing.assert_array_equal(e[:, 0, 0], e[:, 1, 1])


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"feed_tilt_deg": 0.0}, "identity"),
        ({"feed_tilt_deg": 90.0}, "between -90 and"),
        ({"focal_length_m": 0.0}, "greater than 0"),
        ({"aperture_centre_offset_m": -1.0}, "greater than or equal to 0"),
        ({"system": "mizuguchi"}, "single_offset"),
        ({"convention": "chu_turrin"}, "adatia_rudge_squint_equivalent_v1"),
    ],
)
def test_out_of_domain_and_identity_blocks_are_rejected_by_the_document(
    tmp_path: Path, changes: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(Exception, match=fragment):
        _resolve(tmp_path, _offset_beams(**changes))


def test_every_field_is_required(tmp_path: Path) -> None:
    for name in list(_offset_block()):
        block = _offset_block()
        del block[name]
        with pytest.raises(Exception, match=name):
            _resolve(tmp_path / name, _analytic_beams(model=_uniform_model(block)))


def test_the_illumination_models_do_not_take_the_block(tmp_path: Path) -> None:
    model = {
        "kind": "numerical_illumination",
        "illumination": {"kind": "corrugated_horn", "pattern": "feed"},
        "offset_reflector": _offset_block(),
    }
    with pytest.raises(Exception, match="offset_reflector"):
        _resolve(tmp_path, _analytic_beams(model=model))


def _go_tau_nonlinearity(focal: float, centre: float, diameter: float) -> float:
    """Own GO estimate of ``max|tau - kappa y| / max|kappa y|`` (bisector feed)."""
    tilt = math.radians(_bisector_tilt_deg(focal, centre, diameter))
    r, a = np.meshgrid(
        np.linspace(0.0, diameter / 2.0, 41), np.linspace(0, 2 * np.pi, 181)
    )
    x = (centre + r * np.cos(a)).ravel()
    y = (r * np.sin(a)).ravel()
    point = np.stack((x, y, (x * x + y * y) / (4 * focal) - focal), axis=-1)
    ray = point / np.linalg.norm(point, axis=-1)[:, None]
    f = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    q = np.array([0.0, 1.0, 0.0])
    p = np.cross(q, f)
    # Ludwig-3 co-polar of the p-polarized Huygens source, written directly as
    # p' = p - (stuff) using its closed form in the feed frame.
    psi = np.arccos(np.clip(ray @ f, -1, 1))
    chi = np.arctan2(ray @ q, ray @ p)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    e = (
        (cos_psi * np.cos(chi) ** 2 + np.sin(chi) ** 2)[:, None] * p
        + ((cos_psi - 1.0) * np.cos(chi) * np.sin(chi))[:, None] * q
        - (sin_psi * np.cos(chi))[:, None] * f
    )
    n = np.stack((-x / (2 * focal), -y / (2 * focal), np.ones_like(x)), axis=-1)
    n /= np.linalg.norm(n, axis=-1)[:, None]
    out = 2.0 * np.sum(n * e, axis=-1)[:, None] * n - e
    tau = np.arctan2(out[:, 1], out[:, 0])
    linear = y * math.sin(tilt) / (2 * focal)
    return float(np.max(np.abs(tau - linear)) / np.max(np.abs(linear)))


def test_a_geometry_outside_the_validity_range_is_refused(tmp_path: Path) -> None:
    from radiosim.core.beam import OffsetReflectorError

    focal = 0.4 * DIAMETER_M
    tilt = _bisector_tilt_deg(focal, CENTRE_OFFSET_M, DIAMETER_M)
    # Own GO measurement: F/D 0.4, clearance 0.1 D departs by about 0.16.
    assert _go_tau_nonlinearity(focal, CENTRE_OFFSET_M, DIAMETER_M) > 0.15
    assert _go_tau_nonlinearity(FOCAL_M, CENTRE_OFFSET_M, DIAMETER_M) < 0.05
    with pytest.raises(OffsetReflectorError, match="validity range"):
        _beam_system(tmp_path, _offset_beams(focal_length_m=focal, feed_tilt_deg=tilt))


def test_the_offset_reflector_and_beams_squint_are_refused_together(
    tmp_path: Path,
) -> None:
    from radiosim.core.beam import OffsetReflectorError

    beams = _offset_beams()
    beams["squint"] = {
        "default": {
            "convention": "cotton_uson_exact_v1",
            "reference_frequency_hz": FREQUENCY_HZ,
            "per_feed_offset_deg_at_reference": 0.5,
            "mechanical_feed_position_angle_deg": 0.0,
            "positive_native_feed": "r",
        }
    }
    circular = {"default": {"basis": "circular", "feed_rotation_deg": 0.0}}
    with pytest.raises(OffsetReflectorError, match="twice"):
        _beam_system(tmp_path, beams, receptors=circular)


def test_the_mmode_solver_refuses_the_block_on_its_public_path(
    tmp_path: Path,
) -> None:
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument
    from radiosim.simulator.mmode import (
        MMODE_OFFSET_REFLECTOR_CODE,
        static_public_capability_issues,
    )

    bundle = _resolve(tmp_path, _offset_beams())
    state = resolve_beam_assignments(
        bundle.runtime.beams, resolve_instrument(bundle.runtime.instrument)
    )
    codes = [
        issue.code
        for issue in static_public_capability_issues(
            sky_representation="point_sources", jones=None, beam_assignments=state
        )
    ]
    assert MMODE_OFFSET_REFLECTOR_CODE in codes


# --- independent physical-optics oracle -------------------------------------------


def _po_jones(
    focal: float,
    diameter: float,
    centre: float,
    wavelength: float,
    phi_off: float,
    s_ne: np.ndarray,
    *,
    depolarize: bool,
    taper_db: float = 12.0,
) -> np.ndarray:
    """GO aperture field of the offset paraboloid, PO-integrated, ``(n, 2, 2)``.

    ``E[r, q]``: the feed whose aperture-centre field is the body vector ``r``
    (0 North, 1 East) responding to the incident component ``q``.
    """
    upper = 2.0 * math.atan((centre + diameter / 2) / (2 * focal))
    lower = 2.0 * math.atan((centre - diameter / 2) / (2 * focal))
    tilt, half = 0.5 * (upper + lower), 0.5 * (upper - lower)
    xg, wg = np.polynomial.legendre.leggauss(120)
    r = 0.25 * diameter * (xg + 1)
    a = 2 * np.pi * np.arange(192) / 192
    rr, aa = np.meshgrid(r, a, indexing="ij")
    w = (
        np.repeat((0.25 * diameter * wg * r)[:, None], 192, axis=1) * 2 * np.pi / 192
    ).ravel()
    x = (centre + rr * np.cos(aa)).ravel()
    y = (rr * np.sin(aa)).ravel()
    point = np.stack((x, y, (x * x + y * y) / (4 * focal) - focal), axis=-1)
    dist = np.linalg.norm(point, axis=-1)
    ray = point / dist[:, None]
    f = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    q = np.array([0.0, 1.0, 0.0])
    p = np.cross(q, f)
    psi = np.arccos(np.clip(ray @ f, -1, 1))
    chi = np.arctan2(ray @ q, ray @ p)
    th = (
        (np.cos(psi) * np.cos(chi))[:, None] * p
        + (np.cos(psi) * np.sin(chi))[:, None] * q
        - np.sin(psi)[:, None] * f
    )
    ph = -np.sin(chi)[:, None] * p + np.cos(chi)[:, None] * q
    amp = 10 ** (-taper_db / 20 * (psi / half) ** 2) * (1 + np.cos(psi)) / 2 / dist
    n = np.stack((-x / (2 * focal), -y / (2 * focal), np.ones_like(x)), axis=-1)
    n /= np.linalg.norm(n, axis=-1)[:, None]
    xh = np.array([math.cos(phi_off), math.sin(phi_off)])
    yh = np.array([math.sin(phi_off), -math.cos(phi_off)])
    fields = []
    for e3, centre_vec in (
        (np.cos(chi)[:, None] * th - np.sin(chi)[:, None] * ph, xh),
        (np.sin(chi)[:, None] * th + np.cos(chi)[:, None] * ph, yh),
    ):
        out = amp[:, None] * (2 * np.sum(n * e3, -1)[:, None] * n - e3)
        if not depolarize:
            out = np.hypot(out[:, 0], out[:, 1])[:, None] * np.array(
                [1.0 if centre_vec is xh else 0.0, 0.0 if centre_vec is xh else 1.0, 0]
            )
        ne = out[:, 0:1] * xh + out[:, 1:2] * yh
        fields.append(ne * np.sign(np.sum(w[:, None] * ne, 0) @ centre_vec))
    rho = x[:, None] * xh + y[:, None] * yh
    phase = np.exp(1j * 2 * np.pi / wavelength * (rho @ s_ne.T))
    g = np.empty((s_ne.shape[0], 2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            g[:, i, j] = (w * fields[i][:, j]) @ phase
    basis = np.array([xh, yh]).T
    # The co-polar response at boresight with no polarization turn.
    norm = np.sum(w * np.linalg.norm(fields[0], axis=1))
    return np.einsum("rp,npq->nrq", basis, g) / norm


class _PhysicalOpticsCopolar:
    """A scalar evaluator whose pattern is the PO co-polar pattern of the dish.

    Fixed zenith-pointing body frame: ``s_N = cos(alt) cos(az)``,
    ``s_E = cos(alt) sin(az)``.  It stands in for the scalar analytic
    evaluator the shipped :class:`OffsetReflectorEvaluator` wraps, so the
    shipped displacement, squint angle and circular composition are what is
    compared with the depolarizing physical-optics integration.
    """

    def __init__(
        self,
        focal: float,
        diameter: float,
        centre: float,
        wavelength: float,
        phi: float,
    ) -> None:
        self._args = (focal, diameter, centre, wavelength, phi)

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        return 1.0

    def evaluate_numpy(self, altitude, azimuth, frequency_hz, time_mjd):
        s_ne = np.stack(
            (np.cos(altitude) * np.cos(azimuth), np.cos(altitude) * np.sin(azimuth)),
            axis=-1,
        )
        copolar = _po_jones(*self._args, s_ne, depolarize=False)[:, 0, 0]
        out = np.zeros((altitude.size, 2, 2), dtype=np.complex128)
        out[:, 0, 0] = copolar
        out[:, 1, 1] = copolar
        return out


def test_physical_optics_confirms_the_squint_direction_magnitude_and_cross_level() -> (
    None
):
    """F/D 1, clearance 0.1 D, D/lambda 20, feed at the rim bisector.

    The shipped evaluator (its squint sine, great-circle displacement and
    circular composition) wraps the PO co-polar pattern and is compared with
    the depolarizing PO integration of the same dish.
    """
    from radiosim.core.beam.models import ResolvedOffsetReflector
    from radiosim.core.beam.offset_reflector import (
        OffsetReflectorEvaluator,
        squint_sine,
    )

    focal, diameter, centre = 1.0, 1.0, 0.6
    wavelength = diameter / 20.0
    phi = math.radians(30.0)
    upper = 2.0 * math.atan((centre + 0.5) / 2.0)
    lower = 2.0 * math.atan((centre - 0.5) / 2.0)
    tilt = 0.5 * (upper + lower)
    frequency = 299_792_458.0 / wavelength
    offset = ResolvedOffsetReflector(
        "adatia_rudge_squint_equivalent_v1",
        "single_offset",
        focal,
        math.degrees(tilt),
        centre,
        30.0,
    )
    sin_delta = squint_sine(offset, frequency)
    assert sin_delta == pytest.approx(
        wavelength * math.sin(tilt) / (4 * math.pi * focal), rel=1e-14
    )
    u_r = np.array([math.cos(phi + np.pi / 2), math.sin(phi + np.pi / 2)])
    t = np.linspace(-2.0, 2.0, 201) * wavelength / diameter
    s = t[:, None] * u_r
    exact = _po_jones(focal, diameter, centre, wavelength, phi, s, depolarize=True)
    # The R hand, row (1, i), peaks toward phi + 90 deg at the closed-form angle.
    r_hand = np.abs((_C_CIRC @ exact @ _C_CIRC.conj().T)[:, 0, 0])
    i = int(np.argmax(r_hand))
    y0, y1, y2 = r_hand[i - 1], r_hand[i], r_hand[i + 1]
    peak = t[i] + (t[1] - t[0]) * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    assert peak > 0.0
    assert abs(peak / sin_delta - 1.0) < 5e-3
    # The shipped composition around the same aperture's co-polar pattern.
    altitude = np.arccos(np.hypot(s[:, 0], s[:, 1]))
    azimuth = np.arctan2(s[:, 1], s[:, 0])
    shipped = OffsetReflectorEvaluator(
        _PhysicalOpticsCopolar(focal, diameter, centre, wavelength, phi), offset
    ).evaluate_numpy(altitude, azimuth, frequency, 60_000.0)
    assert np.max(np.abs(exact - shipped)) < 5e-4
    cross_exact = np.max(np.abs(exact[:, 0, 1]))
    cross_shipped = np.max(np.abs(shipped[:, 0, 1]))
    assert abs(20 * math.log10(cross_shipped / cross_exact)) < 0.05
    assert -30.0 < 20 * math.log10(cross_exact) < -26.0  # -28.25 dB measured


def test_dual_offset_equivalent_paraboloid_reproduces_the_evla_squint() -> None:
    """Uson and Cotton (2008, arXiv:0807.0026) Eq. 1 with the (E)VLA equivalent
    paraboloid of Napier (1994): F_eq = 59.1 m, |theta_beta - alpha| =
    59.8 - 1 = 58.8 deg, which they print as 237.56 arcsec per metre of
    wavelength; at 1.4 GHz each hand is displaced 50.87 arcsec."""
    from radiosim.core.beam.models import ResolvedOffsetReflector
    from radiosim.core.beam.offset_reflector import squint_sine

    offset = ResolvedOffsetReflector(
        "adatia_rudge_squint_equivalent_v1",
        "dual_offset_equivalent_paraboloid",
        59.1,
        58.8,
        0.0,
        0.0,
    )
    frequency = 1.4e9
    delta_arcsec = math.degrees(math.asin(squint_sine(offset, frequency))) * 3600.0
    wavelength = 299_792_458.0 / frequency
    assert delta_arcsec == pytest.approx(237.56 * wavelength, abs=0.01)
    assert round(delta_arcsec, 2) == 50.87


# --- solver level: backend parity and the effect on visibilities -------------------

_FREQS = np.array([1.0e8, 1.01e8])
_BAND = {
    "mode": "explicit",
    "channel_frequencies_hz": list(_FREQS),
    "channel_widths_hz": [1.0e6, 1.0e6],
}


def _run(tmp_path: Path, beams: dict[str, Any], receptors: dict[str, Any]):
    """Return ``build(backend)`` for one document's components, set up once."""
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _solver_components,
        _workload_point_sources,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    instrument, beam_system, resolved = _solver_components(
        tmp_path, frequency=_BAND, beams=beams, receptors=receptors
    )
    sources = _workload_point_sources(polarized=False, gaussian=False)

    def build(backend: Any) -> Any:
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_FREQS,
            backend=backend,
            receptors=resolved,
        )

    return build


def _cube(
    tmp_path: Path, beams: dict[str, Any], receptors: dict[str, Any]
) -> np.ndarray:
    from radiosim.backends import get_backend

    numpy_backend = get_backend("numpy")
    return np.asarray(
        numpy_backend.to_numpy(_run(tmp_path, beams, receptors)(numpy_backend))
    )


_LINEAR = {"default": {"basis": "linear", "feed_rotation_deg": 23.0}}
_CIRCULAR = {"default": {"basis": "circular", "feed_rotation_deg": 0.0}}


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_the_offset_reflector(
    tmp_path: Path, backend_name: str
) -> None:
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    assert_backend_parity(
        _run(tmp_path, _offset_beams(), _LINEAR), backend_name=backend_name
    )


def test_an_unpolarized_source_gains_the_same_stokes_v_in_both_bases(
    tmp_path: Path,
) -> None:
    """The model's prediction for an unpolarized sky: per source
    ``E B E^H = (I/2)[s I + i d J]`` with ``d = (|P_R|^2 - |P_L|^2)/2``, so
    linear ``XY - YX = -i (RR - LL)`` and ``XX + YY = RR + LL``, with
    ``RR - LL`` nonzero off boresight; the scalar beam gives exactly none."""
    beams = _offset_beams()
    lin = _cube(
        tmp_path / "lin",
        beams,
        {"default": {"basis": "linear", "feed_rotation_deg": 0.0}},
    )
    circ = _cube(tmp_path / "circ", beams, _CIRCULAR)
    rr_minus_ll = circ[..., 0, 0] - circ[..., 1, 1]
    scale = np.max(np.abs(circ[..., 0, 0]))
    assert np.max(np.abs(rr_minus_ll)) > 1e-5 * scale
    np.testing.assert_allclose(
        lin[..., 0, 1] - lin[..., 1, 0], -1j * rr_minus_ll, atol=1e-12 * scale
    )
    np.testing.assert_allclose(
        lin[..., 0, 0] + lin[..., 1, 1],
        circ[..., 0, 0] + circ[..., 1, 1],
        atol=1e-12 * scale,
    )
    scalar = _cube(
        tmp_path / "scalar",
        _analytic_beams(model=_uniform_model(None)),
        _CIRCULAR,
    )
    np.testing.assert_array_equal(scalar[..., 0, 0] - scalar[..., 1, 1], 0.0)
