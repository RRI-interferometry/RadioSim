"""Cross-polarization of an offset paraboloid (owner decision D18, level L3).

An offset paraboloid fed at its focus by a balanced (Huygens) feed whose axis is
tilted by ``theta_0`` from the parent axis turns the aperture field of either
feed polarization by an angle ``tau(x, y)`` (T. S. Chu and R. H. Turrin, IEEE
Trans. Antennas Propag. 21, 339, 1973; A. W. Rudge and N. A. Adatia, Proc. IEEE
66, 1592, 1978).  To first order ``tau = kappa y`` with
``kappa = sin(theta_0) / (2 F)`` and ``y`` the aperture coordinate perpendicular
to the plane of symmetry, so a circularly polarized feed sees a linear aperture
phase and its beam is the co-polar pattern displaced by ``delta`` with::

    sin(delta) = lambda sin(theta_0) / (4 pi F)

(Duan and Rahmat-Samii, IEEE Trans. Antennas Propag. 39, 612, 1991, as printed
in Uson and Cotton, arXiv:0807.0026, Eq. 1; also Cwik and Jamnejad, TDA Progress
Report 42-128, 1997).  The convention literal names N. A. Adatia and A. W.
Rudge, Electron. Lett. 11(21), 513, 1975, whose abstract announces a squint
formula for this case; their text was not read.  The two hands
move in opposite directions perpendicular to the plane of symmetry: with the
offset direction at body-frame position angle ``phi_off``, ``R`` peaks toward
``phi_off + 90 deg`` and ``L`` toward ``phi_off - 90 deg`` under this
project's receive phase ``exp(+i k x.s)`` and circular rows
``R = (N + iE)/sqrt 2``, ``L = (N - iE)/sqrt 2``.

The response is the squint composition with the circular native pair,
``E = C_c^H diag(P_R, P_L) C_c``, whatever the receptor basis: in
``(North, East)`` it is ``a I + b [[0, 1], [-1, 0]]``, which commutes with every
rotation of the tangent pair.  It is therefore the same matrix in every receptor
frame, it commutes with ``P``, and the receptor's own feed rotation cancels, so
no receptor input and no mount restriction are needed.  For linear receptors
``b`` is the cross-polar lobe pair of Chu and Turrin: zero in the plane of
symmetry, opposite in sign across it, in quadrature with the co-polar beam.

Validity.  The closed form keeps only the linear part of ``tau``.  The load
computes the exact geometric-optics ``tau`` over the projected aperture and
refuses a geometry whose relative non-linearity
``max |tau - kappa y| / max |kappa y|`` exceeds :data:`NONLINEARITY_BOUND`.
On the 10 of 19 measured geometries the bound accepts (F/D 0.25 to 1.0,
clearance 0 to 0.3 D, 12 dB Gaussian feed taper, feed aimed at the rim
bisector), the closed form's squint angle was within 1.71 % and its peak
cross-polar level within 0.12 dB of a physical-optics integration of the exact
geometric-optics aperture field.  The bound does not look at where the feed
points: on six accepted geometries not aimed at the bisector (D = 40 lambda)
the squint differed by -3.07 % to +2.54 % (row 62 measurement).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from radiosim.core.beam.errors import (
    BeamAngularDomainError,
    BeamEvaluationError,
    OffsetReflectorError,
)
from radiosim.core.beam.models import ResolvedOffsetReflector

_C_M_PER_S = 299_792_458.0

#: The largest accepted relative non-linearity of the aperture rotation.
NONLINEARITY_BOUND = 0.1

#: Polar sampling of the projected aperture for the validity measure; the
#: rim is included, where the non-linearity is largest.
_N_RADIAL = 33
_N_AZIMUTHAL = 128


def _aperture_rotation(
    focal_length_m: float,
    feed_tilt_rad: float,
    aperture_centre_offset_m: float,
    diameter_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y, tau)`` over the projected aperture, exact geometric optics.

    The reflector frame has ``z`` along the parent axis toward the sky, ``x``
    toward the aperture centre and the focus at the origin.  The aperture point
    ``(x, y)`` lies on the dish at ``z = (x^2 + y^2) / (4F) - F``; the ray from
    the focus to it carries the balanced feed's Ludwig-3 co-polar field for the
    in-plane polarization, reflection ``E_r = 2 (n.e) n - e`` takes it to the
    aperture, and ``tau`` is the angle of the reflected field from ``x``.
    """
    radius = np.linspace(0.0, 0.5 * diameter_m, _N_RADIAL)
    angle = 2.0 * math.pi * np.arange(_N_AZIMUTHAL) / _N_AZIMUTHAL
    rr, aa = np.meshgrid(radius, angle, indexing="ij")
    x = (aperture_centre_offset_m + rr * np.cos(aa)).ravel()
    y = (rr * np.sin(aa)).ravel()
    z = (x * x + y * y) / (4.0 * focal_length_m) - focal_length_m
    points = np.stack((x, y, z), axis=-1)
    ray = points / np.linalg.norm(points, axis=-1)[:, None]
    feed_axis = np.array([math.sin(feed_tilt_rad), 0.0, -math.cos(feed_tilt_rad)])
    pol_b = np.array([0.0, 1.0, 0.0])
    pol_a = np.cross(pol_b, feed_axis)
    psi = np.arccos(np.clip(ray @ feed_axis, -1.0, 1.0))
    chi = np.arctan2(ray @ pol_b, ray @ pol_a)
    theta_hat = (
        (np.cos(psi) * np.cos(chi))[:, None] * pol_a
        + (np.cos(psi) * np.sin(chi))[:, None] * pol_b
        - np.sin(psi)[:, None] * feed_axis
    )
    phi_hat = -np.sin(chi)[:, None] * pol_a + np.cos(chi)[:, None] * pol_b
    copolar = np.cos(chi)[:, None] * theta_hat - np.sin(chi)[:, None] * phi_hat
    normal = np.stack(
        (-x / (2.0 * focal_length_m), -y / (2.0 * focal_length_m), np.ones_like(x)),
        axis=-1,
    )
    normal /= np.linalg.norm(normal, axis=-1)[:, None]
    reflected = 2.0 * np.sum(normal * copolar, axis=-1)[:, None] * normal - copolar
    tau = np.arctan2(reflected[:, 1], reflected[:, 0])
    return y, tau


def rotation_nonlinearity(
    offset: ResolvedOffsetReflector, *, diameter_m: float
) -> float:
    """Return ``max |tau - kappa y| / max |kappa y|`` over the projected aperture."""
    tilt = math.radians(offset.feed_tilt_deg)
    y, tau = _aperture_rotation(
        offset.focal_length_m, tilt, offset.aperture_centre_offset_m, diameter_m
    )
    linear = y * (math.sin(tilt) / (2.0 * offset.focal_length_m))
    return float(np.max(np.abs(tau - linear)) / np.max(np.abs(linear)))


def squint_sine(offset: ResolvedOffsetReflector, frequency_hz: float) -> float:
    """Return ``sin(delta) = lambda sin(theta_0) / (4 pi F)`` at one frequency."""
    wavelength_m = _C_M_PER_S / frequency_hz
    return (
        wavelength_m
        * math.sin(math.radians(offset.feed_tilt_deg))
        / (4.0 * math.pi * offset.focal_length_m)
    )


def hand_displacement(
    offset: ResolvedOffsetReflector, frequency_hz: float
) -> tuple[float, float]:
    """Return ``(beta_R, delta)``: the axis angle and the R hand's displacement.

    The R hand's pattern is displaced by ``+delta`` along position angle
    ``beta_R = phi_off + 90 deg`` (wrapped to ``[-pi, pi)``), the L hand's by
    ``-delta``.
    """
    from radiosim.core.beam.runtime import (
        _wrap_to_pi,  # pyright: ignore[reportPrivateUsage]
    )

    beta_r = _wrap_to_pi(
        math.radians(offset.offset_direction_position_angle_deg) + math.pi / 2.0
    )
    return beta_r, math.asin(squint_sine(offset, frequency_hz))


def check_offset_reflector(
    offset: ResolvedOffsetReflector,
    *,
    diameter_m: float,
    observation_frequencies_hz: tuple[float, ...],
    identity: str,
) -> None:
    """Refuse a geometry outside the closed form's validity range."""
    nonlinearity = rotation_nonlinearity(offset, diameter_m=diameter_m)
    if not nonlinearity <= NONLINEARITY_BOUND:
        raise OffsetReflectorError(
            f"{identity}: beams.model.offset_reflector is outside the validity "
            "range of adatia_rudge_squint_equivalent_v1: on this antenna "
            f"(diameter {diameter_m!r} m) the aperture polarization rotation "
            f"departs from its linear part by {nonlinearity:.4f} of its largest "
            f"value, above the bound {NONLINEARITY_BOUND}.  A longer focal "
            "length, a smaller feed tilt or a smaller offset brings it inside; "
            "otherwise use a full-efield beam file."
        )
    for frequency in observation_frequencies_hz:
        argument = squint_sine(offset, frequency)
        if not -1.0 <= argument <= 1.0:
            raise OffsetReflectorError(
                f"{identity}: beams.model.offset_reflector: the squint sine "
                f"lambda sin(theta_0) / (4 pi F) is {argument!r} at "
                f"{frequency!r} Hz, outside [-1, 1]."
            )


class OffsetReflectorEvaluator:
    """``E = C_c^H diag(P_R, P_L) C_c`` around one scalar analytic evaluator.

    ``P_R`` and ``P_L`` are the wrapped scalar pattern sampled at the visible
    directions displaced by ``-/+ delta`` about the horizontal axis
    perpendicular to ``phi_off + 90 deg``, through the same great-circle
    rotation and circular receptor matrix the ``beams.squint`` composition
    uses.  Below-horizon directions are not displaced, so the horizon stays on
    the true altitude, exactly as for squint.
    """

    __slots__ = ("_offset", "_scalar")

    def __init__(self, scalar: Any, offset: ResolvedOffsetReflector) -> None:
        self._scalar = scalar
        self._offset = offset

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        return float(self._scalar.voltage_feature_scale_rad(frequency_hz))

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return the scalar pattern's bound: ``C_c`` is unitary."""
        return float(self._scalar.native_operator_ceiling(frequency_hz))

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        from radiosim.core.beam.runtime import (
            _displaced_beam_directions,  # pyright: ignore[reportPrivateUsage]
            _native_receptor_matrix,  # pyright: ignore[reportPrivateUsage]
        )

        if (
            type(altitude_rad) is not np.ndarray
            or type(azimuth_rad) is not np.ndarray
            or altitude_rad.ndim != 1
            or altitude_rad.shape != azimuth_rad.shape
            or altitude_rad.dtype.kind not in "fiu"
            or azimuth_rad.dtype.kind not in "fiu"
            or type(frequency_hz) is not float
            or not math.isfinite(frequency_hz)
            or frequency_hz <= 0.0
        ):
            # The scalar evaluator owns the typed domain errors.
            return np.asarray(
                self._scalar.evaluate_numpy(
                    altitude_rad, azimuth_rad, frequency_hz, time_mjd
                )
            )
        argument = squint_sine(self._offset, frequency_hz)
        if not -1.0 <= argument <= 1.0:
            raise BeamEvaluationError(
                "offset-reflector squint sine left [-1, 1] at evaluation time "
                f"after the load check accepted it; observed {argument!r}."
            )
        beta_r, delta = hand_displacement(self._offset, frequency_hz)
        altitude = np.asarray(altitude_rad, dtype=np.float64)
        azimuth = np.asarray(azimuth_rad, dtype=np.float64)
        if not (np.all(np.isfinite(altitude)) and np.all(np.isfinite(azimuth))):
            return np.asarray(
                self._scalar.evaluate_numpy(
                    altitude_rad, azimuth_rad, frequency_hz, time_mjd
                )
            )
        if np.any(np.abs(altitude) > math.pi / 2.0):
            raise BeamAngularDomainError(
                "altitude_rad values must lie in [-pi/2, pi/2]."
            )
        visible = altitude >= 0.0
        samples: list[np.ndarray] = []
        for sign in (1.0, -1.0):  # R, then L
            hand_altitude = np.array(altitude, copy=True, order="C")
            hand_azimuth = np.array(azimuth, copy=True, order="C")
            if bool(np.any(visible)):
                moved_altitude, moved_azimuth = _displaced_beam_directions(
                    hand_altitude[visible],
                    hand_azimuth[visible],
                    beta_squint_rad=beta_r,
                    signed_offset_rad=sign * delta,
                )
                hand_altitude[visible] = moved_altitude
                hand_azimuth[visible] = moved_azimuth
            sampled = self._scalar.evaluate_numpy(
                hand_altitude, hand_azimuth, frequency_hz, time_mjd
            )
            samples.append(np.asarray(sampled)[:, 0, 0])
        dtype = np.dtype(samples[0].dtype)
        diagonal = np.zeros((samples[0].size, 2, 2), dtype=dtype, order="C")
        diagonal[:, 0, 0] = samples[0]
        diagonal[:, 1, 1] = samples[1]
        circular = _native_receptor_matrix("circular", 0.0, dtype)
        composed = np.array(
            circular.conj().T @ diagonal @ circular,
            dtype=dtype,
            copy=True,
            order="C",
        )
        composed.setflags(write=False)
        return composed


__all__ = [
    "NONLINEARITY_BOUND",
    "OffsetReflectorEvaluator",
    "check_offset_reflector",
    "hand_displacement",
    "rotation_nonlinearity",
    "squint_sine",
]
