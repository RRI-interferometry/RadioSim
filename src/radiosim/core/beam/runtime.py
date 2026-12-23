"""Canonical per-antenna beam runtime and private evaluator primitives."""

from __future__ import annotations

import importlib
import logging
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

from radiosim.core.beam.aperture import (
    ApertureSpecification,
    RuzePowerDiagnostic,
)
from radiosim.core.beam.aperture import (
    evaluate_ruze_power_diagnostic as _evaluate_ruze_power_diagnostic,
)
from radiosim.core.beam.body_frame import (
    ResolvedBodyFrame,
    nasmyth_coefficient,
    resolve_body_frame,
)
from radiosim.core.beam.errors import (
    BeamAngularDomainError,
    BeamDependencyError,
    BeamEvaluationError,
    BeamFileReadError,
    BeamFrequencyDomainError,
    DualReflectorError,
    InconsistentBeamAssignmentError,
    NonFiniteBeamResponseError,
    OffsetReflectorError,
    SquintFrequencyDomainError,
    SquintReceptorBasisError,
    UnsupportedBeamBasisError,
    UnsupportedBeamPrecisionError,
)
from radiosim.core.beam.models import (
    LoadedBeamHandlerState,
    LoadedBeamState,
    ResolvedAnalyticBeamDefinition,
    ResolvedBeamAssignment,
    ResolvedBeamState,
    ResolvedFITSBeamDefinition,
    ResolvedOffsetDualReflectorBeamModel,
    ResolvedShortDipoleBeamModel,
    ResolvedSquint,
    ResolvedSurfaceError,
    _canonical_digest,  # pyright: ignore[reportPrivateUsage]
    _create_loaded_beam_state,  # pyright: ignore[reportPrivateUsage]
)
from radiosim.core.instrument import AntennaId
from radiosim.core.precision import PrecisionConfig
from radiosim.core.receptor import (
    ResolvedFeedPair,
    ResolvedReceptorSet,
    ResolvedSingleFeed,
    UnsupportedFeedGeometryError,
)

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend

ArrayLike = Any

_FREQUENCY_MATCH_TOLERANCE_HZ = 1e-6
_C_M_PER_S = 299_792_458.0
_LOGGER = logging.getLogger(__name__)


def ruze_power_efficiency(
    *,
    rms_surface_error_m: float,
    wavelength_m: float,
) -> float:
    """Return Ruze's random-surface **power** efficiency.

    ``eta_s = exp(-(4 pi sigma / lambda)^2)`` (Ruze 1966, *Antenna tolerance
    theory -- a review*, Proc. IEEE 54, 633). This is a gain ratio, so the
    factor RadioSim applies to its *voltage* beam is ``sqrt(eta_s)``: the
    visibility amplitude on a baseline of two antennas sharing this ``sigma``
    is then scaled by exactly ``eta_s``. That is the same voltage/power
    discipline the tropospheric opacity uses for ``exp(-tau/2)``.

    The rule of thumb quoted alongside the equation, ``lambda_min ~= 10 sigma``,
    is the wavelength at which ``eta_s`` has already fallen to
    ``exp(-(0.4 pi)^2) ~= 0.206`` -- the point past which a dish stops being
    usable rather than a point at which anything diverges, so it bounds nothing
    here and is not enforced as a rejection.

    Parameters
    ----------
    rms_surface_error_m
        Reflector surface RMS error ``sigma``, in metres. Must be finite and
        nonnegative.
    wavelength_m
        Observing wavelength, in metres. Must be finite and positive.
    """
    if type(rms_surface_error_m) is not float or not math.isfinite(rms_surface_error_m):
        raise NonFiniteBeamResponseError(
            "rms_surface_error_m must be an exact finite Python float."
        )
    if rms_surface_error_m < 0.0:
        raise ValueError("rms_surface_error_m must be >= 0")
    if type(wavelength_m) is not float or not math.isfinite(wavelength_m):
        raise NonFiniteBeamResponseError(
            "wavelength_m must be an exact finite Python float."
        )
    if wavelength_m <= 0.0:
        raise BeamFrequencyDomainError("wavelength_m must be positive.")
    return math.exp(-((4.0 * math.pi * rms_surface_error_m / wavelength_m) ** 2))


def ruze_voltage_factor(
    *,
    rms_surface_error_m: float,
    wavelength_m: float,
) -> float:
    """Return the real scalar Ruze applies to the **voltage** beam.

    This is ``sqrt(eta_s)`` of :func:`ruze_power_efficiency`, written directly
    as ``exp(-(1/2)(4 pi sigma / lambda)^2)`` rather than as a square root, so
    that a surface rough enough to underflow ``eta_s`` still carries a
    representable voltage factor. The two agree to double rounding, which is
    asserted by test rather than assumed.
    """
    efficiency = ruze_power_efficiency(
        rms_surface_error_m=rms_surface_error_m,
        wavelength_m=wavelength_m,
    )
    if efficiency == 1.0:
        return 1.0
    argument = 4.0 * math.pi * rms_surface_error_m / wavelength_m
    return math.exp(-0.5 * argument * argument)


def _rotate_into_beam_frame(
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    frame: ResolvedBodyFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Express topocentric directions in one antenna's body (beam) frame.

    The frame is the one :func:`~radiosim.core.beam.body_frame.resolve_body_frame`
    built from the antenna's mount and pointing offset; this returns the
    directions as ``axes^T n``, in the ``(alt, az)`` parameterization every
    evaluator consumes.  For the ``azimuth_tilt`` construction the boresight
    sits at topocentric azimuth ``s`` and zenith angle ``t``, so the beam's
    peak has moved by exactly ``t`` of great-circle angle and a pure azimuth
    offset moves it not at all -- the alt-az keyhole degeneracy, which is real
    at a zenith-pointed mount.

    The horizon gate is *not* applied here. A rotation of the beam frame does
    not move the ground, so the caller keeps the below-horizon directions at
    their true altitude and lets the evaluator zero them.
    """
    beam_altitude, beam_azimuth = frame.to_body(altitude_rad, azimuth_rad)
    return beam_altitude, beam_azimuth


#: The label pairing: the feed that is not the positive one takes the
#: negative displacement, and each pair belongs to exactly one receptor basis.
_REQUIRED_BASIS_BY_FEED: Mapping[str, str] = MappingProxyType(
    {"x": "linear", "y": "linear", "r": "circular", "l": "circular"}
)


@dataclass(frozen=True, slots=True)
class _SquintPlan:
    """Everything one antenna's native-feed squint needs, resolved once.

    The receptor half is read from the resolved receptor set the ``C`` term
    itself comes from, so the ``C`` inside ``E`` and the chain's ``C`` cannot
    disagree.
    """

    squint: ResolvedSquint
    receptor_basis: str
    feed_rotation_rad: float
    feed_array: tuple[str, ...]
    feed_pair: ResolvedFeedPair | None = None
    single_feed: ResolvedSingleFeed | None = None


def _check_squint_inverse_precision(
    plans: Mapping[AntennaId, _SquintPlan],
    precision: PrecisionConfig,
    frequencies_hz: tuple[float, ...],
) -> None:
    """Refuse a general pair whose squint inverse loses too much at this dtype.

    ``C^-1`` amplifies rounding by about ``1/|det C|``.  Resolution's
    :data:`~radiosim.core.receptor.MIN_FEED_PAIR_DETERMINANT` keeps the relative
    rounding of the inverse below ``eps64 / 1e-9`` (about ``2.2e-7``) at
    ``complex128``; the squinted beam is composed at the beam's evaluation dtype
    (the ``default`` precision), so the same relative bound scales the
    determinant limit by ``eps(dtype) / eps64``.  At ``complex128`` the limit is
    the resolution bound itself; at ``complex64`` it is about ``0.54``.  A
    tabulated pair is judged at every observation channel.
    """
    from radiosim.core.receptor import (
        MIN_FEED_PAIR_DETERMINANT,
        DegenerateFeedPairError,
    )

    dtype = np.dtype(precision.get_complex_dtype("default"))
    limit = MIN_FEED_PAIR_DETERMINANT * float(
        np.finfo(dtype).eps / np.finfo(np.float64).eps
    )
    for antenna_id, plan in plans.items():
        if plan.feed_pair is None:
            continue
        determinant = min(
            plan.feed_pair.determinant_magnitude(frequency)
            for frequency in frequencies_hz
        )
        if determinant < limit:
            raise DegenerateFeedPairError(
                "beams.squint: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} has a "
                f"general feed pair with |det C| = {determinant!r}, below "
                f"{limit!r}, the bound at which the squinted beam's C^-1, "
                f"composed at {dtype.name}, keeps the relative rounding of the "
                "double-precision bound (about 2.2e-7). Use a higher 'default' "
                "precision or a pair closer to orthogonal."
            )


def _squint_arcsine_argument(
    *,
    reference_frequency_hz: float,
    per_feed_offset_deg_at_reference: float,
    frequency_hz: float,
) -> float:
    """Return the exact binary64 Cotton/Uson arcsine argument.

    The frequency
    law is ``delta(nu) = asin[(nu_ref / nu) sin delta_ref]`` (J. M. Uson and
    W. D. Cotton, *Beam squint and Stokes V with off-axis feeds*, arXiv:0807.0026,
    2008).  The setup preflight and the evaluation path compute this identical
    expression, so an argument the preflight accepted cannot leave the domain
    later.
    """
    return (reference_frequency_hz / frequency_hz) * math.sin(
        math.radians(per_feed_offset_deg_at_reference)
    )


def _wrap_to_pi(angle_rad: float) -> float:
    """The ``wrap`` onto the canonical ``(-pi, pi]`` interval."""
    wrapped = math.remainder(angle_rad, 2.0 * math.pi)
    return math.pi if wrapped == -math.pi else wrapped


def _squint_position_angle_rad(
    squint: ResolvedSquint,
    *,
    boresight_altitude_rad: float,
) -> float:
    """Return ``beta_squint`` for one antenna, in its body frame.

    ``beta_feed = wrap(beta_mechanical + nu_p alt_b)`` is the physical
    feed-location ray in the dish body frame, North through East: a feed bolted
    to the dish keeps its body angle wherever the dish points, so no
    parallactic term enters (the body frame already carries the dish's turn on
    the sky), and a Nasmyth feed in the cabin turns against the dish by the
    boresight elevation ``alt_b`` with the mount's Nasmyth coefficient
    ``nu_p`` -- the one coefficient the receptor frame uses too
    (:func:`~radiosim.core.beam.body_frame.nasmyth_coefficient`).  The squint
    direction is orthogonal to the optical-axis/feed plane, which the v1
    handedness fixes as ``beta_feed + pi/2``.
    """
    nasmyth = nasmyth_coefficient(squint.mount_type)
    feed_angle = math.radians(squint.mechanical_feed_position_angle_deg)
    if nasmyth != 0.0:
        feed_angle = feed_angle + nasmyth * boresight_altitude_rad
    return _wrap_to_pi(_wrap_to_pi(feed_angle) + math.pi / 2.0)


def _displaced_beam_directions(
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    *,
    beta_squint_rad: float,
    signed_offset_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``R(-s_f delta; a_p) n`` as beam-frame ``(altitude, azimuth)``.

    The exact Rodrigues rotation about the horizontal axis
    ``a_p = sin(beta_squint) N - cos(beta_squint) E``, so that rotating the
    beam-frame zenith by ``+delta`` about ``a_p`` moves it along
    ``+u_squint``.  The components are written in the right-handed
    ``(East, North, Up)`` triad -- ``N x E = -U``, so writing the cross product
    with the memo's ``(North, East)`` ordering would reverse the rotation -- and
    the inverse is taken with the same ``arctan2`` forms the accepted pointing
    rotation uses.  Everything here is binary64, matching the accepted
    ``DirectionBatch`` and pointing-rotation contract.
    """
    cos_altitude = np.cos(altitude_rad)
    vectors = np.stack(
        (
            cos_altitude * np.sin(azimuth_rad),
            cos_altitude * np.cos(azimuth_rad),
            np.sin(altitude_rad),
        ),
        axis=-1,
    )
    axis = np.array(
        [-math.cos(beta_squint_rad), math.sin(beta_squint_rad), 0.0],
        dtype=np.float64,
    )
    angle = -signed_offset_rad
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    cross = np.cross(np.broadcast_to(axis, vectors.shape), vectors)
    projection = vectors @ axis
    rotated = (
        vectors * cos_angle
        + cross * sin_angle
        + axis * projection[..., None] * (1.0 - cos_angle)
    )
    east = rotated[..., 0]
    north = rotated[..., 1]
    up = rotated[..., 2]
    return np.arctan2(up, np.hypot(east, north)), np.arctan2(east, north)


def _native_receptor_matrix(
    basis: str,
    chi_rad: float,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Return ``C = M(basis) @ R(chi)`` at the resolved beam dtype.

    The same formulas serve the squint composition ``E = C^dagger D_b C`` and
    the full-efield factorization ``E = C^dagger J_native R(psi)``, and both require the composition to
    stay at the resolved beam width, so this is written here rather than taken
    from :func:`radiosim.core.jones.receptor.receptor_matrix`, which is defined
    at ``complex128`` and would narrow an extended-width composition.  The
    basis and rotation come from the same resolved receptor set the solver's own
    ``C`` term is built from, so the two cannot disagree.
    """
    real_dtype = np.real(np.empty(0, dtype=dtype)).dtype
    chi = real_dtype.type(chi_rad)
    rotation = np.array(
        [
            [np.cos(chi), np.sin(chi)],
            [-np.sin(chi), np.cos(chi)],
        ],
        dtype=dtype,
    )
    if basis == "linear":
        leading = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
    elif basis == "circular":
        one = real_dtype.type(1.0)
        inverse_root_two = one / np.sqrt(real_dtype.type(2.0))
        leading = inverse_root_two * np.array(
            [[1.0, 1.0j], [1.0, -1.0j]],
            dtype=dtype,
        )
    else:  # pragma: no cover - receptor resolution owns the two-member vocabulary
        raise UnsupportedBeamBasisError(
            f"receptor basis {basis!r} is not one of 'linear' or 'circular'."
        )
    return np.asarray(leading @ rotation, dtype=dtype)


#: The activation literal and its accepted-subset version literal.
_FULL_EFIELD_NORMALIZATION = "uvbeam_peak_common_v1"
_FULL_EFIELD_SUBSET_VERSION = "sci005-stage3-full-efield-v1"

#: The analytic short dipole's literals in the same two plan fields: its
#: pattern is unit at the zenith for both dipoles and generated, not loaded.
_SHORT_DIPOLE_NORMALIZATION = "short_dipole_unit_zenith_v1"
_SHORT_DIPOLE_SUBSET_VERSION = "radiosim.short_dipole_full_efield.v1"


def _dipole_pair_rotation(chi_rad: float, dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``Rot(chi)``, which turns the east/north dipole pair to ``chi``.

    A receptor at feed rotation ``chi`` has its ``X`` dipole along the ground
    unit vector ``(E, N) = (cos chi, -sin chi)`` and its ``Y`` dipole along
    ``(sin chi, cos chi)`` (``receptor.py``'s feed angles ``pi/2 + chi`` and
    ``chi``, North through East).  Each voltage is linear in its dipole axis,
    so the turned pair's ``J_native`` is ``Rot(chi) J_native(0)`` with
    ``Rot(chi) = [[cos chi, -sin chi], [sin chi, cos chi]]`` acting on the feed
    index.
    """
    chi = np.finfo(dtype).dtype.type(chi_rad)
    cosine = np.cos(chi)
    sine = np.sin(chi)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=dtype)


#: The frozen conversion: the **constant** real
#: orthogonal ``M`` with ``det M = +1`` and ``M^T = -M``.
_CHAIN_CONVERSION: NDArray[np.float64] = np.array(
    [[0.0, 1.0], [-1.0, 0.0]],
    dtype=np.float64,
)
_CHAIN_CONVERSION.setflags(write=False)


def chain_conversion() -> NDArray[np.float64]:
    """Return the frozen conversion matrix ``M``.

    ``M = [[0, 1], [-1, 0]]`` carries the native UVBeam ``az_za`` field
    components -- vector axis ``0`` the azimuth component and ``1`` the
    zenith-angle component, per
    ``pyuvdata.analytic_beam.ShortDipoleBeam._efield_eval`` -- into the
    beam-frame sky tangent pair, the mixed-sign ``(-e_theta, +e_az_uv)``,
    giving ``J_native[f, 0] = -E_theta`` and ``J_native[f, 1] = +E_az_uv``.

    That pair is the proper rotation ``R(psi)`` of the celestial
    ``(N_hat, E_hat)`` pair the coherency is stated in, because
    ``e_theta = -(cos psi N_hat + sin psi E_hat)`` while
    ``e_az_uv = -sin psi N_hat + cos psi E_hat`` is unnegated, with ``psi`` the
    position angle of the beam-frame zenith; :meth:`BeamSystem.evaluate_jones`
    applies that ``R(psi(s))`` per direction.  The mixed sign is structurally
    necessary rather than accidental: ``N_hat x E_hat = -r_hat`` while
    ``e_theta x e_az_uv = +r_hat``, so the two frames carry opposite handedness
    and a proper rotation cannot deliver a common-sign copy of one from the
    other.

    ``M`` is constant, orthogonal with ``M^T M = I_2``, **antisymmetric** with
    ``M^T = -M``, and proper with ``det M = +1``, so it preserves total field
    power exactly, introduces no reflection into the chain, and leaves every
    complex phase in ``data``.  Ludwig's third definition (A. C. Ludwig, *The
    definition of cross polarization*, IEEE Trans. Antennas Propag. 21, 116,
    1973) survives as diagnostic and oracle language only: the chain-basis to
    Ludwig-3 map is the proper rotation
    ``S(phi) = [[-cos phi, -sin phi], [sin phi, -cos phi]]``.
    """
    return _CHAIN_CONVERSION


def _zenith_spin_rotation(  # pyright: ignore[reportUnusedFunction]
    angle_rad: np.ndarray,
) -> np.ndarray:
    """Return the zenith rotation ``R(x)``.

    ``R(x) = [[cos x, sin x], [-sin x, cos x]]``.  The frozen zenith predicate
    is ``J(az_uv) = J(az_ref) R(az_uv - az_ref)``, equivalently that
    ``J(az_uv) R(az_uv)^T`` is constant across the degenerate ``za = 0`` row.
    The sense is tied to the conversion's orientation: under a ``det = -1``
    conversion it would reverse to ``R(-x)``, which is one more reason the sign
    of ``M`` is not a matter of taste.
    """
    angle = np.asarray(angle_rad, dtype=np.float64)
    matrix = np.empty(angle.shape + (2, 2), dtype=np.float64)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    matrix[..., 0, 0] = cosine
    matrix[..., 0, 1] = sine
    matrix[..., 1, 0] = -sine
    matrix[..., 1, 1] = cosine
    return matrix


def _celestial_pole_in_beam_frame(
    latitude_rad: float,
    frame: ResolvedBodyFrame | None,
) -> tuple[float, float, float]:
    """Return the site's apparent celestial pole in one antenna's body frame.

    The pole is ``p = (0, cos lat, sin lat)`` in topocentric
    ``(East, North, Up)`` -- the same pole the direction batch's inverse
    horizontal transform and the ``P`` term's parallactic angle are defined
    against, and the pole of the operational ``(North, East)`` basis the solvers
    transport catalogue polarization into.  With a body frame it is mapped by
    exactly the rotation :func:`_rotate_into_beam_frame` applies to every
    direction, so a direction and the pole are expressed in one frame.
    """
    cos_latitude = math.cos(latitude_rad)
    sin_latitude = math.sin(latitude_rad)
    if frame is None:
        return (0.0, cos_latitude, sin_latitude)
    return frame.vector_in_body((0.0, cos_latitude, sin_latitude))


def _celestial_to_beam_tangent_angle(
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    pole: tuple[float, float, float],
) -> np.ndarray:
    """Return the position angle of the beam-frame zenith seen from each direction.

    For a beam-frame direction ``s = (cos a sin A, cos a cos A, sin a)`` and the
    celestial pole ``p = (p_E, p_N, p_U)`` in the same frame, the sky's unit
    North tangent is ``N ~ p - (p.s) s`` and East is ``E = N x s``.  The
    beam-frame pair the full-efield conversion delivers is
    ``(t_0, t_1) = (-e_theta', +e_az_uv')``, where ``t_0`` points from ``s``
    toward the beam-frame zenith ``b``.  Both pairs carry the same handedness
    (``N x E = t_0 x t_1 = -s``), so ``t_c . (N, E)`` is the proper rotation
    ``R(psi)`` with ``psi = atan2(b . E, b . N)``, which expands to::

        psi = atan2(p_E cos A - p_N sin A,
                    p_U cos a - sin a (p_E sin A + p_N cos A))

    after the common positive factor ``cos a`` is cancelled.  Without a
    pointing offset this is the parallactic angle (the position angle of the
    zenith, North through East).  The cancelled form is what keeps the composed
    response single valued through the beam-frame zenith: there ``psi`` tends
    to ``A + pi - atan2(p_E, p_N)``, linear in ``A`` with unit slope, which
    exactly cancels the de-spin law ``J(az_uv) = J(az_ref) R(az_uv - az_ref)``
    with ``az_uv = pi/2 - A``.  The two arguments vanish together only at the
    celestial pole itself, where Stokes ``Q`` and ``U`` are undefined.
    """
    pole_east, pole_north, pole_up = pole
    altitude = np.asarray(altitude_rad, dtype=np.float64)
    azimuth = np.asarray(azimuth_rad, dtype=np.float64)
    sin_azimuth = np.sin(azimuth)
    cos_azimuth = np.cos(azimuth)
    return np.arctan2(
        pole_east * cos_azimuth - pole_north * sin_azimuth,
        pole_up * np.cos(altitude)
        - np.sin(altitude) * (pole_east * sin_azimuth + pole_north * cos_azimuth),
    )


def _tangent_rotation(angle_rad: np.ndarray) -> np.ndarray:
    """Return ``R(x) = [[cos x, sin x], [-sin x, cos x]]`` per angle, binary64."""
    angle = np.asarray(angle_rad, dtype=np.float64)
    matrix = np.empty(angle.shape + (2, 2), dtype=np.float64)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    matrix[..., 0, 0] = cosine
    matrix[..., 0, 1] = sine
    matrix[..., 1, 0] = -sine
    matrix[..., 1, 1] = cosine
    return matrix


def _converted_native_jones(components: np.ndarray) -> np.ndarray:
    """Return ``J_native[..., f, c] = sum_a data[a, f, ...] M[a, c]``.

    The sum has no conjugation and no implicit transpose anywhere, and no
    intermediate composed basis: the stored
    basis-vector array contributes no factor, because item 10 requires it to be
    the native identity and ``UVBeam._prepare_basis_vector_array`` discards it
    and rebuilds that identity per interpolation point in any case.

    ``components`` is indexed ``[vector_axis, feed, ...point axes]``.
    """
    return np.einsum(
        "af...,ac->...fc",
        np.asarray(components, dtype=np.complex128),
        _CHAIN_CONVERSION,
        optimize=True,
    )


def _despun_components(  # pyright: ignore[reportUnusedFunction]
    components: np.ndarray, azimuth_rad: np.ndarray
) -> np.ndarray:
    """Return native components in the basis that does not turn with azimuth.

    The ``(azimuth, zenith-angle)`` pair turns once per turn of the azimuth
    coordinate, so near the zenith even a uniform field varies as ``cos`` and
    ``sin`` of it, and an interpolator errs in proportion to the field itself.
    ``K = J R(az_uv)^T`` removes that turn: it is the quantity the load-time
    zenith predicate requires to be constant over the ``za = 0`` row, and it is
    what the evaluator interpolates.  ``M`` is itself the rotation
    ``R(pi/2)``, so it commutes with ``R`` and the de-spin acts on the stored
    components directly.

    ``components`` is indexed ``[vector_axis, feed, ..., azimuth]``.
    """
    azimuth = np.asarray(azimuth_rad, dtype=np.float64)
    cosine = np.cos(azimuth)
    sine = np.sin(azimuth)
    return np.stack(
        [
            cosine * components[0] + sine * components[1],
            cosine * components[1] - sine * components[0],
        ]
    )


def _respun_native_jones(matrices: np.ndarray, azimuth_rad: np.ndarray) -> np.ndarray:
    """Return ``J = K R(az_uv)``, the inverse of :func:`_despun_components`."""
    cosine = np.cos(azimuth_rad)[:, None]
    sine = np.sin(azimuth_rad)[:, None]
    return np.stack(
        [
            cosine * matrices[..., 0] - sine * matrices[..., 1],
            sine * matrices[..., 0] + cosine * matrices[..., 1],
        ],
        axis=-1,
    )


#: Spline degree of each angular interpolation, the same along both axes.
_ANGULAR_SPLINE_DEGREE: Mapping[str, int] = MappingProxyType(
    {"bilinear": 1, "bicubic": 3}
)


def _angular_spline_options(angular_interpolation: str) -> dict[str, int]:
    """Return the ``RectBivariateSpline`` options of one angular interpolation.

    ``s = 0`` makes either spline pass through every stored sample.
    """
    degree = _ANGULAR_SPLINE_DEGREE[angular_interpolation]
    return {"kx": degree, "ky": degree, "s": 0}


def _bicubic_operator_ceiling(
    matrices: np.ndarray,
    *,
    azimuth_rad: np.ndarray,
    zenith_angle_rad: np.ndarray,
) -> float:
    """Return a bound on the operator norm of a bicubic spline of matrices.

    A cubic spline can exceed its nodes between them, so the node maximum is
    not a bound.  Its B-spline basis is nonnegative and sums to one, so every
    value is a convex combination of the spline's *coefficient* matrices, and
    the operator norm is convex.  The spline is the one pyuvdata evaluates: the
    azimuth axis is continued by three samples on each side.  Only coefficients
    whose support reaches the visible hemisphere are counted.

    ``matrices`` is indexed ``[zenith angle, azimuth, row, column]``.
    """
    spline_type: Any = importlib.import_module("scipy.interpolate").RectBivariateSpline
    options = _angular_spline_options("bicubic")
    rows = zenith_angle_rad.size
    step = float(azimuth_rad[1] - azimuth_rad[0])
    steps = step * np.arange(1, 4)
    azimuth = np.concatenate(
        [azimuth_rad[0] - steps[::-1], azimuth_rad, azimuth_rad[-1] + steps]
    )
    extended = np.asarray(
        np.concatenate([matrices[:, -3:], matrices, matrices[:, :3]], axis=1),
        dtype=np.complex128,
    )
    coefficients = np.empty(extended.shape, dtype=np.complex128)
    reaches_visible = np.ones(rows, dtype=np.bool_)
    for index in np.ndindex(extended.shape[2:]):
        samples = extended[(..., *index)]
        real: Any = spline_type(zenith_angle_rad, azimuth, np.real(samples), **options)
        imag: Any = spline_type(zenith_angle_rad, azimuth, np.imag(samples), **options)
        coefficients[(..., *index)] = (
            real.get_coeffs() + 1j * imag.get_coeffs()
        ).reshape(samples.shape)
        # Coefficient ``i`` acts from knot ``i`` on.
        reaches_visible = np.asarray(real.get_knots()[0])[:rows] <= np.pi / 2.0
    visible = coefficients[reaches_visible]
    return float(np.max(np.linalg.norm(visible, ord=2, axis=(-2, -1))))


def _rows_to_horizon(values: np.ndarray, zenith_angle_rad: np.ndarray) -> np.ndarray:
    """Return the nodes whose convex hull holds a bilinear visible hemisphere.

    ``values`` is indexed ``[zenith angle, ...]``.  A grid may put the horizon
    between two rows, and the visible part of that cell then takes a share of
    the row below.  Cut there, the cell is still bilinear, so its corners are
    the last row above the horizon and the interpolated row on it.
    """
    horizon = np.pi / 2.0
    above = int(np.count_nonzero(zenith_angle_rad < horizon))
    if above == zenith_angle_rad.size:
        return values
    upper = float(zenith_angle_rad[above])
    lower = float(zenith_angle_rad[above - 1])
    share = (horizon - lower) / (upper - lower)
    on_horizon = values[above - 1] * (1.0 - share) + values[above] * share
    return np.concatenate([values[:above], on_horizon[None]])


def _similarity_norm_ceiling(receptor: np.ndarray) -> float:
    """Return the largest ``||C^-1 D C||_2`` over diagonal ``D``, ``|D| <= 1``.

    Scaling a row of ``C`` commutes with ``D`` and changes nothing, so take unit
    rows with inner product ``c``.  Convexity puts the maximum on ``|d| = 1``,
    where ``D = diag(1, -1)`` up to a phase is the worst case: ``C^-1 D C`` is
    then a reflection of norm ``(1 + c) / |det C| = cond(C)``.  Orthogonal rows
    give ``1``.
    """
    matrix = np.asarray(receptor, dtype=np.complex128)
    rows = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    overlap = float(np.abs(np.sum(np.conj(rows[0]) * rows[1])))
    determinant = float(abs(rows[0, 0] * rows[1, 1] - rows[0, 1] * rows[1, 0]))
    return (1.0 + overlap) / determinant


@dataclass(frozen=True, slots=True)
class _EfieldReceptorExpectation:
    """One assigned antenna's resolved receptor, as items 5-7 compare it."""

    antenna_id: AntennaId
    basis: str
    feed_rotation_rad: float
    feed_array: tuple[str, ...]
    feed_angle_rad: tuple[float, ...]
    single_feed: ResolvedSingleFeed | None = None


@dataclass(frozen=True, slots=True)
class _EfieldPlan:
    """One antenna's full-efield receptor factorization, resolved once.

    The receptor half is read from the resolved receptor set the ``C`` term
    itself comes from, so the ``C`` inside ``E`` and the chain's ``C`` cannot
    disagree.

    ``celestial_pole_beam_frame`` is the apparent celestial pole of the site,
    ``(0, cos lat, sin lat)`` in topocentric ``(East, North, Up)``, expressed in
    this antenna's own beam frame (used unless the caller passes the pole its
    sky basis is built on) -- the identity mapping without a pointing
    offset, and ``R^T p`` with one -- so that the per-direction rotation from
    the sky's ``(North, East)`` tangent basis into the beam-frame tangent pair
    is a closed form in the beam-frame direction alone.
    """

    normalization: str
    accepted_subset_version: str
    receptor_basis: str
    feed_rotation_rad: float
    celestial_pole_beam_frame: tuple[float, float, float]
    single_feed: ResolvedSingleFeed | None = None


class _UVBeamLike(Protocol):
    """Structural subset of UVBeam privately consumed by the loader."""

    data_array: NDArray[np.complexfloating[Any, Any]]
    basis_vector_array: NDArray[np.floating[Any]]
    freq_array: NDArray[np.floating[Any]]
    axis1_array: NDArray[np.floating[Any]]
    axis2_array: NDArray[np.floating[Any]]

    def interp(self, **kwargs: Any) -> object: ...


class _UVBeamLoaderProtocol(Protocol):
    """Private injectable reader boundary for one complete BeamFITS file."""

    def read(self, path: Path) -> _UVBeamLike: ...


class _ProductionUVBeamLoader:
    """Lazy pyuvdata 3.2.1 reader used only at the actual load boundary."""

    __slots__ = ()

    def read(self, path: Path) -> _UVBeamLike:
        try:
            module = importlib.import_module("pyuvdata")
        except (ImportError, ModuleNotFoundError) as exc:
            raise BeamDependencyError(
                "BeamFITS loading requires pyuvdata 3.2.1; install the pinned "
                "RadioSim dependency and retry."
            ) from exc
        beam = module.UVBeam()
        result = beam.read_beamfits(path)
        if result is not None:
            raise BeamFileReadError(
                f"BeamFITS {path}: UVBeam.read_beamfits returned {result!r}; "
                "RadioSim requires the pinned pyuvdata 3.2.1 mutating-None contract."
            )
        return beam


class _BeamEvaluator(Protocol):
    """Private evaluator contract shared by later canonical beam runtimes."""

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> NDArray[np.complexfloating[Any, Any]]: ...

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float: ...

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return an upper bound on the norm of every matrix it can return."""
        ...


def _frame_payload(frame: ResolvedBodyFrame) -> dict[str, Any]:
    """Return the response-identity payload of one antenna's body frame."""
    if frame.kind == "azimuth_tilt":
        return {
            "body_frame": "azimuth_tilt",
            "azimuth_offset_rad": frame.azimuth_shift_rad,
            "elevation_offset_rad": frame.tilt_rad,
        }
    return {
        "body_frame": "polar_axis",
        "hour_angle_rad": frame.hour_angle_rad,
        "declination_rad": frame.declination_rad,
    }


def _response_key(
    handler_id: str,
    pointing: ResolvedBodyFrame | None,
    surface_error: ResolvedSurfaceError | None,
    squint_plan: _SquintPlan | None = None,
    efield_plan: _EfieldPlan | None = None,
) -> str:
    """Return the key two antennas share iff their responses are identical.

    It is the ``handler_id`` itself whenever the antenna carries no mount
    physics, which keeps the plain solver cache behaviour, and its
    keys, unchanged by construction.

    The response identity is widened exactly when squint is present, and the receptor half is part of it
    because ``E = C^dagger D_b C`` differs between two antennas that share a
    handler and a squint record but not a receptor.  It is widened the
    same way for the full-efield subset, where ``E = C^dagger J_native R(psi)``
    differs between two antennas that share one handler and one file but not one
    receptor; the file's own content identity is already inside ``handler_id``,
    which embeds the handler scientific fingerprint, so it is not repeated. An
    antenna with neither produces the plain key.
    """
    if (
        pointing is None
        and surface_error is None
        and squint_plan is None
        and efield_plan is None
    ):
        return handler_id
    payload: dict[str, Any] = {
        "kind": "beam_response_key",
        "handler_id": handler_id,
        "pointing": None if pointing is None else _frame_payload(pointing),
        "surface_error": (
            None
            if surface_error is None
            else {"rms_surface_error_m": surface_error.rms_surface_error_m}
        ),
    }
    if squint_plan is not None:
        squint = squint_plan.squint
        squint_payload: dict[str, Any] = {
            "reference_frequency_hz": squint.reference_frequency_hz,
            "per_feed_offset_deg_at_reference": (
                squint.per_feed_offset_deg_at_reference
            ),
            "mechanical_feed_position_angle_deg": (
                squint.mechanical_feed_position_angle_deg
            ),
            "positive_native_feed": squint.positive_native_feed,
            "mount_type": squint.mount_type,
            "receptor_basis": squint_plan.receptor_basis,
            # NaN for a receptor tabulated against frequency, whose angles are
            # in the geometry payload below.
            "feed_rotation_rad": (
                None
                if math.isnan(squint_plan.feed_rotation_rad)
                else squint_plan.feed_rotation_rad
            ),
        }
        # The composed response reads the whole receptor, not only the two
        # fields an ideal pair is described by, so a general pair's ellipses
        # and a single feed's label and ellipse are part of the identity.
        # Present only when set: an ideal pair keeps its key.
        if squint_plan.feed_pair is not None:
            squint_payload["feed_pair"] = squint_plan.feed_pair.to_payload()
        if squint_plan.single_feed is not None:
            squint_payload["single_feed"] = squint_plan.single_feed.to_payload()
        payload["squint"] = squint_payload
    if efield_plan is not None:
        efield_payload: dict[str, Any] = {
            "normalization": efield_plan.normalization,
            "accepted_subset_version": efield_plan.accepted_subset_version,
            "receptor_basis": efield_plan.receptor_basis,
            "feed_rotation_rad": efield_plan.feed_rotation_rad,
        }
        if efield_plan.single_feed is not None:
            efield_payload["single_feed"] = efield_plan.single_feed.to_payload()
        payload["efield"] = efield_payload
    digest = _canonical_digest(payload)
    return f"{handler_id}+{digest[:16]}"


class _BeamSystemRuntime:
    """Unpublished evaluator lookup owned by exactly one BeamSystem."""

    __slots__ = (
        "efield_by_antenna",
        "evaluator_by_handler_id",
        "handler_id_by_antenna",
        "frame_by_antenna",
        "response_key_by_antenna",
        "ruze_diagnostic_by_antenna",
        "squint_by_antenna",
        "surface_error_by_antenna",
    )
    evaluator_by_handler_id: Mapping[str, _BeamEvaluator]
    handler_id_by_antenna: Mapping[AntennaId, str]
    frame_by_antenna: Mapping[AntennaId, ResolvedBodyFrame]
    surface_error_by_antenna: Mapping[AntennaId, ResolvedSurfaceError]
    ruze_diagnostic_by_antenna: Mapping[AntennaId, _RuzeDiagnosticPlan]
    squint_by_antenna: Mapping[AntennaId, _SquintPlan]
    efield_by_antenna: Mapping[AntennaId, _EfieldPlan]
    response_key_by_antenna: Mapping[AntennaId, str]

    def __init__(
        self,
        *,
        evaluator_by_handler_id: dict[str, _BeamEvaluator],
        handler_id_by_antenna: dict[AntennaId, str],
        frame_by_antenna: dict[AntennaId, ResolvedBodyFrame],
        surface_error_by_antenna: dict[AntennaId, ResolvedSurfaceError],
        ruze_diagnostic_by_antenna: dict[AntennaId, _RuzeDiagnosticPlan],
        squint_by_antenna: dict[AntennaId, _SquintPlan] | None = None,
        efield_by_antenna: dict[AntennaId, _EfieldPlan] | None = None,
    ) -> None:
        # Absent squint is the default runtime, so the new map
        # defaults to empty rather than making every construction site pass one.
        squint_plans: dict[AntennaId, _SquintPlan] = dict(squint_by_antenna or {})
        efield_plans: dict[AntennaId, _EfieldPlan] = dict(efield_by_antenna or {})
        object.__setattr__(
            self,
            "evaluator_by_handler_id",
            MappingProxyType(dict(evaluator_by_handler_id)),
        )
        object.__setattr__(
            self,
            "handler_id_by_antenna",
            MappingProxyType(dict(handler_id_by_antenna)),
        )
        object.__setattr__(
            self,
            "frame_by_antenna",
            MappingProxyType(dict(frame_by_antenna)),
        )
        object.__setattr__(
            self,
            "surface_error_by_antenna",
            MappingProxyType(dict(surface_error_by_antenna)),
        )
        object.__setattr__(
            self,
            "ruze_diagnostic_by_antenna",
            MappingProxyType(dict(ruze_diagnostic_by_antenna)),
        )
        object.__setattr__(
            self,
            "squint_by_antenna",
            MappingProxyType(squint_plans),
        )
        object.__setattr__(
            self,
            "efield_by_antenna",
            MappingProxyType(efield_plans),
        )
        object.__setattr__(
            self,
            "response_key_by_antenna",
            MappingProxyType(
                {
                    antenna_id: _response_key(
                        handler_id,
                        frame_by_antenna.get(antenna_id),
                        surface_error_by_antenna.get(antenna_id),
                        squint_plans.get(antenna_id),
                        efield_plans.get(antenna_id),
                    )
                    for antenna_id, handler_id in handler_id_by_antenna.items()
                }
            ),
        )

    @override
    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("BeamSystem runtime attributes are immutable")


@dataclass(frozen=True, slots=True)
class _RuzeDiagnosticPlan:
    """Everything one antenna's Ruze power diagnostic needs, resolved once."""

    aperture: ApertureSpecification
    rms_surface_error_m: float
    correlation_length_m: float
    real_dtype: np.dtype[Any]
    complex_dtype: np.dtype[Any]


def _require_exact_finite_float(value: Any, field_name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise NonFiniteBeamResponseError(
            f"{field_name} must be an exact finite Python float; observed {value!r}."
        )
    return value


def _is_intrinsic_frequency(frequencies_hz: np.ndarray, target_hz: float) -> bool:
    return bool(
        np.min(np.abs(frequencies_hz - target_hz)) < _FREQUENCY_MATCH_TOLERANCE_HZ
    )


def _preflight_frequency(
    *,
    frequencies_hz: np.ndarray,
    target_hz: float,
    interpolation_kind: str,
    identity: str,
) -> None:
    if target_hz <= 0.0:
        raise BeamFrequencyDomainError(
            f"{identity}: frequency_hz={target_hz!r} must be finite and positive."
        )
    minimum = float(frequencies_hz[0])
    maximum = float(frequencies_hz[-1])
    if target_hz < minimum or target_hz > maximum:
        raise BeamFrequencyDomainError(
            f"{identity}: frequency_hz={target_hz!r} is outside the closed loaded "
            f"interval [{minimum!r}, {maximum!r}] Hz; select an in-domain channel."
        )
    if _is_intrinsic_frequency(frequencies_hz, target_hz):
        return
    required = 2 if interpolation_kind == "linear" else 4
    if frequencies_hz.size < required:
        raise BeamFrequencyDomainError(
            f"{identity}: {interpolation_kind} interpolation at "
            f"frequency_hz={target_hz!r} requires at least {required} intrinsic "
            f"channels; the BeamFITS source has {frequencies_hz.size}."
        )


def _validated_direction_arrays(
    identity: str,
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the accepted binary64 direction pair, or raise the typed failure."""
    if type(altitude_rad) is not np.ndarray or type(azimuth_rad) is not np.ndarray:
        raise BeamAngularDomainError(
            f"{identity}: altitude_rad and azimuth_rad must be "
            "one-dimensional NumPy arrays."
        )
    if altitude_rad.ndim != 1 or azimuth_rad.ndim != 1:
        raise BeamAngularDomainError(
            f"{identity}: altitude_rad and azimuth_rad must be "
            "one-dimensional NumPy arrays."
        )
    if altitude_rad.shape != azimuth_rad.shape:
        raise BeamAngularDomainError(
            f"{identity}: altitude_rad shape {altitude_rad.shape!r} and "
            f"azimuth_rad shape {azimuth_rad.shape!r} must match."
        )
    try:
        if altitude_rad.dtype.kind not in "fiu" or azimuth_rad.dtype.kind not in "fiu":
            raise TypeError("direction arrays must have real numeric dtypes")
        altitude_values = np.asarray(altitude_rad, dtype=np.float64)
        azimuth_values = np.asarray(azimuth_rad, dtype=np.float64)
        finite = bool(
            np.all(np.isfinite(altitude_values)) and np.all(np.isfinite(azimuth_values))
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise BeamAngularDomainError(
            f"{identity}: direction arrays must contain real numeric radian values."
        ) from exc
    if not finite:
        raise NonFiniteBeamResponseError(
            f"{identity}: direction coordinates must be finite."
        )
    if np.any(altitude_values < -np.pi / 2.0) or np.any(altitude_values > np.pi / 2.0):
        raise BeamAngularDomainError(
            f"{identity}: altitude values must lie inside the closed "
            "interval [-pi/2, pi/2] radians; horizon and zenith are included."
        )
    return altitude_values, azimuth_values


class _UVBeamScalarEvaluator:  # pyright: ignore[reportUnusedClass]
    """Private owned, locked evaluator for the accepted scalar ``e I2`` subset."""

    __slots__ = (
        "_angular_interpolation",
        "_beam",
        "_ceiling_by_frequency",
        "_feature_scale_rad",
        "_frequency_interpolation",
        "_frequencies_hz",
        "_identity",
        "_lock",
        "_result_dtype",
        "_scalar_atol",
        "_scalar_rtol",
    )

    def __init__(
        self,
        *,
        beam: _UVBeamLike,
        identity: str,
        angular_interpolation: str,
        frequency_interpolation: str,
        frequencies_hz: np.ndarray,
        scalar_absolute_tolerance: float,
        scalar_relative_tolerance: float,
        feature_scale_rad: float,
        result_dtype: np.dtype[Any],
    ) -> None:
        self._beam = beam
        self._identity = identity
        self._angular_interpolation = angular_interpolation
        self._frequency_interpolation = frequency_interpolation
        self._frequencies_hz = np.array(
            frequencies_hz,
            dtype=np.float64,
            copy=True,
            order="C",
        )
        self._frequencies_hz.setflags(write=False)
        self._scalar_atol = scalar_absolute_tolerance
        self._scalar_rtol = scalar_relative_tolerance
        self._feature_scale_rad = feature_scale_rad
        self._result_dtype = np.dtype(result_dtype)
        self._lock = threading.RLock()
        self._ceiling_by_frequency: dict[float, float] = {}

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        """Return the fixed native-grid representation scale for an in-domain Hz."""
        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )
        return self._feature_scale_rad

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        """Evaluate owned read-only Jones matrices in RadioSim coordinates."""
        altitude_values, azimuth_values = _validated_direction_arrays(
            self._identity,
            altitude_rad,
            azimuth_rad,
        )

        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _ = _require_exact_finite_float(time_mjd, "time_mjd")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )

        count = altitude_rad.size
        output = np.zeros((count, 2, 2), dtype=np.complex128)
        visible = altitude_values >= 0.0
        if np.any(visible):
            visible_altitude = altitude_values[visible]
            visible_azimuth = azimuth_values[visible]
            azimuth_uv = (np.pi / 2.0 - visible_azimuth) % (2.0 * np.pi)
            zenith_angle = np.pi / 2.0 - visible_altitude
            try:
                with self._lock:
                    interpolated = self._beam.interp(
                        az_array=azimuth_uv,
                        za_array=zenith_angle,
                        interpolation_function="az_za_simple",
                        freq_array=np.array([target], dtype=np.float64),
                        freq_interp_kind=self._frequency_interpolation,
                        freq_interp_tol=_FREQUENCY_MATCH_TOLERANCE_HZ,
                        return_basis_vector=False,
                        spline_opts=_angular_spline_options(
                            self._angular_interpolation
                        ),
                    )
            except ValueError as exc:
                message = str(exc).lower()
                error_type = (
                    BeamFrequencyDomainError
                    if "freq" in message
                    else BeamAngularDomainError
                )
                raise error_type(
                    f"{self._identity}: pyuvdata rejected an already preflighted "
                    "interpolation domain; verify the BeamFITS native axes."
                ) from exc
            except Exception as exc:
                raise BeamEvaluationError(
                    f"{self._identity}: pyuvdata interpolation failed after RadioSim "
                    "domain preflight; inspect the chained dependency failure."
                ) from exc
            if type(interpolated) is not tuple:
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: UVBeam.interp must return exact "
                    "(data, None); the installed dependency contract is unsupported."
                )
            interpolation_tuple = cast(tuple[object, ...], interpolated)
            if len(interpolation_tuple) != 2:
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: UVBeam.interp must return exact "
                    "(data, None); the installed dependency contract is unsupported."
                )
            data, basis = interpolation_tuple
            if basis is not None:
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: UVBeam.interp returned a basis despite "
                    "return_basis_vector=False; the installed dependency contract "
                    "is unsupported."
                )
            if not isinstance(data, np.ndarray):
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: UVBeam.interp data must be a NumPy array."
                )
            data_array = cast(np.ndarray[Any, Any], data)
            if data_array.dtype != np.dtype(np.complex128):
                raise UnsupportedBeamPrecisionError(
                    f"{self._identity}: UVBeam.interp returned dtype "
                    f"{data_array.dtype.name!r}; the pinned contract requires "
                    "complex128 before the final RadioSim precision cast."
                )
            expected_shape = (2, 2, 1, int(np.count_nonzero(visible)))
            if data_array.shape != expected_shape:
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: interpolated E-field shape "
                    f"{data_array.shape!r} is unsupported; expected "
                    f"{expected_shape!r}."
                )
            if not np.all(np.isfinite(data_array)):
                raise NonFiniteBeamResponseError(
                    f"{self._identity}: interpolated E-field contains NaN or Inf."
                )
            jones = np.transpose(
                np.asarray(data_array[:, :, 0, :], dtype=np.complex128),
                (2, 1, 0),
            )
            matrix_scale = np.max(np.abs(jones), axis=(1, 2))
            bound = self._scalar_atol + self._scalar_rtol * matrix_scale
            if np.any(np.abs(jones[:, 0, 1]) > bound) or np.any(
                np.abs(jones[:, 1, 0]) > bound
            ):
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: interpolated Jones response contains "
                    "cross-polar terms; RadioSim accepts only scalar e I2 response."
                )
            if np.any(np.abs(jones[:, 0, 0] - jones[:, 1, 1]) > bound):
                raise UnsupportedBeamBasisError(
                    f"{self._identity}: interpolated X/Y diagonal responses differ; "
                    "RadioSim accepts only scalar e I2 response."
                )
            scalar = jones[:, 0, 0]
            canonical = np.zeros_like(jones)
            canonical[:, 0, 0] = scalar
            canonical[:, 1, 1] = scalar
            output[visible] = canonical

        result = np.array(output, dtype=self._result_dtype, copy=True, order="C")
        result.setflags(write=False)
        return result

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return a bound on ``|e|`` over the visible hemisphere.

        The file's unit peak holds in its stored channels and on its rows above
        the horizon.  Cubic frequency interpolation can exceed it between
        channels, so the nodes are first interpolated to the requested
        frequency, exactly as an evaluation does.  Under ``bilinear`` every
        response is then a convex combination of those nodes
        (:func:`_rows_to_horizon`) and the bound is attained; a ``bicubic``
        spline can exceed its nodes too and is bounded by its coefficients
        (:func:`_bicubic_operator_ceiling`).
        """
        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )
        with self._lock:
            known = self._ceiling_by_frequency.get(target)
            if known is not None:
                return known
            interpolated = self._beam.interp(
                az_array=None,
                za_array=None,
                interpolation_function="az_za_simple",
                freq_array=np.array([target], dtype=np.float64),
                freq_interp_kind=self._frequency_interpolation,
                freq_interp_tol=_FREQUENCY_MATCH_TOLERANCE_HZ,
                return_basis_vector=False,
            )
            nodes = np.asarray(cast(tuple[Any, ...], interpolated)[0])[0, 0, 0]
            zenith = np.asarray(self._beam.axis2_array, dtype=np.float64)
            if self._angular_interpolation == "bicubic":
                ceiling = _bicubic_operator_ceiling(
                    nodes[..., None, None],
                    azimuth_rad=np.asarray(self._beam.axis1_array, dtype=np.float64),
                    zenith_angle_rad=zenith,
                )
            else:
                ceiling = float(np.max(np.abs(_rows_to_horizon(nodes, zenith))))
            self._ceiling_by_frequency[target] = ceiling
            return ceiling


class _UVBeamEfieldEvaluator:  # pyright: ignore[reportUnusedClass]
    """Private owned, locked evaluator for the full-efield subset.

    ``beam`` holds the file's components in the non-spinning basis of
    :func:`_despun_components`, where the field next to the zenith is smooth in
    azimuth.  The interpolated components are converted by the frozen
    constant real orthogonal ``M`` of :func:`chain_conversion` into the
    beam-frame sky tangent pair -- the mixed-sign ``(-e_theta, +e_az_uv)`` --
    and the turn ``R(az_uv)`` is then put back at the requested azimuth,
    giving the complete matrix ``J_native`` that maps the incident tangent field
    into the file's native feed voltages.  At a stored node the two turns cancel
    to rounding.  The sky-to-beam
    frame change ``R(psi(s))`` and the receptor factorization
    ``E = C^dagger J_native R(psi(s))`` are the beam runtime's, applied in
    :meth:`BeamSystem.evaluate_jones`, so this evaluator publishes
    ``J_native`` itself.

    The returned basis vectors are requested in order to be **verified**, never
    composed: ``UVBeam._prepare_basis_vector_array`` builds them from
    ``numpy.ones`` and ``numpy.zeros``, and item 10 has already rejected any
    stored basis that is not itself that identity, so a returned array which is
    not the identity means the pinned dependency contract has changed beneath
    RadioSim and is an internal failure rather than a file rejection.
    """

    __slots__ = (
        "_angular_interpolation",
        "_beam",
        "_ceiling_by_frequency",
        "_feature_scale_rad",
        "_frequency_interpolation",
        "_frequencies_hz",
        "_identity",
        "_lock",
        "_result_dtype",
    )

    def __init__(
        self,
        *,
        beam: _UVBeamLike,
        identity: str,
        angular_interpolation: str,
        frequency_interpolation: str,
        frequencies_hz: np.ndarray,
        feature_scale_rad: float,
        result_dtype: np.dtype[Any],
    ) -> None:
        self._beam = beam
        self._identity = identity
        self._angular_interpolation = angular_interpolation
        self._frequency_interpolation = frequency_interpolation
        self._frequencies_hz = np.array(
            frequencies_hz,
            dtype=np.float64,
            copy=True,
            order="C",
        )
        self._frequencies_hz.setflags(write=False)
        self._feature_scale_rad = feature_scale_rad
        self._result_dtype = np.dtype(result_dtype)
        self._lock = threading.RLock()
        self._ceiling_by_frequency: dict[float, float] = {}

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        """Return the fixed native-grid representation scale for an in-domain Hz."""
        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )
        return self._feature_scale_rad

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        """Return owned read-only ``J_native`` matrices in RadioSim coordinates."""
        altitude_values, azimuth_values = _validated_direction_arrays(
            self._identity,
            altitude_rad,
            azimuth_rad,
        )

        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _ = _require_exact_finite_float(time_mjd, "time_mjd")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )

        count = altitude_rad.size
        output = np.zeros((count, 2, 2), dtype=np.complex128)
        visible = altitude_values >= 0.0
        if np.any(visible):
            zenith_angle = np.pi / 2.0 - altitude_values[visible]
            azimuth_uv = (np.pi / 2.0 - azimuth_values[visible]) % (2.0 * np.pi)
            # The interpolated matrix is ``K = J R(az_uv)^T``, which load has
            # required to be constant over the degenerate ``za = 0`` row, so the
            # zenith is read from the stored node ``az_uv = 0`` (item 9 requires
            # a zero-origin azimuth axis) and not across the row's rounding.
            # The turn put back below is the zenith law
            # ``J(az_uv) = J(az_ref) R(az_uv - az_ref)``, which delivers the
            # ``az_radiosim = 0`` member, whose chain pair is exactly
            # ``-(N_hat, E_hat)``.
            at_zenith = zenith_angle == 0.0
            sampled_azimuth_uv = np.where(at_zenith, 0.0, azimuth_uv)
            data_array, basis_array = self._interpolate(
                azimuth_uv=sampled_azimuth_uv,
                zenith_angle=zenith_angle,
                target_hz=target,
                point_count=int(np.count_nonzero(visible)),
            )
            self._require_returned_identity(basis_array)
            output[visible] = _respun_native_jones(
                _converted_native_jones(data_array[:, :, 0, :]),
                azimuth_uv,
            )

        result = np.array(output, dtype=self._result_dtype, copy=True, order="C")
        result.setflags(write=False)
        return result

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return a bound on the ``J_native`` operator norm above the horizon.

        The turn ``R(az_uv)`` is orthogonal, so ``K`` and ``J_native`` have the
        same norm.  The frequency interpolation is linear in the stored values
        and commutes with the angular one.  Under ``bilinear`` every
        interpolated ``K`` is a convex combination of the node matrices at that
        frequency.  The operator norm is convex, so its value at the nodes
        bounds it.  The nodes are the rows above the horizon and the row
        interpolated onto it, which takes its share of a first row below when
        the grid has none at the horizon.  A ``bicubic`` spline can exceed its
        nodes and is bounded by its coefficients instead
        (:func:`_bicubic_operator_ceiling`).
        """
        target = _require_exact_finite_float(frequency_hz, "frequency_hz")
        _preflight_frequency(
            frequencies_hz=self._frequencies_hz,
            target_hz=target,
            interpolation_kind=self._frequency_interpolation,
            identity=self._identity,
        )
        with self._lock:
            known = self._ceiling_by_frequency.get(target)
            if known is None:
                known = self._derived_operator_ceiling(target)
                self._ceiling_by_frequency[target] = known
            return known

    def _derived_operator_ceiling(self, target: float) -> float:
        azimuth = np.asarray(self._beam.axis1_array, dtype=np.float64)
        zenith = np.asarray(self._beam.axis2_array, dtype=np.float64)
        bicubic = self._angular_interpolation == "bicubic"
        if not bicubic and zenith[-1] >= np.pi / 2.0:
            zenith = np.append(zenith[zenith < np.pi / 2.0], np.pi / 2.0)
        grid_azimuth, grid_zenith = np.meshgrid(azimuth, zenith, indexing="xy")
        data_array, basis_array = self._interpolate(
            azimuth_uv=grid_azimuth.ravel(),
            zenith_angle=grid_zenith.ravel(),
            target_hz=target,
            point_count=int(grid_azimuth.size),
        )
        self._require_returned_identity(basis_array)
        converted = _converted_native_jones(data_array[:, :, 0, :])
        if bicubic:
            return _bicubic_operator_ceiling(
                converted.reshape(zenith.size, azimuth.size, 2, 2),
                azimuth_rad=azimuth,
                zenith_angle_rad=zenith,
            )
        return float(np.max(np.linalg.norm(converted, ord=2, axis=(-2, -1))))

    def _interpolate(
        self,
        *,
        azimuth_uv: np.ndarray,
        zenith_angle: np.ndarray,
        target_hz: float,
        point_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the pinned ``(data, basis)`` pair, or the typed rejection.

        Every interpolation argument except ``return_basis_vector`` is
        byte-identical to the accepted scalar path, and
        ``polarizations`` is never requested because it is a power-beam knob
        with no efield meaning.
        """
        try:
            with self._lock:
                interpolated = self._beam.interp(
                    az_array=azimuth_uv,
                    za_array=zenith_angle,
                    interpolation_function="az_za_simple",
                    freq_array=np.array([target_hz], dtype=np.float64),
                    freq_interp_kind=self._frequency_interpolation,
                    freq_interp_tol=_FREQUENCY_MATCH_TOLERANCE_HZ,
                    return_basis_vector=True,
                    spline_opts=_angular_spline_options(self._angular_interpolation),
                )
        except ValueError as exc:
            message = str(exc).lower()
            error_type = (
                BeamFrequencyDomainError
                if "freq" in message
                else BeamAngularDomainError
            )
            raise error_type(
                f"{self._identity}: pyuvdata rejected an already preflighted "
                "interpolation domain; verify the BeamFITS native axes."
            ) from exc
        except Exception as exc:
            raise BeamEvaluationError(
                f"{self._identity}: pyuvdata interpolation failed after RadioSim "
                "domain preflight; inspect the chained dependency failure."
            ) from exc
        if (
            type(interpolated) is not tuple
            or len(cast(tuple[object, ...], interpolated)) != 2
        ):
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp must return exact "
                "(data, basis_vector) under return_basis_vector=True; the "
                "installed pyuvdata 3.2.1 contract is unsupported."
            )
        data, basis = cast(tuple[object, object], interpolated)
        if basis is None:
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp returned no basis despite "
                "return_basis_vector=True; the installed pyuvdata 3.2.1 "
                "contract is unsupported."
            )
        if not isinstance(data, np.ndarray) or not isinstance(basis, np.ndarray):
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp data and basis vectors must be "
                "NumPy arrays under the pinned pyuvdata 3.2.1 contract."
            )
        data_array = cast(np.ndarray[Any, Any], data)
        basis_array = cast(np.ndarray[Any, Any], basis)
        if data_array.dtype != np.dtype(np.complex128):
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp returned data dtype "
                f"{data_array.dtype.name!r}; the pinned pyuvdata 3.2.1 contract "
                "requires complex128."
            )
        if basis_array.dtype != np.dtype(np.float64):
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp returned basis dtype "
                f"{basis_array.dtype.name!r}; the pinned pyuvdata 3.2.1 contract "
                "requires float64."
            )
        expected_data_shape = (2, 2, 1, point_count)
        if data_array.shape != expected_data_shape:
            raise UnsupportedBeamBasisError(
                f"{self._identity}: interpolated E-field shape "
                f"{data_array.shape!r} is unsupported; expected "
                f"{expected_data_shape!r}."
            )
        expected_basis_shape = (2, 2, point_count)
        if basis_array.shape != expected_basis_shape:
            raise UnsupportedBeamBasisError(
                f"{self._identity}: interpolated basis-vector shape "
                f"{basis_array.shape!r} is unsupported; expected "
                f"{expected_basis_shape!r} under the pinned pyuvdata 3.2.1 "
                "contract."
            )
        if not np.all(np.isfinite(data_array)):
            raise NonFiniteBeamResponseError(
                f"{self._identity}: interpolated E-field contains NaN or Inf."
            )
        return data_array, basis_array

    def _require_returned_identity(self, basis_array: np.ndarray) -> None:
        """Verify the returned basis is exactly the native identity."""
        expected = np.zeros(basis_array.shape, dtype=np.float64)
        expected[0, 0] = 1.0
        expected[1, 1] = 1.0
        if not np.array_equal(basis_array, expected):
            raise UnsupportedBeamBasisError(
                f"{self._identity}: UVBeam.interp returned basis vectors that are "
                "not exactly the native identity; the pinned pyuvdata 3.2.1 "
                "contract builds them from numpy.ones and numpy.zeros, so the "
                "installed dependency no longer satisfies it."
            )


def _evaluate_squinted_response(
    evaluator: _BeamEvaluator,
    squint_plan: _SquintPlan,
    *,
    true_altitude_rad: Any,
    beam_altitude_rad: Any,
    beam_azimuth_rad: Any,
    frequency_hz: float,
    time_mjd: float,
    boresight_altitude_rad: float,
) -> np.ndarray:
    """Return one antenna's composed ``E = C^dagger D_b C``.

    The two native feeds sample the antenna's existing scalar evaluator at
    oppositely displaced directions: the common pointing rotation has already
    expressed the true visible directions in the beam frame, and each feed adds
    its own exact great-circle rotation about the resolved boresight.  The
    horizon gate stays on true topocentric altitude, so only visible directions
    are rotated and the evaluator's own domain behaviour applies to a displaced
    direction exactly as it does to a pointing-rotated one.
    """
    if type(beam_altitude_rad) is not np.ndarray or (
        type(beam_azimuth_rad) is not np.ndarray
    ):
        raise BeamAngularDomainError(
            "altitude_rad and azimuth_rad must be one-dimensional NumPy arrays."
        )
    squint = squint_plan.squint
    argument = _squint_arcsine_argument(
        reference_frequency_hz=squint.reference_frequency_hz,
        per_feed_offset_deg_at_reference=(squint.per_feed_offset_deg_at_reference),
        frequency_hz=float(frequency_hz),
    )
    if not -1.0 <= argument <= 1.0:
        # The setup preflight evaluates this identical binary64 expression over
        # every observation channel, so reaching here is an internal failure.
        raise BeamEvaluationError(
            "Beam squint arcsine argument left [-1, 1] at evaluation time after "
            f"the load preflight accepted it; observed {argument!r}."
        )
    offset_rad = math.asin(argument)
    beta_squint_rad = _squint_position_angle_rad(
        squint,
        boresight_altitude_rad=boresight_altitude_rad,
    )
    visible = np.asarray(true_altitude_rad, dtype=np.float64) >= 0.0

    samples: list[np.ndarray] = []
    for label in squint_plan.feed_array:
        sign = 1.0 if label == squint.positive_native_feed else -1.0
        feed_altitude = np.array(
            beam_altitude_rad,
            dtype=np.float64,
            copy=True,
            order="C",
        )
        feed_azimuth = np.array(
            beam_azimuth_rad,
            dtype=np.float64,
            copy=True,
            order="C",
        )
        if bool(np.any(visible)):
            displaced_altitude, displaced_azimuth = _displaced_beam_directions(
                feed_altitude[visible],
                feed_azimuth[visible],
                beta_squint_rad=beta_squint_rad,
                signed_offset_rad=sign * offset_rad,
            )
            feed_altitude[visible] = displaced_altitude
            feed_azimuth[visible] = displaced_azimuth
        sampled = evaluator.evaluate_numpy(
            feed_altitude,
            feed_azimuth,
            frequency_hz,
            time_mjd,
        )
        samples.append(np.asarray(sampled)[:, 0, 0])

    result_dtype = np.dtype(samples[0].dtype)
    if squint_plan.single_feed is not None:
        # One feed sees its own displaced beam: ``C E = d C`` on its one row is
        # met by the scalar ``E = d I2`` (the zero row of ``C`` reads nothing).
        single = np.zeros((samples[0].size, 2, 2), dtype=result_dtype, order="C")
        single[:, 0, 0] = samples[0]
        single[:, 1, 1] = samples[0]
        single.setflags(write=False)
        return single
    diagonal = np.zeros((samples[0].size, 2, 2), dtype=result_dtype, order="C")
    diagonal[:, 0, 0] = samples[0]
    diagonal[:, 1, 1] = samples[1]
    if squint_plan.feed_pair is None:
        receptor = _native_receptor_matrix(
            squint_plan.receptor_basis,
            squint_plan.feed_rotation_rad,
            result_dtype,
        )
        # Unitary: ``C^-1 = C^dagger`` exactly, and the ideal pair keeps the
        # bits it always had.
        inverse = receptor.conj().T
    else:
        # A general pair: ``C E = D_b C`` needs ``E = C^-1 D_b C``, a change
        # of coordinates.  The explicit 2x2 inverse keeps any complex width.
        receptor = squint_plan.feed_pair.matrix(
            result_dtype, frequency_hz=float(frequency_hz)
        )
        determinant = receptor[0, 0] * receptor[1, 1] - receptor[0, 1] * receptor[1, 0]
        inverse = (
            np.array(
                [[receptor[1, 1], -receptor[0, 1]], [-receptor[1, 0], receptor[0, 0]]],
                dtype=result_dtype,
            )
            / determinant
        )
    composed = np.array(
        inverse @ diagonal @ receptor,
        dtype=result_dtype,
        copy=True,
        order="C",
    )
    composed.setflags(write=False)
    return composed


def _require_lookup_antenna_id(value: Any) -> AntennaId:
    if type(value) is not AntennaId:
        if isinstance(value, AntennaId):
            raise InconsistentBeamAssignmentError(
                "BeamSystem has no handler assignment for canonical antenna "
                f"number={value.number}, name={value.name!r}; loaded beam state "
                "is inconsistent."
            )
        raise TypeError("antenna_id must be an exact AntennaId")
    return value


def _convert_backend_result(
    backend: Any,
    host_result: NDArray[np.complexfloating[Any, Any]],
) -> Any:
    from radiosim.backends.base import ArrayBackend

    if not isinstance(backend, ArrayBackend):
        raise TypeError("backend must be an ArrayBackend or None")
    converted = backend.asarray(host_result, dtype=host_result.dtype)
    try:
        converted_shape = tuple(converted.shape)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BeamEvaluationError(
            "Beam backend conversion returned a value without a valid shape."
        ) from exc
    if converted_shape != host_result.shape:
        raise BeamEvaluationError(
            "Beam backend conversion returned shape "
            f"{converted_shape!r}; expected {host_result.shape!r}."
        )
    try:
        converted_dtype = np.dtype(converted.dtype)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BeamEvaluationError(
            "Beam backend conversion returned a value without a valid dtype."
        ) from exc
    if converted_dtype != host_result.dtype:
        raise BeamEvaluationError(
            "Beam backend conversion returned dtype "
            f"{converted_dtype!s}; expected {host_result.dtype!s}."
        )
    if isinstance(converted, np.ndarray):
        owned = np.array(
            converted,
            dtype=host_result.dtype,
            copy=True,
            order="C",
        )
        owned.setflags(write=False)
        return owned
    return converted


class BeamSystem:
    """Final canonical per-antenna beam runtime created only by its factory."""

    __slots__ = ("__runtime", "__state")
    __runtime: _BeamSystemRuntime
    __state: LoadedBeamState

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("BeamSystem does not support subclassing")

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("BeamSystem instances must be created by load_beam_system")

    @override
    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("BeamSystem attributes are immutable")

    @property
    def state(self) -> LoadedBeamState:
        """Return the immutable detached loaded-state snapshot."""
        return self.__state

    def response_key(self, antenna_id: AntennaId) -> str:
        """Return the key two antennas share iff their responses are identical.

        A per-``(time, frequency)`` caller that evaluates one direction batch
        per beam handler must key its cache on this and not on ``handler_id``:
        two antennas of the same diameter and model share a handler, and
        per-antenna pointing offsets and surface errors are what
        make their responses differ. With neither configured the key *is*
        the ``handler_id``, so nothing about the absent case changes.
        """
        canonical = _require_lookup_antenna_id(antenna_id)
        key = self.__runtime.response_key_by_antenna.get(canonical)
        if key is None:
            raise InconsistentBeamAssignmentError(
                "BeamSystem has no handler assignment for canonical antenna "
                f"number={canonical.number}, name={canonical.name!r}; loaded "
                "beam state is inconsistent."
            )
        return key

    def sampled_frame_zeniths(
        self, antenna_id: AntennaId, *, frequency_hz: float
    ) -> np.ndarray:
        """Return the topocentric zenith of every frame the evaluator samples.

        Each row is a unit ``(East, North, Up)`` vector.  :meth:`evaluate_jones`
        rotates the visible directions into the antenna's beam frame (pointing
        offset) and, under squint, into each native feed's displaced frame, or
        under an offset reflector into each circular hand's displaced frame,
        and the evaluator returns zero wherever a rotated direction falls
        below that frame's own horizon.  The response is therefore cut along
        the great circle normal to each row, inside the visible sky, and an
        integral over the sky converges only if it is split there.  Without a
        pointing offset, squint or offset reflector the one sampled frame is the topocentric
        frame, its horizon is the true horizon, and the result is empty.
        """
        canonical = _require_lookup_antenna_id(antenna_id)
        canonical = AntennaId(canonical.number, canonical.name)
        offset = self.__runtime.frame_by_antenna.get(canonical)
        squint_plan = self.__runtime.squint_by_antenna.get(canonical)
        reflector = next(
            (
                getattr(
                    getattr(assignment.definition, "model", None),
                    "offset_reflector",
                    None,
                )
                for assignment in self.state.resolved.assignments
                if assignment.antenna_id == canonical
            ),
            None,
        )
        if offset is None and squint_plan is None and reflector is None:
            return np.empty((0, 3), dtype=np.float64)
        # East, North, Up as (altitude, azimuth): the rotations are linear, so
        # the zenith n of a frame R satisfies n_j = Up . R e_j.
        altitude = np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float64)
        azimuth = np.array([math.pi / 2.0, 0.0, 0.0], dtype=np.float64)
        if offset is not None:
            altitude, azimuth = _rotate_into_beam_frame(altitude, azimuth, offset)
        frames: list[np.ndarray] = []
        if reflector is not None:
            # Exclusive with squint; its evaluator displaces the beam-frame
            # directions it is given, once per circular hand.
            from radiosim.core.beam.offset_reflector import hand_displacement

            beta_r, delta = hand_displacement(reflector, float(frequency_hz))
            for sign in (1.0, -1.0):
                displaced, _ = _displaced_beam_directions(
                    np.asarray(altitude, dtype=np.float64),
                    np.asarray(azimuth, dtype=np.float64),
                    beta_squint_rad=beta_r,
                    signed_offset_rad=sign * delta,
                )
                frames.append(np.asarray(displaced, dtype=np.float64))
        elif squint_plan is None:
            frames.append(np.asarray(altitude, dtype=np.float64))
        else:
            squint = squint_plan.squint
            offset_rad = math.asin(
                _squint_arcsine_argument(
                    reference_frequency_hz=squint.reference_frequency_hz,
                    per_feed_offset_deg_at_reference=(
                        squint.per_feed_offset_deg_at_reference
                    ),
                    frequency_hz=float(frequency_hz),
                )
            )
            beta_squint_rad = _squint_position_angle_rad(
                squint,
                boresight_altitude_rad=(
                    math.pi / 2.0 if offset is None else offset.boresight_altitude_rad
                ),
            )
            for label in squint_plan.feed_array:
                sign = 1.0 if label == squint.positive_native_feed else -1.0
                displaced, _ = _displaced_beam_directions(
                    np.asarray(altitude, dtype=np.float64),
                    np.asarray(azimuth, dtype=np.float64),
                    beta_squint_rad=beta_squint_rad,
                    signed_offset_rad=sign * offset_rad,
                )
                frames.append(np.asarray(displaced, dtype=np.float64))
        zeniths = np.sin(np.stack(frames))
        return zeniths / np.linalg.norm(zeniths, axis=1, keepdims=True)

    def evaluate_jones(
        self,
        antenna_id: AntennaId,
        *,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
        backend: ArrayBackend | None = None,
        celestial_pole_enu: tuple[float, float, float] | None = None,
    ) -> np.ndarray | ArrayLike:
        """Evaluate one antenna's canonical Jones response.

        The response is the accepted scalar ``e I2`` unless the antenna carries
        native-feed squint, in which case it is the composed
        ``E = C^dagger D_b C``, displaced in the antenna's own body frame
        (:mod:`radiosim.core.beam.body_frame`); the boresight altitude a
        Nasmyth feed angle needs is read from that frame, which the system
        resolved at load.

        For an antenna assigned a full-efield definition the evaluator
        publishes the complete ``J_native`` matrix, which acts on the beam-frame
        tangent pair ``(-e_theta', +e_az_uv')``, and this method composes
        ``E = C^dagger J_native R(psi(s))``, so that
        ``C E = J_native R(psi(s))`` holds exactly against the canonical chain's
        own ``C``.  ``R(psi(s))`` carries the celestial ``(North, East)`` tangent
        basis the coherency is stated in into that beam-frame pair at each
        direction; ``psi`` is measured to the beam frame's own pole, so a
        pointing offset rotates the beam's polarization basis rigidly with its
        pattern.  ``celestial_pole_enu`` is the topocentric pole of the basis the
        caller states the sky's polarization in; the direct solvers pass the
        Celestial Intermediate Pole.  ``None`` takes the pole bound at load,
        along the Earth-fixed axis (the site's geodetic latitude), which is the
        ``mmode`` solver's operational pole.  A full-efield antenna carries no
        squint.
        """
        antenna_id = _require_lookup_antenna_id(antenna_id)
        try:
            canonical = AntennaId(antenna_id.number, antenna_id.name)
        except (TypeError, ValueError) as exc:
            raise InconsistentBeamAssignmentError(
                "BeamSystem has no handler assignment for canonical antenna "
                f"number={antenna_id.number!r}, name={antenna_id.name!r}; loaded "
                "beam state is inconsistent."
            ) from exc
        handler_id = self.__runtime.handler_id_by_antenna.get(canonical)
        if handler_id is None:
            raise InconsistentBeamAssignmentError(
                "BeamSystem has no handler assignment for canonical antenna "
                f"number={canonical.number}, name={canonical.name!r}; loaded "
                "beam state is inconsistent."
            )
        evaluator = self.__runtime.evaluator_by_handler_id.get(handler_id)
        if evaluator is None:
            raise InconsistentBeamAssignmentError(
                f"BeamSystem has no evaluator for handler_id={handler_id!r}; "
                "loaded beam runtime is inconsistent."
            )
        squint_plan = self.__runtime.squint_by_antenna.get(canonical)
        evaluated_altitude = altitude_rad
        evaluated_azimuth = azimuth_rad
        offset = self.__runtime.frame_by_antenna.get(canonical)
        if offset is not None and type(altitude_rad) is np.ndarray:
            # The horizon gate belongs to the ground, not to the beam frame, so
            # only the visible directions are rotated; the rest keep their true
            # below-horizon altitude and the evaluator zeroes them exactly as it
            # would have without an offset.  A visible direction whose rotated
            # altitude falls below zero -- a band |elevation_offset_rad| wide at
            # the horizon -- is zeroed by the evaluator's own forward-hemisphere
            # domain, which is what a reflector actually does.
            visible = np.asarray(altitude_rad, dtype=np.float64) >= 0.0
            if bool(np.any(visible)):
                beam_altitude, beam_azimuth = _rotate_into_beam_frame(
                    np.asarray(altitude_rad, dtype=np.float64)[visible],
                    np.asarray(azimuth_rad, dtype=np.float64)[visible],
                    offset,
                )
                evaluated_altitude = np.array(
                    altitude_rad,
                    dtype=np.float64,
                    copy=True,
                    order="C",
                )
                evaluated_azimuth = np.array(
                    azimuth_rad,
                    dtype=np.float64,
                    copy=True,
                    order="C",
                )
                evaluated_altitude[visible] = beam_altitude
                evaluated_azimuth[visible] = beam_azimuth

        if squint_plan is None:
            host_result = evaluator.evaluate_numpy(
                evaluated_altitude,
                evaluated_azimuth,
                frequency_hz,
                time_mjd,
            )
        else:
            host_result = _evaluate_squinted_response(
                evaluator,
                squint_plan,
                true_altitude_rad=altitude_rad,
                beam_altitude_rad=evaluated_altitude,
                beam_azimuth_rad=evaluated_azimuth,
                frequency_hz=frequency_hz,
                time_mjd=time_mjd,
                boresight_altitude_rad=(
                    math.pi / 2.0 if offset is None else offset.boresight_altitude_rad
                ),
            )

        efield_plan = self.__runtime.efield_by_antenna.get(canonical)
        if efield_plan is not None:
            # A single feed's ``C`` is its row ``c`` in its label's slot and a
            # zero row, so ``C^dagger J_native`` is ``c^dagger j`` with ``j`` that
            # label's row of the file, and ``C E = [j R; 0]`` because ``|c| = 1``.
            receptor = (
                _native_receptor_matrix(
                    efield_plan.receptor_basis,
                    efield_plan.feed_rotation_rad,
                    np.dtype(host_result.dtype),
                )
                if efield_plan.single_feed is None
                else efield_plan.single_feed.matrix(host_result.dtype)
            )
            # ``J_native`` acts on the beam-frame tangent pair at the very
            # direction the evaluator sampled; the sky coherency is stated in
            # the celestial ``(North, East)`` pair.  The frame change between
            # them is ``R(psi(s))`` and belongs to this ground-fixed antenna,
            # not to ``P``, which resolution keeps out of every full-efield
            # antenna's chain.
            if celestial_pole_enu is None:
                beam_pole = efield_plan.celestial_pole_beam_frame
            elif offset is None:
                beam_pole = celestial_pole_enu
            else:
                beam_pole = offset.vector_in_body(celestial_pole_enu)
            sky_to_beam = _tangent_rotation(
                _celestial_to_beam_tangent_angle(
                    np.asarray(evaluated_altitude, dtype=np.float64),
                    np.asarray(evaluated_azimuth, dtype=np.float64),
                    beam_pole,
                )
            ).astype(host_result.dtype)
            native = host_result
            if efield_plan.normalization == _SHORT_DIPOLE_NORMALIZATION:
                native = (
                    _dipole_pair_rotation(
                        efield_plan.feed_rotation_rad, np.dtype(host_result.dtype)
                    )
                    @ host_result
                )
            composed = np.array(
                receptor.conj().T @ native @ sky_to_beam,
                dtype=host_result.dtype,
                copy=True,
                order="C",
            )
            composed.setflags(write=False)
            host_result = composed

        surface_error = self.__runtime.surface_error_by_antenna.get(canonical)
        if surface_error is not None:
            voltage_factor = ruze_voltage_factor(
                rms_surface_error_m=surface_error.rms_surface_error_m,
                wavelength_m=_C_M_PER_S / float(frequency_hz),
            )
            real_dtype = np.empty(0, dtype=host_result.dtype).real.dtype
            scaled = np.asarray(
                host_result * real_dtype.type(voltage_factor),
                dtype=host_result.dtype,
            )
            host_result = np.array(scaled, copy=True, order="C")
            host_result.setflags(write=False)

        if backend is None:
            return host_result
        return _convert_backend_result(backend, host_result)

    def voltage_operator_ceiling(
        self, antenna_id: AntennaId, *, frequency_hz: float
    ) -> float:
        """Return an upper bound on ``||E(s)||_2`` over the visible sky.

        The bound is the evaluator's own (``native_operator_ceiling``), at the
        requested frequency, never below ``1``:

        * a BeamFITS response is bounded by its nodes after the frequency
          interpolation, or under ``bicubic`` by its spline coefficients;
        * an analytic aperture is normalized by the integral of its unblocked
          field, so its response is at most the integral of the field's
          magnitude over that one: ``1`` unless the dish field changes sign;
        * the analytic short dipole is at most ``1``: its two ground dipoles are
          an orthonormal pair, so ``J_native^T J_native`` is the tangent-plane
          restriction of a projector;
        * the linearized offset reflector keeps its scalar pattern's bound, since
          ``C_c`` is unitary, and the offset dual reflector is at most ``1``:
          ``E = a I - c J`` is normal with singular values ``|a -+ i c|``, each a
          transform of a non-negative aperture weight over its own sum.

        ``R(psi)`` and an ideal ``C`` are unitary, pointing offsets only move
        directions, and a Ruze factor is at most ``1``, so none of them raises
        the bound.  Squint on a general feed pair does: ``E = C^-1 D_b C`` is
        bounded by ``cond(C)`` times it (:func:`_similarity_norm_ceiling`).

        This bounds the response in exact arithmetic.  An evaluated matrix is
        rounded to the beam's precision and can exceed it by that rounding.
        """
        antenna_id = _require_lookup_antenna_id(antenna_id)
        canonical = AntennaId(antenna_id.number, antenna_id.name)
        evaluator = self.__runtime.evaluator_by_handler_id.get(
            self.__runtime.handler_id_by_antenna.get(canonical, "")
        )
        if evaluator is None:
            raise InconsistentBeamAssignmentError(
                "BeamSystem has no evaluator for canonical antenna "
                f"number={canonical.number}, name={canonical.name!r}; loaded "
                "beam state is inconsistent."
            )
        ceiling = float(evaluator.native_operator_ceiling(frequency_hz))
        squint_plan = self.__runtime.squint_by_antenna.get(canonical)
        if squint_plan is not None and squint_plan.feed_pair is not None:
            ceiling *= _similarity_norm_ceiling(
                squint_plan.feed_pair.matrix(frequency_hz=float(frequency_hz))
            )
        return max(1.0, ceiling)

    def evaluate_ruze_power_diagnostic(
        self,
        antenna_id: AntennaId,
        *,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> RuzePowerDiagnostic:
        """Return one antenna's Ruze ensemble-power diagnostic.

        The whole algorithm is host-side, so the method accepts
        no backend argument; it never mutates or substitutes the matrix returned
        by :meth:`evaluate_jones`, and it creates no Jones voltage.  Unlike
        ``evaluate_jones`` it requires at least one direction, because the
        convergence maxima it retains are part of its result.
        """
        canonical = _require_lookup_antenna_id(antenna_id)
        plan = self.__runtime.ruze_diagnostic_by_antenna.get(canonical)
        if plan is None:
            raise BeamEvaluationError(
                "A Ruze power diagnostic is not configured for this antenna."
            )
        if type(altitude_rad) is not np.ndarray or altitude_rad.ndim != 1:
            raise BeamAngularDomainError(
                "altitude_rad must be a one-dimensional array."
            )
        if type(azimuth_rad) is not np.ndarray or azimuth_rad.ndim != 1:
            raise BeamAngularDomainError("azimuth_rad must be a one-dimensional array.")
        if altitude_rad.shape != azimuth_rad.shape:
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must have identical shapes."
            )
        frequency = _require_exact_finite_float(frequency_hz, "frequency_hz")
        time_value = _require_exact_finite_float(time_mjd, "time_mjd")
        if frequency <= 0.0:
            raise BeamFrequencyDomainError("frequency_hz must be positive.")
        return _evaluate_ruze_power_diagnostic(
            plan.aperture,
            antenna_id=AntennaId(canonical.number, canonical.name),
            altitude_rad=altitude_rad,
            azimuth_rad=azimuth_rad,
            frequency_hz=frequency,
            time_mjd=time_value,
            rms_surface_error_m=plan.rms_surface_error_m,
            correlation_length_m=plan.correlation_length_m,
            real_dtype=plan.real_dtype,
            complex_dtype=plan.complex_dtype,
        )


def _validated_observation_frequencies(
    value: tuple[float, ...],
) -> tuple[float, ...]:
    if type(value) is not tuple or not value:
        raise BeamFrequencyDomainError(
            "observation_frequencies_hz must be a nonempty exact tuple."
        )
    copied: list[float] = []
    previous: float | None = None
    for frequency in value:
        if type(frequency) is not float or not math.isfinite(frequency):
            raise NonFiniteBeamResponseError(
                "observation_frequencies_hz must contain exact finite Python floats."
            )
        if frequency <= 0.0:
            raise BeamFrequencyDomainError(
                "observation_frequencies_hz must contain positive frequencies."
            )
        if previous is not None and frequency <= previous:
            raise BeamFrequencyDomainError(
                "observation_frequencies_hz must be strictly increasing."
            )
        copied.append(frequency)
        previous = frequency
    return tuple(copied)


def _squint_plans(
    resolved_state: ResolvedBeamState,
    *,
    observation_frequencies_hz: tuple[float, ...],
    receptors: ResolvedReceptorSet | None,
) -> dict[AntennaId, _SquintPlan]:
    """Resolve and preflight every squint-carrying antenna.

    Both rejections are raised before any handler evaluation: the exact
    Cotton/Uson arcsine domain over every observation channel, which rejects and
    never clips, and the receptor-basis membership of the authored feed label,
    which needs the resolved receptor set and therefore cannot be a document
    check.
    """
    squinting = tuple(
        assignment
        for assignment in resolved_state.assignments
        if assignment.squint is not None
    )
    if not squinting:
        return {}
    for assignment in squinting:
        # D18 L3: an offset reflector's circular squint is the same mechanism
        # as beams.squint, and the squint composition reads only the scalar
        # part of its evaluator, so one antenna may not carry both.
        model = getattr(assignment.definition, "model", None)
        if getattr(model, "offset_reflector", None) is not None:
            antenna_id = assignment.antenna_id
            raise OffsetReflectorError(
                "beams: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} carries "
                "both beams.squint and beams.model.offset_reflector; the offset "
                "reflector already displaces the two circular hands, so the "
                "squint would count the effect twice. Remove one of them."
            )
        if type(model) is ResolvedOffsetDualReflectorBeamModel:
            antenna_id = assignment.antenna_id
            raise DualReflectorError(
                "beams: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} carries "
                "both beams.squint and an offset_dual_reflector beam. The traced "
                "pair already separates the two circular hands by its own "
                "polarization rotation, and the squint composition reads only a "
                "scalar beam. Remove the squint."
            )
    if receptors is None:
        raise TypeError(
            "load_beam_system requires the resolved receptor set whenever any "
            "resolved antenna carries beams.squint; pass receptors="
            "<ResolvedReceptorSet>."
        )
    if type(receptors) is not ResolvedReceptorSet:
        raise TypeError("receptors must be an exact ResolvedReceptorSet")

    for assignment in squinting:
        squint = cast(ResolvedSquint, assignment.squint)
        antenna_id = assignment.antenna_id
        for frequency_hz in observation_frequencies_hz:
            argument = _squint_arcsine_argument(
                reference_frequency_hz=squint.reference_frequency_hz,
                per_feed_offset_deg_at_reference=(
                    squint.per_feed_offset_deg_at_reference
                ),
                frequency_hz=frequency_hz,
            )
            if not -1.0 <= argument <= 1.0:
                raise SquintFrequencyDomainError(
                    "beams.squint: canonical antenna "
                    f"number={antenna_id.number}, name={antenna_id.name!r} has "
                    "no real feed displacement at observation frequency "
                    f"{frequency_hz!r} Hz: the exact Cotton/Uson argument "
                    f"(reference_frequency_hz={squint.reference_frequency_hz!r} "
                    f"/ {frequency_hz!r}) * sin(radians("
                    "per_feed_offset_deg_at_reference="
                    f"{squint.per_feed_offset_deg_at_reference!r})) is "
                    f"{argument!r}, which is outside [-1, 1]; RadioSim rejects "
                    "the observation rather than clipping the displacement."
                )

    plans: dict[AntennaId, _SquintPlan] = {}
    for assignment in squinting:
        squint = cast(ResolvedSquint, assignment.squint)
        antenna_id = assignment.antenna_id
        receptor = receptors.receptor_by_antenna.get(antenna_id)
        if receptor is None:
            raise InconsistentBeamAssignmentError(
                "The resolved receptor set has no receptor for canonical "
                f"antenna number={antenna_id.number}, name={antenna_id.name!r}; "
                "receptor and beam resolution disagree."
            )
        required_basis = _REQUIRED_BASIS_BY_FEED[squint.positive_native_feed]
        if receptor.basis != required_basis:
            raise SquintReceptorBasisError(
                "beams.squint: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} declares "
                f"positive_native_feed={squint.positive_native_feed!r}, which "
                f"requires the {required_basis!r} receptor basis, but the "
                f"antenna's resolved receptor basis is {receptor.basis!r}; "
                "'x'/'y' belong to 'linear' and 'r'/'l' to 'circular'."
            )
        plans[AntennaId(antenna_id.number, antenna_id.name)] = _SquintPlan(
            squint=squint,
            receptor_basis=receptor.basis,
            feed_rotation_rad=receptor.feed_rotation_rad,
            feed_array=receptor.feed_array,
            feed_pair=receptor.feed_pair,
            single_feed=receptor.single_feed,
        )
    return plans


def _is_full_efield_definition(definition: object) -> bool:
    """Return whether one resolved definition publishes a full-efield ``J_native``.

    A BeamFITS definition under ``uvbeam_peak_common_v1``, or the analytic
    ``short_dipole``.
    """
    if type(definition) is ResolvedFITSBeamDefinition:
        return definition.normalization == _FULL_EFIELD_NORMALIZATION
    return _is_short_dipole_definition(definition)


def _is_short_dipole_definition(definition: object) -> bool:
    """Return whether one resolved definition is the analytic short dipole."""
    return type(definition) is ResolvedAnalyticBeamDefinition and (
        type(definition.model) is ResolvedShortDipoleBeamModel
    )


#: The ellipticity, under the IAU sign, of the ideal feed each label names.
_IDEAL_LABEL_ELLIPTICITY_RAD = {
    "x": 0.0,
    "y": 0.0,
    "r": math.pi / 4.0,
    "l": -math.pi / 4.0,
}


def _require_single_feed_the_file_can_describe(
    antenna_id: AntennaId, single: ResolvedSingleFeed, *, short_dipole: bool
) -> None:
    """Refuse a single feed whose declared ellipse a full-efield beam ignores.

    ``C`` cancels in ``C E = J_native R``: the response is the file's, whatever
    ellipse the receptor declares.  The file can name its feed only by label and
    angle, so the declared ellipse must be the ideal one of its label; the label
    and angle are then compared with the file's at load.
    """
    where = (
        "beams: canonical antenna "
        f"number={antenna_id.number}, name={antenna_id.name!r} has a "
        "single feed (receptors.*.single_feed) and a full-efield beam"
    )
    if short_dipole:
        raise UnsupportedFeedGeometryError(
            f"{where}, the analytic 'short_dipole'. That model is a pair of "
            "dipoles; choosing one of them for a one-receptor antenna is not "
            "implemented. Use a one-feed or two-feed BeamFITS file, or a scalar "
            "or squinted beam."
        )
    from radiosim.core.receptor import ResolvedFeed

    feed = single.feed
    sign = -1.0 if single.handedness == "optics" else 1.0
    if type(feed) is not ResolvedFeed or (
        sign * feed.ellipticity_rad != _IDEAL_LABEL_ELLIPTICITY_RAD[single.label]
    ):
        raise UnsupportedFeedGeometryError(
            f"{where}. The file already is the feed's polarization response, so a "
            "declared ellipse other than the ideal one of the label "
            f"{single.label!r} (ellipticity 0 for x and y, right-handed 45 for r, "
            "left-handed 45 for l), or one tabulated against frequency, would "
            "never be read. Declare the ideal ellipse, or use a scalar or "
            "squinted beam."
        )


def _efield_receptor_expectations(
    resolved_state: ResolvedBeamState,
    *,
    receptors: ResolvedReceptorSet | None,
) -> dict[AntennaId, _EfieldReceptorExpectation]:
    """Resolve every full-efield antenna's receptor.

    The receptor half of items 5 through 7 needs the resolved receptor set, so
    ``load_beam_system`` requires its already-accepted ``receptors`` keyword
    whenever any resolved antenna is assigned a ``uvbeam_peak_common_v1``
    definition, exactly as it already does for squint.
    """
    assigned = tuple(
        assignment
        for assignment in resolved_state.assignments
        if _is_full_efield_definition(assignment.definition)
    )
    if not assigned:
        return {}
    if receptors is None:
        raise TypeError(
            "load_beam_system requires the resolved receptor set whenever any "
            "resolved antenna is assigned a 'uvbeam_peak_common_v1' BeamFITS "
            "definition; pass receptors=<ResolvedReceptorSet>."
        )
    if type(receptors) is not ResolvedReceptorSet:
        raise TypeError("receptors must be an exact ResolvedReceptorSet")

    expectations: dict[AntennaId, _EfieldReceptorExpectation] = {}
    for assignment in assigned:
        antenna_id = assignment.antenna_id
        receptor = receptors.receptor_by_antenna.get(antenna_id)
        if receptor is None:
            raise InconsistentBeamAssignmentError(
                "The resolved receptor set has no receptor for canonical "
                f"antenna number={antenna_id.number}, name={antenna_id.name!r}; "
                "receptor and beam resolution disagree."
            )
        canonical = AntennaId(antenna_id.number, antenna_id.name)
        if receptor.single_feed is not None:
            _require_single_feed_the_file_can_describe(
                antenna_id,
                receptor.single_feed,
                short_dipole=_is_short_dipole_definition(assignment.definition),
            )
        if receptor.feed_pair is not None:
            raise UnsupportedFeedGeometryError(
                "beams: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} has a "
                "general feed pair (receptors.*.feeds) and a full-efield beam. "
                "The beam's native-feed efield already is the feeds' "
                "polarization response, so the feed ellipses would be either "
                "unread or counted twice; use the ideal basis/feed_rotation_deg "
                "form with this beam, or a scalar or squinted beam with the pair."
            )
        if _is_short_dipole_definition(assignment.definition) and (
            receptor.basis != "linear"
        ):
            raise UnsupportedBeamBasisError(
                "beams: canonical antenna "
                f"number={antenna_id.number}, name={antenna_id.name!r} is assigned "
                "the analytic 'short_dipole' beam but its resolved receptor basis "
                f"is {receptor.basis!r}. A short dipole pair is linearly polarized; set "
                "the antenna's receptors basis to 'linear'."
            )
        expectations[canonical] = _EfieldReceptorExpectation(
            antenna_id=canonical,
            basis=receptor.basis,
            feed_rotation_rad=receptor.feed_rotation_rad,
            feed_array=receptor.feed_array,
            feed_angle_rad=receptor.feed_angle_rad,
            single_feed=receptor.single_feed,
        )
    return expectations


def _efield_site_latitude(
    site_latitude_rad: float | None,
    *,
    required: bool,
) -> float | None:
    """Validate the site latitude a full-efield factorization needs.

    Required exactly when some antenna is assigned a ``uvbeam_peak_common_v1``
    definition, raising the same ``TypeError`` a missing ``receptors`` set
    does; otherwise it is neither needed nor read.
    """
    if not required:
        return None
    if site_latitude_rad is None:
        raise TypeError(
            "load_beam_system requires the site latitude whenever any resolved "
            "antenna is assigned a 'uvbeam_peak_common_v1' BeamFITS definition; "
            "pass site_latitude_rad=<geodetic latitude in radians>."
        )
    if type(site_latitude_rad) is not float or not math.isfinite(site_latitude_rad):
        raise TypeError("site_latitude_rad must be an exact finite Python float")
    if abs(site_latitude_rad) > math.pi / 2.0:
        raise ValueError("site_latitude_rad must lie in [-pi/2, pi/2]")
    return site_latitude_rad


def _frame_site_latitude(
    site_latitude_rad: float | None,
    assignment: ResolvedBeamAssignment,
) -> float | None:
    """Return the latitude an antenna's body frame needs, or ``None``.

    Only an equatorial antenna with a pointing offset reads it: its polar axis
    is set by the latitude.  Missing there, it raises the same ``TypeError`` a
    missing full-efield latitude does.
    """
    if assignment.pointing is None or assignment.mount_type != "equatorial":
        return None
    if site_latitude_rad is None:
        raise TypeError(
            "load_beam_system requires the site latitude whenever an equatorial "
            "antenna carries a pointing offset, because its polar axis is set by "
            "it; pass site_latitude_rad=<geodetic latitude in radians>."
        )
    if type(site_latitude_rad) is not float or not math.isfinite(site_latitude_rad):
        raise TypeError("site_latitude_rad must be an exact finite Python float")
    if abs(site_latitude_rad) > math.pi / 2.0:
        raise ValueError("site_latitude_rad must lie in [-pi/2, pi/2]")
    return site_latitude_rad


def _preload_plans(
    resolved_state: ResolvedBeamState,
    *,
    observation_frequencies_hz: tuple[float, ...],
    receptors: ResolvedReceptorSet | None,
) -> tuple[
    tuple[float, ...],
    dict[AntennaId, _SquintPlan],
    dict[AntennaId, _EfieldReceptorExpectation],
]:
    """Run the beam-system rules that precede every handler load.

    The observation frequencies, the squint plans (the Cotton/Uson arcsine
    domain at every channel and the receptor-basis membership of the authored
    feed label) and the full-efield receptor expectations need only the
    resolved assignments, the receptor set and the frequencies: no beam file
    is read and no handler is built.  ``load_beam_system`` and
    :func:`check_beam_plans` both call this, so the rules have one
    implementation.
    """
    frequencies = _validated_observation_frequencies(observation_frequencies_hz)
    squint_by_antenna = _squint_plans(
        resolved_state,
        observation_frequencies_hz=frequencies,
        receptors=receptors,
    )
    for assignment in resolved_state.assignments:
        # D18 L3: the offset reflector's validity range needs the resolved
        # diameter and the band, and no handler.
        offset = getattr(
            getattr(assignment.definition, "model", None), "offset_reflector", None
        )
        if offset is not None:
            from radiosim.core.beam.offset_reflector import check_offset_reflector

            antenna_id = assignment.antenna_id
            check_offset_reflector(
                offset,
                diameter_m=assignment.antenna_diameter_m,
                observation_frequencies_hz=frequencies,
                identity=(
                    f"beams: canonical antenna number={antenna_id.number}, "
                    f"name={antenna_id.name!r}"
                ),
            )
        model = getattr(assignment.definition, "model", None)
        if type(model) is ResolvedOffsetDualReflectorBeamModel:
            # Row 30: compensation, clearance and the shaping solve need the
            # resolved diameter, and no handler; the traced pair is cached.
            from radiosim.core.beam.dual_reflector import dual_reflector_optics

            antenna_id = assignment.antenna_id
            _ = dual_reflector_optics(
                model,
                diameter_m=assignment.antenna_diameter_m,
                identity=(
                    f"beams: canonical antenna number={antenna_id.number}, "
                    f"name={antenna_id.name!r}"
                ),
            )
    efield_expectations = _efield_receptor_expectations(
        resolved_state,
        receptors=receptors,
    )
    return frequencies, squint_by_antenna, efield_expectations


def check_beam_plans(
    resolved_state: ResolvedBeamState,
    *,
    observation_frequencies_hz: tuple[float, ...],
    receptors: ResolvedReceptorSet,
) -> None:
    """Raise what ``load_beam_system`` would raise before its first handler load.

    This is the part of beam loading the document decides: squint
    feasibility at every observation frequency, the squint feed label against
    each antenna's receptor basis, and the full-efield receptor lookup.  It
    reads no beam file and builds no analytic or FITS handler, so what those
    reject (a file's contents, a beam precision this platform cannot
    represent) is decided only by ``load_beam_system``.

    Raises
    ------
    SquintFrequencyDomainError, SquintReceptorBasisError
        Exactly as ``load_beam_system`` raises them, with the same messages.
    """
    if type(resolved_state) is not ResolvedBeamState:
        raise TypeError("resolved_state must be an exact ResolvedBeamState")
    _ = _preload_plans(
        resolved_state,
        observation_frequencies_hz=observation_frequencies_hz,
        receptors=receptors,
    )


def _load_beam_system(
    resolved_state: ResolvedBeamState,
    *,
    observation_frequencies_hz: tuple[float, ...],
    precision: PrecisionConfig,
    loader: _UVBeamLoaderProtocol,
    receptors: ResolvedReceptorSet | None = None,
    site_latitude_rad: float | None = None,
) -> BeamSystem:
    """Private injectable implementation of the atomic BeamSystem factory."""
    if type(resolved_state) is not ResolvedBeamState:
        raise TypeError("resolved_state must be an exact ResolvedBeamState")
    resolved_state.__post_init__()
    if type(precision) is not PrecisionConfig:
        raise TypeError("precision must be an exact PrecisionConfig")
    if not callable(getattr(loader, "read", None)):
        raise TypeError("loader must provide a callable read(path) method")
    frequencies, squint_by_antenna, efield_expectations = _preload_plans(
        resolved_state,
        observation_frequencies_hz=observation_frequencies_hz,
        receptors=receptors,
    )
    _check_squint_inverse_precision(squint_by_antenna, precision, frequencies)
    efield_latitude_rad = _efield_site_latitude(
        site_latitude_rad,
        required=bool(efield_expectations),
    )

    from radiosim.core.beam.analytic import (
        _analytic_preload_key,  # pyright: ignore[reportPrivateUsage]
        _load_analytic_handler,  # pyright: ignore[reportPrivateUsage]
    )
    from radiosim.core.beam.fits import (
        _fits_preload_key,  # pyright: ignore[reportPrivateUsage]
        _load_fits_handler,  # pyright: ignore[reportPrivateUsage]
    )

    def _preload_key(assignment: Any) -> object:
        definition = assignment.definition
        if type(definition) is ResolvedAnalyticBeamDefinition:
            return (
                "analytic",
                _analytic_preload_key(
                    definition,
                    assignment.antenna_diameter_m,
                    assignment.aperture_physics,
                ),
            )
        if type(definition) is ResolvedFITSBeamDefinition:
            return ("fits", _fits_preload_key(definition))
        raise TypeError("resolved assignment contains an unsupported definition")

    # One handler validates against *every* antenna the file is assigned to,
    # so the assigned receptors are grouped
    # by pre-load key before the first read rather than discovered per antenna.
    assignment_keys = [
        _preload_key(assignment) for assignment in resolved_state.assignments
    ]
    expectations_by_key: dict[object, list[_EfieldReceptorExpectation]] = {}
    for key, assignment in zip(
        assignment_keys, resolved_state.assignments, strict=True
    ):
        expectation = efield_expectations.get(
            AntennaId(assignment.antenna_id.number, assignment.antenna_id.name)
        )
        if expectation is not None:
            expectations_by_key.setdefault(key, []).append(expectation)

    cached: dict[object, tuple[LoadedBeamHandlerState, _BeamEvaluator]] = {}
    handlers: list[LoadedBeamHandlerState] = []
    assignment_handler_ids: list[tuple[AntennaId, str]] = []
    evaluator_by_handler_id: dict[str, _BeamEvaluator] = {}
    handler_id_by_antenna: dict[AntennaId, str] = {}
    frame_by_antenna: dict[AntennaId, ResolvedBodyFrame] = {}
    surface_error_by_antenna: dict[AntennaId, ResolvedSurfaceError] = {}
    ruze_diagnostic_by_antenna: dict[AntennaId, _RuzeDiagnosticPlan] = {}
    efield_by_antenna: dict[AntennaId, _EfieldPlan] = {}

    for assignment, key in zip(
        resolved_state.assignments, assignment_keys, strict=True
    ):
        definition = assignment.definition
        cached_handler = cached.get(key)
        if cached_handler is None:
            handler_ordinal = len(handlers)
            if type(definition) is ResolvedAnalyticBeamDefinition:
                loaded = _load_analytic_handler(
                    definition,
                    antenna_diameter_m=assignment.antenna_diameter_m,
                    observation_frequencies_hz=frequencies,
                    precision=precision,
                    handler_ordinal=handler_ordinal,
                    aperture_physics=assignment.aperture_physics,
                )
            else:
                loaded = _load_fits_handler(
                    cast(ResolvedFITSBeamDefinition, definition),
                    observation_frequencies_hz=frequencies,
                    precision=precision,
                    handler_ordinal=handler_ordinal,
                    loader=loader,
                    efield_receptors=tuple(expectations_by_key.get(key, ())),
                )
            cached_handler = (loaded.state, loaded.evaluator)
            cached[key] = cached_handler
            handlers.append(loaded.state)
            evaluator_by_handler_id[loaded.state.handler_id] = loaded.evaluator

        handler_state = cached_handler[0]
        antenna_id = AntennaId(
            assignment.antenna_id.number,
            assignment.antenna_id.name,
        )
        assignment_handler_ids.append((antenna_id, handler_state.handler_id))
        handler_id_by_antenna[antenna_id] = handler_state.handler_id
        # The full-efield response identity carries the receptor
        # half, because ``E = C^dagger J_native R(psi)`` differs between two antennas
        # that share one handler and one file but not one receptor.
        expectation = efield_expectations.get(antenna_id)
        if expectation is not None:
            dipole = _is_short_dipole_definition(definition)
            efield_by_antenna[antenna_id] = _EfieldPlan(
                normalization=(
                    _SHORT_DIPOLE_NORMALIZATION
                    if dipole
                    else _FULL_EFIELD_NORMALIZATION
                ),
                accepted_subset_version=(
                    _SHORT_DIPOLE_SUBSET_VERSION
                    if dipole
                    else _FULL_EFIELD_SUBSET_VERSION
                ),
                receptor_basis=expectation.basis,
                feed_rotation_rad=expectation.feed_rotation_rad,
                celestial_pole_beam_frame=_celestial_pole_in_beam_frame(
                    cast(float, efield_latitude_rad),
                    resolve_body_frame(
                        assignment.mount_type,
                        assignment.pointing,
                        efield_latitude_rad,
                    ),
                ),
                single_feed=expectation.single_feed,
            )
        # Pointing and surface errors are per-antenna and are applied around the
        # evaluator, never inside it, so they take no part in the preload
        # deduplication above: two mispointed antennas still share one handler.
        frame = resolve_body_frame(
            assignment.mount_type,
            assignment.pointing,
            _frame_site_latitude(site_latitude_rad, assignment),
        )
        if frame is not None:
            frame_by_antenna[antenna_id] = frame
        if assignment.surface_error is not None:
            surface_error_by_antenna[antenna_id] = assignment.surface_error
            diagnostic = assignment.surface_error.error_beam_diagnostic
            if diagnostic is not None:
                if type(definition) is not ResolvedAnalyticBeamDefinition:
                    raise UnsupportedBeamBasisError(
                        "A Ruze power diagnostic requires an analytic circular "
                        "pupil; configuration resolution should already have "
                        "rejected this beam family."
                    )
                from radiosim.core.beam.analytic import (
                    _diagnostic_aperture_specification,  # pyright: ignore[reportPrivateUsage]
                    _real_dtype,  # pyright: ignore[reportPrivateUsage]
                    _result_dtype,  # pyright: ignore[reportPrivateUsage]
                )

                complex_dtype = _result_dtype(precision)
                ruze_diagnostic_by_antenna[antenna_id] = _RuzeDiagnosticPlan(
                    aperture=_diagnostic_aperture_specification(
                        definition,
                        antenna_diameter_m=assignment.antenna_diameter_m,
                        aperture_physics=assignment.aperture_physics,
                    ),
                    rms_surface_error_m=(assignment.surface_error.rms_surface_error_m),
                    correlation_length_m=diagnostic.correlation_length_m,
                    real_dtype=_real_dtype(complex_dtype),
                    complex_dtype=complex_dtype,
                )

    loaded_state = _create_loaded_beam_state(
        resolved=resolved_state,
        handlers=tuple(handlers),
        assignment_handler_ids=tuple(assignment_handler_ids),
    )
    runtime = _BeamSystemRuntime(
        evaluator_by_handler_id=evaluator_by_handler_id,
        handler_id_by_antenna=handler_id_by_antenna,
        frame_by_antenna=frame_by_antenna,
        surface_error_by_antenna=surface_error_by_antenna,
        ruze_diagnostic_by_antenna=ruze_diagnostic_by_antenna,
        squint_by_antenna=squint_by_antenna,
        efield_by_antenna=efield_by_antenna,
    )
    system = object.__new__(BeamSystem)
    object.__setattr__(system, "_BeamSystem__state", loaded_state)
    object.__setattr__(system, "_BeamSystem__runtime", runtime)

    for handler in loaded_state.handlers:
        if handler.file is None:
            transport_path = "<analytic>"
            metadata_summary = (
                f"definition_fingerprint={handler.definition_fingerprint}"
            )
        else:
            transport_path = str(handler.file.resolved_path)
            metadata_summary = (
                f"shape={handler.file.data_shape} "
                f"frequencies_hz=[{handler.file.frequency_min_hz},"
                f"{handler.file.frequency_max_hz}] "
                f"frequency_count={handler.file.frequency_count}"
            )
        _LOGGER.info(
            "BeamSystem handler validated: handler_id=%s kind=%s "
            "transport_path=%s metadata=%s",
            handler.handler_id,
            handler.kind,
            transport_path,
            metadata_summary,
        )
    _LOGGER.info(
        "BeamSystem published: handlers=%d assignments=%d deduplicated_assignments=%d",
        len(loaded_state.handlers),
        len(loaded_state.assignment_handler_ids),
        len(loaded_state.assignment_handler_ids) - len(loaded_state.handlers),
    )
    return system


def load_beam_system(
    resolved_state: ResolvedBeamState,
    *,
    observation_frequencies_hz: tuple[float, ...],
    precision: PrecisionConfig,
    receptors: ResolvedReceptorSet | None = None,
    site_latitude_rad: float | None = None,
) -> BeamSystem:
    """Atomically load one complete canonical per-antenna beam system.

    ``receptors`` is the already-resolved receptor set.
    It is required whenever any resolved antenna carries ``beams.squint`` or is
    assigned a ``uvbeam_peak_common_v1`` BeamFITS definition, because the
    composed ``E = C^dagger D_b C`` and ``E = C^dagger J_native R(psi)`` are built from
    the antenna's own resolved receptor basis and static feed rotation -- the
    same authority the solver's ``C`` term comes from, so the two cannot
    disagree -- and because the full-efield file's own feed labels and angles
    are matched against every assigned antenna's receptor.  Receptor resolution
    is unchanged, and a run with neither neither needs nor reads it.

    ``site_latitude_rad`` is the array's geodetic latitude, the one the direction
    batch and the ``P`` term use.  It is required whenever any antenna is
    assigned a ``uvbeam_peak_common_v1`` definition, because a full-efield
    ``E`` maps the celestial ``(North, East)`` tangent basis, whose pole the
    latitude fixes in the topocentric frame, and whenever an equatorial
    antenna carries a pointing offset, because the latitude sets its polar
    axis (:mod:`radiosim.core.beam.body_frame`); it is neither needed nor read
    otherwise.
    """
    return _load_beam_system(
        resolved_state,
        observation_frequencies_hz=observation_frequencies_hz,
        precision=precision,
        loader=_ProductionUVBeamLoader(),
        receptors=receptors,
        site_latitude_rad=site_latitude_rad,
    )


__all__ = [
    "BeamSystem",
    "check_beam_plans",
    "load_beam_system",
    "ruze_power_efficiency",
    "ruze_voltage_factor",
]
