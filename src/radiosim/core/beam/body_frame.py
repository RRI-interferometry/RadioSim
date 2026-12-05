"""The one body-frame definition per mount type.

An antenna's **body frame** is the orthonormal frame bolted to its dish:
body Up is the boresight, and body North and East span the aperture plane.
RadioSim parks every dish (fixed zenith drift), so the frame is a constant
rotation of the topocentric ``(East, North, Up)`` triad, set once by the
antenna's mount and its pointing offset.  The beam pattern, the per-antenna
pointing offset, the squint displacement, the Ludwig-3 receptor frame and the
full-efield tangent rotation all take the frame from here, so they cannot
disagree about where the dish points or how it is turned about its boresight.

Home orientation
----------------
With no pointing offset every mount is in the same home orientation: the
boresight is the zenith and body ``(East, North, Up)`` coincide with the
topocentric triad.  A dish leaves home only through the motions its mount
has, and the motions differ between mounts, which is what makes two dishes
aimed at the same point carry differently turned frames.

``azimuth_tilt`` (``alt-az``, both Nasmyth variants, ``fixed``)
    Turn by ``s`` about the local vertical (North through East), then tilt
    the boresight by ``t`` away from the zenith toward azimuth ``s``.  The
    boresight is ``(sin t sin s, sin t cos s, cos t)``; body North points
    away from the zenith along the boresight's vertical circle.  A ``fixed``
    dish built tilted uses the same construction.
``polar_axis`` (``equatorial``)
    Tilt by ``dec - lat`` about the home declination axis (East), toward the
    celestial pole for a positive offset, then turn by the hour angle ``H``
    about the polar axis ``p = (0, cos lat, sin lat)``, west positive.  The
    boresight is the direction of ``(H, dec)``, and body North at the
    boresight is celestial North there, which is why the receptor frame never
    rotates an equatorial antenna.

At a common boresight the two frames differ by a rotation about the
boresight of exactly ``psi + pi``, with ``psi`` the parallactic angle there
(North through East): body North of ``azimuth_tilt`` points away from the
zenith, at position angle ``psi + pi``, and body North of ``polar_axis``
points to celestial North, at position angle ``0``.

Pointing-offset forms
---------------------
An offset is written in one named form.  ``azimuth_tilt`` gives ``(s, t)``
and is accepted for every mount; on an equatorial mount the boresight it
names is converted to ``(H, dec)`` and the polar-axis frame is built from
that.  ``hour_angle_declination`` gives ``(H, dec - lat)`` directly and is
accepted only for an equatorial mount, the one mount whose axes it names.

Nasmyth elevation term
----------------------
A Nasmyth receiver sits in the cabin, which turns with the azimuth platform
but not with the elevation structure, so anything fixed in the cabin turns
against the dish body frame by the boresight elevation.  With the tertiary
sending the beam to the right of an observer behind the dish looking out
along the boresight (``alt-az+nasmyth-r``), a cabin-fixed direction has body
angle (North through East) ``const + el``; to the left
(``alt-az+nasmyth-l``), ``const - el``.  That sign is
:data:`~radiosim.core.jones.parallactic.MOUNT_FACTORS`' Nasmyth coefficient,
the same coefficient the receptor frame's ``nasmyth_p el`` uses, and
:func:`nasmyth_coefficient` returns it for both users.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.beam.errors import BeamAngularDomainError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.core.beam.models import (
        ResolvedHourAngleDeclinationOffset,
        ResolvedPointingOffset,
    )

__all__ = [
    "BODY_FRAME_BY_MOUNT",
    "BodyFrameKind",
    "ResolvedBodyFrame",
    "body_frame_kind",
    "nasmyth_coefficient",
    "resolve_body_frame",
]

BodyFrameKind = Literal["azimuth_tilt", "polar_axis"]

#: ``mount_type`` -> body-frame construction; ``None`` is the ``fixed`` case.
BODY_FRAME_BY_MOUNT: Final = MappingProxyType(
    {
        "alt-az": "azimuth_tilt",
        "alt-az+nasmyth-l": "azimuth_tilt",
        "alt-az+nasmyth-r": "azimuth_tilt",
        "fixed": "azimuth_tilt",
        "equatorial": "polar_axis",
    }
)


def body_frame_kind(mount_type: str | None) -> BodyFrameKind:
    """Return the body-frame construction of one resolved mount type."""
    key = "fixed" if mount_type is None else mount_type
    try:
        return cast(BodyFrameKind, BODY_FRAME_BY_MOUNT[key])
    except KeyError:
        raise ValueError(
            f"mount_type={mount_type!r} has no body-frame definition; expected "
            f"one of {', '.join(BODY_FRAME_BY_MOUNT)}."
        ) from None


def nasmyth_coefficient(mount_type: str | None) -> float:
    """Return the signed Nasmyth elevation coefficient (``+1``, ``-1`` or ``0``).

    The one shared definition: the receptor frame and the squint feed ray both
    read it from :data:`~radiosim.core.jones.parallactic.MOUNT_FACTORS`
    through this function or through ``mount_factors`` itself.
    """
    from radiosim.core.jones.parallactic import mount_factors

    return mount_factors(mount_type)[1]


def _rotation(
    axis: tuple[float, float, float], angle: float
) -> npt.NDArray[np.float64]:
    """Return the active right-handed rotation by ``angle`` about ``axis`` (unit)."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def _polar_axes(
    hour_angle_rad: float,
    declination_rad: float,
    latitude_rad: float,
) -> npt.NDArray[np.float64]:
    """Return the polar-axis body axes (columns East, North, Up) in ENU."""
    pole = (0.0, math.cos(latitude_rad), math.sin(latitude_rad))
    return _rotation(pole, -hour_angle_rad) @ _rotation(
        (1.0, 0.0, 0.0), -(declination_rad - latitude_rad)
    )


def _azimuth_tilt_axes(shift_rad: float, tilt_rad: float) -> npt.NDArray[np.float64]:
    """Return the azimuth-tilt body axes (columns East, North, Up) in ENU."""
    cos_shift, sin_shift = math.cos(shift_rad), math.sin(shift_rad)
    cos_tilt, sin_tilt = math.cos(tilt_rad), math.sin(tilt_rad)
    east = (cos_shift, -sin_shift, 0.0)
    north = (sin_shift * cos_tilt, cos_shift * cos_tilt, -sin_tilt)
    up = (sin_shift * sin_tilt, cos_shift * sin_tilt, cos_tilt)
    return np.array([east, north, up], dtype=np.float64).T


@dataclass(frozen=True, slots=True)
class ResolvedBodyFrame:
    """One antenna's body frame, resolved once from its mount and pointing.

    ``axes`` holds body East, North and Up as columns in topocentric
    ``(East, North, Up)``.  For the ``azimuth_tilt`` construction
    ``azimuth_shift_rad`` and ``tilt_rad`` are kept so that directions are
    mapped with the exact two-step arithmetic the beam always used; for
    ``polar_axis`` the boresight's hour angle and declination are kept and the
    matrix is applied.
    """

    kind: BodyFrameKind
    mount_type: str
    azimuth_shift_rad: float = 0.0
    tilt_rad: float = 0.0
    hour_angle_rad: float = 0.0
    declination_rad: float = 0.0
    axes: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )

    def to_body(
        self,
        altitude_rad: npt.ArrayLike,
        azimuth_rad: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Express topocentric directions in this body frame as ``(alt, az)``.

        The map is ``n_body = axes^T n``, read back with ``arctan2`` forms: the
        boresight lands at the pole of this frame, where ``arcsin`` would turn
        an input error of ``eps`` into an angle error of order ``sqrt(eps)``.
        The horizon gate is the caller's: rotating a dish does not move the
        ground.
        """
        altitude = np.asarray(altitude_rad, dtype=np.float64)
        azimuth = np.asarray(azimuth_rad, dtype=np.float64)
        if self.kind == "azimuth_tilt":
            shifted_azimuth = azimuth - self.azimuth_shift_rad
            cos_altitude = np.cos(altitude)
            east = cos_altitude * np.sin(shifted_azimuth)
            north = cos_altitude * np.cos(shifted_azimuth)
            up = np.sin(altitude)
            cos_tilt = math.cos(self.tilt_rad)
            sin_tilt = math.sin(self.tilt_rad)
            body_north = north * cos_tilt - up * sin_tilt
            body_up = north * sin_tilt + up * cos_tilt
            return (
                np.arctan2(body_up, np.hypot(east, body_north)),
                np.arctan2(east, body_north),
            )
        cos_altitude = np.cos(altitude)
        vectors = np.stack(
            (
                cos_altitude * np.sin(azimuth),
                cos_altitude * np.cos(azimuth),
                np.sin(altitude),
            ),
            axis=-1,
        )
        body = vectors @ self.axes
        return (
            np.arctan2(body[..., 2], np.hypot(body[..., 0], body[..., 1])),
            np.arctan2(body[..., 0], body[..., 1]),
        )

    def vector_in_body(
        self, vector_enu: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Return one topocentric vector's ``(East, North, Up)`` body components."""
        if self.kind == "azimuth_tilt":
            east_t, north_t, up_t = vector_enu
            cos_shift = math.cos(self.azimuth_shift_rad)
            sin_shift = math.sin(self.azimuth_shift_rad)
            east = east_t * cos_shift - north_t * sin_shift
            north = east_t * sin_shift + north_t * cos_shift
            cos_tilt = math.cos(self.tilt_rad)
            sin_tilt = math.sin(self.tilt_rad)
            return (
                east,
                north * cos_tilt - up_t * sin_tilt,
                north * sin_tilt + up_t * cos_tilt,
            )
        body = np.asarray(vector_enu, dtype=np.float64) @ self.axes
        return (float(body[0]), float(body[1]), float(body[2]))

    @property
    def boresight_enu(self) -> npt.NDArray[np.float64]:
        """The unit topocentric ``(E, N, U)`` boresight."""
        if self.kind == "azimuth_tilt":
            return np.array(
                [
                    math.sin(self.tilt_rad) * math.sin(self.azimuth_shift_rad),
                    math.sin(self.tilt_rad) * math.cos(self.azimuth_shift_rad),
                    math.cos(self.tilt_rad),
                ]
            )
        return np.array(self.axes[:, 2], dtype=np.float64)

    @property
    def boresight_altitude_rad(self) -> float:
        """The boresight's true topocentric altitude."""
        if self.kind == "azimuth_tilt":
            return math.atan2(math.cos(self.tilt_rad), abs(math.sin(self.tilt_rad)))
        east, north, up = (float(value) for value in self.axes[:, 2])
        return math.atan2(up, math.hypot(east, north))


#: ``cos dec`` at or below which an ``azimuth_tilt`` boresight counts as the
#: celestial pole.  The two hour-angle components are formed from rounded
#: products of order one, so at the pole they are rounding residues of order
#: ``eps`` and their angle is noise; ``64 eps`` (about 1.4e-14, a boresight
#: within 1.4e-14 rad of the pole) is the bound beyond which ``atan2`` of them
#: still names a hour angle.
_POLE_COS_DECLINATION: Final = 64.0 * float(np.finfo(np.float64).eps)

#: The home orientation every mount shares when no offset is configured.
_ZENITH_ALTITUDE_RAD: Final = math.pi / 2.0


def boresight_altitude_rad(frame: ResolvedBodyFrame | None) -> float:
    """The boresight altitude of a body frame, the zenith for ``None``."""
    return _ZENITH_ALTITUDE_RAD if frame is None else frame.boresight_altitude_rad


def resolve_body_frame(
    mount_type: str | None,
    pointing: ResolvedPointingOffset | ResolvedHourAngleDeclinationOffset | None,
    latitude_rad: float | None,
) -> ResolvedBodyFrame | None:
    """Return one antenna's body frame, or ``None`` for the home orientation.

    ``None`` means body and topocentric frames coincide (no offset), which
    holds for every mount.  ``latitude_rad`` is required for an equatorial
    mount with an offset, because the polar axis is set by it.

    Raises
    ------
    BeamAngularDomainError
        An ``hour_angle_declination`` offset names a declination outside
        ``[-90, 90]`` deg or a boresight below the horizon, or an
        ``azimuth_tilt`` offset on an equatorial mount aims the boresight at
        the celestial pole (``cos dec <= 64 eps``), where the hour angle (and
        so the frame's turn about the boresight) is set by rounding.
    ValueError
        An ``hour_angle_declination`` offset on a mount other than
        ``equatorial``, or an equatorial offset without a latitude.
    """
    if pointing is None:
        return None
    kind = body_frame_kind(mount_type)
    mount = "fixed" if mount_type is None else mount_type
    form = pointing.form
    if kind == "azimuth_tilt":
        if form != "azimuth_tilt":
            raise ValueError(
                f"a {form!r} pointing offset applies only to an equatorial "
                f"mount; this antenna's mount_type is {mount!r}."
            )
        azimuth_tilt = cast("ResolvedPointingOffset", pointing)
        shift = float(azimuth_tilt.azimuth_offset_rad)
        tilt = float(azimuth_tilt.elevation_offset_rad)
        return ResolvedBodyFrame(
            kind="azimuth_tilt",
            mount_type=mount,
            azimuth_shift_rad=shift,
            tilt_rad=tilt,
            axes=_azimuth_tilt_axes(shift, tilt),
        )
    if latitude_rad is None:
        raise ValueError(
            "an equatorial antenna with a pointing offset needs the site "
            "latitude, which sets its polar axis."
        )
    latitude = float(latitude_rad)
    if form == "hour_angle_declination":
        hour_declination = cast("ResolvedHourAngleDeclinationOffset", pointing)
        hour_angle = float(hour_declination.hour_angle_offset_rad)
        declination = latitude + float(hour_declination.declination_offset_rad)
        if not -math.pi / 2.0 <= declination <= math.pi / 2.0:
            raise BeamAngularDomainError(
                "an hour_angle_declination pointing offset puts the boresight "
                f"at declination {math.degrees(declination)!r} deg, outside "
                "[-90, 90]."
            )
    else:
        azimuth_tilt = cast("ResolvedPointingOffset", pointing)
        shift = float(azimuth_tilt.azimuth_offset_rad)
        tilt = float(azimuth_tilt.elevation_offset_rad)
        east = math.sin(tilt) * math.sin(shift)
        north = math.sin(tilt) * math.cos(shift)
        up = math.cos(tilt)
        sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
        hour_sine = -east
        hour_cosine = up * cos_lat - north * sin_lat
        if math.hypot(hour_sine, hour_cosine) <= _POLE_COS_DECLINATION:
            raise BeamAngularDomainError(
                "an azimuth_tilt pointing offset aims this equatorial antenna "
                "at the celestial pole (cos dec "
                f"{math.hypot(hour_sine, hour_cosine)!r}), where its hour angle, "
                "and so its turn about the boresight, is set by rounding; write "
                "the offset in the hour_angle_declination form instead."
            )
        hour_angle = math.atan2(hour_sine, hour_cosine)
        declination = math.atan2(
            north * cos_lat + up * sin_lat, math.hypot(hour_sine, hour_cosine)
        )
    axes = _polar_axes(hour_angle, declination, latitude)
    if float(axes[2, 2]) < 0.0:
        raise BeamAngularDomainError(
            "an hour_angle_declination pointing offset puts this equatorial "
            "antenna's boresight below the horizon "
            f"(hour angle {math.degrees(hour_angle)!r} deg, declination "
            f"{math.degrees(declination)!r} deg)."
        )
    axes.setflags(write=False)
    return ResolvedBodyFrame(
        kind="polar_axis",
        mount_type=mount,
        hour_angle_rad=hour_angle,
        declination_rad=declination,
        axes=axes,
    )
