"""Each antenna's own horizon frame, and the apparent celestial pole.

The solvers resolve every direction once per time step, at the array reference
position.  ``P``, ``T`` and ``Z`` read angles that belong to the antenna: the
parallactic angle, the elevation and the slant through a shell.  Over an array
of size ``d`` the local vertical turns by about ``d / R_E`` (0.54 arcmin per
km), so a document that uses one of those terms states ``antenna_geometry``:

``per_antenna``
    The angles are taken in each antenna's own East-North-Up frame.  A
    celestial source is at infinity, so its direction is one vector for the
    whole array, and the antenna's components of it are a constant rotation of
    the reference ones (:class:`AntennaLocalFrames`).  The one thing this
    leaves out is the difference of diurnal aberration between stations, at
    most ``|dv| / c``, 7.3e-8 rad for a 300 km separation.
``array_reference``
    Every antenna uses the angles at the array reference position.  Refused
    when an antenna stands more than :data:`ARRAY_REFERENCE_LIMIT_M` from it.

The solver's own horizon mask and the primary beam ``E`` are evaluated at the
array reference position under both.

The celestial pole
------------------
The apparent equatorial coordinates of date are referred to the Celestial
Intermediate Pole (CIP).  Polar motion puts it up to about 0.5 arcsec from the
Earth-fixed axis that geodetic latitude is measured from.
:func:`apparent_celestial_pole` returns the CIP that astropy's ``AltAz``
transform itself uses, in the site's topocentric frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.geomagnetic import ellipsoid_height_and_normal
from radiosim.core.jones.ionex import site_ecef_frame

__all__ = [
    "ANTENNA_GEOMETRIES",
    "ARRAY_REFERENCE_LIMIT_M",
    "AntennaGeometry",
    "AntennaLocalFrames",
    "ApparentCelestialPole",
    "apparent_celestial_pole",
    "array_reference_violation",
]

AntennaGeometry: TypeAlias = Literal["per_antenna", "array_reference"]

#: The two readings, in the order a refusal names them.
ANTENNA_GEOMETRIES: Final[tuple[AntennaGeometry, ...]] = (
    "per_antenna",
    "array_reference",
)

#: The largest horizontal distance of an antenna from the array reference
#: position that ``array_reference`` accepts, in metres.  At the limit the local
#: vertical is 1.6e-4 rad from the reference one.  The errors measured there are
#: in ``docs/user_guide/jones_terms.rst``.
ARRAY_REFERENCE_LIMIT_M: Final[float] = 1000.0


def array_reference_violation(
    positions_enu_m: Any, antenna_names: Sequence[str]
) -> str | None:
    """Return why ``array_reference`` cannot serve this array, or ``None``.

    The text names the farthest antenna, its distance and the remedy; the
    caller puts the document path in front of it.
    """
    positions = np.asarray(positions_enu_m, dtype=np.float64).reshape(-1, 3)
    distances = np.hypot(positions[:, 0], positions[:, 1])
    row = int(np.argmax(distances))
    if float(distances[row]) <= ARRAY_REFERENCE_LIMIT_M:
        return None
    return (
        "'array_reference' gives every antenna the angles at the array reference "
        f"position and is accepted up to {ARRAY_REFERENCE_LIMIT_M:g} m from it; "
        f"antenna {antenna_names[row]!r} is {float(distances[row]):.6g} m away. "
        "Use 'per_antenna', which takes the angles at each antenna."
    )


@dataclass(frozen=True, eq=False)
class AntennaLocalFrames:
    """Each antenna's own WGS84 East-North-Up frame.

    Parameters
    ----------
    rotations
        ``(n, 3, 3)``: ``rotations[row] @ v`` takes the array reference's
        ``(East, North, Up)`` components of a vector to the antenna's own.
    latitudes_rad
        ``(n,)`` geodetic latitudes.
    """

    rotations: npt.NDArray[np.float64]
    latitudes_rad: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        rotations = np.array(self.rotations, dtype=np.float64, copy=True, order="C")
        latitudes = np.array(self.latitudes_rad, dtype=np.float64, copy=True)
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not len(rotations):
            raise ValueError("AntennaLocalFrames rotations must have shape (n, 3, 3)")
        if latitudes.shape != (len(rotations),):
            raise ValueError("AntennaLocalFrames needs one latitude per antenna row")
        if not (np.isfinite(rotations).all() and np.isfinite(latitudes).all()):
            raise ValueError("AntennaLocalFrames must be finite")
        rotations.setflags(write=False)
        latitudes.setflags(write=False)
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "latitudes_rad", latitudes)

    @classmethod
    def from_site(
        cls,
        *,
        latitude_deg: float,
        longitude_deg: float,
        height_m: float,
        positions_enu_m: Any,
    ) -> AntennaLocalFrames:
        """Build the frames of antennas given by their reference ENU offsets.

        Each offset is carried to Earth-fixed coordinates through the reference
        position's WGS84 frame; the antenna's vertical is the ellipsoid normal
        there.  An antenna straight above or below the reference position has
        exactly the reference frame.
        """
        origin, axes = site_ecef_frame(
            latitude_deg=latitude_deg, longitude_deg=longitude_deg, height_m=height_m
        )
        offsets = np.asarray(positions_enu_m, dtype=np.float64).reshape(-1, 3)
        _, normals = ellipsoid_height_and_normal(origin + offsets @ axes)
        rotations = np.empty((len(offsets), 3, 3), dtype=np.float64)
        latitudes = np.empty(len(offsets), dtype=np.float64)
        for row, (offset, normal) in enumerate(zip(offsets, normals, strict=True)):
            if offset[0] == 0.0 and offset[1] == 0.0:
                rotations[row] = np.eye(3)
                latitudes[row] = math.radians(float(latitude_deg))
                continue
            horizontal = math.hypot(normal[0], normal[1])
            latitudes[row] = math.atan2(normal[2], horizontal)
            longitude = math.atan2(normal[1], normal[0])
            _, own = site_ecef_frame(
                latitude_deg=math.degrees(latitudes[row]),
                longitude_deg=math.degrees(longitude),
                height_m=0.0,
            )
            rotations[row] = own @ axes.T
        return cls(rotations=rotations, latitudes_rad=latitudes)

    @property
    def n_antenna_rows(self) -> int:
        """The number of antenna rows."""
        return int(self.rotations.shape[0])

    def horizontal(
        self, row: int, directions: DirectionBatch
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(alt_rad, az_rad)`` of a batch at one antenna."""
        rotation = self.rotations[row]
        if np.array_equal(rotation, np.eye(3)):
            return directions.alt_rad, directions.az_rad
        reference = np.stack(
            (directions.dir_l, directions.dir_m, directions.dir_n), axis=-1
        )
        east, north, up = (reference @ rotation.T).T
        return np.arctan2(up, np.hypot(east, north)), np.arctan2(east, north)

    def to_antenna(self, row: int, vector_enu: Any) -> npt.NDArray[np.float64]:
        """Return one vector's components in the antenna's own frame."""
        return self.rotations[row] @ np.asarray(vector_enu, dtype=np.float64)

    def to_reference(self, row: int, vector_enu: Any) -> npt.NDArray[np.float64]:
        """Return the reference components of a vector given in the antenna's frame."""
        return self.rotations[row].T @ np.asarray(vector_enu, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ApparentCelestialPole:
    """The Celestial Intermediate Pole in a site's topocentric frame.

    Parameters
    ----------
    altitude_rad, azimuth_rad
        Its direction, azimuth North through East.  Without polar motion these
        are the geodetic latitude and zero.
    local_sidereal_time_rad
        The apparent sidereal time of the meridian through the pole and the
        site's zenith, the one hour angles about this pole are counted from.
    """

    altitude_rad: float
    azimuth_rad: float
    local_sidereal_time_rad: float


def apparent_celestial_pole(obstime: Any, location: Any) -> ApparentCelestialPole:
    """Return the pole of astropy's apparent coordinates of date at a site.

    The CIP is the third axis of the terrestrial intermediate frame, carried to
    the Earth-fixed axes by ERFA's polar-motion matrix ``pom00(x_p, y_p, s')``
    with the ``x_p`` and ``y_p`` astropy's own ``AltAz`` transform reads, and
    then to the site's geodetic East-North-Up axes.  Call it inside the pinned
    Earth-orientation context, like the transform itself.
    """
    from importlib import import_module

    # Untyped libraries, held as ``Any`` (the repository's pattern for them).
    erfa: Any = import_module("erfa")
    frame_utilities: Any = import_module("astropy.coordinates.builtin_frames.utils")
    polar_motion: Callable[[Any], tuple[Any, Any]] = frame_utilities.get_polar_motion

    time = obstime if obstime.isscalar else obstime.reshape(-1)[0]
    x_pole, y_pole = (float(value) for value in polar_motion(time))
    tt, ut1 = time.tt, time.ut1
    terrestrial = np.asarray(
        erfa.pom00(x_pole, y_pole, erfa.sp00(tt.jd1, tt.jd2)), dtype=np.float64
    )
    _, axes = site_ecef_frame(
        latitude_deg=float(location.lat.deg),
        longitude_deg=float(location.lon.deg),
        height_m=0.0,
    )
    east, north, up = (float(value) for value in axes @ terrestrial[:, 2])
    zenith = terrestrial.T @ axes[2]
    sidereal = float(erfa.gst06a(ut1.jd1, ut1.jd2, tt.jd1, tt.jd2))
    return ApparentCelestialPole(
        altitude_rad=math.atan2(up, math.hypot(east, north)),
        azimuth_rad=math.atan2(east, north),
        local_sidereal_time_rad=math.fmod(
            sidereal + math.atan2(float(zenith[1]), float(zenith[0])), 2.0 * math.pi
        ),
    )
