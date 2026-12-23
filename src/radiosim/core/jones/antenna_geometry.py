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
    Every antenna uses the angles at the array reference position.  The document
    states the error it accepts from that (``array_reference_tolerance``), and
    the run is refused when the largest error possible for one of its antennas
    and directions exceeds it.

The solver's own horizon mask and the primary beam ``E`` are evaluated at the
array reference position under both.

The error of ``array_reference``
--------------------------------
An antenna's vertical is tilted by ``theta`` from the reference one (about
``d / R_E``).  Each bound below is the largest difference between the two
choices over every azimuth of the direction and of the tilt, so it needs the
direction's zenith distance ``z`` only.  None of them is a series in ``theta``.

``az_za``
    The feeds follow the great circle from the direction to the vertical.  In the
    triangle of the direction and the two verticals the sine rule gives
    ``sin(delta) <= sin(theta) / sin(z)``, reached where the own vertical is seen
    at a right angle (:func:`az_za_angle_bound_rad`).  Within ``theta`` of the
    zenith there is no bound.
``ludwig3``
    The feed axis is the ground's North carried along the great circle from the
    boresight.  The two readings differ by the turn ``kappa`` of the ground about
    the boresight (the convergence of the meridians, about
    ``d tan(latitude) / R_E`` for an offset to the East) and by the area of the
    triangle of the two boresights and the direction, at most
    ``2 asin(tan(theta_b / 2) tan(z_b / 2))`` with ``z_b`` measured from the
    boresight (:func:`ludwig3_angle_bound_rad`).
``T`` and ``Z``
    Both depend on the direction through a function of the elevation alone, and
    the own elevation lies within ``theta`` of the reference one, so the extreme
    values are those at the ends of that interval
    (:meth:`~radiosim.core.jones.troposphere.TroposphereJones.shared_delay_error_bound_m`,
    :meth:`~radiosim.core.jones.ionosphere.IonosphereJones.shared_slant_error_bound_tecu`).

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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Context
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.geomagnetic import ellipsoid_height_and_normal
from radiosim.core.jones.ionex import site_ecef_frame

__all__ = [
    "ANTENNA_GEOMETRIES",
    "AntennaGeometry",
    "AntennaLocalFrames",
    "ApparentCelestialPole",
    "SharedArrayGeometry",
    "apparent_celestial_pole",
    "az_za_angle_bound_rad",
    "ludwig3_angle_bound_rad",
    "turn_about_axis_rad",
]

AntennaGeometry: TypeAlias = Literal["per_antenna", "array_reference"]

#: The two readings, in the order a refusal names them.
ANTENNA_GEOMETRIES: Final[tuple[AntennaGeometry, ...]] = (
    "per_antenna",
    "array_reference",
)


def az_za_angle_bound_rad(tilt_rad: float, sine_zenith_distance: float) -> float:
    """Return the largest ``az_za`` angle error for a vertical tilted by ``tilt_rad``.

    ``asin(sin(theta) / sin(z))``; ``inf`` for a direction within ``theta`` of the
    zenith, where the two vertical circles can make any angle.

    Parameters
    ----------
    tilt_rad
        The angle between the antenna's vertical and the reference one.
    sine_zenith_distance
        ``sin(z)`` of the direction at the reference.  The bound falls with it, so
        the smallest one of a batch covers the batch.
    """
    if tilt_rad == 0.0:
        return 0.0
    sine = math.sin(tilt_rad)
    if tilt_rad >= 0.5 * math.pi or sine_zenith_distance <= sine:
        return math.inf
    return math.asin(sine / sine_zenith_distance)


def ludwig3_angle_bound_rad(
    turn_rad: float, tilt_rad: float, boresight_distance_rad: float
) -> float:
    """Return the largest ``ludwig3`` angle error of a tilted and turned antenna.

    ``|kappa| + 2 asin(tan(theta_b / 2) tan(z_b / 2))``; ``inf`` where the product
    reaches one, which is at or beyond the point opposite the boresight.

    Parameters
    ----------
    turn_rad
        ``kappa``, the turn about the boresight (:func:`turn_about_axis_rad`).
    tilt_rad
        ``theta_b``, the angle between the antenna's boresight under the two
        choices.
    boresight_distance_rad
        ``z_b``, the direction's angle from the reference-frame boresight.  The
        bound grows with it, so the largest one of a batch covers the batch.
    """
    if tilt_rad == 0.0:
        return abs(turn_rad)
    product = math.tan(0.5 * tilt_rad) * math.tan(0.5 * boresight_distance_rad)
    if boresight_distance_rad >= math.pi or product >= 1.0:
        return math.inf
    return abs(turn_rad) + 2.0 * math.asin(product)


def turn_about_axis_rad(rotation: Any, axis: Any) -> float:
    """Return the turn about ``axis`` a rotation holds besides tilting ``axis``.

    The rotation is the shortest one that carries ``axis`` to its image, after a
    turn by the returned angle about ``axis``.
    """
    matrix = np.asarray(rotation, dtype=np.float64)
    unit = np.asarray(axis, dtype=np.float64)
    skew = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    )
    return math.atan2(
        float(unit @ skew), float(np.trace(matrix)) - float(unit @ matrix @ unit)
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

    def tilt_rad(self, row: int) -> float:
        """Return the angle between an antenna's vertical and the reference one."""
        east, north, up = (float(value) for value in self.rotations[row][2])
        return math.atan2(math.hypot(east, north), up)

    def horizontal(
        self, row: int, directions: DirectionBatch
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(alt_rad, az_rad)`` of a batch at one antenna."""
        rotation = self.rotations[row]
        if np.array_equal(rotation, np.eye(3)):
            return directions.alt_rad, directions.az_rad

        def compute() -> tuple[Any, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            reference = np.stack(
                (directions.dir_l, directions.dir_m, directions.dir_n), axis=-1
            )
            east, north, up = (reference @ rotation.T).T
            return self, np.arctan2(up, np.hypot(east, north)), np.arctan2(east, north)

        # Once per time step, not once per channel and term (row P1).
        _, alt, az = directions.memoized(("antenna_horizontal", id(self), row), compute)
        return alt, az

    def to_antenna(self, row: int, vector_enu: Any) -> npt.NDArray[np.float64]:
        """Return one vector's components in the antenna's own frame."""
        return self.rotations[row] @ np.asarray(vector_enu, dtype=np.float64)

    def to_reference(self, row: int, vector_enu: Any) -> npt.NDArray[np.float64]:
        """Return the reference components of a vector given in the antenna's frame."""
        return self.rotations[row].T @ np.asarray(vector_enu, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class SharedArrayGeometry:
    """An ``array_reference`` choice and the error its document accepts.

    A term holding one evaluates at the array reference position and calls
    :meth:`violation` with its own bound for the directions it was given.

    Parameters
    ----------
    document_path
        The block that states the choice, for the refusal: ``receptors``,
        ``jones.T`` or ``jones.Z``.
    frames
        The antennas' own frames, the geometry the choice leaves out.
    antenna_names, distances_m
        Each antenna's name and horizontal distance from the reference.
    tolerances
        ``array_reference_tolerance`` as written, by field name.
    """

    document_path: str
    frames: AntennaLocalFrames
    antenna_names: tuple[str, ...]
    distances_m: tuple[float, ...]
    tolerances: Mapping[str, float]

    def __post_init__(self) -> None:
        rows = self.frames.n_antenna_rows
        if len(self.antenna_names) != rows or len(self.distances_m) != rows:
            raise ValueError(
                "SharedArrayGeometry needs one name and one distance per antenna row"
            )
        tolerances = {name: float(value) for name, value in self.tolerances.items()}
        if not all(math.isfinite(v) and v > 0.0 for v in tolerances.values()):
            raise ValueError("SharedArrayGeometry tolerances must be positive")
        object.__setattr__(self, "tolerances", MappingProxyType(tolerances))

    @classmethod
    def from_site(
        cls,
        *,
        document_path: str,
        latitude_deg: float,
        longitude_deg: float,
        height_m: float,
        positions_enu_m: Any,
        antenna_names: Sequence[str],
        tolerances: Mapping[str, float],
    ) -> SharedArrayGeometry:
        """Build the geometry of antennas given by their reference ENU offsets."""
        offsets = np.asarray(positions_enu_m, dtype=np.float64).reshape(-1, 3)
        return cls(
            document_path=document_path,
            frames=AntennaLocalFrames.from_site(
                latitude_deg=latitude_deg,
                longitude_deg=longitude_deg,
                height_m=height_m,
                positions_enu_m=offsets,
            ),
            antenna_names=tuple(str(name) for name in antenna_names),
            distances_m=tuple(float(math.hypot(x, y)) for x, y, _ in offsets),
            tolerances=tolerances,
        )

    def violation(
        self,
        row: int,
        bound_of: Callable[[int], float],
        *,
        tolerance: str,
        quantity: str,
        unit: str,
        unbounded_where: str,
        time_idx: int,
        unbounded_remedy: str | None = None,
    ) -> str | None:
        """Return why this antenna row cannot use the reference angles, or ``None``.

        ``bound_of`` gives an antenna row's largest possible error for the
        directions at hand.  The text names the antenna with the largest one, not
        the row that was asked about, so that one change of the tolerance is
        enough for this time sample.

        ``inf`` means there is no bound, for the reason ``unbounded_where`` gives,
        and ``nan`` that the bound could not be computed.  Neither is within any
        tolerance.  ``unbounded_remedy`` replaces the advice to use
        ``per_antenna`` where that choice has no value either.
        """
        accepted = self.tolerances[tolerance]
        if bound_of(row) <= accepted:
            return None
        bounds = [bound_of(index) for index in range(len(self.antenna_names))]
        worst = int(np.argmax(bounds))  # The first ``nan``, where there is one.
        per_antenna = (
            "Use 'per_antenna', which takes the angles at each antenna and has no "
            "such error"
        )
        # Rounded up, so the printed number is itself a sufficient tolerance.
        shown = float(
            Context(prec=3, rounding=ROUND_CEILING).create_decimal_from_float(
                bounds[worst]
            )
        )
        if math.isnan(bounds[worst]):
            size = (
                "has an error that cannot be computed, because a direction or a "
                "value the bound reads is not a number"
            )
            remedy = "Correct that input."
        elif math.isinf(bounds[worst]):
            size = f"has no bound, because {unbounded_where}"
            remedy = unbounded_remedy or f"{per_antenna}."
        else:
            size = f"can be off by {shown:.3g}{unit}"
            remedy = f"{per_antenna}, or state a larger tolerance."
        return (
            f"{self.document_path}.antenna_geometry: 'array_reference' gives every "
            "antenna the angles at the array reference position. Antenna "
            f"{self.antenna_names[worst]!r} is {self.distances_m[worst]:.6g} m from "
            f"it, and for the directions at time sample {time_idx} its {quantity} "
            f"{size}; array_reference_tolerance.{tolerance} accepts "
            f"{accepted:.3g}{unit}. {remedy}"
        )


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
