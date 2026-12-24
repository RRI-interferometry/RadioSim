"""The batch of sky directions every Jones term is evaluated over.

The Jones contract is direction-batched rather than scalar
(``compute_jones(source_idx: int)``), and :class:`DirectionBatch` is the batch: one immutable, host-side, ``float64``
description of every direction a solver has resolved for one
``(time, frequency)`` step.

Why the batch carries two frames
--------------------------------
``(alt, az)`` alone is not sufficient.  The parallactic-angle term ``P`` is
defined in the equatorial frame, so ``ra_rad``, ``dec_rad`` and
``hour_angle_rad`` are first-class fields rather than something each term
re-derives, differently, from whatever it happens to have.

They are the **apparent** equatorial description of the very same directions,
derived here from the horizontal one with the direction of the celestial pole
and the local apparent sidereal time, via the exact inverse of the transform that
produced ``(alt, az)``.  The direct solvers pass the Celestial Intermediate Pole
that astropy's own ``AltAz`` transform turns about
(:func:`~radiosim.core.jones.antenna_geometry.apparent_celestial_pole`); the
``mmode`` solver passes the site's geodetic latitude, the pole its operational
tangent pair is built on.  Three consequences, all deliberate:

* The two halves cannot disagree.  Pairing a catalogue ICRS position with an
  apparent sidereal time would be inconsistent at the equinox-of-date level --
  of order ``1e-2`` radians in 2025 -- and a field rotation computed from the
  mismatched pair would inherit that error.
* The quadrant survives, because the hour angle comes from a two-argument
  arctangent of the same two components the forward transform used, not from an
  arcsine that folds two solutions together.
* The batch works for a sky in any frame.  A HEALPix map may be stored in
  galactic coordinates and has no right ascension to read; its directions still
  have an apparent equatorial description, and this is it.

``ra_rad`` is therefore an *apparent* right ascension of date, not a catalogue
ICRS one.  A term that needs the catalogue position of a source needs the sky
model, not the direction batch.

Why the arrays are host arrays
------------------------------
The host boundary is fixed: astropy coordinate work is host-side by
design and its outputs cross to the backend exactly once per time step.
``DirectionBatch`` sits on the host side of that boundary.  A term that needs a
device array asks the backend for one; a term that needs a host-side scalar
quantity -- an elevation for a mapping function, say -- reads it here instead of
copying back from the device, which is what makes the
"no host-side branch on a traced array" rule satisfiable.

Field naming
------------
The direction cosines are conventionally named ``l``, ``m``, ``n``.  ``l`` is an
ambiguous identifier that the repository's own lint configuration rejects
(ruff ``E741``), and ``n`` would collide with ``n_dir``, so the fields carry the
solvers' existing spelling -- ``dir_l``, ``dir_m``, ``dir_n`` -- which is also
what ``visibility_healpix`` already calls them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, fields
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from typing_extensions import override

__all__ = [
    "DirectionBatch",
    "DirectionBatchError",
    "equatorial_from_horizontal",
    "hour_angle_from_lst",
]


class DirectionBatchError(ValueError):
    """A direction batch was constructed from inconsistent inputs."""


#: The eight per-direction arrays, in declaration order.
_ARRAY_FIELDS = (
    "alt_rad",
    "az_rad",
    "dir_l",
    "dir_m",
    "dir_n",
    "ra_rad",
    "dec_rad",
    "hour_angle_rad",
)


def _read_only_float64(name: str, values: Any) -> npt.NDArray[np.float64]:
    """Return one owned, C-contiguous, finite, read-only ``float64`` array."""
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if array.ndim != 1:
        raise DirectionBatchError(
            f"DirectionBatch.{name} must be a one-dimensional array, got "
            f"{array.ndim} dimensions"
        )
    if not np.all(np.isfinite(array)):
        raise DirectionBatchError(f"DirectionBatch.{name} must be finite")
    array.setflags(write=False)
    return array


def _wrap_to_pi(values: Any) -> npt.NDArray[np.float64]:
    """Wrap angles to ``[-pi, pi)``."""
    array = np.asarray(values, dtype=np.float64)
    return np.mod(array + np.pi, 2.0 * np.pi) - np.pi


def hour_angle_from_lst(
    local_sidereal_time_rad: float,
    ra_rad: Any,
) -> npt.NDArray[np.float64]:
    """Return the local apparent hour angle, wrapped to ``[-pi, pi)``.

    ``H = LST - RA``, with both angles in the same (apparent) frame.  The wrap is
    explicit so that every consumer sees the same branch: a term that needs
    ``cos H`` or ``sin H`` is indifferent, but one that compares hour angles is
    not.
    """
    return _wrap_to_pi(float(local_sidereal_time_rad) - np.asarray(ra_rad))


# |sin(dec)| above which ``equatorial_from_horizontal`` uses its
# well-conditioned forms: cos(dec) < 1/2, dec beyond 60 degrees.
_NEAR_POLE_SIN_DECLINATION = math.sqrt(3.0) / 2.0


def equatorial_from_horizontal(
    *,
    alt_rad: Any,
    az_rad: Any,
    latitude_rad: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return ``(hour_angle_rad, dec_rad)`` for topocentric ``(alt, az)``.

    The exact inverse of the standard horizontal transform, with azimuth measured
    North through East::

        sin(dec)          =  sin(lat) sin(alt) + cos(lat) cos(alt) cos(az)
        cos(dec) sin(H)   = -cos(alt) sin(az)
        cos(dec) cos(H)   =  cos(lat) sin(alt) - sin(lat) cos(alt) cos(az)

    The hour angle comes from the two-argument arctangent of the last two, so it
    keeps the quadrant that an arcsine of either one alone would lose.  At a
    celestial pole both components vanish and the hour angle is undefined; the
    arctangent returns ``0`` there, which is the conventional choice and is
    harmless because every direction-dependent use of ``H`` is multiplied by
    ``cos(dec)``.
    """
    altitude, azimuth = np.broadcast_arrays(
        np.asarray(alt_rad, dtype=np.float64), np.asarray(az_rad, dtype=np.float64)
    )
    latitude = float(latitude_rad)
    sin_latitude = math.sin(latitude)
    cos_latitude = math.cos(latitude)

    sin_altitude = np.sin(altitude)
    cos_altitude = np.cos(altitude)
    cos_azimuth = np.cos(azimuth)

    sin_declination = sin_latitude * sin_altitude + cos_latitude * (
        cos_altitude * cos_azimuth
    )
    east_component = -cos_altitude * np.sin(azimuth)
    meridian_component = np.asarray(
        cos_latitude * sin_altitude - sin_latitude * cos_altitude * cos_azimuth
    )
    declination = np.asarray(np.arcsin(np.clip(sin_declination, -1.0, 1.0)))
    # The meridian component cancels next to a celestial pole, and the arcsine
    # of sin(dec) loses precision there: both err by about 1e-16 / cos(dec).
    # Where cos(dec) < 1/2 they are formed again without cancellation; every
    # other direction keeps the bits of the expressions above. The north
    # celestial pole lies at (alt, az) = (lat, 0) and the south one at
    # (-lat, pi), so next to the pole on the side of sin(dec),
    # sin(alt -+ lat) +- 2 sin(lat) cos(alt) {sin, cos}^2(az / 2) has an exact
    # difference alt -+ lat and no term larger than cos(dec), also at a site
    # near a geographic pole, where the azimuth of such a direction is
    # arbitrary. cos(dec) is then the length of the (meridian, east) pair.
    near_pole = np.abs(sin_declination) > _NEAR_POLE_SIN_DECLINATION
    if np.any(near_pole):
        half_azimuth = 0.5 * azimuth[near_pole]
        altitude_near = altitude[near_pole]
        cos_altitude_near = cos_altitude[near_pole]
        well_conditioned = np.where(
            sin_declination[near_pole] >= 0.0,
            np.sin(altitude_near - latitude)
            + 2.0 * sin_latitude * cos_altitude_near * np.sin(half_azimuth) ** 2,
            np.sin(altitude_near + latitude)
            - 2.0 * sin_latitude * cos_altitude_near * np.cos(half_azimuth) ** 2,
        )
        meridian_component[near_pole] = well_conditioned
        declination[near_pole] = np.arctan2(
            sin_declination[near_pole],
            np.hypot(well_conditioned, east_component[near_pole]),
        )
    hour_angle = np.arctan2(east_component, meridian_component)
    return hour_angle, declination[()]


@dataclass(frozen=True, eq=False)
class DirectionBatch:
    """One immutable batch of sky directions for one ``(time, frequency)`` step.

    Parameters
    ----------
    alt_rad, az_rad : ndarray
        Topocentric altitude and azimuth in radians, azimuth measured North
        through East -- the astropy ``AltAz`` convention the solvers already use.
    dir_l, dir_m, dir_n : ndarray
        Direction cosines in the local ENU frame: ``l`` East, ``m`` North,
        ``n`` Up.
    ra_rad, dec_rad : ndarray
        **Apparent** right ascension and declination of date, in radians -- the
        equatorial description of the same directions, not a catalogue position.
    hour_angle_rad : ndarray
        Local apparent hour angle in radians, wrapped to ``[-pi, pi)``.
    n_dir : int
        The number of directions.  Passed explicitly and checked against every
        array, so a batch assembled from mismatched masks fails at construction
        rather than inside a term.
    pole_altitude_rad, pole_azimuth_rad : float, optional
        The topocentric direction of the (north) celestial pole the equatorial
        half is referred to.  ``P`` measures its angles about this pole, the
        one the sky's ``(North, East)`` basis is built on.  ``None`` for a batch
        assembled by hand without one, which ``P`` refuses.

    Notes
    -----
    Every array is copied, promoted to ``float64``, checked for finiteness, and
    made read-only, so a term cannot mutate the batch its neighbours will see.
    Equality is identity (``eq=False``): element-wise array comparison has no
    single truth value, and a generated ``__eq__`` would raise rather than
    answer.
    """

    alt_rad: npt.NDArray[np.float64]
    az_rad: npt.NDArray[np.float64]
    dir_l: npt.NDArray[np.float64]
    dir_m: npt.NDArray[np.float64]
    dir_n: npt.NDArray[np.float64]
    ra_rad: npt.NDArray[np.float64]
    dec_rad: npt.NDArray[np.float64]
    hour_angle_rad: npt.NDArray[np.float64]
    n_dir: int
    pole_altitude_rad: float | None = None
    pole_azimuth_rad: float | None = None

    def __post_init__(self) -> None:
        if type(self.n_dir) is not int:
            raise DirectionBatchError("DirectionBatch.n_dir must be an exact int")
        if self.n_dir < 0:
            raise DirectionBatchError("DirectionBatch.n_dir must be non-negative")
        for name in _ARRAY_FIELDS:
            array = _read_only_float64(name, getattr(self, name))
            if array.size != self.n_dir:
                raise DirectionBatchError(
                    f"DirectionBatch.{name} has {array.size} entries but n_dir is "
                    f"{self.n_dir}; every direction array must have exactly n_dir "
                    "entries"
                )
            object.__setattr__(self, name, array)
        if (self.pole_altitude_rad is None) != (self.pole_azimuth_rad is None):
            raise DirectionBatchError(
                "DirectionBatch needs both pole angles or neither of them"
            )
        for name in ("pole_altitude_rad", "pole_azimuth_rad"):
            value = getattr(self, name)
            if value is not None:
                if not math.isfinite(float(value)):
                    raise DirectionBatchError(f"DirectionBatch.{name} must be finite")
                object.__setattr__(self, name, float(value))
        # Not a field: values derived from this batch alone, made once
        # (``memoized``).  A batch belongs to one time step of one solver
        # worker, so the store dies with the step and is never shared.
        object.__setattr__(self, "_memo", {})

    def memoized(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        """Return ``compute()``, evaluated once per ``key`` for this batch.

        For a quantity that depends only on these directions and on run
        constants -- an antenna's own horizontal coordinates, or a
        frequency-independent direction-dependent Jones matrix -- which a solver
        would otherwise recompute for every channel of the step.  ``key`` must
        name everything else the value depends on, and the object it is
        computed from must outlive the batch, or be part of the stored value.
        A NumPy result is made read-only before it is shared.
        """
        memo: dict[Hashable, Any] = self.__dict__["_memo"]
        try:
            return memo[key]
        except KeyError:
            value = compute()
            parts: tuple[Any, ...] = (
                cast("tuple[Any, ...]", value) if isinstance(value, tuple) else (value,)
            )
            for part in parts:
                if isinstance(part, np.ndarray):
                    part.flags.writeable = False
            return memo.setdefault(key, value)

    @classmethod
    def from_horizontal(
        cls,
        *,
        alt_rad: Any,
        az_rad: Any,
        dir_l: Any,
        dir_m: Any,
        dir_n: Any,
        latitude_rad: float,
        local_sidereal_time_rad: float,
        pole_azimuth_rad: float = 0.0,
    ) -> DirectionBatch:
        """Build a batch from a solver's host-preprocessing outputs.

        The direction cosines are passed in rather than recomputed here: each
        solver owns a named ``_host_direction_cosines`` stage and this
        constructor must not become a second, silently divergent copy of that
        trigonometry.

        The equatorial half *is* computed here, from ``(alt, az)`` with the
        celestial pole and the local apparent sidereal time, because there must
        be exactly one definition of it and neither solver had one before.

        ``latitude_rad`` is the altitude of the celestial pole and
        ``pole_azimuth_rad`` its azimuth: the CIP's, with the sidereal time of
        the meridian through it, or the site's geodetic latitude and zero for a
        pole taken along the Earth-fixed axis.
        """
        altitude = np.asarray(alt_rad, dtype=np.float64)
        hour_angle, declination = equatorial_from_horizontal(
            alt_rad=altitude,
            az_rad=np.asarray(az_rad, dtype=np.float64) - float(pole_azimuth_rad),
            latitude_rad=latitude_rad,
        )
        return cls(
            alt_rad=altitude,
            az_rad=az_rad,
            dir_l=dir_l,
            dir_m=dir_m,
            dir_n=dir_n,
            ra_rad=np.mod(float(local_sidereal_time_rad) - hour_angle, 2.0 * np.pi),
            dec_rad=declination,
            hour_angle_rad=hour_angle,
            n_dir=int(altitude.size),
            pole_altitude_rad=float(latitude_rad),
            pole_azimuth_rad=float(pole_azimuth_rad),
        )

    def __len__(self) -> int:
        return self.n_dir

    @property
    def celestial_pole_enu(self) -> tuple[float, float, float]:
        """The unit ``(East, North, Up)`` vector of the celestial pole.

        Raises
        ------
        DirectionBatchError
            The batch was built without a pole.
        """
        if self.pole_altitude_rad is None or self.pole_azimuth_rad is None:
            raise DirectionBatchError(
                "this DirectionBatch carries no celestial pole; build it with "
                "DirectionBatch.from_horizontal"
            )
        horizontal = math.cos(self.pole_altitude_rad)
        return (
            horizontal * math.sin(self.pole_azimuth_rad),
            horizontal * math.cos(self.pole_azimuth_rad),
            math.sin(self.pole_altitude_rad),
        )

    @override
    def __repr__(self) -> str:
        return f"DirectionBatch(n_dir={self.n_dir})"

    @property
    def field_names(self) -> tuple[str, ...]:
        """The declared field names, in order -- used by the contract tests."""
        return tuple(field.name for field in fields(self))
