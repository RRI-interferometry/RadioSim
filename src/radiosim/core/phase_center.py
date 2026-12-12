"""Canonical phase-center identities: zenith drift and a tracked RA/Dec centre."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Final, Literal

from radiosim.core.result import InvalidPhaseCenterError
from radiosim.core.runtime_config import FrozenMapping, json_safe_mapping


@dataclass(frozen=True, slots=True)
class PhaseCenter:
    """The exact immutable zenith-drift phase convention."""

    schema_version: Literal["radiosim.phase-center.v1"] = "radiosim.phase-center.v1"
    kind: Literal["zenith_drift"] = "zenith_drift"
    frame: Literal["altaz"] = "altaz"
    azimuth_rad: float = 0.0
    altitude_rad: float = math.pi / 2.0
    time_dependent: Literal[True] = True
    geometric_phase_sign: Literal[-1] = -1
    w_reference: Literal["n_minus_one"] = "n_minus_one"

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("PhaseCenter cannot be subclassed")

    def __post_init__(self) -> None:
        canonical = (
            type(self.schema_version) is str
            and self.schema_version == "radiosim.phase-center.v1"
            and type(self.kind) is str
            and self.kind == "zenith_drift"
            and type(self.frame) is str
            and self.frame == "altaz"
            and type(self.azimuth_rad) is float
            and type(self.altitude_rad) is float
            and type(self.time_dependent) is bool
            and self.time_dependent is True
            and type(self.geometric_phase_sign) is int
            and self.geometric_phase_sign == -1
            and type(self.w_reference) is str
            and self.w_reference == "n_minus_one"
        )
        try:
            azimuth = float(self.azimuth_rad)
            altitude = float(self.altitude_rad)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidPhaseCenterError(
                "phase-center angles must be finite real numbers"
            ) from exc
        if (
            not canonical
            or isinstance(self.azimuth_rad, bool)
            or isinstance(self.altitude_rad, bool)
            or not math.isfinite(azimuth)
            or not math.isfinite(altitude)
            or not 0.0 <= azimuth < 2.0 * math.pi
            or not -math.pi / 2.0 <= altitude <= math.pi / 2.0
            or azimuth != 0.0
            or altitude != math.pi / 2.0
        ):
            raise InvalidPhaseCenterError(
                "PhaseCenter must use the canonical zenith-drift convention"
            )
        object.__setattr__(self, "azimuth_rad", 0.0)
        object.__setattr__(self, "altitude_rad", math.pi / 2.0)

    def to_snapshot(self) -> FrozenMapping:
        """Return an immutable JSON-safe identity snapshot."""
        return json_safe_mapping(
            {
                "schema_version": self.schema_version,
                "kind": self.kind,
                "frame": self.frame,
                "azimuth_rad": self.azimuth_rad,
                "altitude_rad": self.altitude_rad,
                "time_dependent": self.time_dependent,
                "geometric_phase_sign": self.geometric_phase_sign,
                "w_reference": self.w_reference,
            }
        )


#: The solver-provenance convention literal of a tracked run.  A zenith-drift
#: run keeps ``radiosim.rime-zenith-drift.v1``.
TRACKED_RIME_CONVENTION: Final = "radiosim.rime-tracked-phase-center.v1"
TRACKED_PHASE_CENTER_SCHEMA: Final = "radiosim.tracked-phase-center.v1"
#: How the published ``(u, v, w)`` axes are built; named so a reader of the
#: provenance does not have to infer it.  The phase does not depend on it.
TRACKED_UVW_FRAME: Final = (
    "w_to_apparent_centre.v_to_declared_frame_north.u_eq_v_cross_w"
)
TrackedFrame = Literal["icrs", "fk5"]


@dataclass(frozen=True, slots=True)
class TrackedPhaseCenter:
    """A phase centre fixed in right ascension and declination.

    What is held fixed is the coordinate ``(ra_deg, dec_deg)`` in the stated
    catalogue ``frame`` (``icrs``, or ``fk5`` at a stated Julian ``equinox``).
    Its direction ``s0(t)`` at every sample centre is that coordinate carried
    through the same pressure-zero Astropy ``-> AltAz`` transform, at the same
    location and under the same pinned Earth-orientation table, as every sky
    source, so a source at the centre's coordinate has ``s - s0 = 0`` exactly.

    The geometric phase is ``exp(-2 pi i b.(s - s0(t)) / lambda)``, with ``b``
    the ENU baseline ``x_q - x_p``.  Zenith drift (:class:`PhaseCenter`) is the
    case ``s0 = zenith``.  The beam and every other direction-dependent term
    are not affected: a tracked phase centre is a correlator delay choice, not
    a tracked pointing.

    The published ``(u, v, w)`` axes put ``w`` along ``s0(t)`` and ``v`` along
    the image of the declared frame's local north at the centre (orthogonalized
    to ``w``), with ``u = v x w``; see :func:`phase_center_uvw_axes`.
    """

    frame: TrackedFrame
    ra_deg: float
    dec_deg: float
    name: str
    equinox: str | None = None
    schema_version: Literal["radiosim.tracked-phase-center.v1"] = (
        TRACKED_PHASE_CENTER_SCHEMA
    )
    kind: Literal["tracked"] = "tracked"
    time_dependent: Literal[True] = True
    geometric_phase_sign: Literal[-1] = -1
    w_reference: Literal["phase_center"] = "phase_center"
    uvw_frame: str = TRACKED_UVW_FRAME

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("TrackedPhaseCenter cannot be subclassed")

    def __post_init__(self) -> None:
        canonical = (
            type(self.schema_version) is str
            and self.schema_version == TRACKED_PHASE_CENTER_SCHEMA
            and type(self.kind) is str
            and self.kind == "tracked"
            and type(self.time_dependent) is bool
            and self.time_dependent is True
            and type(self.geometric_phase_sign) is int
            and self.geometric_phase_sign == -1
            and type(self.w_reference) is str
            and self.w_reference == "phase_center"
            and type(self.uvw_frame) is str
            and self.uvw_frame == TRACKED_UVW_FRAME
        )
        if not canonical:
            raise InvalidPhaseCenterError(
                "TrackedPhaseCenter must use the canonical tracked convention"
            )
        if type(self.frame) is not str or self.frame not in ("icrs", "fk5"):
            raise InvalidPhaseCenterError(
                "a tracked phase centre frame must be 'icrs' or 'fk5'"
            )
        if self.frame == "fk5":
            if type(self.equinox) is not str:
                raise InvalidPhaseCenterError(
                    "an fk5 phase centre requires a Julian equinox such as 'J2000.0'"
                )
            object.__setattr__(self, "equinox", _julian_equinox(self.equinox))
        elif self.equinox is not None:
            raise InvalidPhaseCenterError(
                "an icrs phase centre takes no equinox; icrs has none"
            )
        for field_name in ("ra_deg", "dec_deg"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise InvalidPhaseCenterError(f"{field_name} must be a real number")
            if not math.isfinite(float(value)):
                raise InvalidPhaseCenterError(f"{field_name} must be finite")
            object.__setattr__(self, field_name, float(value))
        if not 0.0 <= self.ra_deg < 360.0:
            raise InvalidPhaseCenterError("ra_deg must lie in [0, 360)")
        if not -90.0 <= self.dec_deg <= 90.0:
            raise InvalidPhaseCenterError("dec_deg must lie in [-90, 90]")
        if type(self.name) is not str or not self.name.strip():
            raise InvalidPhaseCenterError("name must be a nonempty string")

    @property
    def epoch_year(self) -> float:
        """The Julian epoch pyuvdata records as ``cat_epoch`` (2000.0 for ICRS)."""
        if self.equinox is None:
            return 2000.0
        return float(self.equinox[1:])

    def sky_coordinate(self) -> Any:
        """Return the fixed coordinate as an Astropy ``SkyCoord``."""
        u: Any = import_module("astropy.units")
        coordinates: Any = import_module("astropy.coordinates")
        time: Any = import_module("astropy.time")

        frame: Any = (
            coordinates.ICRS()
            if self.frame == "icrs"
            else coordinates.FK5(equinox=time.Time(self.equinox))
        )
        return coordinates.SkyCoord(
            ra=self.ra_deg * u.deg, dec=self.dec_deg * u.deg, frame=frame
        )

    def to_snapshot(self) -> FrozenMapping:
        """Return an immutable JSON-safe identity snapshot."""
        return json_safe_mapping(
            {
                "schema_version": self.schema_version,
                "kind": self.kind,
                "frame": self.frame,
                "equinox": self.equinox,
                "ra_deg": self.ra_deg,
                "dec_deg": self.dec_deg,
                "name": self.name,
                "time_dependent": self.time_dependent,
                "geometric_phase_sign": self.geometric_phase_sign,
                "w_reference": self.w_reference,
                "uvw_frame": self.uvw_frame,
            }
        )


AnyPhaseCenter = PhaseCenter | TrackedPhaseCenter


def _julian_equinox(value: str) -> str:
    text = value.strip()
    if not text.startswith("J"):
        raise InvalidPhaseCenterError(
            "equinox must be a Julian epoch string such as 'J2000.0'"
        )
    try:
        year = float(text[1:])
    except ValueError as exc:
        raise InvalidPhaseCenterError(
            "equinox must be a Julian epoch string such as 'J2000.0'"
        ) from exc
    if not math.isfinite(year):
        raise InvalidPhaseCenterError("equinox must be finite")
    return f"J{year!r}"


def phase_center_from_snapshot(snapshot: Mapping[str, Any]) -> AnyPhaseCenter:
    """Rebuild either phase-centre kind from its :meth:`to_snapshot` mapping."""
    data = dict(snapshot)
    kind = data.get("kind")
    if kind == "zenith_drift":
        return PhaseCenter(**data)
    if kind == "tracked":
        return TrackedPhaseCenter(**data)
    raise InvalidPhaseCenterError(f"unknown phase-centre kind {kind!r}")


def phase_center_enu(
    phase_center: TrackedPhaseCenter, obstime: Any, location: Any
) -> Any:
    """Return the ``(3,)`` ENU unit vector ``s0`` of the centre at one time.

    The same transform and the same direction-cosine expression the solvers
    apply to every source: ``frame -> AltAz(obstime, location)`` with Astropy's
    default zero pressure, then ``(cos alt sin az, cos alt cos az, sin alt)``.
    The caller supplies the pinned Earth-orientation context.
    """
    import numpy as np

    coordinates: Any = import_module("astropy.coordinates")
    altaz: Any = phase_center.sky_coordinate().transform_to(
        coordinates.AltAz(obstime=obstime, location=location)
    )
    alt = np.atleast_1d(np.asarray(altaz.alt.rad, dtype=np.float64))
    az = np.atleast_1d(np.asarray(altaz.az.rad, dtype=np.float64))
    return np.array(
        [
            float((np.cos(alt) * np.sin(az))[0]),
            float((np.cos(alt) * np.cos(az))[0]),
            float(np.sin(alt)[0]),
        ],
        dtype=np.float64,
    )


def phase_center_uvw_axes(
    phase_center: TrackedPhaseCenter, obstime: Any, location: Any
) -> Any:
    """Return the ``(3, 3)`` ENU rows ``(u_hat, v_hat, w_hat)`` at one time.

    ``w_hat`` is :func:`phase_center_enu`.  ``v_hat`` is the image in ENU of
    the declared frame's local north at the centre -- the exact derivative of
    the pressure-zero frame -> AltAz map (:mod:`radiosim.core.apparent_tangents`)
    -- with its ``w_hat`` component removed and normalized; ``u_hat = v_hat x
    w_hat``.  This is pyuvdata's projected ``uvw`` frame: ``w`` toward the
    apparent topocentric centre and ``v`` turned by ``phase_center_frame_pa``
    onto the phase frame's north.
    """
    import numpy as np

    from radiosim.core.apparent_tangents import (
        apparent_enu_tangents,
        icrs_unit_vectors,
        single_time,
    )

    w_hat = phase_center_enu(phase_center, obstime, location)
    position, _east, north = icrs_unit_vectors(phase_center.sky_coordinate())
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    frame = coordinates.AltAz(
        obstime=single_time(obstime), location=location, pressure=0 * u.hPa
    )
    (north_enu,) = apparent_enu_tangents(
        np.asarray(position, dtype=np.float64).reshape(1, 3),
        (np.asarray(north, dtype=np.float64).reshape(1, 3),),
        frame,
    )
    v_raw = np.asarray(north_enu, dtype=np.float64).reshape(3)
    v_raw = v_raw - w_hat * float(np.dot(v_raw, w_hat))
    v_hat = v_raw / float(np.linalg.norm(v_raw))
    u_hat = np.cross(v_hat, w_hat)
    return np.stack((u_hat, v_hat, w_hat), axis=0)


def tracked_uvw_m(
    phase_center: TrackedPhaseCenter,
    *,
    times: Any,
    location: Any,
    baseline_vectors_enu_m: Any,
) -> Any:
    """Return ``(n_time, n_baseline, 3)`` published ``uvw`` in metres.

    ``times`` is an Astropy ``Time`` array of sample centres.  Each row is
    ``b . (u_hat, v_hat, w_hat)`` with ``b = x_q - x_p`` in ENU; the sign is
    pyuvdata's (``uvw = x_2 - x_1``).  The caller supplies the pinned
    Earth-orientation context.
    """
    import numpy as np

    vectors = np.asarray(baseline_vectors_enu_m, dtype=np.float64)
    rows = [
        vectors @ phase_center_uvw_axes(phase_center, times[index], location).T
        for index in range(len(times))
    ]
    return np.stack(rows, axis=0) if rows else np.zeros((0, len(vectors), 3))


def require_tracked_phase_center(value: object) -> TrackedPhaseCenter | None:
    """Accept ``None`` (zenith drift) or an exact :class:`TrackedPhaseCenter`."""
    if value is None or type(value) is TrackedPhaseCenter:
        return value
    if type(value) is PhaseCenter:
        # The canonical zenith drift is the solvers' ``None``.
        return None
    raise TypeError("phase_center must be None or an exact TrackedPhaseCenter")
