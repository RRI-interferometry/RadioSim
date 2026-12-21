"""The receptor-frame rotation (P).

``P_p(s, t)`` is the rotation that carries the celestial ``(North, East)``
tangent pair the coherency is stated in onto the pair antenna ``p``'s receptors
point along, for a beam that carries no feed orientation of its own (a scalar
beam ``E = e I2``, or a squinted beam built from one).  It is one real rotation
per antenna and direction::

    P_p(s, t) = R(beta_p(s, t))

    R(a) = [[ cos a,  sin a ],
            [-sin a,  cos a ]]

the same ``R`` the receptor mathematics uses (``docs/user_guide/jones_matrices.rst``),
so ``C_p P_p = M(basis) R(chi_p + beta_p)`` exactly.  ``beta`` comes from the
one array-wide ``receptors.frame`` setting (owner decisions D01 and D02):

``celestial``
    ``beta = 0``.  The receptors follow celestial North and East at every
    direction; ``P`` is not in the chain.
``az_za``
    ``beta = psi(s) + nasmyth_p el(s)``, with the parallactic angle::

        psi(H, dec, lat) = atan2( sin H cos lat,
                                  sin lat cos dec - cos lat sin dec cos H )

    Each direction's receptors follow that direction's own vertical circle:
    the per-direction rotation of pyuvsim, matvis, WODEN and OSKAR, and what
    ``jones.P`` applied to alt-az mounts before this setting existed.
    Undefined at the zenith, so a direction exactly there is rejected
    (:class:`~radiosim.core.receptor.ReceptorFrameDomainError`).
``ludwig3``
    ``beta = psi_b(s) + pi - A_b(s) + gamma_p + nasmyth_p el_b``: Ludwig's
    third definition of co-polarization (A. C. Ludwig, IEEE Trans. Antennas
    Propag. 21, 116, 1973) about the antenna's boresight.  ``psi_b`` is the
    position angle of the boresight seen from ``s`` (North through East),
    ``A_b`` the azimuth of ``s`` about the boresight (North through East in
    the antenna's beam frame), ``gamma_p`` the parked feed angle of a rotating
    dish parked at the zenith and ``el_b`` the boresight elevation.  The
    co-polar pair of a ground-fixed feed is orthonormal at every direction and
    equals the feeds' own ground orientation at the boresight; the
    combination ``psi_b - A_b`` is regular there.  It is a rotation, not the
    projected dipole: the non-orthogonal, unequal-norm response of a real
    short dipole is the full-efield ``short_dipole`` beam's.

Antennas the frame does not rotate
----------------------------------
``equatorial`` mounts (feeds that track the sky) and full-efield beams (whose
``E`` already maps the celestial pair into the beam's own feed frame) get
``beta = 0`` under every frame.

Mounts
------
``nasmyth_p`` is the signed elevation coefficient of each antenna's
``mount_type`` (``core/instrument.py``):

====================  ==========  ======================================
``mount_type``        nasmyth     Meaning
====================  ==========  ======================================
``alt-az``            ``0``       dish turns in azimuth and elevation
``equatorial``        ``0``       feeds track the sky; never rotated
``fixed``             ``0``       feeds fixed to the ground
``alt-az+nasmyth-r``  ``+1``      Nasmyth right: ``+ el``
``alt-az+nasmyth-l``  ``-1``      Nasmyth left: ``- el``
====================  ==========  ======================================

The Nasmyth sign was verified from first principles by ray-tracing a
cabin-fixed dipole back through the tertiary and the dish mirrors
(``tests/unit/test_core/test_body_frame.py``): a tertiary sending the beam to
the right of an observer behind the dish looking out along the boresight gives
``+ el``.  The squint feed ray reads the same coefficient
(:mod:`radiosim.core.beam.body_frame`).

An **unspecified** mount (``None``) is the ``fixed`` case.  Any value outside
the five listed mount types is rejected at resolution (R12).

Chain position
--------------
``P`` sits **sky-side** of ``C`` and ``E``.  For a circular receptor a
correlator-side placement would produce ``P C`` and apply a real 2x2 rotation
to the ``(R, L)`` output pair.  The sky-side placement produces ``C P``; since
``S R(beta_p) = diag(e^{-i beta_p}, e^{+i beta_p}) S``, its circular effect is
a pair of opposite phases.

Whose horizon, and which pole
-----------------------------
``psi``, ``el``, ``A_b`` and the boresight belong to the antenna.  Under
``receptors.antenna_geometry: per_antenna`` they are taken in each antenna's own
East-North-Up frame (:mod:`radiosim.core.jones.antenna_geometry`), so a feed's
vertical is its own; under ``array_reference`` every antenna uses the array
reference position's, and the term refuses directions for which that can turn an
antenna's feeds by more than ``receptors.array_reference_tolerance``.

The celestial pole the angles are measured about is the one the direction batch
carries, because ``P`` acts on components in the sky's ``(North, East)`` pair
and that pair is built on the same pole.  The result does not depend on which
pole both use.

Statelessness
-------------
Angles are recomputed on every call rather than memoized against the last
direction batch.  ``execute_time_blocks`` may evaluate two time steps
concurrently, so a cache keyed on the batch would be a data race with a wrong
answer rather than a slow one.

References
----------
Thompson, Moran & Swenson (2017), *Interferometry and Synthesis in Radio
Astronomy*, 3rd ed., Section 4.5 and Appendix 4.1.
Hamaker, Bregman & Sault (1996), A&AS 117, 137, Section 5.
Ludwig (1973), IEEE Trans. Antennas Propag. 21, 116.
Smirnov (2011), A&A 527, A106 (Paper I), Section 6.4.
The pyuvdata/CASA ``parangle`` convention.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from radiosim.core.jones.antenna_geometry import (
    az_za_angle_bound_rad,
    ludwig3_angle_bound_rad,
    turn_about_axis_rad,
)
from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.directions import equatorial_from_horizontal
from radiosim.core.jones_errors import require_finite_jones_block

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.core.jones.antenna_geometry import (
        AntennaLocalFrames,
        SharedArrayGeometry,
    )
    from radiosim.core.jones.directions import DirectionBatch

__all__ = [
    "MOUNT_FACTORS",
    "ROTATING_MOUNT_TYPES",
    "SUPPORTED_MOUNT_TYPES",
    "ParallacticAngleJones",
    "mount_factors",
    "parallactic_angle",
]

#: ``mount_type`` -> ``(eta, nasmyth)``: the parallactic factor and the signed
#: elevation term.  The table, as data, so the five rows exist in
#: exactly one place.
MOUNT_FACTORS: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "alt-az": (1.0, 0.0),
        "equatorial": (0.0, 0.0),
        "fixed": (0.0, 0.0),
        "alt-az+nasmyth-r": (1.0, 1.0),
        "alt-az+nasmyth-l": (1.0, -1.0),
    }
)

#: The five mount types ``P`` models, in the order rejection R12 names them.
SUPPORTED_MOUNT_TYPES: Final[tuple[str, ...]] = (
    "alt-az",
    "equatorial",
    "fixed",
    "alt-az+nasmyth-l",
    "alt-az+nasmyth-r",
)

#: The mounts whose dish turns in azimuth.  A dish of one of these parked with
#: its boresight exactly at the zenith has no azimuth, which is why the
#: ``ludwig3`` frame needs a parked feed angle for it.
ROTATING_MOUNT_TYPES: Final[frozenset[str]] = frozenset(
    {"alt-az", "alt-az+nasmyth-l", "alt-az+nasmyth-r"}
)

#: An unspecified mount is the ``fixed`` case; see the module docstring.
_UNSPECIFIED_MOUNT: Final[str] = "fixed"

#: The receptor frames, in the order ``receptors.frame`` documents them.
_FRAMES: Final[tuple[str, ...]] = ("celestial", "az_za", "ludwig3")

#: The binary64 altitude of the zenith; ``az_za`` rejects a direction there.
_ZENITH_ALTITUDE_RAD: Final[float] = math.pi / 2.0


def mount_factors(mount_type: str | None) -> tuple[float, float]:
    """Return ``(eta, nasmyth)`` for one resolved mount type.

    Parameters
    ----------
    mount_type : str or None
        A value from :data:`SUPPORTED_MOUNT_TYPES`, or ``None`` for an
        instrument source that carried no mount metadata.

    Returns
    -------
    tuple
        The parallactic factor and the signed elevation coefficient.

    Raises
    ------
    ValueError
        The mount type is outside the five ``P`` models.  Reaching this from a
        configuration is rejection R12, which is raised with the antenna number
        by :func:`~radiosim.core.jones_terms.resolve_jones_terms`; this is the
        constructor's own last line of defence.
    """
    if mount_type is None:
        return MOUNT_FACTORS[_UNSPECIFIED_MOUNT]
    try:
        return MOUNT_FACTORS[mount_type]
    except (KeyError, TypeError):
        raise ValueError(
            f"mount_type={mount_type!r} is not one of the five mount types the "
            f"parallactic-angle term models: {', '.join(SUPPORTED_MOUNT_TYPES)}."
        ) from None


def parallactic_angle(
    *,
    hour_angle_rad: Any,
    dec_rad: Any,
    latitude_rad: float,
) -> npt.NDArray[np.float64]:
    """Return the parallactic angle for each direction, in radians.

    The closed form, using the two-argument arctangent so the
    quadrant is correct over the whole sky.  Public because it is the quantity
    the invariant tests compare against an independent oracle, and because a
    caller that wants the angle without the matrix should not have to invert one.

    Parameters
    ----------
    hour_angle_rad, dec_rad : array_like
        The apparent local hour angle and declination of each direction --
        ``DirectionBatch.hour_angle_rad`` and ``DirectionBatch.dec_rad``, which
        are derived together from the same horizontal pair and therefore cannot
        disagree.
    latitude_rad : float
        The altitude of the celestial pole, the same one the pair was derived
        with: the site's geodetic latitude when the pole is the Earth-fixed axis.

    Returns
    -------
    ndarray
        ``float64`` angles in ``[-pi, pi]``, measured North through East: the
        position angle of the zenith as seen from the direction.
    """
    hour_angle = np.asarray(hour_angle_rad, dtype=np.float64)
    dec = np.asarray(dec_rad, dtype=np.float64)
    sin_latitude = math.sin(float(latitude_rad))
    cos_latitude = math.cos(float(latitude_rad))
    return np.arctan2(
        np.sin(hour_angle) * cos_latitude,
        sin_latitude * np.cos(dec) - cos_latitude * np.sin(dec) * np.cos(hour_angle),
    )


@dataclass(frozen=True, slots=True)
class _FrameRow:
    """One antenna row's resolved frame rule, frozen at construction."""

    rule: str  # "identity", "az_za" or "ludwig3"
    nasmyth: float
    body_frame: Any  # ResolvedBodyFrame | None
    parked_feed_angle_rad: float
    boresight_altitude_rad: float


class ParallacticAngleJones(JonesTerm):
    """The receptor-frame rotation ``P``, built from ``receptors.frame``.

    Constructed by the solver, never from a document: ``P`` is solver-owned,
    built once per solve from the resolved receptor set, the beam assignments
    and the site latitude.  It is in the chain only when the frame is
    ``az_za`` or ``ludwig3`` and rotates at least one antenna.

    Parameters
    ----------
    latitude_rad : float
        The array's geodetic latitude in radians.
    frame : str
        ``"celestial"``, ``"az_za"`` or ``"ludwig3"``.
    antennas : sequence of ReceptorFrameAntenna
        One entry per solver antenna row, in row order
        (:func:`radiosim.core.receptor.receptor_frame_plan`).
    local_frames : AntennaLocalFrames, optional
        Each antenna row's own horizon frame (``per_antenna`` geometry).
        ``None`` evaluates every row at the array reference position
        (``array_reference``).
    shared_geometry : SharedArrayGeometry, optional
        The error an ``array_reference`` document accepts; excludes
        ``local_frames``.  ``None`` with no ``local_frames`` checks nothing.

    Raises
    ------
    ValueError
        The latitude is not finite, the frame is unknown, ``antennas`` is
        empty, an entry's mount is outside the five modelled mounts, or a
        ``ludwig3`` row parked at the zenith carries no parked feed angle.
    """

    def __init__(
        self,
        *,
        latitude_rad: float,
        frame: str,
        antennas: Sequence[Any],
        local_frames: AntennaLocalFrames | None = None,
        shared_geometry: SharedArrayGeometry | None = None,
    ) -> None:
        latitude = float(latitude_rad)
        if not math.isfinite(latitude):
            raise ValueError("ParallacticAngleJones latitude_rad must be finite")
        if frame not in _FRAMES:
            raise ValueError(f"frame={frame!r} is not one of {', '.join(_FRAMES)}")
        entries = tuple(antennas)
        if not entries:
            raise ValueError(
                "ParallacticAngleJones antennas must have one entry per antenna row"
            )
        if local_frames is not None and local_frames.n_antenna_rows != len(entries):
            raise ValueError(
                "ParallacticAngleJones local_frames must have one row per antenna row"
            )
        if shared_geometry is not None and (
            local_frames is not None
            or shared_geometry.frames.n_antenna_rows != len(entries)
        ):
            raise ValueError(
                "ParallacticAngleJones shared_geometry needs one row per antenna row "
                "and no local_frames"
            )
        from radiosim.core.beam.body_frame import (
            boresight_altitude_rad,
            resolve_body_frame,
        )

        rows: list[_FrameRow] = []
        for entry in entries:
            _eta, nasmyth = mount_factors(entry.mount_type)
            body_frame = resolve_body_frame(entry.mount_type, entry.pointing, latitude)
            if not entry.rotated or frame == "celestial":
                rule = "identity"
            else:
                rule = frame
            parked = 0.0
            if rule == "ludwig3" and entry.parked_at_zenith:
                if entry.parked_feed_angle_rad is None:
                    raise ValueError(
                        f"antenna {entry.antenna_id.name!r} is a rotating dish "
                        "parked at the zenith and has no parked feed angle"
                    )
                parked = float(entry.parked_feed_angle_rad)
            rows.append(
                _FrameRow(
                    rule=rule,
                    nasmyth=nasmyth,
                    body_frame=body_frame,
                    parked_feed_angle_rad=parked,
                    boresight_altitude_rad=boresight_altitude_rad(body_frame),
                )
            )
        self._latitude_rad = latitude
        self._local_frames = local_frames
        self._shared_geometry = shared_geometry
        self._frame = frame
        self._rows = tuple(rows)
        self._mount_types = tuple(entry.mount_type for entry in entries)

    @property
    @override
    def name(self) -> str:
        return "P"

    @property
    @override
    def term_status(self) -> str:
        """``"implemented"``: ``P`` carries the exact mathematics."""
        return "implemented"

    @property
    def latitude_rad(self) -> float:
        """The array reference position's geodetic latitude."""
        return self._latitude_rad

    @property
    def frame(self) -> str:
        """The receptor frame this term applies."""
        return self._frame

    @property
    def antenna_geometry(self) -> str:
        """``per_antenna`` or ``array_reference``."""
        return "array_reference" if self._local_frames is None else "per_antenna"

    @property
    def shared_geometry(self) -> SharedArrayGeometry | None:
        """The error an ``array_reference`` document accepts, or ``None``."""
        return self._shared_geometry

    @property
    def mount_types(self) -> tuple[str | None, ...]:
        """One resolved mount type per antenna row, in row order."""
        return self._mount_types

    @property
    @override
    def is_direction_dependent(self) -> bool:
        """``True``: the frame angle varies across the field."""
        return True

    @property
    @override
    def is_time_dependent(self) -> bool:
        """``True``: a fixed direction's celestial basis turns with the sky."""
        return True

    @property
    @override
    def is_frequency_dependent(self) -> bool:
        """``False``: a geometric rotation of the feeds is achromatic."""
        return False

    @override
    def is_diagonal(self) -> bool:
        """``True`` only when the term is exactly ``I2`` for every row."""
        return self.is_identity()

    @override
    def is_scalar(self) -> bool:
        """``True`` under the same condition that makes every ``P`` exactly ``I2``."""
        return self.is_identity()

    @override
    def is_unitary(self) -> bool:
        """``True`` always: a real rotation is orthogonal, so ``P P^H = I2``."""
        return True

    def is_identity(self) -> bool:
        """``True`` when no row is rotated: ``celestial``, or nothing to rotate."""
        return all(row.rule == "identity" for row in self._rows)

    def rotates_row(self, antenna_idx: int) -> bool:
        """Return whether antenna row ``antenna_idx`` is rotated by the frame."""
        return self._rows[int(antenna_idx)].rule != "identity"

    def row_rule(self, antenna_idx: int) -> str:
        """Return row ``antenna_idx``'s rule: ``identity``, ``az_za`` or ``ludwig3``."""
        return self._rows[int(antenna_idx)].rule

    def elevation_coefficient(self, antenna_idx: int) -> float:
        """Return row ``antenna_idx``'s signed Nasmyth elevation coefficient."""
        return self._rows[int(antenna_idx)].nasmyth

    def boresight_enu(self, antenna_idx: int) -> npt.NDArray[np.float64]:
        """Return row ``antenna_idx``'s unit boresight, in reference ``(E, N, U)``.

        The body frame is the antenna's mount's own construction
        (:mod:`radiosim.core.beam.body_frame`); without an offset the
        boresight is the zenith: the antenna's own with ``per_antenna``
        geometry.
        """
        row = int(antenna_idx)
        body_frame = self._rows[row].body_frame
        boresight = (
            np.array([0.0, 0.0, 1.0])
            if body_frame is None
            else np.asarray(body_frame.boresight_enu, dtype=np.float64)
        )
        if self._local_frames is None:
            return boresight
        return self._local_frames.to_reference(row, boresight)

    def field_angles(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
    ) -> npt.NDArray[np.float64]:
        """Return one antenna's frame angle ``beta`` for every direction, radians.

        ``az_za``: ``psi(s) + nasmyth el(s)``.  ``ludwig3``:
        ``psi_b(s) + pi - A_b(s) + gamma + nasmyth el_b``.  Identity rows give
        exact zeros.

        Raises
        ------
        ReceptorFrameDomainError
            An ``az_za`` row meets a direction exactly at the zenith.
        """
        row_index = int(antenna_idx)
        if row_index < 0 or row_index >= len(self._rows):
            raise IndexError(
                f"ParallacticAngleJones has frame rows for {len(self._rows)} "
                f"antenna rows; row {row_index} is out of range."
            )
        row = self._rows[row_index]
        if row.rule == "identity":
            return np.zeros(directions.n_dir, dtype=np.float64)
        altitude, azimuth, pole = self._antenna_view(row_index, directions)
        if row.rule == "az_za":
            if bool(np.any(altitude >= _ZENITH_ALTITUDE_RAD)):
                from radiosim.core.receptor import ReceptorFrameDomainError

                raise ReceptorFrameDomainError(
                    "receptors.frame 'az_za' is undefined for a source exactly at "
                    "the zenith: each direction's vertical circle is the frame, "
                    "and at the zenith there is none, so round-off would decide "
                    "the feed orientation. Use 'ludwig3' or 'celestial', or move "
                    "the source."
                )
            if self._local_frames is None:
                assert directions.pole_altitude_rad is not None
                pole_altitude = directions.pole_altitude_rad
                hour_angle, dec = directions.hour_angle_rad, directions.dec_rad
            else:
                pole_altitude = math.atan2(pole[2], math.hypot(pole[0], pole[1]))
                hour_angle, dec = equatorial_from_horizontal(
                    alt_rad=altitude,
                    az_rad=azimuth - math.atan2(pole[0], pole[1]),
                    latitude_rad=pole_altitude,
                )
            angles = parallactic_angle(
                hour_angle_rad=hour_angle, dec_rad=dec, latitude_rad=pole_altitude
            )
            if row.nasmyth != 0.0:
                angles = angles + row.nasmyth * altitude
            return angles
        return self._ludwig3_angles(row, altitude, azimuth, pole)

    def shared_angle_error_bound_rad(
        self, antenna_idx: int, directions: DirectionBatch
    ) -> float:
        """Return the largest frame-angle error ``array_reference`` can make.

        Over the batch, for one antenna, whatever the azimuths
        (:mod:`radiosim.core.jones.antenna_geometry`).  Zero for a row the frame
        does not rotate.  A Nasmyth ``az_za`` row adds its elevation term's own
        largest error, the tilt; the sum is then up to ``sqrt(2)`` above the
        largest error there is.
        """
        shared = self._shared_geometry
        if shared is None:
            raise ValueError("only a term with shared_geometry has this bound")
        row_index = int(antenna_idx)
        row = self._rows[row_index]
        if row.rule == "identity" or directions.n_dir == 0:
            return 0.0
        if row.rule == "az_za":
            tilt = shared.frames.tilt_rad(row_index)
            nearest = float(np.min(np.hypot(directions.dir_l, directions.dir_m)))
            return az_za_angle_bound_rad(tilt, nearest) + abs(row.nasmyth) * tilt
        boresight = self.boresight_enu(row_index)
        own = shared.frames.to_reference(row_index, boresight)
        tilt = math.atan2(
            float(np.linalg.norm(np.cross(boresight, own))), float(boresight @ own)
        )
        along = (
            boresight[0] * directions.dir_l
            + boresight[1] * directions.dir_m
            + boresight[2] * directions.dir_n
        )
        return ludwig3_angle_bound_rad(
            turn_about_axis_rad(shared.frames.rotations[row_index].T, boresight),
            tilt,
            # ``np.clip`` keeps a ``nan``; ``min(1.0, nan)`` is 1.0, the boresight.
            math.acos(float(np.clip(np.min(along), -1.0, 1.0))),
        )

    def reject_shared_geometry(
        self, antenna_idx: int, directions: DirectionBatch, time_idx: int
    ) -> None:
        """Refuse directions the stated ``array_reference`` tolerance does not cover.

        Raised at evaluation, like the elevation floors of ``T`` and ``Z``,
        because the bound belongs to directions.

        Raises
        ------
        InvalidReceptorConfigError
            The bound of this antenna row exceeds the tolerance.
        """
        shared = self._shared_geometry
        if shared is None:
            return
        reason = shared.violation(
            int(antenna_idx),
            lambda row: self.shared_angle_error_bound_rad(row, directions),
            tolerance="frame_angle_rad",
            quantity="feed angle",
            unit=" rad",
            unbounded_where=(
                "a direction is closer to the zenith than that antenna's own "
                "vertical is"
                if self._frame == "az_za"
                else "a direction is opposite that antenna's boresight"
            ),
            time_idx=time_idx,
        )
        if reason is not None:
            from radiosim.core.receptor import InvalidReceptorConfigError

            raise InvalidReceptorConfigError(reason)

    def _antenna_view(
        self, row_index: int, directions: DirectionBatch
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        tuple[float, float, float],
    ]:
        """Return ``(alt, az, celestial pole)`` in the frame this row reads."""
        pole = directions.celestial_pole_enu
        if self._local_frames is None:
            return directions.alt_rad, directions.az_rad, pole
        altitude, azimuth = self._local_frames.horizontal(row_index, directions)
        east, north, up = self._local_frames.to_antenna(row_index, pole)
        return altitude, azimuth, (float(east), float(north), float(up))

    def _ludwig3_angles(
        self,
        row: _FrameRow,
        altitude: npt.NDArray[np.float64],
        azimuth: npt.NDArray[np.float64],
        pole: tuple[float, float, float],
    ) -> npt.NDArray[np.float64]:
        """``psi_b + pi - A_b + gamma + nasmyth el_b`` in the antenna's beam frame.

        The beam frame is the antenna's body frame, the one the beam runtime
        evaluates in (:mod:`radiosim.core.beam.body_frame`), so the Ludwig-3
        pole is the boresight the beam itself is centred on.  ``psi_b`` is the position
        angle of that boresight seen from each direction, measured North
        through East, and ``A_b`` the direction's azimuth about it; their
        combination is regular at the boresight itself, where each alone is
        not.
        """
        from radiosim.core.beam.runtime import (
            _celestial_to_beam_tangent_angle,  # pyright: ignore[reportPrivateUsage]
            _rotate_into_beam_frame,  # pyright: ignore[reportPrivateUsage]
        )

        if row.body_frame is not None:
            altitude, azimuth = _rotate_into_beam_frame(
                altitude, azimuth, row.body_frame
            )
            pole = row.body_frame.vector_in_body(pole)
        psi_b = _celestial_to_beam_tangent_angle(altitude, azimuth, pole)
        angles = psi_b + (math.pi - azimuth)
        constant = row.parked_feed_angle_rad + row.nasmyth * row.boresight_altitude_rad
        if constant != 0.0:
            angles = angles + constant
        return np.asarray(angles, dtype=np.float64)

    @override
    def compute_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        """Return this antenna's ``(n_dir, 2, 2)`` rotations on the device.

        ``R(beta) = [[cos beta, sin beta], [-sin beta, cos beta]]``.  The
        trigonometry runs on the host over the batch's own ``float64`` arrays.
        """
        angles = self.field_angles(antenna_idx, directions)
        self.reject_shared_geometry(antenna_idx, directions, time_idx)
        cosine = np.cos(angles)
        sine = np.sin(angles)
        block = np.empty((angles.size, 2, 2), dtype=np.complex128)
        block[:, 0, 0] = cosine
        block[:, 0, 1] = sine
        block[:, 1, 0] = -sine
        block[:, 1, 1] = cosine
        require_finite_jones_block(self.name, block)
        return backend.xp.array(block, dtype=dtype)

    @override
    def get_config(self) -> dict[str, Any]:
        """Include the frame, geometry, latitude and mounts in the term's record."""
        config = super().get_config()
        config["frame"] = self._frame
        config["antenna_geometry"] = self.antenna_geometry
        if self._shared_geometry is not None:
            config["array_reference_tolerance"] = dict(self._shared_geometry.tolerances)
        config["latitude_rad"] = self._latitude_rad
        config["mount_types"] = list(self._mount_types)
        return config
