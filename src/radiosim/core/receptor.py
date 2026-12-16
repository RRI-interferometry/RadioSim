"""Canonical resolved receptor state and its single precedence authority.

Receptor state is a **sibling** of the resolved instrument, not a part of it:
receptor orientation is not an instrument geometry property, so it must not
enter ``instrument_sha256``.  The models here are keyed by
:class:`~radiosim.core.instrument.AntennaId`, exactly as the beam subsystem
keys loaded beams.

:func:`resolve_receptors` is the only place receptor precedence is decided.  It
is pure: it performs no filesystem, network, backend, or device work, and it
runs before any beam file is opened.

Cross-basis reporting
---------------------
Expressing a circular-native antenna in a linear output basis (or the reverse)
is always an exact unitary coordinate change applied after the antenna's
native-feed effects.  Feed leakage or asymmetric electronics generally do not
commute with that change, so the reported result is not equivalent to a
hypothetical antenna whose same component matrices acted natively in the output
basis.  ``docs/user_guide/jones_matrices`` states that interpretation boundary.

Receptor frame
--------------
A scalar beam ``E = e I2`` carries no feed orientation, so *which way* the
receptors point on the sky is a choice, made once for the array by
``receptors.frame`` (owner decisions D01 and D02).  The choice is applied by
the solver-owned ``P`` term (:mod:`radiosim.core.jones.parallactic`) as one
real rotation ``P_p(s) = R(beta_p(s))`` per antenna and direction, sky-side of
``C`` and ``E``, so ``C_p P_p = M(basis) R(chi_p + beta_p(s))``:

* ``celestial`` -- ``beta = 0``.
* ``az_za`` -- ``beta = psi(s) + nasmyth_p el(s)``, the per-direction
  parallactic angle.
* ``ludwig3`` -- ``beta = psi_b(s) + pi - A_b(s) + gamma_p + nasmyth_p el_b``,
  Ludwig's third definition about the antenna's boresight, where ``psi_b`` is
  the position angle of the boresight seen from ``s``, ``A_b`` the azimuth of
  ``s`` about the boresight, ``gamma_p`` the parked feed angle of a rotating
  dish parked at the zenith, and ``el_b`` the boresight elevation.

A resolved receptor's ``feed_rotation_rad`` is the **static** part of the
orientation.  The mount type is copied from the resolved instrument (it is
already bound by ``instrument_sha256``) because the frame rules depend on it.
The frame and every parked feed angle enter ``receptor_sha256`` only when they
are set, so a run that sets neither keeps the fingerprint it had before the
frame existed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from radiosim.core.instrument import (
    AntennaFieldSource,
    AntennaId,
    ResolvedInstrument,
)
from radiosim.core.polarization_basis import PolarizationBasis

if TYPE_CHECKING:
    from radiosim.core.jones.antenna_geometry import (
        AntennaLocalFrames,
        SharedArrayGeometry,
    )
    from radiosim.io.receptor_config import ReceptorsConfig

ReceptorBasis = Literal["linear", "circular"]
OutputBasisRule = Literal[
    "auto_homogeneous_linear",
    "auto_homogeneous_circular",
    "explicit_linear",
    "explicit_circular",
]

_RECEPTOR_SCHEMA_VERSION = "1.0.0"
_NOMINAL_FEED_ARRAY: dict[str, tuple[str, str]] = {
    "linear": ("x", "y"),
    "circular": ("r", "l"),
}
_SUPPORTED_BASES = frozenset(_NOMINAL_FEED_ARRAY)
_SUPPORTED_OUTPUT_REQUESTS = frozenset({"auto", "linear", "circular"})
_OUTPUT_BASIS_BY_NATIVE: dict[str, PolarizationBasis] = {
    "linear": "linear_xy",
    "circular": "circular_rl",
}
#: The correlation slot of a single feed's label: the index of the label in its
#: basis's ``feed_array``.
SINGLE_FEED_SLOT: dict[str, int] = {"x": 0, "y": 1, "r": 0, "l": 1}
_SINGLE_FEED_BASIS: dict[str, ReceptorBasis] = {
    "x": "linear",
    "y": "linear",
    "r": "circular",
    "l": "circular",
}


class ReceptorError(RuntimeError):
    """Base class for every typed receptor failure."""


class InvalidReceptorConfigError(ReceptorError):
    """The receptor configuration cannot produce a resolved receptor set."""


class UnsupportedReceptorBasisError(InvalidReceptorConfigError):
    """A requested receptor basis is outside the two supported bases."""


class UnsupportedFeedGeometryError(InvalidReceptorConfigError):
    """A general feed pair reached a path that cannot carry it.

    A general pair (``receptors.*.feeds``: elliptical and/or non-orthogonal
    feeds) is carried by both direct-sum solvers, every optional Jones term,
    analytic beams, squinted beams, the noise stage and the HDF5 result.  It is
    refused, with this error, exactly where a second description of the feeds
    or an ideal-pair assumption would silently override it:

    * a full-efield beam (``uvbeam_peak_common_v1`` BeamFITS or the analytic
      ``short_dipole``), whose native-feed efield already is the feeds'
      polarization response;
    * the ``mmode`` solver, whose governed receptor cells rebuild an ideal
      ``C`` from the basis and feed rotation alone;
    * the pyuvdata-based exports (UVData, UVFITS, Measurement Set), whose feed
      metadata can say only "ideal feed at this angle".

    A receptor tabulated against frequency is refused in the same places.  A
    single feed (``receptors.*.single_feed``) is too, except that a full-efield
    BeamFITS file accepts one whose ellipse is the ideal one of its label.
    """


class DegenerateFeedPairError(InvalidReceptorConfigError):
    """The two feeds of a general pair are matched to the same polarization.

    Their receptor matrix ``C`` is singular (``|det C|`` below
    :data:`MIN_FEED_PAIR_DETERMINANT`), so the pair measures one polarization
    twice and the squint composition ``E = C^-1 D C`` is undefined.
    """


class ReceptorFrequencyTableError(InvalidReceptorConfigError):
    """A tabulated feed cannot give a response at a requested frequency.

    The channel lies outside the table (and the document does not state
    ``outside_table: hold_edge_value``), or is not a node under
    ``interpolation: exact``; or two neighbouring nodes are too far apart for
    the named rule to say which way the feed turns between them.
    """


class AmbiguousOutputBasisError(InvalidReceptorConfigError):
    """A mixed array cannot resolve a common output basis under ``auto``."""


class ReceptorAssignmentError(InvalidReceptorConfigError):
    """An override does not name exactly one unclaimed canonical antenna."""


class SingleFeedTermError(InvalidReceptorConfigError):
    """A Jones term that needs two receptors was enabled for a one-feed antenna.

    ``D`` (leakage between an antenna's two receptors) and ``X`` (the phase of
    receptor 1 relative to receptor 0) are defined only for a pair.  A lone
    feed's response to the orthogonal polarization is its own ellipse
    (``receptors.*.single_feed``), and its own phase is ``G``'s, so either term
    would act as the identity or as a bare phase without saying so.
    """


class UnsupportedBasisTransformError(ReceptorError):
    """A requested basis transform is not implemented."""


class ReceptorFrameRequiredError(InvalidReceptorConfigError):
    """``receptors.frame`` is omitted where the frame changes the result."""


class ParkedFeedAngleError(InvalidReceptorConfigError):
    """A parked feed angle is missing where required or set where unread."""


class ReceptorFrameDomainError(ReceptorError):
    """A direction lies where the named receptor frame is undefined.

    Raised by the ``az_za`` frame for a source exactly at the zenith, where
    the per-direction parallactic angle is ``atan2(0, 0)`` and round-off,
    not physics, would decide the feed orientation.
    """


#: The smallest ``|det C|`` a general feed pair may have.  Both response rows
#: have unit norm, so ``|det C|`` lies in ``[0, 1]``: ``1`` for an orthogonal
#: pair, ``0`` for two feeds matched to the same polarization.  ``C^-1`` (used
#: by a squinted beam) amplifies rounding by about ``1/|det C|``, so below this
#: bound a result would keep fewer than about seven significant digits.
MIN_FEED_PAIR_DETERMINANT: float = 1.0e-9

#: The ellipticity-sign readings a general feed pair accepts.  ``ieee`` and
#: ``iau`` are the same reading; ``optics`` is its opposite.
HANDEDNESS_CONVENTIONS: tuple[str, ...] = ("ieee", "iau", "optics")
_HANDEDNESS_SIGN: dict[str, int] = {"ieee": 1, "iau": 1, "optics": -1}

#: How a tabulated feed is read between its nodes.  There is no default.
FEED_TABLE_INTERPOLATIONS: tuple[str, ...] = (
    "exact",
    "linear_angles",
    "linear_response",
)
#: What a channel outside the table does: be refused, or take the edge node's
#: value.  A table is never extrapolated along a slope.
FEED_TABLE_OUTSIDE_RULES: tuple[str, ...] = ("refuse", "hold_edge_value")
#: A channel this close to a node, relative to the channel, is that node.
FEED_TABLE_FREQUENCY_RTOL: float = 1.0e-12

#: The three receptor-frame values ``receptors.frame`` accepts.
RECEPTOR_FRAMES: tuple[str, ...] = ("celestial", "az_za", "ludwig3")

#: Mounts whose dish turns in azimuth, so a zenith-parked dish has no azimuth.
_ROTATING_MOUNTS = frozenset({"alt-az", "alt-az+nasmyth-l", "alt-az+nasmyth-r"})


def _normalize_rotation_deg(value: object, *, field_name: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{field_name} must be a float")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    wrapped = math.remainder(value, 360.0)
    if wrapped == -180.0:
        wrapped = 180.0
    return wrapped + 0.0


def _require_basis(value: object, *, field_name: str) -> ReceptorBasis:
    if not isinstance(value, str) or value not in _SUPPORTED_BASES:
        raise UnsupportedReceptorBasisError(
            f"{field_name}={value!r} is not a supported receptor basis; "
            "only 'linear' and 'circular' are supported."
        )
    return value  # type: ignore[return-value]


def _finite_float(value: object, *, field_name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite float")
    return value


@dataclass(frozen=True, slots=True)
class ResolvedFeed:
    """One feed of a general pair, as declared.

    Parameters
    ----------
    orientation_rad
        Major-axis position angle, North through East, in ``(-pi, pi]``.
    ellipticity_rad
        Declared ellipticity angle in ``[-pi/4, pi/4]``, signed under the
        pair's handedness convention.
    """

    orientation_rad: float
    ellipticity_rad: float

    def __post_init__(self) -> None:
        orientation = _finite_float(self.orientation_rad, field_name="orientation_rad")
        if not -math.pi < orientation <= math.pi:
            raise ValueError("orientation_rad must lie in (-pi, pi]")
        ellipticity = _finite_float(self.ellipticity_rad, field_name="ellipticity_rad")
        if not -math.pi / 4.0 <= ellipticity <= math.pi / 4.0:
            raise ValueError("ellipticity_rad must lie in [-pi/4, pi/4]")

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-safe fingerprint payload."""
        return {
            "orientation_rad": self.orientation_rad,
            "ellipticity_rad": self.ellipticity_rad,
        }


@dataclass(frozen=True, slots=True)
class ResolvedFeedTable:
    """The frequency axis of a tabulated feed, and how it is read.

    Parameters
    ----------
    frequencies_hz
        Strictly increasing node frequencies in Hz.
    interpolation
        ``exact``: every channel must be a node.  ``linear_angles``: the
        orientation and ellipticity are linear in frequency between nodes.
        ``linear_response``: the complex response row is linear in frequency
        between nodes and is rescaled to unit norm.
    outside_table
        ``refuse`` or ``hold_edge_value``.
    """

    frequencies_hz: tuple[float, ...]
    interpolation: str
    outside_table: str

    def __post_init__(self) -> None:
        nodes = tuple(self.frequencies_hz)
        if not nodes or any(
            type(node) is not float or not math.isfinite(node) or node <= 0.0
            for node in nodes
        ):
            raise ValueError("frequencies_hz must be positive finite floats")
        if any(b <= a for a, b in zip(nodes, nodes[1:], strict=False)):
            raise ValueError("frequencies_hz must be strictly increasing")
        if self.interpolation not in FEED_TABLE_INTERPOLATIONS:
            raise InvalidReceptorConfigError(
                f"interpolation={self.interpolation!r} is not one of "
                f"{', '.join(FEED_TABLE_INTERPOLATIONS)}."
            )
        if self.outside_table not in FEED_TABLE_OUTSIDE_RULES:
            raise InvalidReceptorConfigError(
                f"outside_table={self.outside_table!r} is not one of "
                f"{', '.join(FEED_TABLE_OUTSIDE_RULES)}."
            )
        object.__setattr__(self, "frequencies_hz", nodes)

    def locate(self, frequency_hz: float) -> tuple[int, float]:
        """Return ``(lower node, weight of the node above it)``.

        The weight is exactly ``0`` on a node, so a node's own values are used
        there without arithmetic.
        """
        frequency = float(frequency_hz)
        nodes = self.frequencies_hz
        for index, node in enumerate(nodes):
            if abs(node - frequency) <= FEED_TABLE_FREQUENCY_RTOL * frequency:
                return index, 0.0
        if self.interpolation == "exact":
            raise ReceptorFrequencyTableError(
                f"no table frequency equals channel {frequency!r} Hz under "
                "interpolation 'exact'; add the node or name "
                "'linear_angles' or 'linear_response'"
            )
        if not nodes[0] < frequency < nodes[-1]:
            if self.outside_table == "hold_edge_value":
                return (0 if frequency < nodes[0] else len(nodes) - 1), 0.0
            raise ReceptorFrequencyTableError(
                f"channel {frequency!r} Hz lies outside the table "
                f"[{nodes[0]!r}, {nodes[-1]!r}] Hz; extend the table, or state "
                "outside_table: hold_edge_value to use the edge node's feeds there"
            )
        lower = next(i for i in range(len(nodes) - 1) if frequency < nodes[i + 1])
        return lower, (frequency - nodes[lower]) / (nodes[lower + 1] - nodes[lower])

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-safe fingerprint payload."""
        return {
            "frequencies_hz": list(self.frequencies_hz),
            "interpolation": self.interpolation,
            "outside_table": self.outside_table,
        }


@dataclass(frozen=True, slots=True)
class ResolvedFeedTrack:
    """One feed's ellipse at every node of a :class:`ResolvedFeedTable`.

    The angles are kept in degrees as declared, unwrapped, because
    ``linear_angles`` interpolates the orientation along the path as written
    (``179`` then ``181``, not ``-179``).  Each evaluated angle is then wrapped
    and converted by the same two steps a constant feed goes through, so a
    constant track gives a constant feed's bits.
    """

    orientation_deg: tuple[float, ...]
    ellipticity_deg: tuple[float, ...]

    def __post_init__(self) -> None:
        orientation = tuple(self.orientation_deg)
        ellipticity = tuple(self.ellipticity_deg)
        if not orientation or len(orientation) != len(ellipticity):
            raise ValueError("a feed track needs equally many angles of each kind")
        for value in orientation:
            _ = _finite_float(value, field_name="orientation_deg")
        for value in ellipticity:
            if not -45.0 <= _finite_float(value, field_name="ellipticity_deg") <= 45.0:
                raise ValueError("ellipticity_deg must lie in [-45, 45]")
        object.__setattr__(self, "orientation_deg", orientation)
        object.__setattr__(self, "ellipticity_deg", ellipticity)

    def feed(self, lower: int, weight: float = 0.0) -> ResolvedFeed:
        """Return the feed at ``weight`` of the way from node ``lower`` upward."""
        orientation = self.orientation_deg[lower]
        ellipticity = self.ellipticity_deg[lower]
        if weight != 0.0:
            # ``a + w (b - a)`` is exactly ``a`` when the two nodes agree.
            orientation += weight * (self.orientation_deg[lower + 1] - orientation)
            ellipticity += weight * (self.ellipticity_deg[lower + 1] - ellipticity)
            ellipticity = min(45.0, max(-45.0, ellipticity))
        return ResolvedFeed(
            orientation_rad=math.radians(
                _normalize_rotation_deg(orientation, field_name="orientation_deg")
            ),
            ellipticity_rad=math.radians(ellipticity),
        )

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-safe fingerprint payload."""
        return {
            "orientation_deg": list(self.orientation_deg),
            "ellipticity_deg": list(self.ellipticity_deg),
        }


def _check_feed_form(
    feed: object, table: ResolvedFeedTable | None, *, field_name: str
) -> None:
    """Require a track of the table's length with a table, a feed without one."""
    if table is None:
        if type(feed) is not ResolvedFeed:
            raise TypeError(f"{field_name} must be a ResolvedFeed value")
        return
    if type(table) is not ResolvedFeedTable:
        raise TypeError("table must be a ResolvedFeedTable or None")
    if type(feed) is not ResolvedFeedTrack:
        raise TypeError(f"{field_name} must be a ResolvedFeedTrack with a table")
    if len(feed.orientation_deg) != len(table.frequencies_hz):
        raise ValueError(f"{field_name} must have one value per table frequency")


def _feed_response_row(feed: ResolvedFeed, handedness: str, complex_dtype: Any) -> Any:
    """Return one feed's ``(2,)`` response row in ``(North, East)`` at a dtype."""
    import numpy as np

    real = np.empty(0, dtype=complex_dtype).real.dtype.type
    sign = real(_HANDEDNESS_SIGN[handedness])
    theta = real(feed.orientation_rad)
    eps = real(feed.ellipticity_rad)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    major = np.cos(eps)
    minor = sign * np.sin(eps)
    return np.array(
        [
            major * cos_t - 1j * minor * sin_t,
            major * sin_t + 1j * minor * cos_t,
        ],
        dtype=complex_dtype,
    )


def _feed_row_at(
    feed: ResolvedFeed | ResolvedFeedTrack,
    table: ResolvedFeedTable | None,
    handedness: str,
    complex_dtype: Any,
    frequency_hz: float | None,
) -> Any:
    """Return one feed's response row, read from its table when it has one."""
    import numpy as np

    if type(feed) is ResolvedFeed:
        return _feed_response_row(feed, handedness, complex_dtype)
    assert type(feed) is ResolvedFeedTrack and table is not None
    if frequency_hz is None:
        raise ValueError("a tabulated feed needs frequency_hz")
    lower, weight = table.locate(frequency_hz)
    if weight == 0.0 or table.interpolation == "linear_angles":
        return _feed_response_row(feed.feed(lower, weight), handedness, complex_dtype)
    below = _feed_response_row(feed.feed(lower), handedness, complex_dtype)
    above = _feed_response_row(feed.feed(lower + 1), handedness, complex_dtype)
    if np.array_equal(below, above):
        return below
    real = below.real.dtype.type
    blended = below + real(weight) * (above - below)
    norm = np.sqrt(np.sum(blended.real**2 + blended.imag**2))
    return np.asarray(blended / norm, dtype=complex_dtype)


@dataclass(frozen=True, slots=True)
class ResolvedSingleFeed:
    """One receptor: the antenna's only feed, its label and its ellipse.

    The response row is the one-feed form of :class:`ResolvedFeedPair`'s rows,
    ``c = cos(eps) (cos t, sin t) + i s sin(eps) (-sin t, cos t)`` in the sky
    columns ``(North, East)``.  Inside the 2x2 chain it is held as ``C = [c; 0]``
    (label slot 0) or ``[0; c]`` (slot 1): the zero row is no receptor, and
    every product that would read it is absent from the result.
    """

    label: str
    handedness: str
    feed: ResolvedFeed | ResolvedFeedTrack
    table: ResolvedFeedTable | None = None

    def __post_init__(self) -> None:
        if self.label not in SINGLE_FEED_SLOT:
            raise InvalidReceptorConfigError(
                f"single_feed.label={self.label!r} is not one of "
                f"{', '.join(SINGLE_FEED_SLOT)}."
            )
        if self.handedness not in HANDEDNESS_CONVENTIONS:
            raise InvalidReceptorConfigError(
                f"handedness={self.handedness!r} is not one of "
                f"{', '.join(HANDEDNESS_CONVENTIONS)}."
            )
        _check_feed_form(self.feed, self.table, field_name="feed")

    @property
    def slot(self) -> int:
        """Return the correlation slot, ``0`` for ``x``/``r``, ``1`` for ``y``/``l``."""
        return SINGLE_FEED_SLOT[self.label]

    @property
    def basis(self) -> ReceptorBasis:
        """Return the basis the label reports in."""
        return _SINGLE_FEED_BASIS[self.label]

    def row(self, dtype: Any = None, *, frequency_hz: float | None = None) -> Any:
        """Return the ``(2,)`` response row ``c`` at ``dtype`` (``complex128``).

        ``frequency_hz`` is read only, and required, when the feed is tabulated.
        """
        import numpy as np

        complex_dtype = np.dtype(np.complex128 if dtype is None else dtype)
        return _feed_row_at(
            self.feed, self.table, self.handedness, complex_dtype, frequency_hz
        )

    def matrix(self, dtype: Any = None, *, frequency_hz: float | None = None) -> Any:
        """Return ``C`` as a fresh ``(2, 2)`` array: ``c`` in its slot, zeros else."""
        import numpy as np

        complex_dtype = np.dtype(np.complex128 if dtype is None else dtype)
        matrix = np.zeros((2, 2), dtype=complex_dtype)
        matrix[self.slot] = self.row(complex_dtype, frequency_hz=frequency_hz)
        return matrix

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-safe fingerprint payload."""
        payload: dict[str, Any] = {
            "label": self.label,
            "handedness": self.handedness,
            **self.feed.to_payload(),
        }
        if self.table is not None:
            payload["frequency_table"] = self.table.to_payload()
        return payload


@dataclass(frozen=True, slots=True)
class ResolvedFeedPair:
    """A general receptor pair: labels, handedness reading and two feeds.

    The receptor matrix is ``C = [r(first); r(second)]`` with the response row
    ``r = cos(eps) (cos t, sin t) + i s sin(eps) (-sin t, cos t)`` in the sky
    columns ``(North, East)``, ``s = +1`` under ``ieee``/``iau`` and ``-1``
    under ``optics``.
    """

    labels: ReceptorBasis
    handedness: str
    first: ResolvedFeed | ResolvedFeedTrack
    second: ResolvedFeed | ResolvedFeedTrack
    table: ResolvedFeedTable | None = None

    def __post_init__(self) -> None:
        _ = _require_basis(self.labels, field_name="labels")
        if self.handedness not in HANDEDNESS_CONVENTIONS:
            raise InvalidReceptorConfigError(
                f"handedness={self.handedness!r} is not one of "
                f"{', '.join(HANDEDNESS_CONVENTIONS)}."
            )
        _check_feed_form(self.first, self.table, field_name="first")
        _check_feed_form(self.second, self.table, field_name="second")

    def matrix(self, dtype: Any = None, *, frequency_hz: float | None = None) -> Any:
        """Return ``C`` as a fresh ``(2, 2)`` array at ``dtype``.

        ``dtype`` defaults to ``complex128``; any NumPy complex dtype is
        honoured, so an ``extended`` composition is not narrowed.
        ``frequency_hz`` is read only, and required, when the pair is tabulated.
        """
        import numpy as np

        complex_dtype = np.dtype(np.complex128 if dtype is None else dtype)
        rows = [
            _feed_row_at(feed, self.table, self.handedness, complex_dtype, frequency_hz)
            for feed in (self.first, self.second)
        ]
        return np.stack(rows).astype(complex_dtype, copy=False)

    def determinant_magnitude(self, frequency_hz: float | None = None) -> float:
        """Return ``|det C|`` at ``complex128``, in ``[0, 1]``.

        For a tabulated pair without ``frequency_hz``, the smallest value over
        the table's nodes.
        """
        if self.table is not None and frequency_hz is None:
            return min(
                self.determinant_magnitude(node) for node in self.table.frequencies_hz
            )
        matrix = self.matrix(frequency_hz=frequency_hz)
        return float(abs(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]))

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-safe fingerprint payload."""
        payload: dict[str, Any] = {
            "labels": self.labels,
            "handedness": self.handedness,
            "first": self.first.to_payload(),
            "second": self.second.to_payload(),
        }
        if self.table is not None:
            payload["frequency_table"] = self.table.to_payload()
        return payload


def _feed_orientation_rad(feed: ResolvedFeed | ResolvedFeedTrack) -> float:
    """Return a feed's one orientation, or NaN when it is tabulated."""
    return feed.orientation_rad if type(feed) is ResolvedFeed else math.nan


def _same_angle(left: float, right: float) -> bool:
    return left == right or (math.isnan(left) and math.isnan(right))


@dataclass(frozen=True, slots=True)
class ResolvedReceptor:
    """One antenna's canonical receptor pair in the topocentric frame.

    Parameters
    ----------
    basis
        ``linear`` or ``circular``.
    feed_rotation_rad
        The resolved rotation offset, normalized into ``(-pi, pi]``.
    feed_array
        The pyuvdata feed identifiers, ``("x", "y")`` or ``("r", "l")``.
    feed_angle_rad
        The absolute pyuvdata feed angles, measured from North toward East.
    source
        Whether the values came from the default block or an override.
    mount_type
        The antenna's resolved ``mount_type`` from the instrument (``None`` is
        an unspecified mount).  Not part of ``receptor_sha256``: the
        instrument fingerprint already binds it.
    parked_feed_angle_rad
        The parked feed angle of a rotating dish parked at the zenith, in
        ``(-pi, pi]``, or ``None``.  Set only on ``alt-az`` and Nasmyth
        antennas.
    feed_pair
        The general feed pair, or ``None`` for an ideal pair.  When set,
        ``basis`` is the pair's labels, ``feed_angle_rad`` the two feeds'
        orientations and ``feed_rotation_rad`` the second feed's orientation
        (for an ideal pair the same quantities: ``y``'s angle, or the common
        angle of ``r`` and ``l``); the physics is the pair's own ``C``.
    single_feed
        The antenna's only feed, or ``None`` for a pair.  When set, ``basis``
        is the label's basis, ``feed_array`` the one label, ``feed_angle_rad``
        and ``feed_rotation_rad`` the feed's orientation.

    A tabulated pair or single feed (``feed_table`` is not ``None``) has no one
    orientation: its ``feed_rotation_rad`` and ``feed_angle_rad`` are NaN
    (``null`` in a JSON payload), never one node's value.
    """

    basis: ReceptorBasis
    feed_rotation_rad: float
    feed_array: tuple[str, str]
    feed_angle_rad: tuple[float, float]
    source: AntennaFieldSource
    mount_type: str | None = None
    parked_feed_angle_rad: float | None = None
    feed_pair: ResolvedFeedPair | None = None
    single_feed: ResolvedSingleFeed | None = None

    def __post_init__(self) -> None:
        basis = _require_basis(self.basis, field_name="basis")
        rotation = self.feed_rotation_rad
        if self.feed_table is None:
            if type(rotation) is not float or not math.isfinite(rotation):
                raise ValueError("feed_rotation_rad must be a finite float")
            if not -math.pi < rotation <= math.pi:
                raise ValueError("feed_rotation_rad must lie in (-pi, pi]")
        elif not (
            math.isnan(rotation)
            and all(math.isnan(angle) for angle in self.feed_angle_rad)
        ):
            raise ValueError(
                "feed_rotation_rad and feed_angle_rad must be NaN for a tabulated "
                "receptor, which has no one orientation"
            )
        feed_array = tuple(self.feed_array)
        angles = tuple(self.feed_angle_rad)
        single = self.single_feed
        if single is not None:
            if type(single) is not ResolvedSingleFeed:
                raise TypeError("single_feed must be a ResolvedSingleFeed or None")
            if self.feed_pair is not None:
                raise ValueError("an antenna has either a feed_pair or a single_feed")
            if basis != single.basis:
                raise ValueError("basis must be the single feed label's basis")
            if feed_array != (single.label,):
                raise ValueError("feed_array must be the single feed's label alone")
            orientation = _feed_orientation_rad(single.feed)
            if (
                len(angles) != 1
                or not _same_angle(angles[0], orientation)
                or not _same_angle(rotation, orientation)
            ):
                raise ValueError(
                    "feed_angle_rad and feed_rotation_rad must be the single "
                    "feed's orientation"
                )
        else:
            if feed_array != _NOMINAL_FEED_ARRAY[basis]:
                raise ValueError(
                    f"feed_array must be exactly {_NOMINAL_FEED_ARRAY[basis]!r} "
                    f"for a {basis!r} receptor"
                )
            if len(angles) != 2 or any(
                type(angle) is not float
                or (self.feed_table is None and not math.isfinite(angle))
                for angle in angles
            ):
                raise ValueError("feed_angle_rad must be two finite floats")
        if not isinstance(self.source, AntennaFieldSource):
            raise TypeError("source must be an AntennaFieldSource")
        if self.mount_type is not None and type(self.mount_type) is not str:
            raise TypeError("mount_type must be a string or None")
        parked = self.parked_feed_angle_rad
        if parked is not None:
            if type(parked) is not float or not math.isfinite(parked):
                raise ValueError("parked_feed_angle_rad must be a finite float")
            if not -math.pi < parked <= math.pi:
                raise ValueError("parked_feed_angle_rad must lie in (-pi, pi]")
            if self.mount_type not in _ROTATING_MOUNTS:
                raise ValueError(
                    "parked_feed_angle_rad is defined only for an alt-az or "
                    "Nasmyth mount"
                )
        pair = self.feed_pair
        if pair is not None:
            if type(pair) is not ResolvedFeedPair:
                raise TypeError("feed_pair must be a ResolvedFeedPair or None")
            if pair.labels != basis:
                raise ValueError("basis must equal feed_pair.labels")
            orientations = [
                _feed_orientation_rad(feed) for feed in (pair.first, pair.second)
            ]
            if not all(
                _same_angle(angle, orientation)
                for angle, orientation in zip(angles, orientations, strict=True)
            ):
                raise ValueError("feed_angle_rad must be the feed_pair orientations")
            if not _same_angle(rotation, orientations[1]):
                raise ValueError(
                    "feed_rotation_rad must be the second feed's orientation"
                )
            if pair.determinant_magnitude() < MIN_FEED_PAIR_DETERMINANT:
                raise DegenerateFeedPairError(
                    "the two feeds of the pair are matched to the same "
                    "polarization (|det C| < MIN_FEED_PAIR_DETERMINANT)"
                )
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "feed_array", feed_array)
        object.__setattr__(self, "feed_angle_rad", angles)

    @property
    def feed_table(self) -> ResolvedFeedTable | None:
        """Return the frequency table of a tabulated receptor, else ``None``."""
        if self.single_feed is not None:
            return self.single_feed.table
        return None if self.feed_pair is None else self.feed_pair.table

    @property
    def receptor_slots(self) -> tuple[bool, bool]:
        """Return which of the two correlation slots carry a receptor."""
        if self.single_feed is None:
            return (True, True)
        return (self.single_feed.slot == 0, self.single_feed.slot == 1)


@dataclass(frozen=True, slots=True)
class ReceptorOverrideApplication:
    """One recorded application of a configured override, in declared order."""

    index: int
    antenna: AntennaId
    basis_applied: bool
    feed_rotation_applied: bool
    parked_feed_angle_applied: bool = False
    feeds_applied: bool = False
    single_feed_applied: bool = False

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 0:
            raise ValueError("index must be a nonnegative integer")
        if type(self.antenna) is not AntennaId:
            raise TypeError("antenna must be an AntennaId")
        if type(self.basis_applied) is not bool:
            raise TypeError("basis_applied must be a bool")
        if type(self.feed_rotation_applied) is not bool:
            raise TypeError("feed_rotation_applied must be a bool")
        if type(self.parked_feed_angle_applied) is not bool:
            raise TypeError("parked_feed_angle_applied must be a bool")
        if type(self.feeds_applied) is not bool:
            raise TypeError("feeds_applied must be a bool")
        if type(self.single_feed_applied) is not bool:
            raise TypeError("single_feed_applied must be a bool")


@dataclass(frozen=True, slots=True)
class ReceptorProvenance:
    """Versioned explanation and fingerprint of one resolved receptor set."""

    schema_version: str
    requested_output_basis: Literal["auto", "linear", "circular"]
    output_basis_rule: OutputBasisRule
    override_applications: tuple[ReceptorOverrideApplication, ...]
    receptor_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != _RECEPTOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {_RECEPTOR_SCHEMA_VERSION!r}")
        if self.requested_output_basis not in _SUPPORTED_OUTPUT_REQUESTS:
            raise InvalidReceptorConfigError(
                f"receptors.output_basis={self.requested_output_basis!r} is not a "
                "supported request; use 'auto', 'linear', or 'circular'."
            )
        applications = tuple(self.override_applications)
        if any(type(item) is not ReceptorOverrideApplication for item in applications):
            raise TypeError(
                "override_applications must contain only "
                "ReceptorOverrideApplication values"
            )
        if not isinstance(self.receptor_sha256, str) or len(self.receptor_sha256) != 64:
            raise ValueError(
                "receptor_sha256 must be a 64-character hexadecimal SHA-256"
            )
        object.__setattr__(self, "override_applications", applications)


def _receptor_row_payload(
    antenna_id: AntennaId, receptor: ResolvedReceptor
) -> dict[str, Any]:
    # A tabulated receptor has no one orientation; its NaN is ``null`` in JSON.
    tabulated = receptor.feed_table is not None
    row: dict[str, Any] = {
        "antenna_number": antenna_id.number,
        "antenna_name": antenna_id.name,
        "basis": receptor.basis,
        "feed_rotation_rad": None if tabulated else receptor.feed_rotation_rad,
        "feed_array": list(receptor.feed_array),
        "feed_angle_rad": [
            None if tabulated else angle for angle in receptor.feed_angle_rad
        ],
        "source": receptor.source.value,
    }
    # Present only when set, so a run without a parked feed angle keeps the
    # receptor fingerprint it had before the field existed.
    if receptor.parked_feed_angle_rad is not None:
        row["parked_feed_angle_rad"] = receptor.parked_feed_angle_rad
    # Likewise present only for a general pair, so every ideal-pair document
    # keeps its receptor fingerprint.
    if receptor.feed_pair is not None:
        row["feed_pair"] = receptor.feed_pair.to_payload()
    # And for a single feed.
    if receptor.single_feed is not None:
        row["single_feed"] = receptor.single_feed.to_payload()
    return row


def _canonical_receptor_fingerprint_payload(
    output_basis: PolarizationBasis,
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor],
    frame: str | None = None,
    antenna_geometry: str | None = None,
) -> dict[str, Any]:
    """Return the exact canonical receptor hash payload in antenna order.

    ``frame`` is a key of the payload only when it is set, for the same reason
    the parked feed angle is a key of a row only when it is set.
    ``antenna_geometry`` is a key only for ``per_antenna``: a rotating frame always
    states its geometry, so a payload with such a frame and no key is
    ``array_reference``, the one geometry there was before the field existed, and
    it keeps its fingerprint.
    """
    payload: dict[str, Any] = {
        "schema_version": _RECEPTOR_SCHEMA_VERSION,
        "output_basis": output_basis,
        "receptors": [
            _receptor_row_payload(antenna_id, receptor)
            for antenna_id, receptor in receptor_by_antenna.items()
        ],
    }
    if frame is not None:
        payload["frame"] = frame
    if antenna_geometry == "per_antenna":
        payload["antenna_geometry"] = antenna_geometry
    return payload


def _compute_receptor_sha256(
    output_basis: PolarizationBasis,
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor],
    frame: str | None = None,
    antenna_geometry: str | None = None,
) -> str:
    """Compute SHA-256 over the canonical UTF-8 JSON receptor payload.

    Each row's ``source`` (which rule chose the receptor) and ``feed_array``
    (the labels its basis implies) are left out: they say how the set was
    resolved, not what it is, so an override that only restates the default
    keeps the fingerprint.  The resolved configuration, which the provenance
    fingerprint binds, still records how each receptor was chosen.
    """
    payload = _canonical_receptor_fingerprint_payload(
        output_basis, receptor_by_antenna, frame, antenna_geometry
    )
    for row in payload["receptors"]:
        del row["source"]
        del row["feed_array"]
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ResolvedReceptorSet:
    """One array-wide receptor inventory and its single common output basis.

    Every antenna carries an ideal orthogonal pair sharing one basis, a
    general pair (``feed_pair``) reported natively under its own labels, or a
    single feed (``single_feed``) reported natively in its label's slot.  The
    whole array is reported in exactly one ``output_basis``.

    Basis semantics
    ---------------
    The reporting-basis transform is an exact unitary change of coordinates
    applied after native-feed effects. Leakage, gains, delays, and bandpass
    remain defined in the physical native-feed basis; they need not be equal
    between feeds for the output-basis conversion to remain exact.

    Parameters
    ----------
    output_basis
        ``linear_xy`` or ``circular_rl``, resolved once before any solver work.
    receptor_by_antenna
        Read-only mapping in canonical instrument antenna order.
    provenance
        Requested basis, resolution rule, override applications, and fingerprint.
    frame
        ``receptors.frame``: ``celestial``, ``az_za``, ``ludwig3``, or ``None``
        when the document does not name one.
    antenna_geometry
        ``receptors.antenna_geometry``: ``per_antenna`` or ``array_reference``
        with an ``az_za`` or ``ludwig3`` frame, ``None`` otherwise.
    array_reference_tolerance_rad
        ``receptors.array_reference_tolerance.frame_angle_rad``: set exactly with
        ``array_reference``.  It decides whether a run is accepted and changes no
        number in it, so the snapshot names it and the fingerprint does not.
    """

    output_basis: PolarizationBasis
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor]
    provenance: ReceptorProvenance
    frame: str | None = None
    antenna_geometry: str | None = None
    array_reference_tolerance_rad: float | None = None

    def __post_init__(self) -> None:
        if self.output_basis not in _OUTPUT_BASIS_BY_NATIVE.values():
            raise InvalidReceptorConfigError(
                f"output_basis={self.output_basis!r} must be 'linear_xy' or "
                "'circular_rl'"
            )
        if not isinstance(self.receptor_by_antenna, Mapping):
            raise TypeError("receptor_by_antenna must be a mapping")
        canonical: dict[AntennaId, ResolvedReceptor] = {}
        for antenna_id, receptor in self.receptor_by_antenna.items():
            if type(antenna_id) is not AntennaId:
                raise TypeError("receptor_by_antenna keys must be AntennaId values")
            if type(receptor) is not ResolvedReceptor:
                raise TypeError(
                    "receptor_by_antenna values must be ResolvedReceptor values"
                )
            canonical[antenna_id] = receptor
        if not canonical:
            raise ValueError("receptor_by_antenna must contain at least one antenna")
        if type(self.provenance) is not ReceptorProvenance:
            raise TypeError("provenance must be a ReceptorProvenance")
        if self.frame is not None and self.frame not in RECEPTOR_FRAMES:
            raise InvalidReceptorConfigError(
                f"receptors.frame={self.frame!r} is not one of "
                f"{', '.join(RECEPTOR_FRAMES)}."
            )

        if self.frame in ("az_za", "ludwig3"):
            if self.antenna_geometry not in ("per_antenna", "array_reference"):
                raise InvalidReceptorConfigError(
                    f"receptors.antenna_geometry={self.antenna_geometry!r} must be "
                    "'per_antenna' or 'array_reference' with receptors.frame "
                    f"{self.frame!r}."
                )
        elif self.antenna_geometry is not None:
            raise InvalidReceptorConfigError(
                "receptors.antenna_geometry is read only with receptors.frame "
                "'az_za' or 'ludwig3'."
            )
        tolerance = self.array_reference_tolerance_rad
        if (tolerance is not None) != (self.antenna_geometry == "array_reference"):
            raise InvalidReceptorConfigError(
                "receptors.array_reference_tolerance.frame_angle_rad is required "
                "with receptors.antenna_geometry 'array_reference' and read only "
                "there."
            )

        expected = _compute_receptor_sha256(
            self.output_basis, canonical, self.frame, self.antenna_geometry
        )
        if self.provenance.receptor_sha256 != expected:
            raise ValueError(
                "provenance.receptor_sha256 does not match canonical receptor content"
            )
        object.__setattr__(
            self,
            "receptor_by_antenna",
            MappingProxyType(canonical),
        )

    @property
    def has_single_feed(self) -> bool:
        """Return whether any antenna has one receptor."""
        return any(
            receptor.single_feed is not None
            for receptor in self.receptor_by_antenna.values()
        )

    def correlation_presence(self, baselines: Any) -> Any:
        """Return the ``(B, 4)`` boolean mask of the products that exist.

        Product ``(a, b)`` in row-major order ``aa, ab, ba, bb`` exists on
        baseline ``pq`` when slot ``a`` carries a receptor on ``p`` and slot
        ``b`` one on ``q``.  ``baselines`` is a sequence of objects with
        ``ant1``/``ant2`` antenna identifiers (or ``(number, number)``-keyed
        ones resolvable to this set).  An array of pairs only is all ``True``.
        """
        import numpy as np

        slots_by_number = {
            antenna_id.number: receptor.receptor_slots
            for antenna_id, receptor in self.receptor_by_antenna.items()
        }
        rows: list[list[bool]] = []
        for baseline in baselines:
            p_slots = slots_by_number[int(baseline.ant1.number)]
            q_slots = slots_by_number[int(baseline.ant2.number)]
            rows.append([p_slots[a] and q_slots[b] for a in (0, 1) for b in (0, 1)])
        return np.array(rows, dtype=np.bool_).reshape(len(rows), 4)

    @property
    def native_basis_counts(self) -> dict[str, int]:
        """Return a fresh count of native receptor bases present in the array."""
        counts = {"linear": 0, "circular": 0}
        for receptor in self.receptor_by_antenna.values():
            counts[receptor.basis] += 1
        return counts

    def to_snapshot(self) -> dict[str, Any]:
        """Return a fresh deterministic JSON-safe receptor snapshot."""
        payload = _canonical_receptor_fingerprint_payload(
            self.output_basis,
            self.receptor_by_antenna,
            self.frame,
            self.antenna_geometry,
        )
        if self.antenna_geometry is not None:
            payload["antenna_geometry"] = self.antenna_geometry
        if self.array_reference_tolerance_rad is not None:
            payload["array_reference_tolerance"] = {
                "frame_angle_rad": self.array_reference_tolerance_rad
            }
        payload["receptor_sha256"] = self.provenance.receptor_sha256
        payload["requested_output_basis"] = self.provenance.requested_output_basis
        payload["output_basis_rule"] = self.provenance.output_basis_rule
        payload["native_basis_counts"] = self.native_basis_counts
        payload["override_applications"] = [
            _override_application_snapshot(item)
            for item in self.provenance.override_applications
        ]
        return payload


def _override_application_snapshot(
    item: ReceptorOverrideApplication,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "index": item.index,
        "antenna_number": item.antenna.number,
        "antenna_name": item.antenna.name,
        "basis_applied": item.basis_applied,
        "feed_rotation_applied": item.feed_rotation_applied,
    }
    if item.parked_feed_angle_applied:
        snapshot["parked_feed_angle_applied"] = True
    if item.feeds_applied:
        snapshot["feeds_applied"] = True
    if item.single_feed_applied:
        snapshot["single_feed_applied"] = True
    return snapshot


def _feed_angles(basis: ReceptorBasis, rotation_rad: float) -> tuple[float, float]:
    """Return the absolute pyuvdata feed angles for one resolved receptor."""
    if basis == "linear":
        return (math.pi / 2.0 + rotation_rad, rotation_rad)
    return (rotation_rad, rotation_rad)


def _resolve_feed_table(config: Any) -> ResolvedFeedTable | None:
    """Resolve the ``frequency_table`` of one ``feeds`` or ``single_feed`` block."""
    table = config.frequency_table
    if table is None:
        return None
    return ResolvedFeedTable(
        frequencies_hz=tuple(table.frequencies_hz),
        interpolation=table.interpolation,
        outside_table=table.outside_table,
    )


def _resolve_feed_track(
    config: Any, table: ResolvedFeedTable, handedness: str, *, field_name: str
) -> ResolvedFeedTrack:
    """Resolve one feed's tabulated ellipse.

    A single number holds at every node.  Neighbouring nodes the named rule
    cannot join without guessing are refused: an orientation step above 180
    degrees under ``linear_angles`` (a value wrapped the other way round), and
    response rows more than 90 degrees apart, ``Re(r_i . conj(r_j)) < 0``, under
    ``linear_response`` (a sign flip, across which the blend would vanish).
    """
    count = len(table.frequencies_hz)

    def column(value: float | tuple[float, ...]) -> tuple[float, ...]:
        return value if isinstance(value, tuple) else (value,) * count

    track = ResolvedFeedTrack(
        orientation_deg=column(config.orientation_deg),
        ellipticity_deg=column(config.ellipticity_deg),
    )
    for index in range(count - 1):
        where = (
            f"{field_name}: between {table.frequencies_hz[index]!r} and "
            f"{table.frequencies_hz[index + 1]!r} Hz"
        )
        step = track.orientation_deg[index + 1] - track.orientation_deg[index]
        if table.interpolation == "linear_angles" and abs(step) > 180.0:
            raise ReceptorFrequencyTableError(
                f"{where} orientation_deg steps by {step!r} degrees. Under "
                "linear_angles the orientation follows the path as written, so "
                "write it without wrapping (181 after 179, not -179), or add nodes."
            )
        if table.interpolation == "linear_response":
            rows: list[list[complex]] = [
                _feed_response_row(track.feed(node), handedness, complex).tolist()
                for node in (index, index + 1)
            ]
            overlap = sum(
                (low.conjugate() * high).real for low, high in zip(*rows, strict=True)
            )
            if overlap < -1e-12:
                raise ReceptorFrequencyTableError(
                    f"{where} the two response rows are more than 90 degrees "
                    f"apart (Re(r_i . conj(r_j)) = {overlap!r}), so a straight line "
                    "between them shrinks toward zero. A feed at t and one at "
                    "t + 180 degrees have opposite signs: write the orientation "
                    "continuously, add nodes, or use linear_angles."
                )
    return track


def _resolve_feed_pair(pair_config: Any, *, field_name: str) -> ResolvedFeedPair:
    """Resolve one ``feeds`` block, refusing a degenerate pair."""
    feeds: list[ResolvedFeed | ResolvedFeedTrack] = []
    table = _resolve_feed_table(pair_config)
    for key in ("first", "second"):
        feed = getattr(pair_config, key)
        if table is not None:
            feeds.append(
                _resolve_feed_track(
                    feed,
                    table,
                    pair_config.handedness,
                    field_name=f"{field_name}.{key}",
                )
            )
            continue
        orientation_deg = _normalize_rotation_deg(
            feed.orientation_deg, field_name=f"{field_name}.{key}.orientation_deg"
        )
        ellipticity_deg = feed.ellipticity_deg
        if type(ellipticity_deg) is not float or not -45.0 <= ellipticity_deg <= 45.0:
            raise InvalidReceptorConfigError(
                f"{field_name}.{key}.ellipticity_deg={ellipticity_deg!r} must be a "
                "float in [-45, 45]."
            )
        feeds.append(
            ResolvedFeed(
                orientation_rad=math.radians(orientation_deg),
                ellipticity_rad=math.radians(ellipticity_deg),
            )
        )
    pair = ResolvedFeedPair(
        labels=_require_basis(pair_config.labels, field_name=f"{field_name}.labels"),
        handedness=pair_config.handedness,
        first=feeds[0],
        second=feeds[1],
        table=table,
    )
    determinant = pair.determinant_magnitude()
    if determinant < MIN_FEED_PAIR_DETERMINANT:
        raise DegenerateFeedPairError(
            f"{field_name}: the two feeds are matched to the same polarization "
            f"(|det C| = {determinant!r} < {MIN_FEED_PAIR_DETERMINANT!r}), so the "
            "pair measures one polarization twice and its receptor matrix is "
            "singular; give two feeds with different polarization ellipses."
        )
    return pair


def _resolve_single_feed(config: Any, *, field_name: str) -> ResolvedSingleFeed:
    """Resolve one ``single_feed`` block."""
    table = _resolve_feed_table(config)
    if table is not None:
        return ResolvedSingleFeed(
            label=config.label,
            handedness=config.handedness,
            feed=_resolve_feed_track(
                config, table, config.handedness, field_name=field_name
            ),
            table=table,
        )
    orientation_deg = _normalize_rotation_deg(
        config.orientation_deg, field_name=f"{field_name}.orientation_deg"
    )
    ellipticity_deg = config.ellipticity_deg
    if type(ellipticity_deg) is not float or not -45.0 <= ellipticity_deg <= 45.0:
        raise InvalidReceptorConfigError(
            f"{field_name}.ellipticity_deg={ellipticity_deg!r} must be a float in "
            "[-45, 45]."
        )
    return ResolvedSingleFeed(
        label=config.label,
        handedness=config.handedness,
        feed=ResolvedFeed(
            orientation_rad=math.radians(orientation_deg),
            ellipticity_rad=math.radians(ellipticity_deg),
        ),
    )


def _shown_reference(reference: object) -> str:
    from radiosim.io.instrument_config import (
        AntennaNameReference,
        AntennaNumberReference,
    )

    if type(reference) is AntennaNumberReference:
        return f"number {reference.number}"
    if type(reference) is AntennaNameReference:
        return f"name {reference.name!r}"
    raise TypeError("override antenna must be an exact AntennaReference")


def receptor_local_frames(
    receptors: ResolvedReceptorSet, *, positions_enu_m: Any, location: Any
) -> AntennaLocalFrames | None:
    """Return the antennas' own horizon frames, or ``None`` for the reference's.

    ``positions_enu_m`` is in solver antenna-row order and ``location`` is the
    array reference position (an astropy ``EarthLocation``).
    """
    if receptors.antenna_geometry != "per_antenna":
        return None
    from radiosim.core.jones.antenna_geometry import AntennaLocalFrames

    return AntennaLocalFrames.from_site(
        latitude_deg=float(location.lat.deg),
        longitude_deg=float(location.lon.deg),
        height_m=float(location.height.to_value("m")),
        positions_enu_m=positions_enu_m,
    )


def receptor_shared_geometry(
    receptors: ResolvedReceptorSet,
    *,
    positions_enu_m: Any,
    antenna_names: Sequence[str],
    location: Any,
) -> SharedArrayGeometry | None:
    """Return the ``array_reference`` geometry and its tolerance, or ``None``.

    The arguments are those of :func:`receptor_local_frames` and the antennas'
    names in the same order.
    """
    tolerance = receptors.array_reference_tolerance_rad
    if tolerance is None:
        return None
    from radiosim.core.jones.antenna_geometry import SharedArrayGeometry

    return SharedArrayGeometry.from_site(
        document_path="receptors",
        latitude_deg=float(location.lat.deg),
        longitude_deg=float(location.lon.deg),
        height_m=float(location.height.to_value("m")),
        positions_enu_m=positions_enu_m,
        antenna_names=antenna_names,
        tolerances={"frame_angle_rad": tolerance},
    )


def resolve_receptors(
    config: ReceptorsConfig,
    instrument: ResolvedInstrument,
) -> ResolvedReceptorSet:
    """Resolve one canonical receptor set from configuration and an instrument.

    Precedence, in order: the default definition for every antenna in canonical
    instrument order; then each override in declared order, replacing only the
    fields it declares; then the derived feed identifiers and angles; then the
    common output basis; then the deferred-geometry rejections; then the
    fingerprint.

    Parameters
    ----------
    config
        The strict ``receptors:`` input section.
    instrument
        The already-resolved canonical instrument.

    Returns
    -------
    ResolvedReceptorSet
        The complete receptor inventory and its provenance.

    Raises
    ------
    UnsupportedReceptorBasisError
        A basis outside ``linear``/``circular`` reached resolution.
    AmbiguousOutputBasisError
        A mixed array was requested under ``output_basis: auto``.
    ReceptorAssignmentError
        An override names an absent or already-overridden antenna.
    """
    from radiosim.io.receptor_config import ReceptorsConfig as _ReceptorsConfig

    if type(config) is not _ReceptorsConfig:
        raise TypeError("config must be a ReceptorsConfig")
    if type(instrument) is not ResolvedInstrument:
        raise TypeError("instrument must be a ResolvedInstrument")

    requested_output = config.output_basis
    if requested_output not in _SUPPORTED_OUTPUT_REQUESTS:
        raise InvalidReceptorConfigError(
            f"receptors.output_basis={requested_output!r} is not a supported "
            "request; use 'auto', 'linear', or 'circular'."
        )

    default_basis = _require_basis(
        config.default.basis,
        field_name="receptors.default.basis",
    )
    default_rotation_deg = _normalize_rotation_deg(
        config.default.feed_rotation_deg,
        field_name="receptors.default.feed_rotation_deg",
    )

    frame = config.frame
    if frame is not None and frame not in RECEPTOR_FRAMES:
        raise InvalidReceptorConfigError(
            f"receptors.frame={frame!r} is not one of {', '.join(RECEPTOR_FRAMES)}."
        )
    antenna_geometry = config.antenna_geometry
    tolerance = config.array_reference_tolerance
    default_parked_deg = (
        None
        if config.default.parked_feed_angle_deg is None
        else _normalize_rotation_deg(
            config.default.parked_feed_angle_deg,
            field_name="receptors.default.parked_feed_angle_deg",
        )
    )
    mount_by_antenna = {
        AntennaId(antenna.id.number, antenna.id.name): antenna.mount_type
        for antenna in instrument.antennas
    }

    default_pair = (
        None
        if config.default.feeds is None
        else _resolve_feed_pair(
            config.default.feeds, field_name="receptors.default.feeds"
        )
    )
    default_single = (
        None
        if config.default.single_feed is None
        else _resolve_single_feed(
            config.default.single_feed, field_name="receptors.default.single_feed"
        )
    )
    staged: dict[AntennaId, tuple[ReceptorBasis, float, AntennaFieldSource]] = {}
    pair_by_antenna: dict[AntennaId, ResolvedFeedPair | None] = {}
    single_by_antenna: dict[AntennaId, ResolvedSingleFeed | None] = {}
    parked_override_deg: dict[AntennaId, float] = {}
    for antenna in instrument.antennas:
        antenna_id = AntennaId(antenna.id.number, antenna.id.name)
        staged[antenna_id] = (
            default_basis,
            default_rotation_deg,
            AntennaFieldSource.CONFIG_DEFAULT,
        )
        pair_by_antenna[antenna_id] = default_pair
        single_by_antenna[antenna_id] = default_single

    by_number = {antenna.id.number: antenna.id for antenna in instrument.antennas}
    by_name = {antenna.id.name: antenna.id for antenna in instrument.antennas}
    claimed_by: dict[AntennaId, int] = {}
    applications: list[ReceptorOverrideApplication] = []

    for index, override in enumerate(config.overrides):
        from radiosim.io.instrument_config import AntennaNumberReference

        reference = override.antenna
        if type(reference) is AntennaNumberReference:
            matched = by_number.get(reference.number)
        else:
            matched = by_name.get(getattr(reference, "name", None))
        if matched is None:
            raise ReceptorAssignmentError(
                f"receptors.overrides[{index}] references antenna "
                f"{_shown_reference(reference)}, which is absent from the "
                "resolved instrument."
            )
        antenna_id = AntennaId(matched.number, matched.name)
        previous = claimed_by.get(antenna_id)
        if previous is not None:
            raise ReceptorAssignmentError(
                f"receptors.overrides[{index}] duplicates antenna "
                f"{antenna_id.name!r}, already set by "
                f"receptors.overrides[{previous}]."
            )
        claimed_by[antenna_id] = index

        basis, rotation_deg, _source = staged[antenna_id]
        if override.feeds is not None:
            pair_by_antenna[antenna_id] = _resolve_feed_pair(
                override.feeds, field_name=f"receptors.overrides[{index}].feeds"
            )
            single_by_antenna[antenna_id] = None
        elif override.single_feed is not None:
            single_by_antenna[antenna_id] = _resolve_single_feed(
                override.single_feed,
                field_name=f"receptors.overrides[{index}].single_feed",
            )
            pair_by_antenna[antenna_id] = None
        elif (
            pair_by_antenna[antenna_id] is not None
            or single_by_antenna[antenna_id] is not None
        ) and (override.basis is not None or override.feed_rotation_deg is not None):
            replaced, origin = (
                ("general feed pair", "receptors.default.feeds")
                if pair_by_antenna[antenna_id] is not None
                else ("single feed", "receptors.default.single_feed")
            )
            if override.basis is None or override.feed_rotation_deg is None:
                raise InvalidReceptorConfigError(
                    f"receptors.overrides[{index}] replaces the {replaced} "
                    f"of antenna {antenna_id.name!r} (from {origin}) "
                    "with an ideal pair, so it must give both 'basis' and "
                    "'feed_rotation_deg'; there is no default to inherit."
                )
            pair_by_antenna[antenna_id] = None
            single_by_antenna[antenna_id] = None
        if override.basis is not None:
            basis = _require_basis(
                override.basis,
                field_name=f"receptors.overrides[{index}].basis",
            )
        if override.feed_rotation_deg is not None:
            rotation_deg = _normalize_rotation_deg(
                override.feed_rotation_deg,
                field_name=f"receptors.overrides[{index}].feed_rotation_deg",
            )
        if override.parked_feed_angle_deg is not None:
            field = f"receptors.overrides[{index}].parked_feed_angle_deg"
            if mount_by_antenna[antenna_id] not in _ROTATING_MOUNTS:
                raise ParkedFeedAngleError(
                    f"{field} is set for antenna {antenna_id.name!r}, whose "
                    f"mount_type is {mount_by_antenna[antenna_id]!r}. A parked "
                    "feed angle belongs to an alt-az or Nasmyth dish parked at "
                    "the zenith and is not read for any other mount; remove it."
                )
            parked_override_deg[antenna_id] = _normalize_rotation_deg(
                override.parked_feed_angle_deg, field_name=field
            )
        staged[antenna_id] = (
            basis,
            rotation_deg,
            AntennaFieldSource.EXPLICIT_OVERRIDE,
        )
        applications.append(
            ReceptorOverrideApplication(
                index=index,
                antenna=antenna_id,
                basis_applied=override.basis is not None,
                feed_rotation_applied=override.feed_rotation_deg is not None,
                parked_feed_angle_applied=override.parked_feed_angle_deg is not None,
                feeds_applied=override.feeds is not None,
                single_feed_applied=override.single_feed is not None,
            )
        )

    if default_parked_deg is not None and not any(
        mount_by_antenna[antenna_id] in _ROTATING_MOUNTS
        and antenna_id not in parked_override_deg
        for antenna_id in staged
    ):
        raise ParkedFeedAngleError(
            "receptors.default.parked_feed_angle_deg is set, but no antenna "
            "without its own override is on an alt-az or Nasmyth mount, so the "
            "value would never be read; remove it."
        )

    receptor_by_antenna: dict[AntennaId, ResolvedReceptor] = {}
    for antenna_id, (basis, rotation_deg, source) in staged.items():
        rotation_rad = math.radians(rotation_deg)
        mount_type = mount_by_antenna[antenna_id]
        parked_deg = parked_override_deg.get(antenna_id)
        if parked_deg is None and mount_type in _ROTATING_MOUNTS:
            parked_deg = default_parked_deg
        pair = pair_by_antenna[antenna_id]
        single = single_by_antenna[antenna_id]
        feed_array: tuple[str, ...]
        angles: tuple[float, ...]
        if single is not None:
            basis = single.basis
            rotation_rad = _feed_orientation_rad(single.feed)
            angles = (rotation_rad,)
            feed_array = (single.label,)
        elif pair is not None:
            basis = pair.labels
            rotation_rad = _feed_orientation_rad(pair.second)
            angles = (_feed_orientation_rad(pair.first), rotation_rad)
            feed_array = _NOMINAL_FEED_ARRAY[basis]
        else:
            angles = _feed_angles(basis, rotation_rad)
            feed_array = _NOMINAL_FEED_ARRAY[basis]
        receptor_by_antenna[antenna_id] = ResolvedReceptor(
            basis=basis,
            feed_rotation_rad=rotation_rad,
            feed_array=feed_array,  # type: ignore[arg-type]
            feed_angle_rad=angles,  # type: ignore[arg-type]
            feed_pair=pair,
            single_feed=single,
            source=source,
            mount_type=mount_type,
            parked_feed_angle_rad=(
                None if parked_deg is None else math.radians(parked_deg)
            ),
        )

    counts = {"linear": 0, "circular": 0}
    for receptor in receptor_by_antenna.values():
        counts[receptor.basis] += 1

    if requested_output == "auto":
        if counts["linear"] and counts["circular"]:
            raise AmbiguousOutputBasisError(
                "receptors.output_basis='auto' cannot resolve a mixed array "
                f"(linear antennas: {counts['linear']}, circular antennas: "
                f"{counts['circular']}); set receptors.output_basis to 'linear' "
                "or 'circular'."
            )
        native = "linear" if counts["linear"] else "circular"
        output_basis = _OUTPUT_BASIS_BY_NATIVE[native]
        rule: OutputBasisRule = f"auto_homogeneous_{native}"  # type: ignore[assignment]
    else:
        output_basis = _OUTPUT_BASIS_BY_NATIVE[requested_output]
        rule = f"explicit_{requested_output}"  # type: ignore[assignment]

    # A general pair is reported natively: there is no ideal native basis and
    # no reference rotation to define a change into another basis.  A single
    # feed has no partner, so no basis change exists for it at all.
    for antenna_id, receptor in receptor_by_antenna.items():
        if (
            receptor.single_feed is not None
            and _OUTPUT_BASIS_BY_NATIVE[receptor.basis] != output_basis
        ):
            raise UnsupportedBasisTransformError(
                f"antenna {antenna_id.name!r} has a single feed labelled "
                f"{receptor.single_feed.label!r} ({receptor.basis}), and "
                f"receptors.output_basis resolves to {output_basis!r}. A basis "
                "change needs both orthogonal components of the incoming field, "
                "and a single feed measures one; set receptors.output_basis to "
                f"{receptor.basis!r} (or 'auto' for a homogeneous array)."
            )
        if (
            receptor.feed_pair is not None
            and _OUTPUT_BASIS_BY_NATIVE[receptor.basis] != output_basis
        ):
            raise UnsupportedBasisTransformError(
                f"antenna {antenna_id.name!r} has a general feed pair labelled "
                f"{receptor.basis!r}, and receptors.output_basis resolves to "
                f"{output_basis!r}. A general pair's products are reported "
                "natively under its own labels: converting them into the other "
                "basis needs an ideal native basis and a reference rotation, "
                "which a general pair does not have. Set receptors.output_basis "
                f"to {receptor.basis!r} (or 'auto' for a homogeneous array)."
            )

    provenance = ReceptorProvenance(
        schema_version=_RECEPTOR_SCHEMA_VERSION,
        requested_output_basis=requested_output,
        output_basis_rule=rule,
        override_applications=tuple(applications),
        receptor_sha256=_compute_receptor_sha256(
            output_basis, receptor_by_antenna, frame, antenna_geometry
        ),
    )
    return ResolvedReceptorSet(
        output_basis=output_basis,
        receptor_by_antenna=receptor_by_antenna,
        provenance=provenance,
        frame=frame,
        antenna_geometry=antenna_geometry,
        array_reference_tolerance_rad=(
            None if tolerance is None else tolerance.frame_angle_rad
        ),
    )


def check_receptor_frequencies(
    receptors: ResolvedReceptorSet, frequencies_hz: Any
) -> None:
    """Require every tabulated receptor to have a response at every channel.

    Raises
    ------
    ReceptorFrequencyTableError
        A channel is outside a table that does not hold its edges, or is not a
        node of an ``exact`` table.
    DegenerateFeedPairError
        Between two sound nodes the pair's feeds meet at a channel.
    """
    for antenna_id, receptor in receptors.receptor_by_antenna.items():
        if receptor.feed_table is None:
            continue
        for value in frequencies_hz:
            frequency = float(value)
            try:
                _ = receptor.feed_table.locate(frequency)
            except ReceptorFrequencyTableError as exc:
                raise ReceptorFrequencyTableError(
                    f"receptors: antenna {antenna_id.name!r}: {exc}."
                ) from None
            if receptor.feed_pair is None:
                continue
            determinant = receptor.feed_pair.determinant_magnitude(frequency)
            if determinant < MIN_FEED_PAIR_DETERMINANT:
                raise DegenerateFeedPairError(
                    f"receptors: antenna {antenna_id.name!r}: at channel "
                    f"{frequency!r} Hz the interpolated feeds are matched to the "
                    f"same polarization (|det C| = {determinant!r} < "
                    f"{MIN_FEED_PAIR_DETERMINANT!r})."
                )


#: Chain terms that need two receptors on every antenna they act on.
_PAIR_ONLY_TERMS: dict[str, str] = {
    "D": (
        "D is the leakage between an antenna's two receptors; a lone feed's "
        "response to the orthogonal polarization is its own ellipse "
        "(single_feed.ellipticity_deg and orientation_deg), so describe it there"
    ),
    "X": (
        "X is the phase of receptor 1 relative to receptor 0; with one receptor "
        "there is no relative phase, and the feed's own phase is G's"
    ),
}
#: Chain terms keyed per (antenna, feed) whose overrides must name a present feed.
_PER_FEED_TERMS = ("G", "B", "Rc", "Kd")


def _complex_entry(value: object) -> complex:
    if isinstance(value, tuple):
        real, imaginary = value  # type: ignore[misc]
        return complex(float(real), float(imaginary))  # type: ignore[arg-type]
    return complex(float(value))  # type: ignore[arg-type]


def check_single_feed_jones(
    receptors: ResolvedReceptorSet,
    jones_config: Any,
    baselines: Any,
) -> None:
    """Refuse a ``jones:`` entry that would be silently unread for a single feed.

    * ``D`` and ``X`` need two receptors: either one in a run with any
      single-feed antenna is refused (their array-wide value reaches every
      antenna).
    * A ``per_antenna`` override of ``G``, ``B``, ``Rc`` or ``Kd`` that names the
      absent feed of a single-feed antenna would never be read.
    * An ``M`` entry other than ``1`` on a product a baseline does not form
      would never be read.

    ``G``, ``B``, ``Rc``, ``Kd`` on the present feed, and ``T``, ``Z``, ``Q``,
    act on a single feed and are accepted.
    """
    if jones_config is None or not receptors.has_single_feed:
        return
    single = {
        antenna_id.number: receptor.single_feed
        for antenna_id, receptor in receptors.receptor_by_antenna.items()
        if receptor.single_feed is not None
    }
    names = {
        antenna_id.number: antenna_id.name
        for antenna_id in receptors.receptor_by_antenna
    }
    for letter, reason in _PAIR_ONLY_TERMS.items():
        if getattr(jones_config, letter, None) is not None:
            first = min(single)
            raise SingleFeedTermError(
                f"jones.{letter} is enabled, and antenna {names[first]!r} has a "
                f"single feed (receptors.*.single_feed). {reason}; remove "
                f"jones.{letter} or give the antenna a feed pair."
            )
    for letter in _PER_FEED_TERMS:
        block = getattr(jones_config, letter, None)
        if block is None:
            continue
        for index, entry in enumerate(getattr(block, "per_antenna", ())):
            feed = single.get(entry.antenna)
            if feed is not None and entry.feed != feed.slot:
                raise SingleFeedTermError(
                    f"jones.{letter}.per_antenna[{index}] sets feed {entry.feed} of "
                    f"antenna {names[entry.antenna]!r}, which has a single feed "
                    f"labelled {feed.label!r} in slot {feed.slot}; the value would "
                    "never be read. Remove the entry or key it to that slot."
                )
    block = getattr(jones_config, "M", None)
    if block is None:
        return
    overrides = {tuple(entry.antennas): entry.matrix for entry in block.per_baseline}
    presence = receptors.correlation_presence(baselines)
    for row, baseline in enumerate(baselines):
        key = (int(baseline.ant1.number), int(baseline.ant2.number))
        matrix = overrides.get(key, block.matrix)
        if matrix is None:
            continue
        for product in range(4):
            entry = _complex_entry(matrix[product // 2][product % 2])
            if not presence[row, product] and entry != 1.0:
                raise SingleFeedTermError(
                    f"jones.M sets entry [{product // 2}][{product % 2}] = {entry!r} "
                    f"on baseline {key}, a product that baseline does not form "
                    "because an antenna of it has a single feed; the value would "
                    "never be read. Set that entry to 1."
                )


@dataclass(frozen=True, slots=True)
class ReceptorFrameAntenna:
    """How ``receptors.frame`` acts on one antenna, resolved against its beam.

    Parameters
    ----------
    antenna_id
        The canonical antenna.
    rotated
        Whether the frame rotation applies.  It does not for an ``equatorial``
        mount, whose feeds track the sky (the celestial frame is its physics),
        nor for a full-efield beam (a ``uvbeam_peak_common_v1`` file or the
        analytic ``short_dipole``), whose ``E`` already carries the rotation
        from the sky's ``(North, East)`` pair into its own feed frame.
    mount_type
        The resolved mount type, ``None`` for an unspecified mount.
    pointing
        The antenna's resolved pointing offset, or ``None`` (boresight at the
        zenith).
    parked_feed_angle_rad
        The resolved parked feed angle, or ``None``.
    zenith_boresight
        Whether the boresight is exactly the zenith: no pointing offset, or an
        ``azimuth_tilt`` one whose tilt is exactly zero.
    """

    antenna_id: AntennaId
    rotated: bool
    mount_type: str | None
    pointing: Any
    parked_feed_angle_rad: float | None
    zenith_boresight: bool

    @property
    def parked_at_zenith(self) -> bool:
        """A rotating dish whose boresight is exactly the zenith."""
        return (
            self.rotated
            and self.mount_type in _ROTATING_MOUNTS
            and self.zenith_boresight
        )


def is_full_efield_definition(definition: object) -> bool:
    """Return whether a resolved beam definition carries its own feed frame.

    That is a BeamFITS definition under the ``uvbeam_peak_common_v1``
    normalization or the analytic ``short_dipole`` model.
    """
    if getattr(definition, "kind", None) == "fits":
        return getattr(definition, "normalization", None) == "uvbeam_peak_common_v1"
    model = getattr(definition, "model", None)
    return getattr(model, "kind", None) == "short_dipole"


def receptor_frame_plan(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
) -> tuple[ReceptorFrameAntenna, ...]:
    """Return how the receptor frame acts on each assigned antenna.

    Parameters
    ----------
    receptors
        The resolved receptor set.
    beam_assignments
        The resolved beam state (``ResolvedBeamState``) or its assignments;
        read for each antenna's definition and pointing offset.
    """
    assignments = getattr(beam_assignments, "assignments", beam_assignments)
    plan: list[ReceptorFrameAntenna] = []
    for assignment in assignments:
        antenna_id = AntennaId(assignment.antenna_id.number, assignment.antenna_id.name)
        receptor = receptors.receptor_by_antenna.get(antenna_id)
        if receptor is None:
            raise ReceptorAssignmentError(
                f"antenna {antenna_id.name!r} has a beam assignment but no "
                "resolved receptor; receptor and beam resolution disagree."
            )
        pointing = assignment.pointing
        plan.append(
            ReceptorFrameAntenna(
                antenna_id=antenna_id,
                rotated=(
                    receptor.mount_type != "equatorial"
                    and not is_full_efield_definition(assignment.definition)
                ),
                mount_type=receptor.mount_type,
                pointing=pointing,
                parked_feed_angle_rad=receptor.parked_feed_angle_rad,
                zenith_boresight=(
                    pointing is None
                    or (
                        pointing.form == "azimuth_tilt"
                        and float(pointing.elevation_offset_rad) == 0.0
                    )
                ),
            )
        )
    return tuple(plan)


def check_parked_feed_angles(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
) -> None:
    """Require a parked feed angle exactly where ``ludwig3`` reads one.

    Under ``receptors.frame: ludwig3`` an ``alt-az`` or Nasmyth dish whose
    boresight is exactly the zenith has no azimuth, so its feed frame is fixed
    only by ``parked_feed_angle_deg``; it is required for every such antenna
    and rejected on any other.  The schema already rejects the field under any
    other frame.

    Raises
    ------
    ParkedFeedAngleError
        A required angle is missing, or a set one would not be read.
    """
    if receptors.frame != "ludwig3":
        return
    overridden = {
        item.antenna
        for item in receptors.provenance.override_applications
        if item.parked_feed_angle_applied
    }
    plan = receptor_frame_plan(receptors, beam_assignments)
    missing = [
        entry.antenna_id
        for entry in plan
        if entry.parked_at_zenith and entry.parked_feed_angle_rad is None
    ]
    if missing:
        names = ", ".join(repr(antenna.name) for antenna in missing)
        raise ParkedFeedAngleError(
            "receptors.frame is 'ludwig3' and antenna(s) "
            f"{names} are on an alt-az or Nasmyth mount whose boresight is "
            "exactly the zenith, where the dish has no azimuth. Set "
            "receptors.default.parked_feed_angle_deg (or a per-antenna "
            "receptors.overrides[].parked_feed_angle_deg): the rotation of the "
            "parked dish's feed frame about the zenith, North through East."
        )
    unread = [
        entry.antenna_id
        for entry in plan
        if entry.parked_feed_angle_rad is not None and not entry.parked_at_zenith
    ]
    unread_override = [antenna for antenna in unread if antenna in overridden]
    if unread_override:
        antenna = unread_override[0]
        raise ParkedFeedAngleError(
            f"a receptors.overrides[] parked_feed_angle_deg is set for antenna "
            f"{antenna.name!r}, whose boresight is not exactly the zenith (or "
            "whose beam carries its own feed frame), so the value would never "
            "be read; remove it."
        )
    if unread and not any(
        entry.parked_at_zenith and entry.antenna_id not in overridden for entry in plan
    ):
        raise ParkedFeedAngleError(
            "receptors.default.parked_feed_angle_deg is set, but no antenna "
            "inheriting it is an alt-az or Nasmyth dish whose boresight is "
            "exactly the zenith, so the value would never be read; remove it."
        )


def sky_carries_linear_polarization(sky_model: Any) -> bool:
    """Return whether any component of a sky carries a nonzero Stokes Q or U.

    Reads the point payload's reference Q and U, its sampled per-channel Q and
    U, and the HEALPix ``q_maps`` and ``u_maps``.  Both signed zeros are zero.
    """

    def _nonzero(values: Any) -> bool:
        if values is None:
            return False
        import numpy as np

        array = np.asarray(values)
        return bool(array.size) and bool(np.any(array != 0))

    point = getattr(sky_model, "point", None)
    if point is not None:
        if _nonzero(getattr(point, "stokes_q", None)) or _nonzero(
            getattr(point, "stokes_u", None)
        ):
            return True
        spectrum = getattr(point, "spectrum", None)
        if spectrum is not None and (
            _nonzero(getattr(spectrum, "stokes_q", None))
            or _nonzero(getattr(spectrum, "stokes_u", None))
        ):
            return True
    healpix = getattr(sky_model, "healpix", None)
    if healpix is not None and (
        _nonzero(getattr(healpix, "q_maps", None))
        or _nonzero(getattr(healpix, "u_maps", None))
    ):
        return True
    return False


def check_receptor_frame_named(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
    sky_model: Any,
) -> None:
    """Reject a run that omits ``receptors.frame`` where the frame matters.

    The frame rotates the receptors of every antenna it applies to.  It cannot
    change a result when the sky has no Stokes ``Q`` or ``U`` *and* every
    antenna would be rotated alike under every frame: a common real rotation
    on both sides of a baseline commutes with an unpolarized (and a Stokes
    ``V``) coherency.  Everywhere else it can, and then it must be named.

    Raises
    ------
    ReceptorFrameRequiredError
        The frame is omitted and the run's result depends on it.
    """
    if receptors.frame is not None:
        return
    plan = receptor_frame_plan(receptors, beam_assignments)
    rotated = [entry for entry in plan if entry.rotated]
    if not rotated:
        return
    if sky_carries_linear_polarization(sky_model):
        reason = "the sky carries Stokes Q or U"
    else:
        keys = {
            (
                "fixed" if entry.mount_type is None else entry.mount_type,
                entry.pointing,
            )
            for entry in rotated
        }
        if len(keys) == 1 and len(rotated) == len(plan):
            return
        reason = (
            "the antennas would not all be rotated alike (they differ in mount "
            "type, pointing offset, or whether their beam carries its own feed "
            "frame), so the frame changes even an unpolarized result"
        )
    raise ReceptorFrameRequiredError(
        f"receptors.frame is required because {reason}, and the receptors of "
        f"{len(rotated)} antenna(s) have no feed orientation of their own (a "
        "scalar or squinted beam on a fixed, unspecified, alt-az or Nasmyth "
        "mount). There is no default; name one of: 'celestial' (receptors "
        "follow celestial North/East at every direction, RadioSim's behaviour "
        "before this setting existed), 'az_za' (each direction's own vertical "
        "circle: the pyuvsim, matvis, WODEN and OSKAR convention), or "
        "'ludwig3' (the ground-fixed frame: Ludwig's third definition about "
        "the antenna's boresight)."
    )


__all__ = [
    "AmbiguousOutputBasisError",
    "DegenerateFeedPairError",
    "FEED_TABLE_INTERPOLATIONS",
    "FEED_TABLE_OUTSIDE_RULES",
    "HANDEDNESS_CONVENTIONS",
    "InvalidReceptorConfigError",
    "MIN_FEED_PAIR_DETERMINANT",
    "ResolvedFeed",
    "ResolvedFeedPair",
    "ResolvedFeedTable",
    "ResolvedFeedTrack",
    "ResolvedSingleFeed",
    "SINGLE_FEED_SLOT",
    "SingleFeedTermError",
    "ReceptorFrameAntenna",
    "check_parked_feed_angles",
    "check_receptor_frequencies",
    "check_single_feed_jones",
    "check_receptor_frame_named",
    "is_full_efield_definition",
    "receptor_frame_plan",
    "receptor_local_frames",
    "receptor_shared_geometry",
    "sky_carries_linear_polarization",
    "OutputBasisRule",
    "ParkedFeedAngleError",
    "RECEPTOR_FRAMES",
    "ReceptorAssignmentError",
    "ReceptorBasis",
    "ReceptorError",
    "ReceptorFrameDomainError",
    "ReceptorFrameRequiredError",
    "ReceptorFrequencyTableError",
    "ReceptorOverrideApplication",
    "ReceptorProvenance",
    "ResolvedReceptor",
    "ResolvedReceptorSet",
    "UnsupportedBasisTransformError",
    "UnsupportedFeedGeometryError",
    "UnsupportedReceptorBasisError",
    "resolve_receptors",
]
