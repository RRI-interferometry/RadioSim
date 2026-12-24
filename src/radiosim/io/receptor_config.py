"""Strict, frozen receptor and polarization-basis input models.

These models own the *receiving receptor* vocabulary — ``basis``, ``feed``, and
``feed_rotation``.  Aperture *illumination* is a disjoint concept owned by the
beam subsystem under ``beams.model.illumination`` and must never be configured
here.

Antenna tagging reuses the :data:`AntennaReference` discriminated union
rather than redefining antenna identity.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self, cast

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from radiosim.io.instrument_config import (
    AntennaNameReference,
    AntennaNumberReference,
    AntennaReference,
)
from radiosim.io.model_base import StrictFrozenModel

ReceptorBasis = Literal["linear", "circular"]
OutputBasisRequest = Literal["auto", "linear", "circular"]
#: The three receptor frames of a beam that carries no feed orientation of its
#: own (a scalar beam, or a squinted one built from it).  There is no default;
#: see :class:`ReceptorsConfig`.
ReceptorFrameName = Literal["celestial", "az_za", "ludwig3"]
#: Where the angles of a term that reads an antenna's horizon are taken.  There
#: is no default.
AntennaGeometryName = Literal["per_antenna", "array_reference"]
#: Which reading of "right-handed" a feed's ellipticity sign follows.  ``ieee``
#: and ``iau`` are the same reading (the IAU adopted the IEEE definition in
#: 1973): positive ellipticity is right-handed, the feed whose parallel-hand
#: response is ``(I + V)/2`` with IAU Stokes ``V``.  ``optics`` is the opposite
#: reading (Born and Wolf), so positive ellipticity is IAU left-handed.  There is
#: no default.
HandednessConvention = Literal["ieee", "iau", "optics"]
#: The correlation slot of a single feed: ``x``/``r`` is slot 0, ``y``/``l``
#: slot 1, the order of a pair's ``feed_array``.
SingleFeedLabel = Literal["x", "y", "r", "l"]

_StrictFiniteFloat = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False),
]
_EllipticityDeg = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False, ge=-45.0, le=45.0),
]
_PositiveHz = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False, gt=0.0),
]
#: One number, or one per frequency of the block's ``frequency_table``.
OrientationInput = _StrictFiniteFloat | tuple[_StrictFiniteFloat, ...]
EllipticityInput = _EllipticityDeg | tuple[_EllipticityDeg, ...]


class FeedFrequencyTableConfig(StrictFrozenModel, frozen=True):
    """The frequencies a feed's ellipse is tabulated at, and how it is read.

    Parameters
    ----------
    frequencies_hz
        Strictly increasing node frequencies in Hz.
    interpolation
        How a channel between two nodes is read.  There is no default: the two
        linear rules agree on the nodes and differ between them.

        * ``exact`` -- nothing is interpolated; every channel must be a node.
        * ``linear_angles`` -- ``orientation_deg`` and ``ellipticity_deg`` are
          each linear in frequency.  The orientation follows the path as
          written, so a feed turning through 180 degrees is written ``179``
          then ``181``.
        * ``linear_response`` -- the feed's complex response row is linear in
          frequency and is rescaled to unit norm.
    outside_table
        What a channel outside the table does.  ``refuse`` (also what an omitted
        field means) rejects the run; ``hold_edge_value`` uses the edge node's
        feed.  A table is never continued along a slope.
    """

    frequencies_hz: tuple[_PositiveHz, ...] = Field(min_length=1)
    interpolation: Literal["exact", "linear_angles", "linear_response"]
    outside_table: Literal["refuse", "hold_edge_value"] = "refuse"

    @model_validator(mode="after")
    def check_table(self) -> Self:
        nodes = self.frequencies_hz
        if any(
            later <= earlier for earlier, later in zip(nodes, nodes[1:], strict=False)
        ):
            raise ValueError("frequencies_hz must be strictly increasing")
        if self.interpolation == "exact" and self.outside_table != "refuse":
            raise ValueError(
                "outside_table: hold_edge_value has no meaning under "
                "interpolation 'exact', where every channel must be a node"
            )
        return self


def _check_tabulated_fields(
    table: FeedFrequencyTableConfig | None,
    fields: dict[str, float | tuple[float, ...]],
) -> None:
    """Lists and ``frequency_table`` need each other, at one common length."""
    lists = {name: value for name, value in fields.items() if isinstance(value, tuple)}
    if table is None:
        if lists:
            raise ValueError(
                f"{next(iter(lists))} is a list, so the block needs a "
                "frequency_table giving the frequencies it is tabulated at"
            )
        return
    if not lists:
        raise ValueError(
            "frequency_table is set but every angle is a single number, so the "
            "table would never be read; remove it or tabulate an angle"
        )
    count = len(table.frequencies_hz)
    for name, value in lists.items():
        length = len(value)
        if length != count:
            raise ValueError(
                f"{name} has {length} values but frequency_table.frequencies_hz "
                f"has {count}; give one value per frequency"
            )


class FeedEllipseConfig(StrictFrozenModel, frozen=True):
    """The polarization ellipse one feed is matched to.

    Parameters
    ----------
    orientation_deg
        Position angle of the ellipse's major axis, in degrees, North through
        East, in the same topocentric frame and sense as ``feed_rotation_deg``
        (so the frame rotation ``P`` acts on it exactly as on an ideal pair).
        Normalized into ``(-180, 180]`` at resolution; a feed at ``theta`` and
        one at ``theta + 180`` differ in the sign of their voltage.
    ellipticity_deg
        Ellipticity angle ``epsilon`` in ``[-45, 45]``: ``tan|epsilon|`` is the
        minor-to-major axis ratio, ``0`` a linear feed, ``+-45`` a circular one.
        The sign is the handedness, read under the pair's ``handedness``.

    Either angle may be a list, one value per frequency of the pair's
    ``frequency_table``; a single number beside it holds at every frequency.
    """

    orientation_deg: OrientationInput
    ellipticity_deg: EllipticityInput


class FeedPairConfig(StrictFrozenModel, frozen=True):
    """A general receptor pair: two feeds, each its own polarization ellipse.

    The pair need be neither orthogonal nor ideal.  Feed ``k``'s response row
    in the canonical sky columns ``(North, East)`` is::

        r_k = cos(eps_k) (cos t_k, sin t_k) + i s sin(eps_k) (-sin t_k, cos t_k)

    with ``t_k`` the orientation, ``eps_k`` the ellipticity and ``s = +1``
    under ``ieee``/``iau``, ``-1`` under ``optics``; the receptor matrix is
    ``C = [r_first; r_second]``.  ``eps = 0`` reproduces a linear feed at
    ``t`` and ``eps = +-45`` (IAU sense) the circular ``R``/``L`` feeds,
    including the phase ``exp(-+i t)`` an ideal circular pair rotated by
    ``t`` carries.

    Parameters
    ----------
    labels
        The correlation labels the pair's native products are reported
        under: ``linear`` (feeds ``x``, ``y``; products ``XX..YY``) or
        ``circular`` (``r``, ``l``; ``RR..LL``).  A general pair is always
        reported natively, so ``receptors.output_basis`` must resolve to this
        basis; a conversion into the other basis is refused.
    handedness
        The reading of the ellipticity sign; see :data:`HandednessConvention`.
    first, second
        The ``x`` (or ``r``) feed and the ``y`` (or ``l``) feed.
    frequency_table
        Set when an angle of either feed is a list
        (:class:`FeedFrequencyTableConfig`): the pair, and so ``C``, then varies
        with frequency.  Both feeds share the one table.
    """

    labels: ReceptorBasis
    handedness: HandednessConvention
    first: FeedEllipseConfig
    second: FeedEllipseConfig
    frequency_table: FeedFrequencyTableConfig | None = None

    @model_validator(mode="after")
    def check_table_lengths(self) -> Self:
        _check_tabulated_fields(
            self.frequency_table,
            {
                f"{key}.{name}": getattr(getattr(self, key), name)
                for key in ("first", "second")
                for name in ("orientation_deg", "ellipticity_deg")
            },
        )
        return self

    @model_serializer(mode="wrap")
    def omit_absent_table(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_absent_feeds(self, handler(self))


class SingleFeedConfig(StrictFrozenModel, frozen=True):
    """One receptor: an antenna with a single feed.

    The feed's response row in the canonical sky columns ``(North, East)`` is
    the one-feed form of :class:`FeedPairConfig`::

        c = cos(eps) (cos t, sin t) + i s sin(eps) (-sin t, cos t)

    The antenna has no second receptor, so every correlation product that would
    need one is absent from its baselines: flagged, with zero weight and no
    value (NaN), never a zero.

    Parameters
    ----------
    label
        The correlation slot the feed reports under: ``x`` or ``y`` (products
        ``XX..YY``), ``r`` or ``l`` (``RR..LL``).  ``receptors.output_basis``
        must resolve to the label's basis: a lone feed has no partner, so no
        basis change exists for it.
    handedness
        The reading of the ellipticity sign; see :data:`HandednessConvention`.
    orientation_deg
        Position angle of the ellipse's major axis, North through East, as for
        :class:`FeedEllipseConfig`.  An ideal ``x`` feed of an unrotated
        linear array is ``90`` (``X`` is East), an ideal ``y`` is ``0``.
    ellipticity_deg
        Ellipticity angle in ``[-45, 45]``: ``0`` linear, ``+-45`` circular.
    frequency_table
        Set when either angle is a list (:class:`FeedFrequencyTableConfig`).
    """

    label: SingleFeedLabel
    handedness: HandednessConvention
    orientation_deg: OrientationInput
    ellipticity_deg: EllipticityInput
    frequency_table: FeedFrequencyTableConfig | None = None

    @model_validator(mode="after")
    def check_table_lengths(self) -> Self:
        _check_tabulated_fields(
            self.frequency_table,
            {
                "orientation_deg": self.orientation_deg,
                "ellipticity_deg": self.ellipticity_deg,
            },
        )
        return self

    @model_serializer(mode="wrap")
    def omit_absent_table(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_absent_feeds(self, handler(self))


#: Optional receptor-geometry blocks that are left out of every dump when unset.
_OPTIONAL_GEOMETRY_KEYS = ("feeds", "single_feed", "frequency_table")


def _omit_absent_feeds(model: StrictFrozenModel, data: Any) -> Any:
    """Leave absent optional receptor-geometry keys out of every dump.

    The document dump is part of the configuration provenance, so a document
    without a general pair or a single feed must dump exactly as it did before
    the fields existed; ``feeds: null`` would change its ``provenance_sha256``.
    """
    result: Any = data
    if isinstance(result, dict):
        for key in _OPTIONAL_GEOMETRY_KEYS:
            if getattr(model, key, None) is None:
                cast("dict[str, Any]", result).pop(key, None)
    return data


def _reject_pair_with_ideal_fields(model: StrictFrozenModel, where: str) -> None:
    """``feeds`` or ``single_feed`` replaces ``basis`` and ``feed_rotation_deg``."""
    clashing = [
        name
        for name in ("basis", "feed_rotation_deg")
        if name in model.model_fields_set
    ]
    has_pair = getattr(model, "feeds", None) is not None
    has_single = getattr(model, "single_feed", None) is not None
    if has_pair and has_single:
        raise ValueError(
            f"{where} sets both 'feeds' and 'single_feed'; an antenna has either "
            "two feeds or one, so give one of them."
        )
    if (has_pair or has_single) and clashing:
        key = "feeds" if has_pair else "single_feed"
        raise ValueError(
            f"{where} sets both {key!r} and {', '.join(repr(n) for n in clashing)}; "
            f"{key!r} carries its own labels and orientations, so give either "
            f"{key!r} or the ideal 'basis'/'feed_rotation_deg' form."
        )


def _reference_identity(reference: AntennaReference) -> tuple[str, int | str]:
    """Return the normalized comparison key for one tagged antenna reference."""
    if type(reference) is AntennaNumberReference:
        return ("number", reference.number)
    if type(reference) is AntennaNameReference:
        return ("name", reference.name)
    raise ValueError("antenna must be an exact AntennaReference")


class ReceptorDefinitionConfig(StrictFrozenModel, frozen=True):
    """The receptor pair shared by every antenna without an override.

    Parameters
    ----------
    basis
        ``linear`` for an ``x``/``y`` pair or ``circular`` for an ``r``/``l``
        pair.  Both feeds of an antenna are ideal, orthogonal, and share the
        basis.
    feed_rotation_deg
        One rotation offset from the nominal orientation of the selected basis,
        in degrees, in the topocentric horizontal frame.  It is normalized into
        ``(-180, 180]`` at resolution.
    parked_feed_angle_deg
        The rotation of a parked rotating dish's feed frame about the zenith,
        in degrees, measured in the same sense as ``feed_rotation_deg`` (North
        through East), and added to it.  It is required, with no default, for
        every antenna on an ``alt-az`` or Nasmyth mount whose boresight is
        exactly the zenith when ``receptors.frame`` is ``ludwig3``: such a dish
        has no azimuth, so nothing else fixes which way its feeds point.  It is
        rejected wherever it would not be read.
    feeds
        A general feed pair (:class:`FeedPairConfig`), elliptical and/or
        non-orthogonal, in place of ``basis`` and ``feed_rotation_deg``.
    single_feed
        One receptor (:class:`SingleFeedConfig`) in place of a pair.
    """

    basis: ReceptorBasis = "linear"
    feed_rotation_deg: _StrictFiniteFloat = 0.0
    parked_feed_angle_deg: _StrictFiniteFloat | None = None
    feeds: FeedPairConfig | None = None
    single_feed: SingleFeedConfig | None = None

    @model_validator(mode="after")
    def reject_mixed_forms(self) -> Self:
        _reject_pair_with_ideal_fields(self, "receptors.default")
        return self

    @model_serializer(mode="wrap")
    def omit_absent_feeds(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_absent_feeds(self, handler(self))


class ReceptorOverrideConfig(StrictFrozenModel, frozen=True):
    """One partial per-antenna receptor override.

    Parameters
    ----------
    antenna
        Exactly one tagged antenna reference.
    basis
        Optional replacement basis; ``None`` keeps the default.
    feed_rotation_deg
        Optional replacement rotation offset; ``None`` keeps the default.
    parked_feed_angle_deg
        Optional replacement parked feed angle; ``None`` keeps the default.
    feeds
        Optional replacement general feed pair.  It replaces the antenna's
        whole pair; it cannot be combined with ``basis`` or
        ``feed_rotation_deg`` in the same override.
    single_feed
        Optional replacement: the antenna has one receptor.  It replaces the
        antenna's whole receptor definition, under the same exclusions as
        ``feeds``.
    """

    antenna: AntennaReference
    basis: ReceptorBasis | None = None
    feed_rotation_deg: _StrictFiniteFloat | None = None
    parked_feed_angle_deg: _StrictFiniteFloat | None = None
    feeds: FeedPairConfig | None = None
    single_feed: SingleFeedConfig | None = None

    @model_validator(mode="after")
    def reject_mixed_forms(self) -> Self:
        _reject_pair_with_ideal_fields(self, "a receptors.overrides[] entry")
        return self

    @model_serializer(mode="wrap")
    def omit_absent_feeds(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_absent_feeds(self, handler(self))


class ReceptorSharedGeometryTolerance(StrictFrozenModel, frozen=True):
    """The error ``receptors`` accepts from ``antenna_geometry: array_reference``.

    Parameters
    ----------
    frame_angle_rad
        The largest error of one antenna's feed angle in a direction, in radians.
        Turning both ends of a baseline by ``x`` turns ``Q + iU`` by ``2 x``.
    """

    frame_angle_rad: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0)]


class ReceptorsConfig(StrictFrozenModel, frozen=True):
    """Frozen receptor input before any instrument resolution.

    Parameters
    ----------
    default
        The receptor definition applied to every antenna first.
    overrides
        Ordered, immutable partial per-antenna overrides.
    output_basis
        The requested common output basis for the whole array.  ``auto``
        follows a homogeneous array and rejects a mixed one.
    frame
        Which way the receptors of a beam that carries no feed orientation of
        its own -- a scalar beam ``E = e I2``, or a squinted beam built from
        one -- point on the sky, on ``fixed``, unspecified, ``alt-az`` and
        Nasmyth mounts.  One array-wide value, with no default:

        * ``celestial`` -- the receptors follow the celestial ``(North, East)``
          pair at every direction (``X`` is celestial East).  On a rotating
          mount this describes an equatorial mount, not a parked dish.
        * ``az_za`` -- the receptors follow each direction's own vertical
          circle: the per-direction parallactic rotation of pyuvsim, matvis,
          WODEN and OSKAR.  Undefined at the zenith, so a source exactly there
          is rejected.
        * ``ludwig3`` -- the ground-fixed frame: Ludwig's third definition
          about the antenna's boresight, an orthonormal rotation at every
          direction that equals the receptors' ground orientation at the
          boresight.

        The frame is required only when it can change the result: when the
        sky carries Stokes ``Q`` or ``U``, or when the array's antennas would
        not all be rotated alike.  A run that needs it and omits it is
        rejected before the solver runs.  ``equatorial`` antennas (feeds that
        track the sky) and full-efield beams (which carry their own feed
        frame) are never rotated by it.
    antenna_geometry
        Where the angles of an ``az_za`` or ``ludwig3`` frame are taken.
        Required with either of them, with no default, and refused with
        ``celestial`` or no frame, which read no antenna's horizon:

        * ``per_antenna`` -- each antenna's own latitude, longitude and
          vertical, so every feed follows its own ground.
        * ``array_reference`` -- every antenna uses the angles at the array
          reference position.
    array_reference_tolerance
        The largest feed-angle error accepted from ``array_reference``, and
        required with it.  The run is refused when the largest error possible
        for one of the antennas the frame rotates, at its directions, exceeds it.

    Notes
    -----
    The default instance resolves every antenna as linear with zero feed
    rotation and a ``linear_xy`` output basis.  Under the declared east-X
    convention its receptor matrix is the North/East-to-X/Y permutation, not
    the historical identity matrix.
    """

    default: ReceptorDefinitionConfig = Field(default_factory=ReceptorDefinitionConfig)
    overrides: tuple[ReceptorOverrideConfig, ...] = ()
    output_basis: OutputBasisRequest = "auto"
    frame: ReceptorFrameName | None = None
    antenna_geometry: AntennaGeometryName | None = None
    array_reference_tolerance: ReceptorSharedGeometryTolerance | None = None

    @model_serializer(mode="wrap")
    def omit_absent_geometry(self, handler: SerializerFunctionWrapHandler) -> object:
        """Leave an absent geometry and tolerance out of the document dump."""
        data: object = handler(self)
        if isinstance(data, dict):
            mapping = cast("dict[str, object]", data)
            if self.antenna_geometry is None:
                _ = mapping.pop("antenna_geometry", None)
            if self.array_reference_tolerance is None:
                _ = mapping.pop("array_reference_tolerance", None)
        return cast(object, data)

    @model_validator(mode="after")
    def require_geometry_exactly_when_read(self) -> Self:
        reads_horizon = self.frame in ("az_za", "ludwig3")
        if reads_horizon and self.antenna_geometry is None:
            raise ValueError(
                f"receptors.antenna_geometry is required with frame {self.frame!r}: "
                "choose 'per_antenna' (the angles at each antenna's own latitude, "
                "longitude and vertical) or 'array_reference' (one set of angles at "
                "the array reference position for every antenna, within a stated "
                "array_reference_tolerance)"
            )
        if not reads_horizon and self.antenna_geometry is not None:
            raise ValueError(
                "receptors.antenna_geometry is read only with frame 'az_za' or "
                f"'ludwig3'; receptors.frame is {self.frame!r}, so delete it"
            )
        shared = self.antenna_geometry == "array_reference"
        if shared and self.array_reference_tolerance is None:
            raise ValueError(
                "receptors.array_reference_tolerance is required with "
                "antenna_geometry 'array_reference': give frame_angle_rad, the "
                "largest feed-angle error you accept from using the array reference "
                "position's angles for every antenna, or use 'per_antenna', which "
                "has no such error"
            )
        if not shared and self.array_reference_tolerance is not None:
            raise ValueError(
                "receptors.array_reference_tolerance is read only with "
                "antenna_geometry 'array_reference'; delete it"
            )
        return self

    @model_validator(mode="after")
    def require_override_content(self) -> Self:
        for index, override in enumerate(self.overrides):
            if (
                override.basis is None
                and override.feed_rotation_deg is None
                and override.parked_feed_angle_deg is None
                and override.feeds is None
                and override.single_feed is None
            ):
                raise ValueError(
                    f"receptors.overrides[{index}] must set at least one of "
                    "'basis', 'feed_rotation_deg', 'parked_feed_angle_deg', "
                    "'feeds' or 'single_feed'"
                )
        return self

    @model_validator(mode="after")
    def require_ludwig3_for_parked_feed_angles(self) -> Self:
        named: list[str] = []
        if self.default.parked_feed_angle_deg is not None:
            named.append("receptors.default.parked_feed_angle_deg")
        named.extend(
            f"receptors.overrides[{index}].parked_feed_angle_deg"
            for index, override in enumerate(self.overrides)
            if override.parked_feed_angle_deg is not None
        )
        if named and self.frame != "ludwig3":
            raise ValueError(
                f"{named[0]} is set, but receptors.frame is "
                f"{self.frame!r}. A parked feed angle fixes the feed frame of a "
                "rotating dish parked at the zenith and is read only under "
                "receptors.frame: ludwig3; remove it or set the frame."
            )
        return self

    @model_validator(mode="after")
    def reject_repeated_override_references(self) -> Self:
        seen: dict[tuple[str, int | str], int] = {}
        for index, override in enumerate(self.overrides):
            identity = _reference_identity(override.antenna)
            previous = seen.get(identity)
            if previous is not None:
                raise ValueError(
                    f"receptors.overrides[{index}] repeats the antenna reference "
                    f"already used by receptors.overrides[{previous}]"
                )
            seen[identity] = index
        return self


__all__ = [
    "AntennaGeometryName",
    "FeedEllipseConfig",
    "FeedFrequencyTableConfig",
    "FeedPairConfig",
    "HandednessConvention",
    "OutputBasisRequest",
    "ReceptorBasis",
    "ReceptorFrameName",
    "ReceptorDefinitionConfig",
    "ReceptorOverrideConfig",
    "ReceptorsConfig",
    "SingleFeedConfig",
    "SingleFeedLabel",
]
