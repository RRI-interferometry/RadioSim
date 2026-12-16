"""Immutable source-resolved beam definitions and mode inputs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import BaseModel

from radiosim.core.instrument import AntennaId

if TYPE_CHECKING:
    from radiosim.io.instrument_config import AntennaReference

_SCHEMA_VERSION = "tier3-beam-v1"
_FINGERPRINT = re.compile(r"[0-9a-f]{64}\Z")


def _optional_block_fields(dataclass_value: Any) -> tuple[str, ...]:
    """Return the field names an *absent* optional block occupies.

    A resolved field that both defaults to ``None`` and *is* ``None`` describes
    science the configuration never authored, so it is omitted from snapshots
    and canonical payloads rather than serialized as a null. That is what keeps
    equivalent current runs with no ``beams.pointing`` and no
    ``beams.surface_error`` block free of an optional-beam snapshot distinction,
    including in ``scientific_sha256``. A required optional field, such as
    ``BeamAssignmentProvenance.input_index``, has no ``None`` default and is
    always serialized.
    """
    return tuple(
        field.name
        for field in fields(dataclass_value)
        if field.default is None and getattr(dataclass_value, field.name) is None
    )


def _snapshot_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _snapshot_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        dataclass_value = cast(Any, value)
        omitted = _optional_block_fields(dataclass_value)
        return {
            field.name: _snapshot_value(getattr(dataclass_value, field.name))
            for field in fields(dataclass_value)
            if field.name not in omitted
        }
    if isinstance(value, tuple):
        return [_snapshot_value(item) for item in cast(tuple[Any, ...], value)]
    if isinstance(value, list):
        return [_snapshot_value(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return {str(key): _snapshot_value(item) for key, item in mapping.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("resolved beam snapshots require finite floats")
        return value
    if isinstance(value, BaseModel):
        return _snapshot_value(value.model_dump(mode="json"))
    raise TypeError(f"value of type {type(value).__name__} is not JSON-safe")


def _canonical_value(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("beam fingerprints require finite floats")
        return value.hex().lower()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Enum):
        return _canonical_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        dataclass_value = cast(Any, value)
        omitted = _optional_block_fields(dataclass_value)
        return {
            field.name: _canonical_value(getattr(dataclass_value, field.name))
            for field in fields(dataclass_value)
            if field.name not in omitted
        }
    if isinstance(value, (tuple, list)):
        sequence = cast(tuple[Any, ...] | list[Any], value)
        return [_canonical_value(item) for item in sequence]
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return {str(key): _canonical_value(item) for key, item in mapping.items()}
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, BaseModel):
        return _canonical_value(value.model_dump(mode="python"))
    raise TypeError(f"value of type {type(value).__name__} cannot be fingerprinted")


def _definition_fingerprint(kind: str, payload: Any) -> str:
    canonical = _canonical_value(
        {
            "schema_version": _SCHEMA_VERSION,
            "kind": kind,
            "definition": payload,
        }
    )
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_literal(value: Any, expected: str, field_name: str) -> None:
    if type(value) is not str or value != expected:
        raise ValueError(f"{field_name} must be {expected!r}")


def _require_float(
    value: Any,
    field_name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> None:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite float")
    if positive and value <= 0.0:
        raise ValueError(f"{field_name} must be > 0")
    if nonnegative and value < 0.0:
        raise ValueError(f"{field_name} must be >= 0")


def _require_exact(value: Any, allowed: tuple[type[Any], ...], field_name: str) -> None:
    if type(value) not in allowed:
        names = ", ".join(item.__name__ for item in allowed)
        raise TypeError(f"{field_name} must be an exact {names} value")


def _require_fingerprint(value: Any, field_name: str) -> None:
    if type(value) is not str or _FINGERPRINT.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lowercase SHA-256 hex digest")


def _copy_exact_tuple(
    value: Any,
    allowed: tuple[type[Any], ...],
    field_name: str,
) -> tuple[Any, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{field_name} must be an exact tuple")
    source = cast(tuple[Any, ...], value)
    copied: tuple[Any, ...] = tuple(item for item in source)
    if not copied:
        raise ValueError(f"{field_name} must be nonempty")
    for item in copied:
        _require_exact(item, allowed, f"{field_name} item")
    return copied


def _require_absolute_path(value: Any, field_name: str) -> None:
    if type(value) is not type(Path()):
        raise TypeError(f"{field_name} must be an exact Path value")
    if not value.is_absolute():
        raise ValueError(f"{field_name} must be an absolute normalized Path")
    if value != value.resolve(strict=False):
        raise ValueError(f"{field_name} must be an absolute normalized Path")


def _require_antenna_reference(value: Any, field_name: str) -> None:
    from radiosim.io.instrument_config import (
        AntennaNameReference,
        AntennaNumberReference,
    )

    _require_exact(value, (AntennaNumberReference, AntennaNameReference), field_name)


class _ResolvedValue:
    """Shared detached snapshot behavior and final-class enforcement."""

    __slots__ = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if any(
            base is not _ResolvedValue and issubclass(base, _ResolvedValue)
            for base in cls.__bases__
        ):
            raise TypeError("resolved beam dataclasses do not support subclassing")

    def to_snapshot(self) -> dict[str, Any]:
        """Return a detached JSON-safe ordinary mapping."""
        snapshot = _snapshot_value(self)
        if not isinstance(snapshot, dict):
            raise TypeError("resolved beam value did not serialize to a mapping")
        return cast(dict[str, Any], snapshot)


@dataclass(frozen=True, slots=True)
class ResolvedUniformTaper(_ResolvedValue):
    kind: Literal["uniform"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "uniform", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedGaussianTaper(_ResolvedValue):
    kind: Literal["gaussian"]
    edge_taper_db: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "gaussian", "kind")
        _require_float(self.edge_taper_db, "edge_taper_db", nonnegative=True)


@dataclass(frozen=True, slots=True)
class ResolvedParabolicTaper(_ResolvedValue):
    kind: Literal["parabolic"]
    edge_taper_db: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "parabolic", "kind")
        _require_float(self.edge_taper_db, "edge_taper_db", nonnegative=True)


@dataclass(frozen=True, slots=True)
class ResolvedParabolicSquaredTaper(_ResolvedValue):
    kind: Literal["parabolic_squared"]
    edge_taper_db: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "parabolic_squared", "kind")
        _require_float(self.edge_taper_db, "edge_taper_db", nonnegative=True)


@dataclass(frozen=True, slots=True)
class ResolvedCosineTaper(_ResolvedValue):
    kind: Literal["cosine"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "cosine", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedDerivedGaussianTaper(_ResolvedValue):
    kind: Literal["gaussian"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "gaussian", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedDerivedParabolicTaper(_ResolvedValue):
    kind: Literal["parabolic"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "parabolic", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedDerivedParabolicSquaredTaper(_ResolvedValue):
    kind: Literal["parabolic_squared"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "parabolic_squared", "kind")


ResolvedDirectTaper = (
    ResolvedUniformTaper
    | ResolvedGaussianTaper
    | ResolvedParabolicTaper
    | ResolvedParabolicSquaredTaper
    | ResolvedCosineTaper
)
ResolvedDerivedTaper = (
    ResolvedDerivedGaussianTaper
    | ResolvedDerivedParabolicTaper
    | ResolvedDerivedParabolicSquaredTaper
)


#: The two readings of an illumination formula (owner decision D17).  ``feed``:
#: the formula is the radiation pattern of the element at the focus, and the
#: field on the dish adds the paraboloid space attenuation ``(1 + cos psi)/2``.
#: ``aperture``: the formula already *is* the field on the dish, written as a
#: function of the focal angle ``psi``.  Both are normalized to their on-axis
#: value.
IlluminationPattern = Literal["feed", "aperture"]
_ILLUMINATION_PATTERNS = ("feed", "aperture")

#: The open-waveguide illumination forms (row 62): the published TE10-on-ground-plane
#: planes reduced to their BOR1 co-polar mean, and the earlier geometric mean.
WaveguideForm = Literal["te10_ground_plane_bor1_v1", "geometric_mean_te10_v1"]
WAVEGUIDE_FORM_BOR1 = "te10_ground_plane_bor1_v1"
WAVEGUIDE_FORMS: tuple[str, ...] = (WAVEGUIDE_FORM_BOR1, "geometric_mean_te10_v1")

#: The dipole-over-ground-plane illumination forms: the short dipole's BOR1 co-polar
#: mean, and the earlier E-plane element factor applied in every plane.
DipoleForm = Literal["short_dipole_bor1_v1", "e_plane_element_v1"]
DIPOLE_FORM_BOR1 = "short_dipole_bor1_v1"
DIPOLE_FORMS: tuple[str, ...] = (DIPOLE_FORM_BOR1, "e_plane_element_v1")

#: The largest dipole height above its ground plane, in wavelengths.  At half a
#: wavelength the pattern has a null on axis, so no on-axis normalization exists.
DIPOLE_HEIGHT_LIMIT_WAVELENGTHS = 0.5


def pattern_adds_space_attenuation(pattern: IlluminationPattern) -> bool:
    """Return whether an illumination ``pattern`` is the radiated reading.

    The one place that compares against the literal: the analytic evaluator
    asks this question instead of naming the value.
    """
    return pattern == "feed"


def _require_illumination_pattern(value: Any) -> None:
    if type(value) is not str or value not in _ILLUMINATION_PATTERNS:
        raise ValueError("pattern must be 'feed' or 'aperture'")


@dataclass(frozen=True, slots=True)
class ResolvedCorrugatedHornIllumination(_ResolvedValue):
    kind: Literal["corrugated_horn"]
    focal_ratio: float
    q: float
    pattern: IlluminationPattern

    def __post_init__(self) -> None:
        _require_literal(self.kind, "corrugated_horn", "kind")
        _require_float(self.focal_ratio, "focal_ratio", positive=True)
        _require_float(self.q, "q", positive=True)
        _require_illumination_pattern(self.pattern)


@dataclass(frozen=True, slots=True)
class ResolvedOpenWaveguideIllumination(_ResolvedValue):
    """An open rectangular waveguide illumination in one of two stated forms.

    ``te10_ground_plane_bor1_v1``: Balanis's TE10 aperture on a ground plane
    (E-plane ``sinc``, H-plane with its ``cos psi`` obliquity), reduced to the
    circularly symmetric BOR1 co-polar pattern ``(E + H)/2``; it needs the
    narrow-wall width.  ``geometric_mean_te10_v1``: the earlier form, E-plane
    ``cos psi`` and the H-plane without obliquity, combined as
    ``sqrt(|E| |H|)``; it takes no narrow-wall width.
    """

    kind: Literal["open_waveguide"]
    focal_ratio: float
    b_over_lambda: float
    pattern: IlluminationPattern
    form: WaveguideForm
    narrow_wall_over_lambda: float | None

    def __post_init__(self) -> None:
        _require_literal(self.kind, "open_waveguide", "kind")
        _require_float(self.focal_ratio, "focal_ratio", positive=True)
        _require_float(self.b_over_lambda, "b_over_lambda", positive=True)
        _require_illumination_pattern(self.pattern)
        if type(self.form) is not str or self.form not in WAVEGUIDE_FORMS:
            raise ValueError(f"form must be one of {WAVEGUIDE_FORMS}")
        if self.form == WAVEGUIDE_FORM_BOR1:
            _require_float(
                self.narrow_wall_over_lambda, "narrow_wall_over_lambda", positive=True
            )
        elif self.narrow_wall_over_lambda is not None:
            raise ValueError(
                f"narrow_wall_over_lambda belongs to form {WAVEGUIDE_FORM_BOR1!r} only"
            )


@dataclass(frozen=True, slots=True)
class ResolvedDipoleGroundPlaneIllumination(_ResolvedValue):
    """A dipole over a ground plane in one of two stated forms.

    ``short_dipole_bor1_v1``: a short dipole's E-plane factor ``cos psi`` and
    H-plane factor ``1``, times the image-pair factor, reduced to the BOR1
    co-polar pattern ``(E + H)/2``.  ``e_plane_element_v1``: the earlier form,
    the E-plane factor applied in every plane.
    """

    kind: Literal["dipole_ground_plane"]
    focal_ratio: float
    height_wavelengths: float
    pattern: IlluminationPattern
    form: DipoleForm

    def __post_init__(self) -> None:
        _require_literal(self.kind, "dipole_ground_plane", "kind")
        if type(self.form) is not str or self.form not in DIPOLE_FORMS:
            raise ValueError(f"form must be one of {DIPOLE_FORMS}")
        _require_float(self.focal_ratio, "focal_ratio", positive=True)
        _require_float(self.height_wavelengths, "height_wavelengths", positive=True)
        if self.height_wavelengths >= DIPOLE_HEIGHT_LIMIT_WAVELENGTHS:
            raise ValueError(
                "height_wavelengths must be < 0.5: at half a wavelength the "
                "dipole pattern has a null on axis"
            )
        _require_illumination_pattern(self.pattern)


ResolvedIllumination = (
    ResolvedCorrugatedHornIllumination
    | ResolvedOpenWaveguideIllumination
    | ResolvedDipoleGroundPlaneIllumination
)


@dataclass(frozen=True, slots=True)
class ResolvedPrimeFocusReflector(_ResolvedValue):
    kind: Literal["prime_focus"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "prime_focus", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedCassegrainReflector(_ResolvedValue):
    """A classical on-axis Cassegrain pair.

    ``magnification`` maps it to its equivalent paraboloid of focal length
    ``magnification * F``; ``secondary_diameter_m`` is the diameter of the
    second mirror, whose central shadow turns the lit primary into a ring.
    """

    kind: Literal["cassegrain"]
    magnification: float
    secondary_diameter_m: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "cassegrain", "kind")
        _require_float(self.magnification, "magnification", positive=True)
        if self.magnification <= 1.0:
            raise ValueError("magnification must be > 1")
        _require_float(self.secondary_diameter_m, "secondary_diameter_m", positive=True)


ResolvedReflector = ResolvedPrimeFocusReflector | ResolvedCassegrainReflector

_DIRECT_TAPER_TYPES = (
    ResolvedUniformTaper,
    ResolvedGaussianTaper,
    ResolvedParabolicTaper,
    ResolvedParabolicSquaredTaper,
    ResolvedCosineTaper,
)
_DERIVED_TAPER_TYPES = (
    ResolvedDerivedGaussianTaper,
    ResolvedDerivedParabolicTaper,
    ResolvedDerivedParabolicSquaredTaper,
)
_ILLUMINATION_TYPES = (
    ResolvedCorrugatedHornIllumination,
    ResolvedOpenWaveguideIllumination,
    ResolvedDipoleGroundPlaneIllumination,
)
_REFLECTOR_TYPES = (ResolvedPrimeFocusReflector, ResolvedCassegrainReflector)


def _require_effective_edge_angle_below_90_deg(
    illumination: Any,
    reflector: Any,
) -> None:
    """Require the effective edge angle ``psi_e`` to lie below 90 degrees.

    ``psi_e = 2 atan(1 / (4 M f/D))`` with ``M = 1`` for prime focus and the
    Cassegrain magnification otherwise, so the bound is on the effective focal
    ratio ``M f/D > 1/4``, not on the authored primary ``f/D``.
    """
    magnification = (
        reflector.magnification
        if type(reflector) is ResolvedCassegrainReflector
        else 1.0
    )
    if not 4.0 * magnification * illumination.focal_ratio > 1.0:
        raise ValueError(
            "the effective edge angle must be below 90 degrees: the effective "
            "focal ratio magnification * focal_ratio must exceed 0.25, got "
            f"{magnification * illumination.focal_ratio!r}"
        )


@dataclass(frozen=True, slots=True)
class ResolvedOffsetReflector(_ResolvedValue):
    """The resolved offset-paraboloid cross-polarization block (D18, L3).

    Angles are degrees as authored; the evaluator in
    :mod:`radiosim.core.beam.offset_reflector` converts them.
    """

    convention: Literal["adatia_rudge_squint_equivalent_v1"]
    system: Literal["single_offset", "dual_offset_equivalent_paraboloid"]
    focal_length_m: float
    feed_tilt_deg: float
    aperture_centre_offset_m: float
    offset_direction_position_angle_deg: float

    def __post_init__(self) -> None:
        _require_literal(
            self.convention, "adatia_rudge_squint_equivalent_v1", "convention"
        )
        if self.system not in ("single_offset", "dual_offset_equivalent_paraboloid"):
            raise ValueError(
                "system must be 'single_offset' or 'dual_offset_equivalent_paraboloid'"
            )
        _require_float(self.focal_length_m, "focal_length_m", positive=True)
        _require_float(self.feed_tilt_deg, "feed_tilt_deg")
        if self.feed_tilt_deg == 0.0 or not -90.0 < self.feed_tilt_deg < 90.0:
            raise ValueError("feed_tilt_deg must be nonzero and inside (-90, 90)")
        _require_float(self.aperture_centre_offset_m, "aperture_centre_offset_m")
        if self.aperture_centre_offset_m < 0.0:
            raise ValueError("aperture_centre_offset_m must be non-negative")
        _require_float(
            self.offset_direction_position_angle_deg,
            "offset_direction_position_angle_deg",
        )
        if not -360.0 <= self.offset_direction_position_angle_deg <= 360.0:
            raise ValueError(
                "offset_direction_position_angle_deg must lie in [-360, 360]"
            )


@dataclass(frozen=True, slots=True)
class ResolvedCircularApertureBeamModel(_ResolvedValue):
    kind: Literal["circular_aperture"]
    taper: ResolvedDirectTaper
    offset_reflector: ResolvedOffsetReflector | None = None

    #: An absent block stays out of the resolved-config echo, so a document
    #: without it keeps its provenance digest.
    _JSON_OMIT_WHEN_NONE: ClassVar[tuple[str, ...]] = ("offset_reflector",)

    def __post_init__(self) -> None:
        _require_literal(self.kind, "circular_aperture", "kind")
        _require_exact(self.taper, _DIRECT_TAPER_TYPES, "taper")
        if self.offset_reflector is not None:
            _require_exact(
                self.offset_reflector, (ResolvedOffsetReflector,), "offset_reflector"
            )
            self.offset_reflector.__post_init__()


@dataclass(frozen=True, slots=True)
class ResolvedRectangularApertureBeamModel(_ResolvedValue):
    kind: Literal["rectangular_aperture"]
    north_length_m: float
    east_length_m: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "rectangular_aperture", "kind")
        _require_float(self.north_length_m, "north_length_m", positive=True)
        _require_float(self.east_length_m, "east_length_m", positive=True)


@dataclass(frozen=True, slots=True)
class ResolvedEllipticalApertureBeamModel(_ResolvedValue):
    kind: Literal["elliptical_aperture"]
    north_diameter_m: float
    east_diameter_m: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "elliptical_aperture", "kind")
        _require_float(self.north_diameter_m, "north_diameter_m", positive=True)
        _require_float(self.east_diameter_m, "east_diameter_m", positive=True)


@dataclass(frozen=True, slots=True)
class ResolvedAnalyticalIlluminationBeamModel(_ResolvedValue):
    kind: Literal["analytical_illumination"]
    illumination: ResolvedIllumination
    taper_profile: ResolvedDerivedTaper
    reflector: ResolvedReflector

    def __post_init__(self) -> None:
        _require_literal(self.kind, "analytical_illumination", "kind")
        _require_exact(self.illumination, _ILLUMINATION_TYPES, "illumination")
        _require_exact(self.taper_profile, _DERIVED_TAPER_TYPES, "taper_profile")
        _require_exact(self.reflector, _REFLECTOR_TYPES, "reflector")
        _require_effective_edge_angle_below_90_deg(self.illumination, self.reflector)


@dataclass(frozen=True, slots=True)
class ResolvedNumericalIlluminationBeamModel(_ResolvedValue):
    kind: Literal["numerical_illumination"]
    illumination: ResolvedIllumination
    reflector: ResolvedReflector

    def __post_init__(self) -> None:
        _require_literal(self.kind, "numerical_illumination", "kind")
        _require_exact(self.illumination, _ILLUMINATION_TYPES, "illumination")
        _require_exact(self.reflector, _REFLECTOR_TYPES, "reflector")
        _require_effective_edge_angle_below_90_deg(self.illumination, self.reflector)


@dataclass(frozen=True, slots=True)
class ResolvedGaussianFeed(_ResolvedValue):
    """A balanced feed, voltage ``10^(-T/20 (psi/psi_e)^2)`` at cone edge ``psi_e``."""

    kind: Literal["gaussian"]
    edge_taper_db: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "gaussian", "kind")
        _require_float(self.edge_taper_db, "edge_taper_db")
        if self.edge_taper_db < 0.0:
            raise ValueError("edge_taper_db must be non-negative")


@dataclass(frozen=True, slots=True)
class ResolvedCosinePowerFeed(_ResolvedValue):
    """A balanced feed with voltage pattern ``cos(psi)^exponent``."""

    kind: Literal["cosine_power"]
    exponent: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "cosine_power", "kind")
        _require_float(self.exponent, "exponent", positive=True)


@dataclass(frozen=True, slots=True)
class ResolvedConicSurfaces(_ResolvedValue):
    """No shaping: the authored conic and paraboloid themselves."""

    kind: Literal["conic"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "conic", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedUniformAperture(_ResolvedValue):
    """Surfaces shaped for a uniform aperture power density."""

    kind: Literal["uniform"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "uniform", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedUniformGaussianAperture(_ResolvedValue):
    """Surfaces shaped for a uniform centre with a Gaussian roll-off.

    The power density is 1 inside ``uniform_radius_fraction`` ``r`` of the
    aperture radius and ``10^(-T/10 ((q - r)/(1 - r))^2)`` outside it.
    """

    kind: Literal["uniform_gaussian"]
    edge_taper_db: float
    uniform_radius_fraction: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "uniform_gaussian", "kind")
        _require_float(self.edge_taper_db, "edge_taper_db", positive=True)
        _require_float(self.uniform_radius_fraction, "uniform_radius_fraction")
        if not 0.0 <= self.uniform_radius_fraction < 1.0:
            raise ValueError("uniform_radius_fraction must lie in [0, 1)")


@dataclass(frozen=True, slots=True)
class ResolvedOpticsCompensation(_ResolvedValue):
    """Whether the document claims the Mizuguchi-Dragone condition."""

    kind: Literal["mizuguchi_dragone", "not_claimed"]
    max_equivalent_tilt_deg: float | None

    def __post_init__(self) -> None:
        if self.kind == "mizuguchi_dragone":
            _require_float(
                self.max_equivalent_tilt_deg, "max_equivalent_tilt_deg", positive=True
            )
        elif self.kind != "not_claimed":
            raise ValueError("kind must be 'mizuguchi_dragone' or 'not_claimed'")
        elif self.max_equivalent_tilt_deg is not None:
            raise ValueError("max_equivalent_tilt_deg belongs to mizuguchi_dragone")


_OPTICS_FEED_TYPES = (ResolvedGaussianFeed, ResolvedCosinePowerFeed)
_OPTICS_SHAPING_TYPES = (
    ResolvedConicSurfaces,
    ResolvedUniformAperture,
    ResolvedUniformGaussianAperture,
)


@dataclass(frozen=True, slots=True)
class ResolvedOffsetDualReflectorBeamModel(_ResolvedValue):
    """An offset Gregorian or Cassegrain pair, conic or shaped (D17, row 30).

    Lengths are metres and angles degrees, as authored; the ray trace in
    :mod:`radiosim.core.beam.dual_reflector` states the frame.
    """

    kind: Literal["offset_dual_reflector"]
    convention: Literal["geometrical_optics_aperture_field_v1"]
    system: Literal["gregorian", "cassegrain"]
    main_focal_length_m: float
    aperture_centre_offset_m: float
    offset_direction_position_angle_deg: float
    subreflector_eccentricity: float
    interfocal_distance_m: float
    subreflector_axis_angle_deg: float
    feed_axis_angle_deg: float
    subreflector_half_angle_deg: float
    feed: ResolvedGaussianFeed | ResolvedCosinePowerFeed
    compensation: ResolvedOpticsCompensation
    shaping: (
        ResolvedConicSurfaces
        | ResolvedUniformAperture
        | ResolvedUniformGaussianAperture
    )

    def __post_init__(self) -> None:
        _require_literal(self.kind, "offset_dual_reflector", "kind")
        _require_literal(
            self.convention, "geometrical_optics_aperture_field_v1", "convention"
        )
        for name in (
            "main_focal_length_m",
            "aperture_centre_offset_m",
            "subreflector_eccentricity",
            "interfocal_distance_m",
            "subreflector_half_angle_deg",
        ):
            _require_float(getattr(self, name), name, positive=True)
        for name in (
            "offset_direction_position_angle_deg",
            "subreflector_axis_angle_deg",
            "feed_axis_angle_deg",
        ):
            _require_float(getattr(self, name), name)
        eccentricity = self.subreflector_eccentricity
        if self.system not in ("gregorian", "cassegrain"):
            raise ValueError("system must be 'gregorian' or 'cassegrain'")
        if eccentricity == 1.0 or (eccentricity < 1.0) != (self.system == "gregorian"):
            raise ValueError(
                "subreflector_eccentricity must be below 1 for a gregorian system "
                "and above 1 for a cassegrain one"
            )
        if self.subreflector_half_angle_deg >= 90.0:
            raise ValueError("subreflector_half_angle_deg must be below 90")
        if not -360.0 <= self.offset_direction_position_angle_deg <= 360.0:
            raise ValueError(
                "offset_direction_position_angle_deg must lie in [-360, 360]"
            )
        for name in ("subreflector_axis_angle_deg", "feed_axis_angle_deg"):
            if not -180.0 < getattr(self, name) < 180.0:
                raise ValueError(f"{name} must lie strictly between -180 and 180")
        _require_exact(self.feed, _OPTICS_FEED_TYPES, "feed")
        _require_exact(self.compensation, (ResolvedOpticsCompensation,), "compensation")
        _require_exact(self.shaping, _OPTICS_SHAPING_TYPES, "shaping")


@dataclass(frozen=True, slots=True)
class ResolvedShortDipoleBeamModel(_ResolvedValue):
    """The analytic full-efield crossed short (Hertzian) dipole pair.

    Two ideal short dipoles fixed to the ground along the receptor's ``X`` and
    ``Y`` directions; each responds to the projection of its axis onto the
    tangent plane of the incoming direction, which is non-orthogonal and of
    unequal norm off the principal planes.  No parameter: the pattern is
    achromatic and independent of the antenna diameter, and is ``1`` at the
    zenith for both dipoles.
    """

    kind: Literal["short_dipole"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "short_dipole", "kind")


ResolvedAnalyticBeamModel = (
    ResolvedCircularApertureBeamModel
    | ResolvedRectangularApertureBeamModel
    | ResolvedEllipticalApertureBeamModel
    | ResolvedAnalyticalIlluminationBeamModel
    | ResolvedNumericalIlluminationBeamModel
    | ResolvedShortDipoleBeamModel
    | ResolvedOffsetDualReflectorBeamModel
)
_ANALYTIC_MODEL_TYPES = (
    ResolvedCircularApertureBeamModel,
    ResolvedRectangularApertureBeamModel,
    ResolvedEllipticalApertureBeamModel,
    ResolvedAnalyticalIlluminationBeamModel,
    ResolvedNumericalIlluminationBeamModel,
    ResolvedShortDipoleBeamModel,
    ResolvedOffsetDualReflectorBeamModel,
)


@dataclass(frozen=True, slots=True)
class ResolvedAnalyticBeamDefinition(_ResolvedValue):
    kind: Literal["analytic"]
    model: ResolvedAnalyticBeamModel
    definition_fingerprint: str

    def __post_init__(self) -> None:
        _require_literal(self.kind, "analytic", "kind")
        _require_exact(self.model, _ANALYTIC_MODEL_TYPES, "model")
        _require_fingerprint(self.definition_fingerprint, "definition_fingerprint")
        expected = _definition_fingerprint("analytic", self.model)
        if self.definition_fingerprint != expected:
            raise ValueError("definition_fingerprint does not match analytic model")


def fits_definition_payload(
    *,
    normalization: str,
    angular_interpolation: str,
    frequency_interpolation: str,
    file_normalization: str | None = None,
    zenith_row_tolerance: float | None = None,
    time_convention: str | None = None,
) -> dict[str, Any]:
    """Return the load-settings payload a FITS definition fingerprint binds.

    The two file-preparation settings and ``time_convention`` enter only when
    authored, so a definition that authors none keeps its fingerprint byte for
    byte.
    """
    payload: dict[str, Any] = {
        "normalization": normalization,
        "angular_interpolation": angular_interpolation,
        "frequency_interpolation": frequency_interpolation,
    }
    if file_normalization is not None:
        payload["file_normalization"] = file_normalization
    if zenith_row_tolerance is not None:
        payload["zenith_row_tolerance"] = zenith_row_tolerance
    if time_convention is not None:
        payload["time_convention"] = time_convention
    return payload


#: The two readings of a complex BeamFITS sample, as the sign of the time
#: dependence of the phasors the file holds.  RadioSim works in the first, so a
#: file in the second is conjugated when it is loaded.
_TIME_CONVENTIONS = ("exp_plus_i_omega_t", "exp_minus_i_omega_t")


#: The ``file_normalization`` settings that rescale a file to unit peak; each
#: accepts the ``data_normalization`` of its own name.  Both labels differ from
#: ``'peak'`` by one positive constant per channel (an antenna gain, or
#: ``1/Omega`` of the beam solid angle), which the rescale removes.
_RESCALED_FILE_NORMALIZATIONS = frozenset({"physical", "solid_angle"})


def _require_time_convention(value: Any) -> None:
    if value is not None and (type(value) is not str or value not in _TIME_CONVENTIONS):
        raise ValueError(
            "time_convention must be 'exp_plus_i_omega_t', 'exp_minus_i_omega_t' "
            "or None"
        )


@dataclass(frozen=True, slots=True)
class ResolvedFITSBeamDefinition(_ResolvedValue):
    """One resolved BeamFITS definition.

    ``file_normalization`` and ``zenith_row_tolerance`` are the two opt-in
    file-preparation settings of the full-efield subset (see
    :class:`radiosim.io.beam_config.FITSBeamSourceConfig`).  Each is ``None``
    unless authored (an authored ``file_normalization: peak`` resolves to
    ``None``), so a definition that authors neither keeps its snapshot and
    fingerprint byte for byte; both are ``None`` under the scalar ``peak``
    normalization.  ``_JSON_OMIT_WHEN_NONE`` keeps them out of the
    resolved-configuration echo too, so such a document also keeps its
    ``provenance_sha256``.

    ``time_convention`` is ``None`` unless authored and is left out in the same
    way.  Whether the file needs one is known only once its samples are read, so
    the loader decides that, for both normalizations.
    """

    kind: Literal["fits"]
    path: Path
    normalization: Literal["peak", "uvbeam_peak_common_v1"]
    angular_interpolation: Literal["bilinear", "bicubic"]
    frequency_interpolation: Literal["cubic", "linear"]
    path_provenance_key: str
    definition_fingerprint: str
    file_normalization: Literal["physical", "solid_angle"] | None = None
    zenith_row_tolerance: float | None = None
    time_convention: Literal["exp_plus_i_omega_t", "exp_minus_i_omega_t"] | None = None

    #: Left out of the resolved-configuration echo while ``None``, so a document
    #: that authors neither keeps its ``provenance_sha256``.
    _JSON_OMIT_WHEN_NONE: ClassVar[tuple[str, ...]] = (
        "file_normalization",
        "zenith_row_tolerance",
        "time_convention",
    )

    def __post_init__(self) -> None:
        _require_literal(self.kind, "fits", "kind")
        _require_absolute_path(self.path, "path")
        # The second literal selects the
        # full-efield subset of the same file, and nothing else.
        if type(self.normalization) is not str or self.normalization not in {
            "peak",
            "uvbeam_peak_common_v1",
        }:
            raise ValueError("normalization must be 'peak' or 'uvbeam_peak_common_v1'")
        if type(self.angular_interpolation) is not str or (
            self.angular_interpolation not in {"bilinear", "bicubic"}
        ):
            raise ValueError("angular_interpolation must be 'bilinear' or 'bicubic'")
        if type(self.frequency_interpolation) is not str or (
            self.frequency_interpolation not in {"cubic", "linear"}
        ):
            raise ValueError("frequency_interpolation must be 'cubic' or 'linear'")
        if (
            type(self.path_provenance_key) is not str
            or not self.path_provenance_key.strip()
        ):
            raise ValueError("path_provenance_key must be nonempty")
        _require_fingerprint(self.definition_fingerprint, "definition_fingerprint")
        if self.file_normalization is not None and (
            type(self.file_normalization) is not str
            or self.file_normalization not in _RESCALED_FILE_NORMALIZATIONS
        ):
            raise ValueError(
                "file_normalization must be 'physical', 'solid_angle' or None"
            )
        if self.zenith_row_tolerance is not None:
            _require_float(
                self.zenith_row_tolerance, "zenith_row_tolerance", positive=True
            )
            if self.zenith_row_tolerance > 0.1:
                raise ValueError("zenith_row_tolerance must be at most 0.1")
        if self.normalization != "uvbeam_peak_common_v1" and (
            self.file_normalization is not None or self.zenith_row_tolerance is not None
        ):
            raise ValueError(
                "file_normalization and zenith_row_tolerance require "
                "normalization 'uvbeam_peak_common_v1'"
            )
        _require_time_convention(self.time_convention)
        # The fingerprint binds only the load settings, never the path: the
        # path is filesystem transport, and hashing it would make every
        # downstream fingerprint differ between checkouts of the same science.
        # File content is bound at load time by the handler's
        # scientific_fingerprint; pre-load identity keys that must distinguish
        # distinct files compare the stored path field directly.
        expected = _definition_fingerprint(
            "fits",
            fits_definition_payload(
                normalization=self.normalization,
                angular_interpolation=self.angular_interpolation,
                frequency_interpolation=self.frequency_interpolation,
                file_normalization=self.file_normalization,
                zenith_row_tolerance=self.zenith_row_tolerance,
                time_convention=self.time_convention,
            ),
        )
        if self.definition_fingerprint != expected:
            raise ValueError("definition_fingerprint does not match FITS definition")


@dataclass(frozen=True, slots=True)
class ResolvedPointingOffset(_ResolvedValue):
    """One antenna's deterministic mispointing, in the ``azimuth_tilt`` form.

    The offset is a fixed rotation of the antenna's beam frame relative to the
    topocentric horizontal frame, composed as the two encoder errors of an
    alt-az mount: a rotation about the local vertical that increases azimuth by
    ``azimuth_offset_rad`` (North through East), then a tilt of
    ``elevation_offset_rad`` carrying the boresight away from the zenith. For
    RadioSim's zenith-pointed beams the composed boresight lands at topocentric
    azimuth ``azimuth_offset_rad`` and zenith angle ``elevation_offset_rad``.
    This is the native form of the ``azimuth_tilt`` body frame (alt-az,
    Nasmyth and fixed mounts); on an equatorial mount the boresight it names
    is converted and the polar-axis frame is built
    (:mod:`radiosim.core.beam.body_frame`).

    An offset of exactly zero is not representable: it resolves to ``None``, so
    that a configuration authoring one is bit-identical to one authoring nothing
    all the way down to ``assignment_fingerprint``.
    """

    azimuth_offset_rad: float
    elevation_offset_rad: float

    def __post_init__(self) -> None:
        _require_float(self.azimuth_offset_rad, "azimuth_offset_rad")
        _require_float(self.elevation_offset_rad, "elevation_offset_rad")
        if abs(self.elevation_offset_rad) > math.pi / 2.0:
            raise ValueError("elevation_offset_rad must lie in [-pi/2, pi/2]")
        if self.azimuth_offset_rad == 0.0 and self.elevation_offset_rad == 0.0:
            raise ValueError(
                "an inert pointing offset resolves to None, never to a stored zero"
            )

    @property
    def form(self) -> Literal["azimuth_tilt"]:
        """The authored offset form, stated by name in the configuration."""
        return "azimuth_tilt"


@dataclass(frozen=True, slots=True)
class ResolvedHourAngleDeclinationOffset(_ResolvedValue):
    """One equatorial antenna's mispointing, written in its own two axes.

    The dish leaves its home orientation (boresight at the zenith, hour angle
    ``0``, declination equal to the site latitude) by turning
    ``hour_angle_offset_rad`` about the polar axis (west positive) and
    ``declination_offset_rad`` about the declination axis (toward the
    celestial pole positive), so its boresight sits at hour angle
    ``hour_angle_offset_rad`` and declination
    ``latitude + declination_offset_rad``.  Accepted only for an equatorial
    mount; :mod:`radiosim.core.beam.body_frame` builds the frame.
    """

    hour_angle_offset_rad: float
    declination_offset_rad: float

    def __post_init__(self) -> None:
        _require_float(self.hour_angle_offset_rad, "hour_angle_offset_rad")
        _require_float(self.declination_offset_rad, "declination_offset_rad")
        if abs(self.hour_angle_offset_rad) > math.pi:
            raise ValueError("hour_angle_offset_rad must lie in [-pi, pi]")
        if abs(self.declination_offset_rad) > math.pi:
            raise ValueError("declination_offset_rad must lie in [-pi, pi]")
        if self.hour_angle_offset_rad == 0.0 and self.declination_offset_rad == 0.0:
            raise ValueError(
                "an inert pointing offset resolves to None, never to a stored zero"
            )

    @property
    def form(self) -> Literal["hour_angle_declination"]:
        """The authored offset form, stated by name in the configuration."""
        return "hour_angle_declination"


#: The two resolved pointing-offset forms.
ResolvedPointing = ResolvedPointingOffset | ResolvedHourAngleDeclinationOffset
_POINTING_TYPES: tuple[type[Any], ...] = (
    ResolvedPointingOffset,
    ResolvedHourAngleDeclinationOffset,
)


@dataclass(frozen=True, slots=True)
class ResolvedRuzePowerDiagnostic(_ResolvedValue):
    """One antenna's resolved ``error_beam_diagnostic`` declaration.

    The literal ``gaussian_covariance_power`` declares a real, zero-mean, jointly Gaussian,
    second-order stationary aperture-equivalent surface-error field whose
    covariance is ``sigma_h^2 exp[-(|Delta|/L)^2]``, so ``correlation_length_m``
    is that field's one-over-e correlation length.  The declaration selects an
    ensemble-power diagnostic; it never creates a deterministic error-beam
    voltage, and it never enters a cross-correlation Jones matrix.
    """

    kind: Literal["gaussian_covariance_power"]
    correlation_length_m: float

    def __post_init__(self) -> None:
        _require_literal(self.kind, "gaussian_covariance_power", "kind")
        _require_float(
            self.correlation_length_m,
            "correlation_length_m",
            positive=True,
        )


@dataclass(frozen=True, slots=True)
class ResolvedSurfaceError(_ResolvedValue):
    """One antenna's Ruze random-surface RMS, in metres.

    The power efficiency is ``eta_s = exp(-(4 pi sigma / lambda)^2)`` (Ruze
    1966); the factor applied to the *voltage* beam is its square root, so that
    a baseline of two antennas sharing this ``sigma`` loses exactly ``eta_s`` of
    power. A zero RMS resolves to ``None`` for the same reason a zero pointing
    offset does.

    ``error_beam_diagnostic`` is the optional nested
    ensemble-power declaration.  It leaves the coherent voltage meaning of
    ``rms_surface_error_m`` exactly as accepted.
    """

    rms_surface_error_m: float
    error_beam_diagnostic: ResolvedRuzePowerDiagnostic | None = None

    def __post_init__(self) -> None:
        _require_float(
            self.rms_surface_error_m,
            "rms_surface_error_m",
            positive=True,
        )
        if self.error_beam_diagnostic is not None:
            _require_exact(
                self.error_beam_diagnostic,
                (ResolvedRuzePowerDiagnostic,),
                "error_beam_diagnostic",
            )
            self.error_beam_diagnostic.__post_init__()


@dataclass(frozen=True, slots=True)
class ResolvedAntennaPointingOffset(_ResolvedValue):
    """One authored per-antenna pointing override.

    ``offset=None`` is the authored *exact zero*: it suppresses the array-wide
    default for this antenna rather than being absent from the list.
    """

    antenna: AntennaReference
    offset: ResolvedPointing | None

    def __post_init__(self) -> None:
        _require_antenna_reference(self.antenna, "antenna")
        if self.offset is not None:
            _require_exact(self.offset, _POINTING_TYPES, "offset")
            self.offset.__post_init__()


@dataclass(frozen=True, slots=True)
class ResolvedAntennaSurfaceError(_ResolvedValue):
    """One authored per-antenna surface-error override."""

    antenna: AntennaReference
    surface_error: ResolvedSurfaceError | None

    def __post_init__(self) -> None:
        _require_antenna_reference(self.antenna, "antenna")
        if self.surface_error is not None:
            _require_exact(
                self.surface_error,
                (ResolvedSurfaceError,),
                "surface_error",
            )
            self.surface_error.__post_init__()

    @property
    def error_beam_diagnostic(self) -> ResolvedRuzePowerDiagnostic | None:
        """Return this override's nested diagnostic, if any.

        A read-only view of ``surface_error.error_beam_diagnostic`` rather than
        a second stored field, so the override cannot carry a diagnostic that
        disagrees with the surface error it belongs to and no new key enters the
        canonical snapshot.
        """
        if self.surface_error is None:
            return None
        return self.surface_error.error_beam_diagnostic


def _copy_override_tuple(
    value: Any,
    allowed: tuple[type[Any], ...],
    field_name: str,
) -> tuple[Any, ...]:
    """Copy a possibly empty exact override tuple."""
    if type(value) is not tuple:
        raise TypeError(f"{field_name} must be an exact tuple")
    copied: tuple[Any, ...] = tuple(item for item in cast(tuple[Any, ...], value))
    for item in copied:
        _require_exact(item, allowed, f"{field_name} item")
        item.__post_init__()
    return copied


@dataclass(frozen=True, slots=True)
class ResolvedBeamPointing(_ResolvedValue):
    """The authored ``beams.pointing`` block, resolved but not yet assigned."""

    default: ResolvedPointing | None
    per_antenna: tuple[ResolvedAntennaPointingOffset, ...]

    def __post_init__(self) -> None:
        if self.default is not None:
            _require_exact(self.default, _POINTING_TYPES, "default")
            self.default.__post_init__()
        per_antenna = cast(
            tuple[ResolvedAntennaPointingOffset, ...],
            _copy_override_tuple(
                self.per_antenna,
                (ResolvedAntennaPointingOffset,),
                "per_antenna",
            ),
        )
        if self.default is None and not any(
            item.offset is not None for item in per_antenna
        ):
            raise ValueError(
                "a resolved pointing block must carry at least one non-zero offset"
            )
        object.__setattr__(self, "per_antenna", per_antenna)


@dataclass(frozen=True, slots=True)
class ResolvedBeamSurfaceError(_ResolvedValue):
    """The authored ``beams.surface_error`` block, resolved but not assigned."""

    default: ResolvedSurfaceError | None
    per_antenna: tuple[ResolvedAntennaSurfaceError, ...]

    def __post_init__(self) -> None:
        if self.default is not None:
            _require_exact(self.default, (ResolvedSurfaceError,), "default")
            self.default.__post_init__()
        per_antenna = cast(
            tuple[ResolvedAntennaSurfaceError, ...],
            _copy_override_tuple(
                self.per_antenna,
                (ResolvedAntennaSurfaceError,),
                "per_antenna",
            ),
        )
        if self.default is None and not any(
            item.surface_error is not None for item in per_antenna
        ):
            raise ValueError(
                "a resolved surface-error block must carry at least one non-zero RMS"
            )
        object.__setattr__(self, "per_antenna", per_antenna)


#: The five accepted mount literals, with ``None`` already resolved to
#: ``fixed`` by beam-assignment resolution.
SquintMountType = Literal[
    "alt-az",
    "equatorial",
    "fixed",
    "alt-az+nasmyth-l",
    "alt-az+nasmyth-r",
]

#: The four accepted native feed labels.
NativeFeedLabel = Literal["x", "y", "r", "l"]

_SQUINT_MOUNT_TYPES: tuple[str, ...] = (
    "alt-az",
    "equatorial",
    "fixed",
    "alt-az+nasmyth-l",
    "alt-az+nasmyth-r",
)
_NATIVE_FEED_LABELS: tuple[str, ...] = ("x", "y", "r", "l")


def _require_member(value: Any, allowed: tuple[str, ...], field_name: str) -> None:
    if type(value) is not str or value not in allowed:
        raise ValueError(f"{field_name} must be one of {allowed!r}")


#: The squint convention literal each native feed pair belongs to: circular
#: hands squint under the Uson-Cotton law, linear X/Y feeds under this
#: project's differential-pointing model.
SquintConvention = Literal["cotton_uson_exact_v1", "differential_pointing_exact_v1"]
SQUINT_CONVENTION_BY_FEED: Mapping[str, str] = MappingProxyType(
    {
        "r": "cotton_uson_exact_v1",
        "l": "cotton_uson_exact_v1",
        "x": "differential_pointing_exact_v1",
        "y": "differential_pointing_exact_v1",
    }
)


def _require_squint_fields(record: Any) -> None:
    """Validate the five authored squint values every resolved record carries."""
    _require_member(
        record.convention,
        ("cotton_uson_exact_v1", "differential_pointing_exact_v1"),
        "convention",
    )
    _require_float(
        record.reference_frequency_hz,
        "reference_frequency_hz",
        positive=True,
    )
    _require_float(
        record.per_feed_offset_deg_at_reference,
        "per_feed_offset_deg_at_reference",
        positive=True,
    )
    if record.per_feed_offset_deg_at_reference >= 90.0:
        raise ValueError("per_feed_offset_deg_at_reference must lie in (0, 90)")
    _require_float(
        record.mechanical_feed_position_angle_deg,
        "mechanical_feed_position_angle_deg",
    )
    if not -180.0 < record.mechanical_feed_position_angle_deg <= 180.0:
        raise ValueError("mechanical_feed_position_angle_deg must lie in (-180, 180]")
    _require_member(
        record.positive_native_feed,
        _NATIVE_FEED_LABELS,
        "positive_native_feed",
    )
    expected = SQUINT_CONVENTION_BY_FEED[record.positive_native_feed]
    if record.convention != expected:
        raise ValueError(
            f"convention {record.convention!r} does not apply to native feed "
            f"{record.positive_native_feed!r}; that feed squints under "
            f"{expected!r}"
        )


@dataclass(frozen=True, slots=True)
class ResolvedSquintRecord(_ResolvedValue):
    """One authored ``beams.squint`` record, resolved but not yet assigned.

    The nominal pointing is the midpoint of the two native feeds, ``delta_ref`` is the
    displacement of *one* hand, and the mechanical position angle is the
    physical off-axis feed direction in the dish body frame, measured North
    through East (for a Nasmyth mount, its body angle at zero elevation).  The mount literal is not here because it belongs to the
    instrument and is captured only when the record is assigned.
    """

    convention: SquintConvention
    reference_frequency_hz: float
    per_feed_offset_deg_at_reference: float
    mechanical_feed_position_angle_deg: float
    positive_native_feed: NativeFeedLabel

    def __post_init__(self) -> None:
        _require_squint_fields(self)


@dataclass(frozen=True, slots=True)
class ResolvedAntennaSquint(_ResolvedValue):
    """One authored per-antenna squint override.

    There is no suppression form, so ``squint`` is always a
    real record: an antenna that must not squint is simply not named.
    """

    antenna: AntennaReference
    squint: ResolvedSquintRecord

    def __post_init__(self) -> None:
        _require_antenna_reference(self.antenna, "antenna")
        _require_exact(self.squint, (ResolvedSquintRecord,), "squint")
        self.squint.__post_init__()

    @property
    def convention(self) -> str:
        """This override's authored convention literal."""
        return self.squint.convention

    @property
    def reference_frequency_hz(self) -> float:
        """This override's authored reference frequency, in Hz."""
        return self.squint.reference_frequency_hz

    @property
    def per_feed_offset_deg_at_reference(self) -> float:
        """This override's authored one-hand displacement, in degrees."""
        return self.squint.per_feed_offset_deg_at_reference

    @property
    def mechanical_feed_position_angle_deg(self) -> float:
        """This override's authored mechanical feed position angle."""
        return self.squint.mechanical_feed_position_angle_deg

    @property
    def positive_native_feed(self) -> str:
        """The native feed label carrying the positive displacement."""
        return self.squint.positive_native_feed


@dataclass(frozen=True, slots=True)
class ResolvedBeamSquint(_ResolvedValue):
    """The authored ``beams.squint`` block, resolved but not yet assigned."""

    default: ResolvedSquintRecord | None
    per_antenna: tuple[ResolvedAntennaSquint, ...]

    def __post_init__(self) -> None:
        if self.default is not None:
            _require_exact(self.default, (ResolvedSquintRecord,), "default")
            self.default.__post_init__()
        per_antenna = cast(
            tuple[ResolvedAntennaSquint, ...],
            _copy_override_tuple(
                self.per_antenna,
                (ResolvedAntennaSquint,),
                "per_antenna",
            ),
        )
        if self.default is None and not per_antenna:
            raise ValueError("a resolved squint block must carry at least one record")
        object.__setattr__(self, "per_antenna", per_antenna)


@dataclass(frozen=True, slots=True)
class ResolvedSquint(_ResolvedValue):
    """One antenna's assigned native-feed squint.

    The five authored values plus the antenna's resolved mount literal.  The
    feed ray is an angle in the dish body frame
    (:mod:`radiosim.core.beam.body_frame`), North through East:
    ``beta_feed = wrap(beta_mechanical + nu_p alt_b)``, where ``nu_p`` is the
    mount's Nasmyth coefficient (``+1`` right, ``-1`` left, ``0`` otherwise)
    and ``alt_b`` the boresight altitude.  A feed bolted to the dish keeps
    its body angle whatever the dish points at, so no parallactic term
    enters; a Nasmyth feed in the cabin turns against the dish by the
    elevation.  An instrument source carrying no mount metadata resolves to
    ``fixed``, which is that value's accepted reading.
    """

    convention: SquintConvention
    reference_frequency_hz: float
    per_feed_offset_deg_at_reference: float
    mechanical_feed_position_angle_deg: float
    positive_native_feed: NativeFeedLabel
    mount_type: SquintMountType

    def __post_init__(self) -> None:
        _require_squint_fields(self)
        _require_member(self.mount_type, _SQUINT_MOUNT_TYPES, "mount_type")


def _require_squint_block(value: Any) -> None:
    if value is not None:
        _require_exact(value, (ResolvedBeamSquint,), "squint")
        value.__post_init__()


ZERNIKE_MAX_RADIAL_ORDER = 32
"""The v1 radial-order computation bound.

It is a bound on what this version evaluates, not a statement that higher
physical modes do not exist.
"""


@dataclass(frozen=True, slots=True)
class ResolvedSupportLeg(_ResolvedValue):
    """One resolved support leg.

    ``position_angle_deg`` has already been checked against its canonical
    ``(-180, 180]`` interval, and ``width_m`` is the physical strip width in
    metres.  The leg is the closed outward half-strip from the edge of the
    central shadow to the ideal pupil edge; two legs 180 degrees apart describe
    a structure crossing the dish.
    """

    position_angle_deg: float
    width_m: float

    def __post_init__(self) -> None:
        _require_float(self.position_angle_deg, "position_angle_deg")
        if not (-180.0 < self.position_angle_deg <= 180.0):
            raise ValueError("position_angle_deg must lie in (-180, 180]")
        _require_float(self.width_m, "width_m", positive=True)


@dataclass(frozen=True, slots=True)
class ResolvedApertureBlockage(_ResolvedValue):
    """The resolved central shadow and its support legs."""

    central_diameter_ratio: float
    support_legs: tuple[ResolvedSupportLeg, ...]

    def __post_init__(self) -> None:
        _require_float(self.central_diameter_ratio, "central_diameter_ratio")
        if not (0.0 < self.central_diameter_ratio < 1.0):
            raise ValueError("central_diameter_ratio must satisfy 0 < epsilon < 1")
        if type(self.support_legs) is not tuple:
            raise TypeError("support_legs must be an exact tuple")
        legs = tuple(cast(tuple[Any, ...], self.support_legs))
        seen: set[float] = set()
        for leg in legs:
            _require_exact(leg, (ResolvedSupportLeg,), "support_legs item")
            leg.__post_init__()
            if leg.position_angle_deg in seen:
                raise ValueError("support_legs must have unique resolved angles")
            seen.add(leg.position_angle_deg)
        object.__setattr__(self, "support_legs", legs)


@dataclass(frozen=True, slots=True)
class ResolvedZernikeMode(_ResolvedValue):
    """One resolved real unit-RMS disk Zernike mode."""

    n: int
    m: int
    surface_height_coefficient_m: float

    def __post_init__(self) -> None:
        if type(self.n) is not int or type(self.m) is not int:
            raise TypeError("n and m must be exact Python integers")
        if not (0 <= self.n <= ZERNIKE_MAX_RADIAL_ORDER):
            raise ValueError("n must satisfy 0 <= n <= 32")
        if abs(self.m) > self.n or (self.n - abs(self.m)) % 2 != 0:
            raise ValueError("m must satisfy |m| <= n with n - |m| even")
        if (self.n, self.m) in {(0, 0), (1, -1), (1, 1)}:
            raise ValueError("piston and tip/tilt are owned by delay and pointing")
        _require_float(
            self.surface_height_coefficient_m,
            "surface_height_coefficient_m",
        )


@dataclass(frozen=True, slots=True)
class ResolvedZernikeSurface(_ResolvedValue):
    """The resolved deterministic surface-height map.

    ``modes`` is sorted by ``(n, m)`` so the fingerprint is stable; sorting a
    sum of orthogonal basis functions does not change the exact mathematical
    sum.
    """

    convention: Literal["radiosim.real_unit_rms_disk_surface_height.v1"]
    modes: tuple[ResolvedZernikeMode, ...]

    def __post_init__(self) -> None:
        _require_literal(
            self.convention,
            "radiosim.real_unit_rms_disk_surface_height.v1",
            "convention",
        )
        modes = cast(
            tuple[ResolvedZernikeMode, ...],
            _copy_exact_tuple(self.modes, (ResolvedZernikeMode,), "modes"),
        )
        seen: set[tuple[int, int]] = set()
        for mode in modes:
            mode.__post_init__()
            if (mode.n, mode.m) in seen:
                raise ValueError("modes must have unique (n, m) index pairs")
            seen.add((mode.n, mode.m))
        if not any(mode.surface_height_coefficient_m != 0.0 for mode in modes):
            raise ValueError("an all-zero Zernike block is an exact identity")
        object.__setattr__(
            self,
            "modes",
            tuple(sorted(modes, key=lambda mode: (mode.n, mode.m))),
        )


@dataclass(frozen=True, slots=True)
class ResolvedAperturePhysics(_ResolvedValue):
    """The resolved array-wide ``beams.aperture_physics`` block.

    At least one effective child is required: a parent whose children together
    resolve to the identity is rejected rather than accepted and discarded.
    """

    normalization: Literal["unmodified_ideal_aperture_v1"]
    blockage: ResolvedApertureBlockage | None = None
    zernike_surface: ResolvedZernikeSurface | None = None

    def __post_init__(self) -> None:
        _require_literal(
            self.normalization,
            "unmodified_ideal_aperture_v1",
            "normalization",
        )
        if self.blockage is not None:
            _require_exact(self.blockage, (ResolvedApertureBlockage,), "blockage")
            self.blockage.__post_init__()
        if self.zernike_surface is not None:
            _require_exact(
                self.zernike_surface,
                (ResolvedZernikeSurface,),
                "zernike_surface",
            )
            self.zernike_surface.__post_init__()
        if self.blockage is None and self.zernike_surface is None:
            raise ValueError(
                "aperture physics requires at least one effective child block"
            )


def _require_aperture_physics(value: Any) -> None:
    if value is not None:
        _require_exact(value, (ResolvedAperturePhysics,), "aperture_physics")
        value.__post_init__()


@dataclass(frozen=True, slots=True)
class ResolvedAnalyticBeamChoice(_ResolvedValue):
    kind: Literal["analytic"]

    def __post_init__(self) -> None:
        _require_literal(self.kind, "analytic", "kind")


@dataclass(frozen=True, slots=True)
class ResolvedFITSBeamAssignmentInput(_ResolvedValue):
    antenna: AntennaReference
    beam: ResolvedFITSBeamDefinition

    def __post_init__(self) -> None:
        _require_antenna_reference(self.antenna, "antenna")
        _require_exact(self.beam, (ResolvedFITSBeamDefinition,), "beam")


@dataclass(frozen=True, slots=True)
class ResolvedMixedBeamAssignmentInput(_ResolvedValue):
    antenna: AntennaReference
    beam: ResolvedAnalyticBeamChoice | ResolvedFITSBeamDefinition

    def __post_init__(self) -> None:
        _require_antenna_reference(self.antenna, "antenna")
        _require_exact(
            self.beam,
            (ResolvedAnalyticBeamChoice, ResolvedFITSBeamDefinition),
            "beam",
        )


def _require_mount_blocks(value: Any) -> None:
    """Validate the two mode-independent mount blocks every input carries.

    Pointing offsets and surface errors describe the mount and the dish, not the
    beam model, so they are available in all four modes rather than only where
    the configuration happens to be per-antenna already.
    """
    pointing, surface_error = value
    if pointing is not None:
        _require_exact(pointing, (ResolvedBeamPointing,), "pointing")
        pointing.__post_init__()
    if surface_error is not None:
        _require_exact(surface_error, (ResolvedBeamSurfaceError,), "surface_error")
        surface_error.__post_init__()


@dataclass(frozen=True, slots=True)
class ResolvedAnalyticBeamsInput(_ResolvedValue):
    mode: Literal["analytic"]
    model: ResolvedAnalyticBeamDefinition
    pointing: ResolvedBeamPointing | None = None
    surface_error: ResolvedBeamSurfaceError | None = None
    aperture_physics: ResolvedAperturePhysics | None = None
    squint: ResolvedBeamSquint | None = None

    def __post_init__(self) -> None:
        _require_literal(self.mode, "analytic", "mode")
        _require_exact(self.model, (ResolvedAnalyticBeamDefinition,), "model")
        _require_mount_blocks((self.pointing, self.surface_error))
        _require_aperture_physics(self.aperture_physics)
        _require_squint_block(self.squint)


@dataclass(frozen=True, slots=True)
class ResolvedSharedFITSBeamsInput(_ResolvedValue):
    mode: Literal["shared_fits"]
    beam: ResolvedFITSBeamDefinition
    pointing: ResolvedBeamPointing | None = None
    surface_error: ResolvedBeamSurfaceError | None = None
    aperture_physics: ResolvedAperturePhysics | None = None
    squint: ResolvedBeamSquint | None = None

    def __post_init__(self) -> None:
        _require_literal(self.mode, "shared_fits", "mode")
        _require_exact(self.beam, (ResolvedFITSBeamDefinition,), "beam")
        _require_mount_blocks((self.pointing, self.surface_error))
        _require_aperture_physics(self.aperture_physics)
        _require_squint_block(self.squint)


@dataclass(frozen=True, slots=True)
class ResolvedPerAntennaFITSBeamsInput(_ResolvedValue):
    mode: Literal["per_antenna_fits"]
    assignments: tuple[ResolvedFITSBeamAssignmentInput, ...]
    pointing: ResolvedBeamPointing | None = None
    surface_error: ResolvedBeamSurfaceError | None = None
    aperture_physics: ResolvedAperturePhysics | None = None
    squint: ResolvedBeamSquint | None = None

    def __post_init__(self) -> None:
        _require_literal(self.mode, "per_antenna_fits", "mode")
        copied = _copy_exact_tuple(
            self.assignments,
            (ResolvedFITSBeamAssignmentInput,),
            "assignments",
        )
        _require_mount_blocks((self.pointing, self.surface_error))
        _require_aperture_physics(self.aperture_physics)
        _require_squint_block(self.squint)
        object.__setattr__(self, "assignments", copied)


@dataclass(frozen=True, slots=True)
class ResolvedMixedBeamsInput(_ResolvedValue):
    mode: Literal["mixed"]
    analytic_model: ResolvedAnalyticBeamDefinition
    assignments: tuple[ResolvedMixedBeamAssignmentInput, ...]
    pointing: ResolvedBeamPointing | None = None
    surface_error: ResolvedBeamSurfaceError | None = None
    aperture_physics: ResolvedAperturePhysics | None = None
    squint: ResolvedBeamSquint | None = None

    def __post_init__(self) -> None:
        _require_literal(self.mode, "mixed", "mode")
        _require_exact(
            self.analytic_model,
            (ResolvedAnalyticBeamDefinition,),
            "analytic_model",
        )
        copied = _copy_exact_tuple(
            self.assignments,
            (ResolvedMixedBeamAssignmentInput,),
            "assignments",
        )
        _require_mount_blocks((self.pointing, self.surface_error))
        _require_aperture_physics(self.aperture_physics)
        _require_squint_block(self.squint)
        object.__setattr__(self, "assignments", copied)


ResolvedBeamsInput = (
    ResolvedAnalyticBeamsInput
    | ResolvedSharedFITSBeamsInput
    | ResolvedPerAntennaFITSBeamsInput
    | ResolvedMixedBeamsInput
)

_RESOLVED_BEAMS_INPUT_TYPES = (
    ResolvedAnalyticBeamsInput,
    ResolvedSharedFITSBeamsInput,
    ResolvedPerAntennaFITSBeamsInput,
    ResolvedMixedBeamsInput,
)

_BEAM_DEFINITION_TYPES = (
    ResolvedAnalyticBeamDefinition,
    ResolvedFITSBeamDefinition,
)
_ASSIGNMENT_SOURCES = frozenset({"analytic_mode", "shared_mode", "explicit_assignment"})
_STATE_MODES = frozenset({"analytic", "shared_fits", "per_antenna_fits", "mixed"})


def _require_normalized_string(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be an exact string")
    normalized = unicodedata.normalize("NFC", value.strip())
    if not normalized:
        raise ValueError(f"{field_name} must be nonblank")
    if normalized != value:
        raise ValueError(f"{field_name} must already be stripped and NFC-normalized")
    return value


def _require_exact_integer(
    value: Any,
    field_name: str,
    *,
    positive: bool = False,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an exact integer")
    if positive and value <= 0:
        raise ValueError(f"{field_name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{field_name} must be nonnegative")
    return value


def _copy_string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{field_name} must be an exact tuple")
    source = cast(tuple[Any, ...], value)
    copied = tuple(cast(str, item) for item in source)
    if not copied:
        raise ValueError(f"{field_name} must be nonempty")
    for index, item in enumerate(copied):
        _ = _require_normalized_string(item, f"{field_name}[{index}]")
    return copied


def _copy_integer_tuple(value: Any, field_name: str) -> tuple[int, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{field_name} must be an exact tuple")
    source = cast(tuple[Any, ...], value)
    copied = tuple(cast(int, item) for item in source)
    if not copied:
        raise ValueError(f"{field_name} must be nonempty")
    for index, item in enumerate(copied):
        _ = _require_exact_integer(
            item,
            f"{field_name}[{index}]",
            positive=True,
        )
    return copied


#: The feeds a one-feed full-efield file may hold.
_ONE_FEED_ARRAYS = frozenset({("x",), ("y",), ("r",), ("l",)})


@dataclass(frozen=True, slots=True)
class BeamFileProvenance(_ResolvedValue):
    """Detached immutable provenance for one validated BeamFITS transport.

    The fields from ``accepted_subset_version`` to ``zenith_row_tolerance`` are for
    the full-efield subset.  Every one is
    annotated ``<type> | None = None`` and left ``None`` on the accepted scalar
    ``peak`` path, which is what keeps :func:`_optional_block_fields` omitting
    them from both ``to_snapshot`` and the canonical fingerprint payload: a
    ``peak`` document's beam snapshot, scientific digest, HDF5
    ``provenance/beam_json``, and result bytes stay byte-identical.
    """

    resolved_path: Path
    size_bytes: int
    sha256: str
    pyuvdata_version: str
    beam_type: str
    antenna_type: str
    pixel_coordinate_system: str
    mount_type: str
    data_normalization: str
    feed_array: tuple[str, ...]
    x_orientation: str | None
    data_shape: tuple[int, ...]
    native_dtype: str
    frequency_min_hz: float
    frequency_max_hz: float
    frequency_count: int
    azimuth_step_rad: float
    zenith_angle_step_rad: float
    zenith_angle_max_rad: float
    basis_tolerance: float
    scalar_absolute_tolerance: float
    scalar_relative_tolerance: float
    normalization_absolute_tolerance: float
    accepted_subset_version: str | None = None
    radiosim_normalization: str | None = None
    resolved_feed_array: tuple[str, ...] | None = None
    derived_x_orientation_verdict: str | None = None
    basis_vector_convention: str | None = None
    factorization_convention: str | None = None
    stored_grid_peak_by_frequency: tuple[tuple[float, float], ...] | None = None
    #: The two authored file-preparation settings of the full-efield subset,
    #: ``None`` unless authored: ``file_normalization`` is then ``'physical'``
    #: or ``'solid_angle'`` (the file's own label, rescaled to the ``peak`` the record states), and
    #: ``zenith_row_tolerance`` the relative zenith-row bound.
    file_normalization: str | None = None
    zenith_row_tolerance: float | None = None
    #: The stated convention of the file's complex samples, on either subset;
    #: ``None`` when the file's samples are all real.  The response RadioSim
    #: evaluates is always an ``exp(+i omega t)`` phasor.
    time_convention: str | None = None

    def __post_init__(self) -> None:
        _require_absolute_path(self.resolved_path, "resolved_path")
        _ = _require_exact_integer(self.size_bytes, "size_bytes")
        _require_fingerprint(self.sha256, "sha256")
        for field_name in (
            "pyuvdata_version",
            "beam_type",
            "antenna_type",
            "pixel_coordinate_system",
            "mount_type",
            "data_normalization",
            "native_dtype",
        ):
            _ = _require_normalized_string(getattr(self, field_name), field_name)
        # ``get_x_orientation_from_feeds`` legitimately returns ``None`` for a
        # rotated linear receptor and for a circular receptor whose static
        # rotation is neither 0 nor pi/2, so the legacy
        # field is nullable while the scalar path still stores exactly "east".
        if self.x_orientation is not None:
            _ = _require_normalized_string(self.x_orientation, "x_orientation")
            if self.x_orientation not in {"east", "north"}:
                raise ValueError("x_orientation must be 'east', 'north', or None")

        if self.pyuvdata_version != "3.2.1":
            raise ValueError("pyuvdata_version must be the pinned '3.2.1' contract")
        expected_metadata = {
            "beam_type": "efield",
            "antenna_type": "simple",
            "pixel_coordinate_system": "az_za",
            "mount_type": "fixed",
            "data_normalization": "peak",
        }
        for field_name, expected in expected_metadata.items():
            if getattr(self, field_name) != expected:
                raise ValueError(f"{field_name} must be {expected!r}")

        feed_array = _copy_string_tuple(self.feed_array, "feed_array")
        # One feed of a pair belongs to the full-efield record alone.
        one_feed = self.resolved_feed_array is not None and len(feed_array) == 1
        if feed_array not in {("x", "y"), ("r", "l")} and not (
            one_feed and feed_array in _ONE_FEED_ARRAYS
        ):
            raise ValueError(
                "feed_array must be exactly ('x', 'y') or ('r', 'l'), or one feed "
                "of a full-efield file"
            )
        data_shape = _copy_integer_tuple(self.data_shape, "data_shape")
        if len(data_shape) != 5 or data_shape[:2] != (2, len(feed_array)):
            raise ValueError("data_shape must be exactly (2, Nfeeds, Nfreq, Nza, Naz)")
        if self.native_dtype not in {"complex64", "complex128"}:
            raise ValueError("native_dtype must be 'complex64' or 'complex128'")

        _require_float(self.frequency_min_hz, "frequency_min_hz", positive=True)
        _require_float(self.frequency_max_hz, "frequency_max_hz", positive=True)
        frequency_count = _require_exact_integer(
            self.frequency_count,
            "frequency_count",
            positive=True,
        )
        if self.frequency_min_hz > self.frequency_max_hz:
            raise ValueError("frequency bounds must be ordered")
        if frequency_count != data_shape[2]:
            raise ValueError("frequency_count must equal data_shape[2]")

        for field_name in (
            "azimuth_step_rad",
            "zenith_angle_step_rad",
            "zenith_angle_max_rad",
            "basis_tolerance",
            "scalar_absolute_tolerance",
            "scalar_relative_tolerance",
            "normalization_absolute_tolerance",
        ):
            _require_float(getattr(self, field_name), field_name, positive=True)
        if self.zenith_angle_max_rad < math.pi / 2.0 - 1e-10:
            raise ValueError("zenith_angle_max_rad must cover the visible hemisphere")
        if self.basis_tolerance != 1e-12:
            raise ValueError("basis_tolerance must be exactly 1e-12")

        peaks = self._validated_stage3_fields()
        if (
            self.file_normalization is not None or self.zenith_row_tolerance is not None
        ) and peaks is None:
            raise ValueError(
                "file_normalization and zenith_row_tolerance belong to the "
                "full-efield record"
            )
        if self.file_normalization is not None and (
            self.file_normalization not in _RESCALED_FILE_NORMALIZATIONS
        ):
            raise ValueError(
                "file_normalization must be 'physical', 'solid_angle' or None"
            )
        if self.zenith_row_tolerance is not None:
            _require_float(
                self.zenith_row_tolerance, "zenith_row_tolerance", positive=True
            )
            if self.zenith_row_tolerance > 0.1:
                raise ValueError("zenith_row_tolerance must be at most 0.1")
        _require_time_convention(self.time_convention)

        object.__setattr__(self, "feed_array", feed_array)
        object.__setattr__(self, "data_shape", data_shape)
        if peaks is not None:
            object.__setattr__(self, "stored_grid_peak_by_frequency", peaks)

    def _validated_stage3_fields(self) -> tuple[tuple[float, float], ...] | None:
        """Validate the appended full-efield record, all or none."""
        stage3 = (
            "accepted_subset_version",
            "radiosim_normalization",
            "resolved_feed_array",
            "derived_x_orientation_verdict",
            "basis_vector_convention",
            "factorization_convention",
            "stored_grid_peak_by_frequency",
        )
        present = tuple(name for name in stage3 if getattr(self, name) is not None)
        if not present:
            return None
        if len(present) != len(stage3):
            raise ValueError(
                "the full-efield provenance fields are all present or all None"
            )
        _require_literal(
            self.accepted_subset_version,
            "sci005-stage3-full-efield-v1",
            "accepted_subset_version",
        )
        _require_literal(
            self.radiosim_normalization,
            "uvbeam_peak_common_v1",
            "radiosim_normalization",
        )
        resolved_feeds = _copy_string_tuple(
            self.resolved_feed_array,
            "resolved_feed_array",
        )
        if resolved_feeds not in {("x", "y"), ("r", "l"), *_ONE_FEED_ARRAYS}:
            raise ValueError(
                "resolved_feed_array must be ('x', 'y'), ('r', 'l') or one feed"
            )
        verdict = _require_normalized_string(
            self.derived_x_orientation_verdict,
            "derived_x_orientation_verdict",
        )
        if verdict not in {"east", "north", "none"}:
            raise ValueError(
                "derived_x_orientation_verdict must be 'east', 'north', or 'none'"
            )
        _require_literal(
            self.basis_vector_convention,
            "uvbeam_theta_phi_chain_tangent_v1",
            "basis_vector_convention",
        )
        _require_literal(
            self.factorization_convention,
            "receptor_conjugated_celestial_native_efield_v2",
            "factorization_convention",
        )
        values = self.stored_grid_peak_by_frequency
        if type(values) is not tuple or not values:
            raise ValueError(
                "stored_grid_peak_by_frequency must be a nonempty exact tuple"
            )
        copied: list[tuple[float, float]] = []
        previous: float | None = None
        for index, pair in enumerate(cast(tuple[Any, ...], values)):
            if type(pair) is not tuple or len(cast(tuple[Any, ...], pair)) != 2:
                raise TypeError(
                    "stored_grid_peak_by_frequency items must be exact pairs"
                )
            frequency_hz, observed_peak = cast(tuple[Any, Any], pair)
            _require_float(
                frequency_hz,
                f"stored_grid_peak_by_frequency[{index}][0]",
                positive=True,
            )
            _require_float(
                observed_peak,
                f"stored_grid_peak_by_frequency[{index}][1]",
                positive=True,
            )
            if previous is not None and frequency_hz <= previous:
                raise ValueError(
                    "stored_grid_peak_by_frequency must be strictly increasing"
                )
            previous = cast(float, frequency_hz)
            copied.append((cast(float, frequency_hz), cast(float, observed_peak)))
        return tuple(copied)


#: Method literal of :class:`AnalyticalIlluminationGap`; it names the sampling
#: below, so a change of method never shares a record with this one.
ANALYTICAL_ILLUMINATION_GAP_METHOD = (
    "radiosim.analytical_illumination_gap.v1:"
    "field_grid_4097_lit_radii;"
    "true_beam_gauss_legendre_256_lit_ring;"
    "half_power_relative_to_boresight"
)


@dataclass(frozen=True, slots=True)
class AnalyticalIlluminationGap(_ResolvedValue):
    """How far ``analytical_illumination`` is from the shape it approximates.

    The analytical model takes one number from the illumination formula -- the
    dish field at the rim -- and assumes the chosen standard profile in
    between.  For the same inputs this record states the gap to the true dish
    field ``A(r)/A(0)`` of that formula (``pattern`` honoured, the Cassegrain
    shadow included):

    - ``max_dish_field_difference``: the largest ``|A(r)/A(0) - f(r)|`` over
      the lit radii, a voltage fraction of the on-axis dish field;
    - ``half_power_width_assumed`` / ``half_power_width_true``: the full width
      at half the boresight power, in units of ``lambda/D`` of
      ``u = D sin(theta) / lambda``, of the assumed profile's beam and of the
      true dish field's beam;
    - ``half_power_width_relative_difference``: assumed / true - 1.

    Frequency does not enter: every quantity is a function of ``u``.
    """

    method: str
    max_dish_field_difference: float
    half_power_width_assumed: float
    half_power_width_true: float
    half_power_width_relative_difference: float

    def __post_init__(self) -> None:
        _require_literal(self.method, ANALYTICAL_ILLUMINATION_GAP_METHOD, "method")
        _require_float(
            self.max_dish_field_difference,
            "max_dish_field_difference",
            nonnegative=True,
        )
        _require_float(
            self.half_power_width_assumed, "half_power_width_assumed", positive=True
        )
        _require_float(
            self.half_power_width_true, "half_power_width_true", positive=True
        )
        _require_float(
            self.half_power_width_relative_difference,
            "half_power_width_relative_difference",
        )


@dataclass(frozen=True, slots=True)
class LoadedBeamHandlerState(_ResolvedValue):
    """Detached immutable state for one standalone validated beam handler.

    ``illumination_gap`` is present on exactly the ``analytical_illumination``
    handlers; elsewhere it is ``None`` and, as an absent optional block, is
    omitted from snapshots and fingerprints.
    """

    handler_id: str
    kind: Literal["analytic", "fits"]
    definition_fingerprint: str
    scientific_fingerprint: str
    file: BeamFileProvenance | None
    voltage_feature_scale_by_frequency: tuple[tuple[float, float], ...]
    illumination_gap: AnalyticalIlluminationGap | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in {"analytic", "fits"}:
            raise ValueError("kind must be 'analytic' or 'fits'")
        if self.illumination_gap is not None:
            _require_exact(
                self.illumination_gap, (AnalyticalIlluminationGap,), "illumination_gap"
            )
            self.illumination_gap.__post_init__()
            if self.kind != "analytic":
                raise ValueError("only analytic handlers carry an illumination_gap")
        _require_fingerprint(self.definition_fingerprint, "definition_fingerprint")
        _require_fingerprint(self.scientific_fingerprint, "scientific_fingerprint")
        if self.kind == "fits":
            _require_exact(self.file, (BeamFileProvenance,), "file")
            cast(BeamFileProvenance, self.file).__post_init__()
        elif self.file is not None:
            raise ValueError("analytic handlers require file=None")
        expected_prefix = f"-{self.scientific_fingerprint[:12]}"
        if (
            type(self.handler_id) is not str
            or re.fullmatch(r"beam-[0-9]{4}-[0-9a-f]{12}", self.handler_id) is None
            or not self.handler_id.endswith(expected_prefix)
        ):
            raise ValueError(
                "handler_id must be beam-{ordinal:04d}-{scientific_fingerprint[:12]}"
            )
        values = self.voltage_feature_scale_by_frequency
        if type(values) is not tuple or not values:
            raise ValueError(
                "voltage_feature_scale_by_frequency must be a nonempty exact tuple"
            )
        copied: list[tuple[float, float]] = []
        previous_frequency: float | None = None
        for index, pair in enumerate(values):
            if type(pair) is not tuple or len(pair) != 2:
                raise TypeError(
                    "voltage_feature_scale_by_frequency items must be exact pairs"
                )
            frequency_hz, scale_rad = pair
            _require_float(
                frequency_hz,
                f"voltage_feature_scale_by_frequency[{index}][0]",
                positive=True,
            )
            _require_float(
                scale_rad,
                f"voltage_feature_scale_by_frequency[{index}][1]",
                positive=True,
            )
            if previous_frequency is not None and frequency_hz <= previous_frequency:
                raise ValueError(
                    "voltage feature-scale frequencies must be strictly increasing"
                )
            previous_frequency = frequency_hz
            copied.append((frequency_hz, scale_rad))
        object.__setattr__(self, "voltage_feature_scale_by_frequency", tuple(copied))


def _canonical_digest(payload: dict[str, Any]) -> str:
    canonical = _canonical_value(payload)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _copy_antenna_id(value: Any, field_name: str) -> AntennaId:
    _require_exact(value, (AntennaId,), field_name)
    canonical = cast(AntennaId, value)
    return AntennaId(canonical.number, canonical.name)


def _require_canonical_authored_name(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be an exact string")
    normalized = unicodedata.normalize("NFC", value.strip())
    if not normalized:
        raise ValueError(f"{field_name} must be nonblank")
    if normalized != value:
        raise ValueError(f"{field_name} must already be stripped and NFC-normalized")
    return value


@dataclass(frozen=True, slots=True)
class BeamAssignmentProvenance(_ResolvedValue):
    source: Literal["analytic_mode", "shared_mode", "explicit_assignment"]
    input_index: int | None
    authored_reference_kind: Literal["number", "name"] | None
    authored_reference_value: int | str | None
    canonical_antenna: AntennaId

    def __post_init__(self) -> None:
        if type(self.source) is not str or self.source not in _ASSIGNMENT_SOURCES:
            raise ValueError(
                "source must be 'analytic_mode', 'shared_mode', or "
                "'explicit_assignment'"
            )
        canonical_antenna = _copy_antenna_id(
            self.canonical_antenna,
            "canonical_antenna",
        )
        if self.source in {"analytic_mode", "shared_mode"}:
            if self.input_index is not None:
                raise ValueError(f"{self.source} requires input_index=None")
            if self.authored_reference_kind is not None:
                raise ValueError(f"{self.source} requires authored_reference_kind=None")
            if self.authored_reference_value is not None:
                raise ValueError(
                    f"{self.source} requires authored_reference_value=None"
                )
        else:
            if type(self.input_index) is not int or self.input_index < 0:
                raise ValueError(
                    "explicit_assignment requires a nonnegative exact input_index"
                )
            if type(self.authored_reference_kind) is not str or (
                self.authored_reference_kind not in {"number", "name"}
            ):
                raise ValueError(
                    "explicit_assignment requires reference kind 'number' or 'name'"
                )
            if self.authored_reference_kind == "number":
                if (
                    type(self.authored_reference_value) is not int
                    or self.authored_reference_value < 0
                ):
                    raise ValueError(
                        "number references require a nonnegative exact integer value"
                    )
                if self.authored_reference_value != canonical_antenna.number:
                    raise ValueError("number reference must identify canonical_antenna")
            else:
                authored_name = _require_canonical_authored_name(
                    self.authored_reference_value,
                    "authored_reference_value",
                )
                if authored_name != canonical_antenna.name:
                    raise ValueError("name reference must identify canonical_antenna")
        object.__setattr__(self, "source", str(self.source))
        object.__setattr__(self, "canonical_antenna", canonical_antenna)


def _effective_assignment_dimensions(
    definition: ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
    antenna_diameter_m: float,
) -> dict[str, Any] | None:
    if type(definition) is ResolvedFITSBeamDefinition:
        return None
    model = cast(ResolvedAnalyticBeamDefinition, definition).model
    if type(model) is ResolvedCircularApertureBeamModel:
        return {"kind": "circular", "diameter_m": antenna_diameter_m}
    if type(model) is ResolvedRectangularApertureBeamModel:
        return {
            "kind": "rectangular",
            "north_length_m": model.north_length_m,
            "east_length_m": model.east_length_m,
        }
    if type(model) is ResolvedEllipticalApertureBeamModel:
        return {
            "kind": "elliptical",
            "north_diameter_m": model.north_diameter_m,
            "east_diameter_m": model.east_diameter_m,
        }
    if type(model) in {
        ResolvedAnalyticalIlluminationBeamModel,
        ResolvedNumericalIlluminationBeamModel,
        ResolvedOffsetDualReflectorBeamModel,
    }:
        return {"kind": "circular", "diameter_m": antenna_diameter_m}
    if type(model) is ResolvedShortDipoleBeamModel:
        # The dipole pattern does not depend on the antenna diameter, so two
        # dipoles of different diameters share one handler.
        return {"kind": "short_dipole"}
    raise TypeError("definition contains an unsupported analytic beam model")


def _aperture_physics_payload(aperture: ResolvedAperturePhysics) -> dict[str, Any]:
    """Return the canonical scientific payload for one resolved aperture block.

    The profile-set convention literal enters the scientific fingerprint
    whenever a feature is explicit, and convention-version literals are
    fingerprinted alongside the resolved physical parameters.  Paths and scheduling choices never appear
    here; only physics and convention versions do.
    """
    payload: dict[str, Any] = {
        "normalization": aperture.normalization,
        "pupil_profile_set": "radiosim.circular_stage1_pupil_profiles.v2",
        "aperture_axes": "north_east_azimuth_north_through_east_v2",
        "aperture_method": "boundary_fitted_polar_gauss_legendre_v1",
    }
    if aperture.blockage is not None:
        payload["blockage"] = {
            "support_mask": "radiosim.central_disk_outward_half_strip_ne.v1",
            "central_diameter_ratio": aperture.blockage.central_diameter_ratio,
            "support_legs": [
                {
                    "position_angle_deg": leg.position_angle_deg,
                    "width_m": leg.width_m,
                }
                for leg in aperture.blockage.support_legs
            ],
        }
    if aperture.zernike_surface is not None:
        payload["zernike_surface"] = {
            "convention": aperture.zernike_surface.convention,
            "modes": [
                {
                    "n": mode.n,
                    "m": mode.m,
                    "surface_height_coefficient_m": (mode.surface_height_coefficient_m),
                }
                for mode in aperture.zernike_surface.modes
            ],
        }
    return payload


def _surface_error_payload(surface_error: ResolvedSurfaceError) -> dict[str, Any]:
    """Return the canonical payload for one resolved surface error.

    An antenna with no nested diagnostic reproduces its payload without the
    diagnostic exactly, so configuring the diagnostic -- and only configuring it -- changes
    the scientific fingerprint.
    """
    payload: dict[str, Any] = {
        "rms_surface_error_m": surface_error.rms_surface_error_m,
    }
    diagnostic = surface_error.error_beam_diagnostic
    if diagnostic is not None:
        payload["error_beam_diagnostic"] = {
            "kind": diagnostic.kind,
            "correlation_length_m": diagnostic.correlation_length_m,
            "covariance_convention": ("gaussian_one_over_e_surface_covariance_v1"),
            "method": "poisson_paired_pupil_separation_v1",
        }
    return payload


def _squint_payload(squint: ResolvedSquint) -> dict[str, Any]:
    """Return the canonical scientific payload for one resolved squint record.

    The key set is frozen: the six resolved field values plus the three convention literals
    that fix which displacement, which frame composition, and which
    factorization the numbers mean.  An antenna without squint contributes no
    key at all, which is what keeps every assignment identity without
    squint byte-identical.
    """
    return {
        "convention": squint.convention,
        "reference_frequency_hz": squint.reference_frequency_hz,
        "per_feed_offset_deg_at_reference": (squint.per_feed_offset_deg_at_reference),
        "mechanical_feed_position_angle_deg": (
            squint.mechanical_feed_position_angle_deg
        ),
        "positive_native_feed": squint.positive_native_feed,
        "mount_type": squint.mount_type,
        "direction_convention": "body_feed_ray_plus_half_pi_north_through_east_v2",
        "frame_convention": "pointing_then_squint_great_circle_v1",
        "factorization_convention": "receptor_conjugated_native_diagonal_v1",
    }


def _pointing_payload(pointing: ResolvedPointing, mount_type: str) -> dict[str, Any]:
    """Return the canonical payload of one assigned pointing offset.

    The form is stated by name and the body frame it is applied in is named
    too, because the same two numbers turn an equatorial dish differently
    from an alt-az one.
    """
    from radiosim.core.beam.body_frame import body_frame_kind

    payload: dict[str, Any] = {
        "form": pointing.form,
        "body_frame": body_frame_kind(mount_type),
    }
    if type(pointing) is ResolvedPointingOffset:
        payload["azimuth_offset_rad"] = pointing.azimuth_offset_rad
        payload["elevation_offset_rad"] = pointing.elevation_offset_rad
    else:
        equatorial = cast(ResolvedHourAngleDeclinationOffset, pointing)
        payload["hour_angle_offset_rad"] = equatorial.hour_angle_offset_rad
        payload["declination_offset_rad"] = equatorial.declination_offset_rad
    return payload


def _assignment_fingerprint(
    antenna_id: AntennaId,
    antenna_diameter_m: float,
    definition: ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
    pointing: ResolvedPointing | None = None,
    surface_error: ResolvedSurfaceError | None = None,
    aperture_physics: ResolvedAperturePhysics | None = None,
    squint: ResolvedSquint | None = None,
    mount_type: SquintMountType | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "kind": "resolved_beam_assignment",
        "canonical_antenna": {
            "number": antenna_id.number,
            "name": antenna_id.name,
        },
        "definition_fingerprint": definition.definition_fingerprint,
    }
    dimensions = _effective_assignment_dimensions(definition, antenna_diameter_m)
    if dimensions is not None:
        payload["effective_dimensions"] = dimensions
    # The pointing and surface-error keys are added only when the science is
    # present, so an assignment with neither reproduces its digest exactly.  An inert
    # value cannot reach here: it resolves to ``None``.
    if pointing is not None:
        if mount_type is None:
            raise ValueError("a pointing offset's assignment must record its mount")
        payload["pointing"] = _pointing_payload(pointing, mount_type)
    if surface_error is not None:
        payload["surface_error"] = _surface_error_payload(surface_error)
    # Aperture physics is array-wide but reaches the response through
    # every assignment, so it is fingerprinted here beside the mount science and
    # is absent -- byte for byte -- when the block is absent.
    if aperture_physics is not None:
        payload["aperture_physics"] = _aperture_physics_payload(aperture_physics)
    # Squint is per-antenna state like pointing and surface error: it
    # enters the assignment identity only when the antenna actually carries it.
    if squint is not None:
        payload["squint"] = _squint_payload(squint)
    return _canonical_digest(payload)


@dataclass(frozen=True, slots=True)
class ResolvedBeamAssignment(_ResolvedValue):
    antenna_id: AntennaId
    antenna_diameter_m: float
    definition: ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition
    provenance: BeamAssignmentProvenance
    assignment_fingerprint: str
    pointing: ResolvedPointing | None = None
    surface_error: ResolvedSurfaceError | None = None
    aperture_physics: ResolvedAperturePhysics | None = None
    squint: ResolvedSquint | None = None
    #: The antenna's mount, recorded exactly when a pointing offset is: the
    #: body frame the offset turns the dish by depends on it, and nothing else
    #: in an assignment does (a squint record carries its own mount).  Absent,
    #: it is omitted from the snapshot, so a run without pointing keeps its
    #: assignment snapshot and ``scientific_sha256``.
    mount_type: SquintMountType | None = None

    def __post_init__(self) -> None:
        antenna_id = _copy_antenna_id(self.antenna_id, "antenna_id")
        if self.pointing is None:
            if self.mount_type is not None:
                raise ValueError("mount_type is recorded only with a pointing offset")
        else:
            _require_member(self.mount_type, _SQUINT_MOUNT_TYPES, "mount_type")
        _require_float(
            self.antenna_diameter_m,
            "antenna_diameter_m",
            positive=True,
        )
        _require_exact(self.definition, _BEAM_DEFINITION_TYPES, "definition")
        _require_exact(
            self.provenance,
            (BeamAssignmentProvenance,),
            "provenance",
        )
        self.definition.__post_init__()
        self.provenance.__post_init__()
        if self.pointing is not None:
            _require_exact(self.pointing, _POINTING_TYPES, "pointing")
            self.pointing.__post_init__()
        if self.surface_error is not None:
            _require_exact(
                self.surface_error,
                (ResolvedSurfaceError,),
                "surface_error",
            )
            self.surface_error.__post_init__()
        _require_aperture_physics(self.aperture_physics)
        if self.squint is not None:
            _require_exact(self.squint, (ResolvedSquint,), "squint")
            self.squint.__post_init__()
            if (
                self.mount_type is not None
                and self.squint.mount_type != self.mount_type
            ):
                raise ValueError(
                    "squint.mount_type must equal the assignment's mount_type"
                )
        if self.provenance.canonical_antenna != antenna_id:
            raise ValueError("provenance.canonical_antenna must equal antenna_id")
        _require_fingerprint(self.assignment_fingerprint, "assignment_fingerprint")
        expected = _assignment_fingerprint(
            antenna_id,
            self.antenna_diameter_m,
            self.definition,
            self.pointing,
            self.surface_error,
            self.aperture_physics,
            self.squint,
            self.mount_type,
        )
        if self.assignment_fingerprint != expected:
            raise ValueError(
                "assignment_fingerprint does not match canonical assignment science"
            )
        object.__setattr__(self, "antenna_id", antenna_id)


def _create_resolved_beam_assignment(  # pyright: ignore[reportUnusedFunction]
    *,
    antenna_id: AntennaId,
    antenna_diameter_m: float,
    definition: ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
    provenance: BeamAssignmentProvenance,
    pointing: ResolvedPointing | None = None,
    surface_error: ResolvedSurfaceError | None = None,
    aperture_physics: ResolvedAperturePhysics | None = None,
    squint: ResolvedSquint | None = None,
    mount_type: SquintMountType | None = None,
) -> ResolvedBeamAssignment:
    fingerprint = _assignment_fingerprint(
        antenna_id,
        antenna_diameter_m,
        definition,
        pointing,
        surface_error,
        aperture_physics,
        squint,
        mount_type,
    )
    return ResolvedBeamAssignment(
        antenna_id=antenna_id,
        antenna_diameter_m=antenna_diameter_m,
        definition=definition,
        provenance=provenance,
        assignment_fingerprint=fingerprint,
        pointing=pointing,
        surface_error=surface_error,
        aperture_physics=aperture_physics,
        squint=squint,
        mount_type=mount_type,
    )


def _definition_identity_key(
    definition: ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
) -> tuple[str, ...]:
    """Return the exact pre-load identity key for one resolved definition.

    FITS definition fingerprints bind only the load settings, so the resolved
    path must join the key to keep two distinct files with identical settings
    distinct until load time binds their content.
    """
    if type(definition) is ResolvedFITSBeamDefinition:
        return (
            "fits",
            definition.definition_fingerprint,
            definition.path.as_posix(),
        )
    return ("analytic", definition.definition_fingerprint)


def _deduplicated_definitions(
    assignments: tuple[ResolvedBeamAssignment, ...],
) -> tuple[ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition, ...]:
    seen: set[tuple[str, ...]] = set()
    unique: list[ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition] = []
    for assignment in assignments:
        key = _definition_identity_key(assignment.definition)
        if key not in seen:
            seen.add(key)
            unique.append(assignment.definition)
    return tuple(unique)


def _state_fingerprint(
    mode: str,
    instrument_fingerprint: str,
    assignments: tuple[ResolvedBeamAssignment, ...],
    unique_definitions: tuple[
        ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
        ...,
    ],
) -> str:
    return _canonical_digest(
        {
            "schema_version": _SCHEMA_VERSION,
            "kind": "resolved_beam_state",
            "mode": mode,
            "instrument_fingerprint": instrument_fingerprint,
            "assignments": [
                assignment.assignment_fingerprint for assignment in assignments
            ],
            "unique_definitions": [
                definition.definition_fingerprint for definition in unique_definitions
            ],
        }
    )


@dataclass(frozen=True, slots=True)
class ResolvedBeamState(_ResolvedValue):
    mode: Literal["analytic", "shared_fits", "per_antenna_fits", "mixed"]
    instrument_fingerprint: str
    assignments: tuple[ResolvedBeamAssignment, ...]
    unique_definitions: tuple[
        ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
        ...,
    ]
    state_fingerprint: str

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in _STATE_MODES:
            raise ValueError(
                "mode must be 'analytic', 'shared_fits', 'per_antenna_fits', or 'mixed'"
            )
        _require_fingerprint(self.instrument_fingerprint, "instrument_fingerprint")
        assignments = cast(
            tuple[ResolvedBeamAssignment, ...],
            _copy_exact_tuple(
                self.assignments,
                (ResolvedBeamAssignment,),
                "assignments",
            ),
        )
        unique_definitions = cast(
            tuple[ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition, ...],
            _copy_exact_tuple(
                self.unique_definitions,
                _BEAM_DEFINITION_TYPES,
                "unique_definitions",
            ),
        )
        for assignment in assignments:
            assignment.__post_init__()
        for definition in unique_definitions:
            definition.__post_init__()

        antenna_ids = tuple(assignment.antenna_id for assignment in assignments)
        numbers = tuple(antenna.number for antenna in antenna_ids)
        names = tuple(antenna.name for antenna in antenna_ids)
        if (
            len(set(antenna_ids)) != len(antenna_ids)
            or len(set(numbers)) != len(numbers)
            or len(set(names)) != len(names)
        ):
            raise ValueError("assignments contain a duplicate canonical antenna")
        if numbers != tuple(sorted(numbers)):
            raise ValueError("assignments must use canonical instrument order")

        expected_source = {
            "analytic": "analytic_mode",
            "shared_fits": "shared_mode",
            "per_antenna_fits": "explicit_assignment",
            "mixed": "explicit_assignment",
        }[self.mode]
        if any(
            assignment.provenance.source != expected_source
            for assignment in assignments
        ):
            raise ValueError(
                f"{self.mode} mode requires {expected_source!r} assignment provenance"
            )

        expected_unique = _deduplicated_definitions(assignments)
        if len(unique_definitions) != len(expected_unique) or any(
            actual is not expected
            for actual, expected in zip(
                unique_definitions, expected_unique, strict=True
            )
        ):
            raise ValueError(
                "unique_definitions must retain the first canonical assignment "
                "definition for each distinct definition identity"
            )

        if self.mode == "analytic" and (
            len(unique_definitions) != 1
            or any(
                type(assignment.definition) is not ResolvedAnalyticBeamDefinition
                for assignment in assignments
            )
        ):
            raise ValueError("analytic mode requires one analytic definition")
        if self.mode == "shared_fits" and (
            len(unique_definitions) != 1
            or any(
                type(assignment.definition) is not ResolvedFITSBeamDefinition
                for assignment in assignments
            )
        ):
            raise ValueError("shared_fits mode requires one FITS definition")
        if self.mode == "per_antenna_fits" and any(
            type(assignment.definition) is not ResolvedFITSBeamDefinition
            for assignment in assignments
        ):
            raise ValueError("per_antenna_fits mode requires FITS definitions")
        if (
            self.mode == "mixed"
            and len(
                {
                    definition.definition_fingerprint
                    for definition in unique_definitions
                    if type(definition) is ResolvedAnalyticBeamDefinition
                }
            )
            > 1
        ):
            raise ValueError("mixed mode requires at most one analytic definition")

        _require_fingerprint(self.state_fingerprint, "state_fingerprint")
        expected_fingerprint = _state_fingerprint(
            self.mode,
            self.instrument_fingerprint,
            assignments,
            unique_definitions,
        )
        if self.state_fingerprint != expected_fingerprint:
            raise ValueError(
                "state_fingerprint does not match canonical beam state science"
            )

        object.__setattr__(self, "mode", str(self.mode))
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "unique_definitions", unique_definitions)


def _create_resolved_beam_state(  # pyright: ignore[reportUnusedFunction]
    *,
    mode: Literal["analytic", "shared_fits", "per_antenna_fits", "mixed"],
    instrument_fingerprint: str,
    assignments: tuple[ResolvedBeamAssignment, ...],
    unique_definitions: tuple[
        ResolvedAnalyticBeamDefinition | ResolvedFITSBeamDefinition,
        ...,
    ],
) -> ResolvedBeamState:
    fingerprint = _state_fingerprint(
        mode,
        instrument_fingerprint,
        assignments,
        unique_definitions,
    )
    return ResolvedBeamState(
        mode=mode,
        instrument_fingerprint=instrument_fingerprint,
        assignments=assignments,
        unique_definitions=unique_definitions,
        state_fingerprint=fingerprint,
    )


def _loaded_state_fingerprint(
    resolved: ResolvedBeamState,
    handlers: tuple[LoadedBeamHandlerState, ...],
    assignment_handler_ids: tuple[tuple[AntennaId, str], ...],
) -> str:
    by_id = {handler.handler_id: handler for handler in handlers}
    return _canonical_digest(
        {
            "schema_version": _SCHEMA_VERSION,
            "kind": "loaded_beam_state",
            "resolved_state_fingerprint": resolved.state_fingerprint,
            "handlers": [
                {
                    "kind": handler.kind,
                    "definition_fingerprint": handler.definition_fingerprint,
                    "scientific_fingerprint": handler.scientific_fingerprint,
                    "voltage_feature_scale_by_frequency": (
                        handler.voltage_feature_scale_by_frequency
                    ),
                }
                for handler in handlers
            ],
            "assignments": [
                {
                    "canonical_antenna": {
                        "number": antenna_id.number,
                        "name": antenna_id.name,
                    },
                    "definition_fingerprint": by_id[handler_id].definition_fingerprint,
                    "scientific_fingerprint": by_id[handler_id].scientific_fingerprint,
                }
                for antenna_id, handler_id in assignment_handler_ids
            ],
        }
    )


@dataclass(frozen=True, slots=True)
class LoadedBeamState(_ResolvedValue):
    """Immutable public snapshot for one completely loaded beam system."""

    resolved: ResolvedBeamState
    handlers: tuple[LoadedBeamHandlerState, ...]
    assignment_handler_ids: tuple[tuple[AntennaId, str], ...]
    loaded_fingerprint: str

    def __post_init__(self) -> None:
        _require_exact(self.resolved, (ResolvedBeamState,), "resolved")
        self.resolved.__post_init__()
        resolved = replace(self.resolved)

        if type(self.handlers) is not tuple or not self.handlers:
            raise ValueError("handlers must be a nonempty exact tuple")
        copied_handlers: list[LoadedBeamHandlerState] = []
        handler_ids: set[str] = set()
        frequency_axis: tuple[float, ...] | None = None
        for index, handler in enumerate(self.handlers):
            _require_exact(
                handler,
                (LoadedBeamHandlerState,),
                f"handlers[{index}]",
            )
            handler.__post_init__()
            copied_file = replace(handler.file) if handler.file is not None else None
            copied = replace(handler, file=copied_file)
            if copied.handler_id in handler_ids:
                raise ValueError("handler_id values must be unique")
            if int(copied.handler_id[5:9]) != index:
                raise ValueError(
                    "handler_id ordinal must match canonical handler order"
                )
            copied_frequency_axis = tuple(
                frequency_hz
                for frequency_hz, _scale_rad in (
                    copied.voltage_feature_scale_by_frequency
                )
            )
            if frequency_axis is None:
                frequency_axis = copied_frequency_axis
            elif copied_frequency_axis != frequency_axis:
                raise ValueError(
                    "loaded handlers must use identical ordered frequency axes"
                )
            handler_ids.add(copied.handler_id)
            copied_handlers.append(copied)
        handlers = tuple(copied_handlers)
        handlers_by_id = {handler.handler_id: handler for handler in handlers}

        if type(self.assignment_handler_ids) is not tuple:
            raise TypeError("assignment_handler_ids must be an exact tuple")
        if len(self.assignment_handler_ids) != len(resolved.assignments):
            raise ValueError(
                "assignment_handler_ids must cover every resolved assignment"
            )
        copied_assignments: list[tuple[AntennaId, str]] = []
        first_used_handler_ids: list[str] = []
        seen_antennas: set[AntennaId] = set()
        for index, pair in enumerate(self.assignment_handler_ids):
            if type(pair) is not tuple or len(pair) != 2:
                raise TypeError("assignment_handler_ids items must be exact pairs")
            antenna_id, handler_id = pair
            copied_antenna = _copy_antenna_id(
                antenna_id,
                f"assignment_handler_ids[{index}][0]",
            )
            if type(handler_id) is not str or handler_id not in handlers_by_id:
                raise ValueError(
                    "assignment_handler_ids must reference a loaded handler_id"
                )
            expected_assignment = resolved.assignments[index]
            if copied_antenna != expected_assignment.antenna_id:
                raise ValueError(
                    "assignment_handler_ids must follow canonical assignment order"
                )
            if copied_antenna in seen_antennas:
                raise ValueError("assignment_handler_ids antenna values must be unique")
            seen_antennas.add(copied_antenna)
            handler = handlers_by_id[handler_id]
            if handler.definition_fingerprint != (
                expected_assignment.definition.definition_fingerprint
            ):
                raise ValueError(
                    "loaded handler definition does not match resolved assignment"
                )
            if handler.kind != expected_assignment.definition.kind:
                raise ValueError(
                    "loaded handler kind does not match resolved assignment"
                )
            if handler.kind == "fits":
                handler_file = cast(BeamFileProvenance, handler.file)
                fits_definition = cast(
                    ResolvedFITSBeamDefinition,
                    expected_assignment.definition,
                )
                if handler_file.resolved_path != fits_definition.path:
                    raise ValueError(
                        "loaded handler file path does not match resolved assignment"
                    )
            if handler_id not in first_used_handler_ids:
                first_used_handler_ids.append(handler_id)
            copied_assignments.append((copied_antenna, handler_id))
        assignment_handler_ids = tuple(copied_assignments)
        if tuple(first_used_handler_ids) != tuple(
            handler.handler_id for handler in handlers
        ):
            raise ValueError(
                "handlers must be ordered by first canonical assignment use"
            )

        _require_fingerprint(self.loaded_fingerprint, "loaded_fingerprint")
        expected = _loaded_state_fingerprint(
            resolved,
            handlers,
            assignment_handler_ids,
        )
        if self.loaded_fingerprint != expected:
            raise ValueError(
                "loaded_fingerprint does not match canonical loaded beam state"
            )

        object.__setattr__(self, "resolved", resolved)
        object.__setattr__(self, "handlers", handlers)
        object.__setattr__(
            self,
            "assignment_handler_ids",
            assignment_handler_ids,
        )


def _create_loaded_beam_state(  # pyright: ignore[reportUnusedFunction]
    *,
    resolved: ResolvedBeamState,
    handlers: tuple[LoadedBeamHandlerState, ...],
    assignment_handler_ids: tuple[tuple[AntennaId, str], ...],
) -> LoadedBeamState:
    fingerprint = _loaded_state_fingerprint(
        resolved,
        handlers,
        assignment_handler_ids,
    )
    return LoadedBeamState(
        resolved=resolved,
        handlers=handlers,
        assignment_handler_ids=assignment_handler_ids,
        loaded_fingerprint=fingerprint,
    )


__all__ = [
    "ZERNIKE_MAX_RADIAL_ORDER",
    "BeamAssignmentProvenance",
    "ResolvedAntennaPointingOffset",
    "ResolvedAntennaSurfaceError",
    "ResolvedApertureBlockage",
    "ResolvedAperturePhysics",
    "ResolvedRuzePowerDiagnostic",
    "ResolvedSupportLeg",
    "ResolvedZernikeMode",
    "ResolvedZernikeSurface",
    "ResolvedBeamPointing",
    "ResolvedBeamSurfaceError",
    "ResolvedHourAngleDeclinationOffset",
    "ResolvedPointingOffset",
    "ResolvedSurfaceError",
    "ResolvedAnalyticBeamChoice",
    "ResolvedAnalyticBeamDefinition",
    "ResolvedAnalyticBeamModel",
    "ResolvedAnalyticBeamsInput",
    "ResolvedAnalyticalIlluminationBeamModel",
    "ResolvedBeamsInput",
    "ResolvedCassegrainReflector",
    "ResolvedCircularApertureBeamModel",
    "ResolvedCorrugatedHornIllumination",
    "ResolvedCosineTaper",
    "ResolvedDerivedGaussianTaper",
    "ResolvedDerivedParabolicSquaredTaper",
    "ResolvedDerivedParabolicTaper",
    "ResolvedDerivedTaper",
    "ResolvedDipoleGroundPlaneIllumination",
    "ResolvedDirectTaper",
    "ResolvedEllipticalApertureBeamModel",
    "ResolvedFITSBeamAssignmentInput",
    "ResolvedFITSBeamDefinition",
    "ResolvedGaussianTaper",
    "ResolvedIllumination",
    "ResolvedMixedBeamAssignmentInput",
    "ResolvedMixedBeamsInput",
    "ResolvedNumericalIlluminationBeamModel",
    "ResolvedOffsetReflector",
    "ResolvedConicSurfaces",
    "ResolvedCosinePowerFeed",
    "ResolvedGaussianFeed",
    "ResolvedOffsetDualReflectorBeamModel",
    "ResolvedOpticsCompensation",
    "ResolvedUniformAperture",
    "ResolvedUniformGaussianAperture",
    "ResolvedShortDipoleBeamModel",
    "LoadedBeamState",
    "ResolvedOpenWaveguideIllumination",
    "ResolvedParabolicSquaredTaper",
    "ResolvedParabolicTaper",
    "ResolvedPerAntennaFITSBeamsInput",
    "ResolvedPrimeFocusReflector",
    "ResolvedRectangularApertureBeamModel",
    "ResolvedBeamAssignment",
    "ResolvedBeamState",
    "ResolvedReflector",
    "ResolvedSharedFITSBeamsInput",
    "ResolvedUniformTaper",
]
