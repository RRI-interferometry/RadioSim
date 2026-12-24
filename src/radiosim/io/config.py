"""Strict, immutable user-input configuration models for RadioSim.

This module owns the input document and its public YAML acquisition and
serialization boundaries.  It validates and copies user-authored values and
exposes pure semantic and unsupported-feature issue collectors.  It does not
select a backend or device, execute sky loaders, or create output directories.
"""

from __future__ import annotations

import difflib
import inspect
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    Literal,
    NoReturn,
    Self,
    TypeVar,
    cast,
    get_type_hints,
)

import numpy as np
import yaml
from pydantic import (
    Discriminator as PydanticDiscriminator,
)
from pydantic import (
    Field,
    PlainSerializer,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic import (
    Tag as PydanticTag,
)
from pydantic_core import PydanticCustomError
from typing_extensions import override

from radiosim.core.precision import (
    REMOVED_PRESET_REPLACEMENTS,
    REMOVED_SKY_MODEL_PRECISION_FIELDS,
    REMOVED_TOP_LEVEL_PRECISION_FIELDS,
    PrecisionLevel,
    removed_preset_message,
    validate_without_removed_fields,
)
from radiosim.core.sky.containers import (
    CmbBrightness,
    MonopoleConvention,
    SkyCoverage,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from radiosim.core.sky.containers.constants import (
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
)
from radiosim.io.model_base import StrictFrozenModel, number_strict_adapter
from radiosim.io.result_format import ResultFormat
from radiosim.utils.vizier_host import VIZIER_HOST_FIELD as _VIZIER_HOST_OPTION
from radiosim.utils.vizier_host import validate_vizier_host

if TYPE_CHECKING:
    from radiosim.core.runtime_config import ResolvedConfiguration
    from radiosim.io.config_resolution import (
        SimulationOverrides,
        WorkflowOverrides,
    )

DEFAULT_SKY_REPRESENTATION: Literal["point_sources"] = "point_sources"

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PositiveFiniteFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeFiniteFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class FrozenDict(Mapping[str, Any]):
    """Copy-owning mapping with no mutable ``dict`` base-class escape hatch."""

    __slots__ = ("_data",)

    _data: Mapping[str, Any]

    def __init__(self, value: Mapping[str, Any] | None = None) -> None:
        copied = {key: _freeze_value(item) for key, item in dict(value or {}).items()}
        object.__setattr__(self, "_data", MappingProxyType(copied))

    @override
    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    @override
    def __len__(self) -> int:
        return len(self._data)

    @override
    def __repr__(self) -> str:
        return repr(dict(self.items()))

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        other_mapping = cast(Mapping[Any, Any], other)
        return dict(self.items()) == dict(other_mapping.items())

    @override
    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise TypeError("FrozenDict is immutable")

    @staticmethod
    def _immutable(*args: object, **kwargs: object) -> None:
        raise TypeError("FrozenDict is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    setdefault = _immutable
    update = _immutable

    def popitem(self) -> NoReturn:
        raise TypeError("FrozenDict is immutable")

    def __ior__(self, value: object) -> NoReturn:
        raise TypeError("FrozenDict is immutable")

    def __copy__(self) -> FrozenDict:
        return FrozenDict({key: _freeze_value(item) for key, item in self.items()})

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenDict:
        return FrozenDict({key: _freeze_value(item) for key, item in self.items()})


_MapValue = TypeVar("_MapValue")


def _serialize_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return an ordinary recursively owned mapping for Pydantic serialization."""
    serialized: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            serialized[key] = _serialize_mapping(cast(Mapping[str, Any], item))
        else:
            serialized[key] = item
    return serialized


SerializableMapping = Annotated[
    Mapping[str, _MapValue],
    PlainSerializer(_serialize_mapping, return_type=dict[str, Any]),
]


def _freeze_value(value: Any) -> Any:
    """Recursively copy mutable input containers into immutable containers."""
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return FrozenDict({key: _freeze_value(item) for key, item in mapping.items()})
    if isinstance(value, np.ndarray):
        return tuple(_freeze_value(item) for item in cast(list[Any], value.tolist()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in cast(Sequence[Any], value))
    return value


def _freeze_dict(value: Mapping[str, Any]) -> FrozenDict:
    return FrozenDict({str(key): _freeze_value(item) for key, item in value.items()})


IssueStage = Literal[
    "source",
    "schema",
    "override",
    "semantic",
    "unsupported",
    "path",
    "resolution",
]
IssueCategory = Literal[
    "source",
    "schema",
    "override",
    "scientific",
    "workflow",
    "unsupported",
    "path",
    "resolution",
]


@dataclass(frozen=True, slots=True)
class ConfigIssue:
    """One immutable, renderable configuration issue."""

    path: str
    code: str
    message: str
    hint: str | None = None
    stage: IssueStage = "semantic"
    category: IssueCategory = "scientific"

    def render(self) -> str:
        text = f"{self.path}: {self.message}" if self.path else self.message
        if self.hint:
            text += f" Hint: {self.hint}"
        return text


_STAGE_ORDER: dict[IssueStage, int] = {
    "source": 0,
    "schema": 1,
    "override": 2,
    "semantic": 3,
    "unsupported": 4,
    "path": 5,
    "resolution": 6,
}


def _ordered_issues(issues: Sequence[ConfigIssue]) -> tuple[ConfigIssue, ...]:
    return tuple(
        sorted(
            issues,
            key=lambda issue: (_STAGE_ORDER[issue.stage], issue.path, issue.code),
        )
    )


def _nonblank(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be nonempty")
    return stripped


def _document_mapping(value: object) -> Mapping[str, object] | None:
    """View a raw document node as a mapping, or ``None`` when it is not one.

    A ``mode="before"`` validator sees the raw YAML/JSON node; returning the
    view leaves the caller's own ``value`` unnarrowed, so it passes through
    to Pydantic with its original static type.
    """
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    return None


def _nonempty_path_input(value: Any, *, field_name: str) -> Any:
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{field_name} must be a nonempty path")
    return value


def _is_valid_nside(value: int) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and value > 0
        and value & (value - 1) == 0
    )


def _validate_nside(value: int) -> int:
    if not _is_valid_nside(value):
        raise ValueError("NSIDE must be a positive power of two")
    return value


_RA_DEG = Annotated[float, Field(ge=0.0, lt=360.0, allow_inf_nan=False)]
_DEC_DEG = Annotated[float, Field(ge=-90.0, le=90.0, allow_inf_nan=False)]
_RA_BOUND_DEG = Annotated[float, Field(ge=0.0, le=360.0, allow_inf_nan=False)]
_REGION_SHAPES = "'sky_circle', 'coordinate_range' or 'sky_rectangle'"


class SkyCircleRegionConfig(StrictFrozenModel, frozen=True):
    """Every point within ``radius_deg`` of a centre: great-circle separation,
    computed in float64, at most the radius."""

    shape: Literal["sky_circle"]
    center_ra_deg: _RA_DEG
    center_dec_deg: _DEC_DEG
    radius_deg: Annotated[float, Field(gt=0.0, le=180.0, allow_inf_nan=False)]


class CoordinateRangeRegionConfig(StrictFrozenModel, frozen=True):
    """Explicit right-ascension and declination bounds; a source on a bound (its
    radians equal to ``np.radians`` of the bound) is inside.

    ``ra_min_deg`` greater than ``ra_max_deg`` wraps through right ascension
    0; ``0`` to ``360`` is every right ascension. A declination bound may be a
    pole exactly, and then holds that pole whatever its right ascension.
    """

    shape: Literal["coordinate_range"]
    ra_min_deg: _RA_BOUND_DEG
    ra_max_deg: _RA_BOUND_DEG
    dec_min_deg: Annotated[float, Field(allow_inf_nan=False)]
    dec_max_deg: Annotated[float, Field(allow_inf_nan=False)]

    @field_validator("dec_min_deg", "dec_max_deg")
    @classmethod
    def declination_within_the_poles(cls, value: float) -> float:
        if not -90.0 <= value <= 90.0:
            raise ValueError(
                f"must be in [-90, 90], got {value}: a coordinate range cannot "
                "extend across a pole; use shape 'sky_rectangle' for a region "
                "that does"
            )
        return value

    @model_validator(mode="after")
    def bounds_are_ordered(self) -> CoordinateRangeRegionConfig:
        if self.ra_min_deg == self.ra_max_deg:
            raise ValueError(
                f"ra_min_deg and ra_max_deg are equal ({self.ra_min_deg}): give 0 "
                "and 360 for every right ascension, or two different bounds"
            )
        if self.ra_min_deg == 360.0 and self.ra_max_deg == 0.0:
            raise ValueError(
                "ra_min_deg 360 and ra_max_deg 0 are the same right ascension, a "
                "range of width 0: give 0 and 360 for every right ascension, or "
                "two different bounds"
            )
        if not self.dec_min_deg < self.dec_max_deg:
            raise ValueError(
                "dec_min_deg must be less than dec_max_deg, got "
                f"{self.dec_min_deg} and {self.dec_max_deg}"
            )
        return self


class SkyRectangleRegionConfig(StrictFrozenModel, frozen=True):
    """A rectangle on the gnomonic plane tangent at the centre: full angular
    ``width_deg`` (east-west) and ``height_deg`` (north-south) measured through
    the centre, each below 180 degrees; edges are great circles."""

    shape: Literal["sky_rectangle"]
    center_ra_deg: _RA_DEG
    center_dec_deg: _DEC_DEG
    width_deg: Annotated[float, Field(gt=0.0, lt=180.0, allow_inf_nan=False)]
    height_deg: Annotated[float, Field(gt=0.0, lt=180.0, allow_inf_nan=False)]


SkyRegionEntryConfig = Annotated[
    SkyCircleRegionConfig | CoordinateRangeRegionConfig | SkyRectangleRegionConfig,
    Field(discriminator="shape"),
]
_SKY_REGION_ENTRY_ADAPTER: TypeAdapter[Any] = TypeAdapter(SkyRegionEntryConfig)
_SkyRegionEntry = (
    SkyCircleRegionConfig | CoordinateRangeRegionConfig | SkyRectangleRegionConfig
)


def _region_input_kind(value: Any) -> str:
    """``many`` for a list of region entries (a union), ``one`` otherwise."""
    return "many" if isinstance(value, (list, tuple)) else "one"


# A single entry or a list of them, told apart before validation, so a refused
# entry reports its own error and not also "should be a valid tuple".
SkyRegionInput = (
    Annotated[
        Annotated[SkyRegionEntryConfig, PydanticTag("one")]
        | Annotated[tuple[SkyRegionEntryConfig, ...], PydanticTag("many")],
        PydanticDiscriminator(_region_input_kind),
    ]
    | None
)

_RETIRED_REGION_SHAPES = {
    "box": (
        "region shape 'box' is retired: its width_deg read either as a span of "
        "right ascension or as an angle on the sky. Use shape 'coordinate_range' "
        "(ra_min_deg, ra_max_deg, dec_min_deg, dec_max_deg) for explicit bounds, "
        "or shape 'sky_rectangle' (center_ra_deg, center_dec_deg, width_deg, "
        "height_deg) for an angular rectangle centred on a sky position"
    ),
    "cone": (
        "region shape 'cone' is retired: use shape 'sky_circle' (center_ra_deg, "
        "center_dec_deg, radius_deg), the same great-circle circle"
    ),
}


def _check_region_shape(entry: Any) -> None:
    """Refuse a region entry without a shape, or with a retired one, by name."""
    if not isinstance(entry, Mapping):
        return
    mapping = cast(Mapping[str, Any], entry)
    if "shape" not in mapping:
        raise ValueError(
            f"a region needs a shape: {_REGION_SHAPES}; there is no default"
        )
    shape = mapping["shape"]
    if isinstance(shape, str) and shape in _RETIRED_REGION_SHAPES:
        raise ValueError(_RETIRED_REGION_SHAPES[shape])


def _copy_region_sequence(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        entries = cast(Sequence[Any], value)
        for entry in entries:
            _check_region_shape(entry)
        return tuple(entries)
    _check_region_shape(value)
    return value


def build_sky_region(
    config: _SkyRegionEntry
    | tuple[_SkyRegionEntry, ...]
    | list[_SkyRegionEntry]
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]]
    | None,
) -> Any:
    """Build a runtime ``SkyRegion`` from already validated config input."""
    if config is None:
        return None

    from radiosim.core.sky.operations.region import SkyRegion

    def _build_one(entry: _SkyRegionEntry | Mapping[str, Any]) -> Any:
        if isinstance(entry, Mapping):
            # Validated input frozen into the runtime config arrives as a
            # read-only mapping.
            _check_region_shape(entry)
            entry = _SKY_REGION_ENTRY_ADAPTER.validate_python(dict(entry))
        if isinstance(entry, SkyCircleRegionConfig):
            return SkyRegion.sky_circle(
                entry.center_ra_deg, entry.center_dec_deg, entry.radius_deg
            )
        if isinstance(entry, CoordinateRangeRegionConfig):
            return SkyRegion.coordinate_range(
                entry.ra_min_deg,
                entry.ra_max_deg,
                entry.dec_min_deg,
                entry.dec_max_deg,
            )
        assert isinstance(entry, SkyRectangleRegionConfig)
        return SkyRegion.sky_rectangle(
            entry.center_ra_deg,
            entry.center_dec_deg,
            entry.width_deg,
            entry.height_deg,
        )

    if isinstance(config, (list, tuple)):
        entries = cast(Sequence[_SkyRegionEntry | Mapping[str, Any]], config)
        return SkyRegion.union([_build_one(entry) for entry in entries])
    return _build_one(cast(_SkyRegionEntry | Mapping[str, Any], config))


class SkyFootprintInput(StrictFrozenModel, frozen=True):
    """Strict immutable HEALPix support footprint."""

    nside: int
    hpx_inds: tuple[int, ...]
    coordinate_frame: Literal["icrs", "galactic"] = "icrs"

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int) -> int:
        return _validate_nside(value)

    @field_validator("hpx_inds", mode="before")
    @classmethod
    def copy_indices(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            if not isinstance(value, np.ndarray):
                raise ValueError("hpx_inds must be a one-dimensional sequence")
        if isinstance(value, np.ndarray):
            if value.ndim != 1:
                raise ValueError("hpx_inds must be one-dimensional")
            items: list[Any] = cast(list[Any], value.tolist())
        else:
            items = list(cast(Sequence[Any], value))
        copied: list[int] = []
        for item in items:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, np.integer)
            ):
                raise ValueError("hpx_inds values must be integers")
            copied.append(int(cast(Any, item)))
        return tuple(copied)

    @model_validator(mode="after")
    def validate_indices(self) -> SkyFootprintInput:
        if not self.hpx_inds:
            raise ValueError("hpx_inds must be nonempty")
        if len(set(self.hpx_inds)) != len(self.hpx_inds):
            raise ValueError("hpx_inds must be unique")
        upper = 12 * self.nside * self.nside
        if any(index < 0 or index >= upper for index in self.hpx_inds):
            raise ValueError(f"hpx_inds must lie in [0, {upper})")
        return self


FinitePair = tuple[FiniteFloat, FiniteFloat]


class SkyProvenanceInput(StrictFrozenModel, frozen=True):
    """Strict user-authored sky provenance metadata."""

    flux_completeness_jy: FinitePair | None = None
    flux_completeness_freq_hz: PositiveFiniteFloat | None = None
    angular_resolution_rad: FinitePair | None = None
    sky_coverage: SkyCoverage = SkyCoverage.UNKNOWN
    coverage_fraction: (
        Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] | None
    ) = None
    coverage_footprint: SkyFootprintInput | None = None
    monopole_convention: MonopoleConvention = MonopoleConvention.UNKNOWN
    cmb_brightness: CmbBrightness | None = None
    monopole_k: FiniteFloat | None = None
    source_subtraction: SourceSubtractionStatus = SourceSubtractionStatus.UNKNOWN
    source_subtraction_threshold_jy: NonNegativeFiniteFloat | None = None
    source_subtraction_freq_hz: PositiveFiniteFloat | None = None
    source_subtraction_gate_mode: SubtractionGateMode | None = None
    source_subtraction_method: str | None = None
    notes: str | None = None
    rng_seed: int | None = None

    @field_validator("source_subtraction_method")
    @classmethod
    def validate_method(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _nonblank(value, field_name="source_subtraction_method")


class TangentPolarizationFrameConfig(StrictFrozenModel, frozen=True):
    """The declared per-source tangent-polarization frame.

    Exactly six fields are fixed, and every point or HEALPix payload with
    non-zero ``Q`` or ``U`` must carry them.  A document declares the *source*
    convention, which is why ``position_angle`` admits the HEALPix/CMB
    ``north_through_west`` sense beside the canonical IAU one: a HEALPix/CMB
    ``U`` convention is converted explicitly to RadioSim IAU North-through-East
    before canonical storage.  The stored frame is always canonical; only the
    declaration may differ.

    The declaration describes the source's *loader output*.  ``Simulator``
    setup applies it to that output, after the loader returns and before
    combination or either solver: ``north_through_west`` negates ``U`` (point
    payloads, their per-channel spectrum, and HEALPix maps alike), and a
    linearly polarized HEALPix payload then carries the canonical frame.
    ``coordinate_frame`` must be the frame the payload's ``Q``/``U`` are written
    in -- ``icrs`` for every point payload, the map's own frame for HEALPix --
    and any other value is rejected rather than relabelled.  A loader whose
    output already carries a canonical frame (``pysm3`` with polarization)
    admits only that canonical declaration.
    """

    schema_version: Literal["radiosim.sky-tangent-polarization.v1"] = (
        "radiosim.sky-tangent-polarization.v1"
    )
    coordinate_frame: Literal["icrs", "galactic"] = "icrs"
    axes: Literal["north_east"] = "north_east"
    position_angle: Literal["north_through_east", "north_through_west"] = (
        "north_through_east"
    )
    linear_complex: Literal["q_plus_i_u"] = "q_plus_i_u"
    stokes_v: Literal["iau_incoming_r_minus_l"] = "iau_incoming_r_minus_l"

    def as_mapping(self) -> dict[str, str]:
        """Return the exact six-key object in canonical order."""
        return {
            "schema_version": self.schema_version,
            "coordinate_frame": self.coordinate_frame,
            "axes": self.axes,
            "position_angle": self.position_angle,
            "linear_complex": self.linear_complex,
            "stokes_v": self.stokes_v,
        }


@dataclass(frozen=True, slots=True)
class SkyLoaderRequestContext:
    """Resolved global context used to build one loader request."""

    flux_multiplier: float = 1.0
    region: Any = None
    brightness_conversion: Literal["planck", "rayleigh-jeans"] | None = None
    frequencies: np.ndarray | None = None
    memmap_path: str | None = None


class SkySourceConfig(StrictFrozenModel, frozen=True):
    """Strict base type for one entry in ``sky_model.sources``."""

    kind: str
    region: SkyRegionInput = None
    brightness_conversion: Literal["planck", "rayleigh-jeans"] | None = None
    provenance_override: SkyProvenanceInput | None = None
    #: The declared source convention.  It is optional here because an
    #: I/V-only payload may omit the tangent block; the m-mode
    #: semantic contract below rejects a *declared* polarized payload without
    #: one, and the container-level ``TangentPolarizationFrame.require_for``
    #: rejects a programmatic one whose polarization is only known after load.
    tangent_polarization_frame: TangentPolarizationFrameConfig | None = None

    def declared_healpix_frame(self) -> str | None:
        """The coordinate frame of the HEALPix map this entry will load, when
        the document fixes it; ``None`` for a point-only entry or one whose
        frame only the loaded data can tell."""
        return None

    def loader_tangent_options(self) -> dict[str, Any]:
        """Loader keywords derived from ``tangent_polarization_frame``.

        Empty for every kind whose loader does not read the declared
        convention; the declaration is then applied after loading as
        :meth:`post_load_tangent_polarization_frame` returns it.
        """
        return {}

    def post_load_tangent_polarization_frame(
        self,
    ) -> TangentPolarizationFrameConfig | None:
        """The declaration to apply to this entry's loader output.

        The declared one, unless the loader already consumed part of it
        (see :meth:`loader_tangent_options`).
        """
        return self.tangent_polarization_frame

    def declares_linear_polarization(self) -> bool:
        """Return whether this document entry declares non-zero ``Q`` or ``U``.

        Only a source kind that carries an explicit linear-polarization control
        can answer at document level.  Every other kind's polarization is a
        property of the data it loads, so the rule is enforced for
        those at the container boundary instead of guessed at here.
        """
        fraction = getattr(self, "polarization_fraction", None)
        return fraction is not None and float(fraction) != 0.0

    @field_validator("kind")
    @classmethod
    def validate_kind(cls, value: str) -> str:
        return _nonblank(value, field_name="kind")

    @field_validator("region", mode="before")
    @classmethod
    def copy_region(cls, value: Any) -> Any:
        return _copy_region_sequence(value)

    def to_loader_request(
        self,
        *,
        flux_multiplier: float = 1.0,
        region: Any = None,
        brightness_conversion: Literal["planck", "rayleigh-jeans"] | None = None,
        frequencies: Sequence[float] | np.ndarray | None = None,
        memmap_path: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Build a resolved loader request without executing the loader."""
        from radiosim.core.sky.registry import loader_registry
        from radiosim.core.sky.support.frequencies import (
            validate_observation_frequencies,
        )

        resolved_frequencies = (
            None
            if frequencies is None
            else validate_observation_frequencies(
                frequencies,
                label="SkySourceConfig.to_loader_request frequencies",
            )
        )

        context = SkyLoaderRequestContext(
            flux_multiplier=flux_multiplier,
            region=region,
            brightness_conversion=brightness_conversion,
            frequencies=resolved_frequencies,
            memmap_path=memmap_path,
        )
        raw_kind, explicit_kwargs = self._build_loader_request(context)
        return loader_registry.resolve_request(raw_kind, explicit_kwargs)

    def _scaled_flux(
        self,
        value: float | None,
        context: SkyLoaderRequestContext,
    ) -> float | None:
        return None if value is None else value * context.flux_multiplier

    def _common_kwargs(
        self,
        context: SkyLoaderRequestContext,
        *,
        include_frequency_context: bool = False,
        include_memmap: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        brightness_conversion = self.brightness_conversion
        if brightness_conversion is None:
            brightness_conversion = context.brightness_conversion
        if brightness_conversion is not None:
            kwargs["brightness_conversion"] = brightness_conversion

        region = (
            build_sky_region(self.region) if self.region is not None else context.region
        )
        if region is not None:
            kwargs["region"] = region

        if include_frequency_context:
            if context.frequencies is not None:
                kwargs["frequencies"] = context.frequencies
        if include_memmap and context.memmap_path is not None:
            kwargs["memmap_path"] = context.memmap_path

        if self.provenance_override is not None:
            from radiosim.core.sky.containers import SkyFootprint, SkyProvenance

            provenance = self.provenance_override.model_dump()
            footprint = self.provenance_override.coverage_footprint
            if footprint is not None:
                provenance["coverage_footprint"] = SkyFootprint(
                    nside=footprint.nside,
                    hpx_inds=np.asarray(footprint.hpx_inds, dtype=np.int64),
                    coordinate_frame=footprint.coordinate_frame,
                )
            kwargs["provenance"] = SkyProvenance(**provenance)
        return kwargs

    def _build_loader_request(
        self,
        context: SkyLoaderRequestContext,
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError


class DiffuseSkySourceConfig(SkySourceConfig, frozen=True):
    kind: Literal["diffuse_sky"] = "diffuse_sky"
    model: str = "gsm2008"
    nside: int = 64
    #: Required, no default: ``icrs`` (rotate at ``working_nside``, then
    #: average down) or ``galactic`` (keep the Galactic pixels, average only).
    output_frame: Literal["icrs", "galactic"]
    #: NSIDE of the rotation and of the average's input; omitted is the
    #: model's native NSIDE.
    working_nside: int | None = None
    include_cmb: bool | None = None
    basemap: str | None = None
    interpolation: str | None = None
    #: Required for ``model: haslam``, refused otherwise; no default.
    haslam_spectral_index: FiniteFloat | None = None
    #: How the CMB enters the map; required where it matters (see the loader).
    cmb_brightness: Literal["rayleigh_jeans", "thermodynamic", "linearized"] | None = (
        None
    )

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int) -> int:
        return _validate_nside(value)

    @model_validator(mode="after")
    def require_stated_conventions(self) -> Self:
        """The Haslam index and the CMB form have no default."""
        _require_diffuse_conventions(
            self.kind,
            {
                "model": self.model,
                "include_cmb": self.include_cmb,
                "haslam_spectral_index": self.haslam_spectral_index,
                "cmb_brightness": self.cmb_brightness,
            },
            field_name="diffuse_sky",
        )
        return self

    @field_validator("working_nside")
    @classmethod
    def validate_working_nside(cls, value: int | None) -> int | None:
        return None if value is None else _validate_nside(value)

    @override
    def declared_healpix_frame(self) -> str | None:
        return self.output_frame

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        kwargs.update(
            {
                "model": self.model,
                "nside": self.nside,
                "output_frame": self.output_frame,
            }
        )
        for name in (
            "working_nside",
            "include_cmb",
            "basemap",
            "interpolation",
            "haslam_spectral_index",
            "cmb_brightness",
        ):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        return self.kind, kwargs


class Pysm3SourceConfig(SkySourceConfig, frozen=True):
    kind: Literal["pysm3"] = "pysm3"
    components: str | tuple[str, ...] = "s1"
    nside: int = 64
    #: Required, no default; as for ``diffuse_sky``.
    output_frame: Literal["icrs", "galactic"]
    #: NSIDE PySM3 computes at; omitted is the components' native NSIDE.
    working_nside: int | None = None
    include_polarization: bool = False

    @field_validator("working_nside")
    @classmethod
    def validate_working_nside(cls, value: int | None) -> int | None:
        return None if value is None else _validate_nside(value)

    @override
    def declared_healpix_frame(self) -> str | None:
        return self.output_frame

    @field_validator("components", mode="before")
    @classmethod
    def copy_components(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError("components must be nonempty")
            return tuple(cast(Sequence[Any], value))
        return value

    @field_validator("components")
    @classmethod
    def validate_components(cls, value: str | tuple[str, ...]) -> Any:
        if isinstance(value, str):
            return _nonblank(value, field_name="components")
        if not value:
            raise ValueError("components must be nonempty")
        return tuple(_nonblank(item, field_name="component") for item in value)

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int) -> int:
        return _validate_nside(value)

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        kwargs.update(
            {
                "components": self.components,
                "nside": self.nside,
                "include_polarization": self.include_polarization,
                "output_frame": self.output_frame,
            }
        )
        if self.working_nside is not None:
            kwargs["working_nside"] = self.working_nside
        return self.kind, kwargs


class PointCatalogSourceConfig(SkySourceConfig, frozen=True):
    #: The flux cut in Jy; required, with no default.
    flux_limit: NonNegativeFiniteFloat
    max_rows: Annotated[int, Field(ge=1)] | None = None
    #: Which flux density the rows load; required, with no default.
    flux_quantity: Literal["integrated", "peak"]
    #: The spectral-index policy; required, with no default.
    spectral_index: Literal["catalogue", "fixed", "screened"]
    #: Every row's index under ``fixed``.
    fixed_spectral_index: FiniteFloat | None = None
    #: The index of a row left without one under ``catalogue``/``screened``.
    missing_spectral_index: FiniteFloat | None = None

    #: The screening criteria this source type offers (MALS only).
    _INDEX_CRITERIA: ClassVar[tuple[str, ...]] = ()

    def _index_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "spectral_index": self.spectral_index,
            "fixed_spectral_index": self.fixed_spectral_index,
            "missing_spectral_index": self.missing_spectral_index,
        }
        for name in self._INDEX_CRITERIA:
            options[name] = getattr(self, name)
        return options

    @model_validator(mode="after")
    def validate_spectral_index(self) -> Self:
        from radiosim.core.sky.loaders.vizier.conventions import (
            catalogue_entry_for_kind,
        )
        from radiosim.core.sky.loaders.vizier.spectral import index_option_messages

        options = self._index_options()
        entry = catalogue_entry_for_kind(self.kind, self._catalogue_identity())
        if entry is None:
            return self
        messages = index_option_messages(
            getattr(entry, "spectral_index", None), options, catalog=repr(self.kind)
        )
        if messages:
            raise ValueError(f"{self.kind!r} source: " + "; ".join(messages))
        return self

    def _catalogue_identity(self) -> dict[str, Any]:
        """The options that name which registry entry the source loads."""
        return {}

    def _build_catalog_kwargs(self, context: SkyLoaderRequestContext) -> dict[str, Any]:
        kwargs = self._common_kwargs(context)
        kwargs["flux_limit"] = self._scaled_flux(self.flux_limit, context)
        if self.max_rows is not None:
            kwargs["max_rows"] = self.max_rows
        kwargs["flux_quantity"] = self.flux_quantity
        for name, value in self._index_options().items():
            if value is not None:
                kwargs[name] = value
        if context.frequencies is not None:
            kwargs["report_frequencies_hz"] = context.frequencies
        return kwargs


class FullCatalogPointSourceConfig(PointCatalogSourceConfig, frozen=True):
    allow_full_catalog: bool = False

    @override
    def _build_catalog_kwargs(self, context: SkyLoaderRequestContext) -> dict[str, Any]:
        kwargs = super()._build_catalog_kwargs(context)
        kwargs["allow_full_catalog"] = self.allow_full_catalog
        return kwargs


class _Skyh5FileLawMixin(StrictFrozenModel, frozen=True):
    """How a skyh5 HEALPix file's stored kelvin are read.

    ``file_temperature_law`` is ``rayleigh_jeans`` when not written: a skyh5
    file's kelvin are Rayleigh-Jeans, as pyradiosky defines them.
    ``thermodynamic`` reads Stokes I as Planck temperatures; ``k_cmb`` reads
    all four Stokes parameters as linearised CMB-anisotropy kelvin about
    ``cmb_temperature_k``, which it requires (the CMB temperature is never
    assumed). It is separate from ``brightness_conversion``, which only sets
    the label the map is held under and never reinterprets stored numbers.
    """

    file_temperature_law: Literal["rayleigh_jeans", "thermodynamic", "k_cmb"] = (
        "rayleigh_jeans"
    )
    cmb_temperature_k: PositiveFiniteFloat | None = None

    @model_validator(mode="after")
    def validate_cmb_temperature(self) -> Self:
        if self.file_temperature_law == "k_cmb" and self.cmb_temperature_k is None:
            raise ValueError(
                "file_temperature_law: k_cmb requires cmb_temperature_k, the CMB "
                "temperature in K the file's anisotropy kelvin are linearised "
                "about (for example 2.7255, Fixsen 2009); it is never assumed."
            )
        if self.file_temperature_law != "k_cmb" and self.cmb_temperature_k is not None:
            raise ValueError(
                "cmb_temperature_k is used only with file_temperature_law: k_cmb; "
                f"this source states {self.file_temperature_law!r}."
            )
        return self

    def _file_law_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"file_temperature_law": self.file_temperature_law}
        if self.cmb_temperature_k is not None:
            kwargs["cmb_temperature_k"] = self.cmb_temperature_k
        return kwargs


class _FrequencyResamplingMixin(StrictFrozenModel, frozen=True):
    """An explicit frequency-resampling declaration on a sampled source.

    Off-grid and out-of-band observation frequencies are rejected by default
    (owner decision D10). ``frequency_resampling`` resamples the source's
    sampled spectra or cubes onto the observation channels at load time with
    the stated rule -- ``cubic`` (pyradiosky's ``subband`` rule), ``loglog``
    (WODEN's list-spectrum rule) or ``nearest`` -- and records it in the
    model's provenance. There is no default rule. ``frequency_extrapolation:
    true`` lets the rule extend past the sampled band; it needs a rule.
    """

    frequency_resampling: Literal["cubic", "loglog", "nearest"] | None = None
    frequency_extrapolation: bool = False

    @model_validator(mode="after")
    def validate_frequency_extrapolation(self) -> Self:
        if self.frequency_extrapolation and self.frequency_resampling is None:
            raise ValueError(
                "frequency_extrapolation: true needs frequency_resampling (cubic, "
                "loglog or nearest): extrapolation is part of an explicit "
                "resampling, never of the plain frequency match."
            )
        return self

    def _frequency_resampling_kwargs(self) -> dict[str, Any]:
        if self.frequency_resampling is None:
            return {}
        return {
            "frequency_resampling": self.frequency_resampling,
            "frequency_extrapolation": self.frequency_extrapolation,
        }


class PyradioskyFileSourceConfig(
    SkySourceConfig, _Skyh5FileLawMixin, _FrequencyResamplingMixin, frozen=True
):
    kind: Literal["pyradiosky_file"] = "pyradiosky_file"
    filename: Path
    filetype: str | None = None
    flux_limit: NonNegativeFiniteFloat | None = None
    reference_frequency_hz: PositiveFiniteFloat | None = None
    spectral_loss_policy: Literal["warn", "error"] = "warn"

    @field_validator("filename", mode="before")
    @classmethod
    def validate_filename(cls, value: Any) -> Any:
        return _nonempty_path_input(value, field_name="filename")

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        kwargs["filename"] = str(self.filename)
        if self.filetype is not None:
            kwargs["filetype"] = self.filetype
        if self.flux_limit is not None:
            kwargs["flux_limit"] = self._scaled_flux(self.flux_limit, context)
        if self.reference_frequency_hz is not None:
            kwargs["reference_frequency_hz"] = self.reference_frequency_hz
        kwargs["spectral_loss_policy"] = self.spectral_loss_policy
        kwargs.update(self._file_law_kwargs())
        kwargs.update(self._frequency_resampling_kwargs())
        return self.kind, kwargs


class BbsSourceConfig(SkySourceConfig, frozen=True):
    """A BBS / DP3 / WSClean / OSKAR text sky model.

    ``plain_angle_unit`` is the unit of a bare-number ``Ra`` or ``Dec`` in a
    file read with DP3's rules, ``empty_field_convention`` the reading of
    an empty or missing Stokes I or Gaussian shape field, and
    ``polarization_spectrum`` whether Q, U and V that no rotation measure sets
    stay fixed in Jy (DP3) or follow Stokes I (OSKAR) on a row with a spectral
    slope. ``gaussian_shape_frame`` is where a Gaussian's shape is measured on
    a row that does not state ``OrientationIsAbsolute`` true: at the source
    (OSKAR) or in the (l, m) plane of ``gaussian_phase_center_deg`` (DP3). None
    has a default: each is required when the file has what it concerns and
    refused when it has none, which only the loader can tell.
    """

    kind: Literal["bbs"] = "bbs"
    filename: Path
    flux_limit: NonNegativeFiniteFloat | None = None
    plain_angle_unit: Literal["rad", "deg"] | None = None
    empty_field_convention: Literal["dp3", "oskar"] | None = None
    polarization_spectrum: Literal["fixed", "follows_stokes_i"] | None = None
    gaussian_shape_frame: Literal["source", "phase_center"] | None = None
    #: ``[ra, dec]`` in degrees; required with ``phase_center`` and only there.
    gaussian_phase_center_deg: (
        tuple[
            FiniteFloat, Annotated[float, Field(ge=-90.0, le=90.0, allow_inf_nan=False)]
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_gaussian_phase_center(self) -> Self:
        needed = self.gaussian_shape_frame == "phase_center"
        if needed and self.gaussian_phase_center_deg is None:
            raise ValueError(
                "gaussian_shape_frame: phase_center requires "
                "gaussian_phase_center_deg, the [ra, dec] in degrees the file's "
                "Gaussian shapes are measured from; there is no default"
            )
        if not needed and self.gaussian_phase_center_deg is not None:
            raise ValueError(
                "gaussian_phase_center_deg applies only to "
                "gaussian_shape_frame: phase_center"
            )
        return self

    @field_validator("filename", mode="before")
    @classmethod
    def validate_filename(cls, value: Any) -> Any:
        return _nonempty_path_input(value, field_name="filename")

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(context)
        kwargs["filename"] = str(self.filename)
        if self.flux_limit is not None:
            kwargs["flux_limit"] = self._scaled_flux(self.flux_limit, context)
        if self.plain_angle_unit is not None:
            kwargs["plain_angle_unit"] = self.plain_angle_unit
        if self.empty_field_convention is not None:
            kwargs["empty_field_convention"] = self.empty_field_convention
        if self.polarization_spectrum is not None:
            kwargs["polarization_spectrum"] = self.polarization_spectrum
        if self.gaussian_shape_frame is not None:
            kwargs["gaussian_shape_frame"] = self.gaussian_shape_frame
        if self.gaussian_phase_center_deg is not None:
            kwargs["gaussian_phase_center_deg"] = self.gaussian_phase_center_deg
        return self.kind, kwargs


class Skyh5MultifileSourceConfig(
    SkySourceConfig, _Skyh5FileLawMixin, _FrequencyResamplingMixin, frozen=True
):
    kind: Literal["skyh5_multifile"] = "skyh5_multifile"
    file_glob: str | None = None
    filenames: tuple[Path, ...] | None = None
    reference_frequency_hz: PositiveFiniteFloat | None = None

    @field_validator("filenames", mode="before")
    @classmethod
    def copy_filenames(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            items = cast(Sequence[Any], value)
            for item in items:
                _nonempty_path_input(item, field_name="filenames entry")
            return tuple(items)
        return value

    @field_validator("file_glob")
    @classmethod
    def validate_file_glob(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _nonblank(value, field_name="file_glob")

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        if self.file_glob is not None:
            kwargs["file_glob"] = self.file_glob
        elif self.filenames is not None:
            kwargs["filenames"] = [str(path) for path in self.filenames]
        if self.reference_frequency_hz is not None:
            kwargs["reference_frequency_hz"] = self.reference_frequency_hz
        kwargs.update(self._file_law_kwargs())
        kwargs.update(self._frequency_resampling_kwargs())
        return self.kind, kwargs


class FitsImageSourceConfig(SkySourceConfig, _FrequencyResamplingMixin, frozen=True):
    """A WCS FITS image, loaded as a HEALPix map or one source per pixel.

    ``representation`` is required. ``nside`` and ``resampling`` are
    required on the ``healpix_map`` route, and they, ``resolution_limit``
    (omitted: the method's measured starting value) and ``output_frame``
    are refused on the ``point_sources`` route. ``output_frame`` is required
    for an image that is not ICRS, ``polarization_reference`` for a linearly
    polarized image and ``beam_convolved: true`` for a Jy/beam image; the
    loader decides these from the file, since only the file tells its frame,
    polarization and unit.

    The sense of the image's Q/U angle comes from the source's
    ``tangent_polarization_frame.position_angle`` (IAU North through East
    when none is declared): the loader applies it before it turns Q/U into
    the output basis, so the declaration it hands on after loading is the
    canonical one.
    """

    kind: Literal["fits_image"] = "fits_image"
    filename: Path
    representation: Literal["healpix_map", "point_sources"]
    nside: int | None = None
    resampling: Literal["flux_conserving", "interpolate"] | None = None
    resolution_limit: PositiveFiniteFloat | None = None
    output_frame: Literal["icrs", "galactic", "native"] | None = None
    polarization_reference: Literal["frame_north", "image_vertical"] | None = None
    beam_convolved: bool | None = None
    image_spectrum: Literal["flat", "power_law"] | None = None
    image_frequency_hz: PositiveFiniteFloat | None = None
    image_spectral_index: FiniteFloat | None = None

    @field_validator("filename", mode="before")
    @classmethod
    def validate_filename(cls, value: Any) -> Any:
        return _nonempty_path_input(value, field_name="filename")

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int | None) -> int | None:
        return None if value is None else _validate_nside(value)

    @model_validator(mode="after")
    def check_image_spectrum(self) -> FitsImageSourceConfig:
        stated = [
            name
            for name in ("image_frequency_hz", "image_spectral_index")
            if getattr(self, name) is not None
        ]
        if self.image_spectrum == "power_law":
            missing = [
                name
                for name in ("image_frequency_hz", "image_spectral_index")
                if name not in stated
            ]
            if missing:
                raise ValueError(
                    "fits_image image_spectrum: power_law needs "
                    f"{' and '.join(missing)}: the frequency the 2-D image is at "
                    "and the spectral index of its BUNIT quantity."
                )
        elif stated:
            raise ValueError(
                f"fits_image {' and '.join(stated)} belong(s) to image_spectrum: "
                "power_law; this source states "
                f"{self.image_spectrum or 'no image_spectrum'}."
            )
        return self

    @model_validator(mode="after")
    def check_route_fields(self) -> FitsImageSourceConfig:
        if self.representation == "healpix_map":
            missing = [
                name for name in ("nside", "resampling") if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    "fits_image with representation healpix_map requires "
                    f"{' and '.join(missing)} (no default): nside is the HEALPix "
                    "resolution; resampling is flux_conserving (each HEALPix "
                    "pixel holds the image flux it contains) or interpolate (each "
                    "HEALPix pixel takes the image brightness at its centre)."
                )
            return self
        refused = [
            name
            for name in ("nside", "resampling", "resolution_limit", "output_frame")
            if getattr(self, name) is not None
        ]
        if refused:
            raise ValueError(
                "fits_image with representation point_sources does not take "
                f"{', '.join(refused)}: those belong to the healpix_map route, "
                "and point sources are always ICRS."
            )
        return self

    @override
    def loader_tangent_options(self) -> dict[str, Any]:
        declaration = self.tangent_polarization_frame
        if declaration is None:
            return {}
        return {"polarization_position_angle": declaration.position_angle}

    @override
    def post_load_tangent_polarization_frame(
        self,
    ) -> TangentPolarizationFrameConfig | None:
        declaration = self.tangent_polarization_frame
        if declaration is None:
            return None
        return declaration.model_copy(update={"position_angle": "north_through_east"})

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        healpix = self.representation == "healpix_map"
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=healpix
        )
        kwargs.update(
            {"filename": str(self.filename), "representation": self.representation}
        )
        for name in (
            "nside",
            "resampling",
            "resolution_limit",
            "output_frame",
            "polarization_reference",
            "beam_convolved",
            "image_spectrum",
            "image_frequency_hz",
            "image_spectral_index",
        ):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        kwargs.update(self._frequency_resampling_kwargs())
        kwargs.update(self.loader_tangent_options())
        return self.kind, kwargs

    @override
    def declared_healpix_frame(self) -> str | None:
        if self.representation != "healpix_map":
            return None
        if self.output_frame is None:
            # Without output_frame only an ICRS image loads.
            return "icrs"
        if self.output_frame == "native":
            return None
        return self.output_frame


class TestSourcesConfig(SkySourceConfig, frozen=True):
    kind: Literal["test_sources"] = "test_sources"
    representation: Literal["point_sources", "healpix_map"] = "point_sources"
    num_sources: Annotated[int, Field(ge=1)] = 100
    #: ``uniform``: a deterministic ring at ``dec_deg``.  ``random``: positions
    #: uniform on the sphere (``sin(dec)`` uniform) inside the band
    #: ``dec_deg +- dec_range_deg``, clipped to the poles; see
    #: ``create_test_sources``.
    distribution: Literal["uniform", "random"] = "uniform"
    #: Seed of the ``random`` draw. Omitted, the document needs
    #: ``sky_model.unseeded_random_sources``.
    seed: int | None = None
    #: Flux bounds, given together; neither draws 1 to 10 Jy.
    flux_min: NonNegativeFiniteFloat | None = None
    flux_max: NonNegativeFiniteFloat | None = None
    dec_deg: Annotated[float, Field(ge=-90.0, le=90.0, allow_inf_nan=False)] | None = (
        None
    )
    #: Half-width (deg) of the ``random`` declination band; default 10.
    dec_range_deg: (
        Annotated[float, Field(ge=0.0, le=90.0, allow_inf_nan=False)] | None
    ) = None
    #: Spectral index of every source; omitted is flat (0).
    spectral_index: FiniteFloat | None = None
    #: Frequency (Hz) at which the fluxes are defined; required with a nonzero
    #: ``spectral_index``.
    reference_frequency_hz: PositiveFiniteFloat | None = None
    polarization_fraction: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ] = 0.0
    polarization_angle_deg: FiniteFloat = 0.0
    #: Signed, as Stokes V is.
    stokes_v_fraction: Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)] = (
        0.0
    )
    nside: int | None = None

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int | None) -> int | None:
        return None if value is None else _validate_nside(value)

    @model_validator(mode="after")
    def validate_polarized_fraction(self) -> Self:
        """Linear and circular polarization together cannot exceed Stokes I."""
        from radiosim.core.sky.operations.factories import (
            polarization_fraction_message,
        )

        message = polarization_fraction_message(
            self.polarization_fraction, self.stokes_v_fraction
        )
        if message is not None:
            raise ValueError(message)
        return self

    @override
    def declared_healpix_frame(self) -> str | None:
        return "icrs" if self.representation == "healpix_map" else None

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        kwargs.update(
            {
                "representation": self.representation,
                "num_sources": self.num_sources,
                "distribution": self.distribution,
                "polarization_fraction": self.polarization_fraction,
                "polarization_angle_deg": self.polarization_angle_deg,
                "stokes_v_fraction": self.stokes_v_fraction,
            }
        )
        for name in (
            "seed",
            "flux_min",
            "flux_max",
            "dec_deg",
            "dec_range_deg",
            "spectral_index",
            "reference_frequency_hz",
            "nside",
        ):
            value = getattr(self, name)
            if value is not None:
                if name in {"flux_min", "flux_max"}:
                    value = self._scaled_flux(value, context)
                kwargs[name] = value
        return self.kind, kwargs


def _validate_catalog_option(name: str, value: Any) -> Any:
    if name == "allow_full_catalog":
        if not isinstance(value, bool):
            raise ValueError("allow_full_catalog must be a boolean")
        return value
    if name == "max_rows":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_rows must be a positive integer")
        return value
    if name == "flux_limit":
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("flux_limit must be a nonnegative finite number")
        result = float(value)
        if not math.isfinite(result) or result < 0.0:
            raise ValueError("flux_limit must be a nonnegative finite number")
        return result
    raise AssertionError(name)


def _validate_poisson_option(name: str, value: Any) -> Any:
    if name in {"flux_range_jy", "spectral_index_dist"}:
        if isinstance(value, (str, bytes)) or len(value) != 2:
            raise ValueError(f"{name} must be a two-value sequence")
        if any(isinstance(item, (bool, np.bool_)) for item in value):
            raise ValueError(f"{name} values must be numbers, not booleans")
        pair = tuple(float(item) for item in value)
        if not all(math.isfinite(item) for item in pair):
            raise ValueError(f"{name} values must be finite")
        return pair
    if name in {"reference_frequency", "area_sr"}:
        if value is None and name == "area_sr":
            return None
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be numeric")
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
        return result
    if name == "nside":
        return _validate_nside(value)
    if name == "seed":
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError("seed must be an integer or null")
        return value
    if name == "representation":
        if value not in {"point_sources", "healpix_map"}:
            raise ValueError("representation must be point_sources or healpix_map")
        return value
    if name == "spectral_index_bounds":
        if value not in (None, "clip", "truncate"):
            raise ValueError("spectral_index_bounds must be clip or truncate")
        return value
    if name == "dn_ds":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("dn_ds must be a nonempty registered preset string")
        return value.strip()
    raise AssertionError(name)


#: Canonical loader names whose output frame a document must choose.
_DIFFUSE_LOADERS = frozenset({"diffuse_sky", "pysm3"})
#: Canonical loaders that build ICRS HEALPix maps when asked for
#: ``representation: healpix_map``.
_ICRS_HEALPIX_WHEN_REQUESTED = frozenset(
    {"poisson_confusion", "test_sources", "extragalactic_point_sources"}
)


def _require_diffuse_output_frame(
    kind: str, options: Mapping[str, Any] | None, *, field_name: str
) -> None:
    """Reject a diffuse loader's options that do not choose its output frame."""
    from radiosim.core.sky.registry import loader_registry

    if loader_registry.resolve_name(kind) not in _DIFFUSE_LOADERS:
        return
    if options is not None and "output_frame" in options:
        return
    raise ValueError(
        f"{field_name} for {kind!r} must set output_frame: 'icrs' (rotate the "
        "Galactic map into ICRS at working_nside, the model's native NSIDE by "
        "default, then average it down) or 'galactic' (keep the Galactic "
        "pixels; average only, no interpolation). There is no default."
    )


def _validate_haslam_spectral_index(value: Any) -> float:
    """``haslam_spectral_index``: a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("haslam_spectral_index must be a number")
    if not math.isfinite(float(value)):
        raise ValueError("haslam_spectral_index must be finite")
    return float(value)


def _validate_cmb_brightness(value: Any) -> str:
    """``cmb_brightness``: ``rayleigh_jeans``, ``thermodynamic`` or ``linearized``."""
    if value not in ("rayleigh_jeans", "thermodynamic", "linearized"):
        raise ValueError(
            "cmb_brightness must be 'rayleigh_jeans', 'thermodynamic' or "
            f"'linearized', got {value!r}"
        )
    return str(value)


def _diffuse_model(kind: str, options: Mapping[str, Any] | None) -> str | None:
    """The pygdsm model a ``diffuse_sky`` loader kind (or alias) loads, or None."""
    from radiosim.core.sky.registry import loader_registry

    if loader_registry.resolve_name(kind) != "diffuse_sky":
        return None
    definition = loader_registry.definition(kind)
    alias = definition.alias_defaults.get(kind.lower(), {})
    return str(dict(options or {}).get("model", alias.get("model", "gsm2008")))


def _require_diffuse_conventions(
    kind: str,
    options: Mapping[str, Any] | None,
    *,
    field_name: str,
    include_cmb: bool | None = None,
) -> None:
    """Refuse a pygdsm source that leaves a stated convention out.

    ``haslam_spectral_index`` (Haslam) and ``cmb_brightness`` (whenever the
    CMB is added, and for Haslam and LFSM always) have no default; the rule is
    the loader's own (:func:`diffuse_convention_issues`).
    """
    from radiosim.core.sky.loaders.diffuse import diffuse_convention_issues

    model = _diffuse_model(kind, options)
    if model is None:
        return
    stated = dict(options or {})
    cmb = stated.get("include_cmb") if include_cmb is None else include_cmb
    issues = diffuse_convention_issues(
        model,
        include_cmb=bool(cmb),
        haslam_spectral_index=stated.get("haslam_spectral_index"),
        cmb_brightness=stated.get("cmb_brightness"),
    )
    if issues:
        raise ValueError(f"{field_name} for {kind!r}: " + "; ".join(issues))


def _validate_registered_options(
    kind: str,
    options: Mapping[str, Any] | None,
    *,
    field_name: str = "options",
    exempt: tuple[str, ...] = (),
) -> FrozenDict:
    """Validate option names and annotated values without executing a loader."""
    from radiosim.core.sky.registry import loader_registry

    definition = loader_registry.definition(kind)
    provided = dict(options or {})
    source_to_loader = {
        source_name: loader_name
        for loader_name, source_name in definition.config_fields.items()
    }
    unknown = sorted(set(provided) - set(source_to_loader))
    if unknown:
        raise ValidationError.from_exception_data(
            "RegisteredLoaderOptions",
            [
                {
                    "type": "extra_forbidden",
                    "loc": (field_name, name),
                    "input": provided[name],
                }
                for name in unknown
            ],
        )

    try:
        annotations = get_type_hints(definition.loader)
    except (NameError, TypeError):
        annotations = {}
    signature = inspect.signature(definition.loader)
    validated: dict[str, Any] = {}
    if _VIZIER_HOST_OPTION in source_to_loader and _VIZIER_HOST_OPTION not in provided:
        # A VizieR catalogue has no default host: the setting is asked for
        # whenever one is loaded.
        _ = validate_vizier_host(None, where=f"{field_name}.{_VIZIER_HOST_OPTION}")
    _require_catalogue_options(kind, provided, field_name=field_name, exempt=exempt)
    for source_name, value in provided.items():
        if source_name == _VIZIER_HOST_OPTION:
            validated[source_name] = validate_vizier_host(
                value, where=f"{field_name}.{_VIZIER_HOST_OPTION}"
            )
            continue
        if source_name in {"flux_limit", "max_rows", "allow_full_catalog"}:
            validated[source_name] = _validate_catalog_option(source_name, value)
            continue
        if source_name == "nside":
            validated[source_name] = _validate_nside(value)
            continue
        if source_name == "output_frame":
            if value not in ("icrs", "galactic"):
                raise ValueError(
                    f"output_frame must be 'icrs' or 'galactic', got {value!r}"
                )
            validated[source_name] = value
            continue
        if source_name == "working_nside":
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise ValueError("working_nside must be a power-of-two integer or null")
            validated[source_name] = None if value is None else _validate_nside(value)
            continue
        if source_name in {"include_cmb", "include_polarization"}:
            if not isinstance(value, bool):
                raise ValueError(f"{source_name} must be a boolean")
            validated[source_name] = value
            continue
        if source_name == "haslam_spectral_index":
            validated[source_name] = _validate_haslam_spectral_index(value)
            continue
        if source_name == "cmb_brightness":
            validated[source_name] = _validate_cmb_brightness(value)
            continue
        if source_name in {"model", "basemap", "interpolation", "components"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source_name} must be a nonempty string")
            validated[source_name] = value.strip()
            continue
        if definition.name == "poisson_confusion":
            validated[source_name] = _validate_poisson_option(source_name, value)
            continue
        loader_name = source_to_loader[source_name]
        if loader_name == "row_selection" and _alias_row_selections(kind):
            validated[source_name] = _check_alias_row_selection(kind, value)
            continue
        annotation = annotations.get(
            loader_name, signature.parameters[loader_name].annotation
        )
        if annotation in {inspect.Parameter.empty, Any} or isinstance(annotation, str):
            raise ValueError(
                f"loader {kind!r} option {source_name!r} lacks a usable type annotation"
            )
        try:
            validated[source_name] = number_strict_adapter(annotation).validate_python(
                value
            )
        except ValidationError as exc:
            raise ValueError(
                f"option {source_name!r} has an invalid value: {exc.errors()[0]['msg']}"
            ) from exc
    return _freeze_dict(validated)


def _require_catalogue_options(
    kind: str,
    provided: Mapping[str, Any],
    *,
    field_name: str,
    exempt: tuple[str, ...] = (),
) -> None:
    """Refuse a catalogue source that leaves out a stated convention.

    A catalogue load (a VizieR catalogue or RACS) names its conventions, such
    as ``flux_quantity``, with no default; each missing one is named.
    """
    from radiosim.core.sky.loaders.vizier.conventions import (
        catalogue_entry_for_kind,
        missing_catalogue_options,
    )

    entry = catalogue_entry_for_kind(kind, provided)
    if entry is None:
        return
    missing = missing_catalogue_options(entry, provided, exempt=exempt)
    if missing:
        raise ValueError(f"{field_name} of {kind!r}: " + "; ".join(missing))


def _loader_takes_vizier_host(kind: str) -> bool:
    """Whether the registered loader ``kind`` names loads from VizieR (it
    maps the ``vizier_host`` setting); an unknown kind is left to the checks
    that report it."""
    from radiosim.core.sky.registry import loader_registry

    try:
        definition = loader_registry.definition(kind)
    except (KeyError, ValueError):
        return False
    return _VIZIER_HOST_OPTION in definition.config_fields.values()


def _alias_row_selections(kind: str) -> tuple[str, ...]:
    """Selection names of the VizieR catalog ``kind`` names (empty if none)."""
    from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS

    entry = VIZIER_POINT_CATALOGS.get(kind)
    return () if entry is None else tuple(sorted(entry.row_selections))


def _check_alias_row_selection(kind: str, row_selection: object) -> str | None:
    """``row_selection`` if the VizieR catalog ``kind`` names has it, else raise.

    One loader can serve several catalogs through aliases (``mals_dr1`` and
    ``mals_dr2`` both call ``load_mals``), so its annotation accepts every
    catalog's selection names; the alias's own catalog entry decides, and
    the error names only that entry's selections.
    """
    allowed = _alias_row_selections(kind)
    if row_selection is None or (
        isinstance(row_selection, str) and row_selection in allowed
    ):
        return row_selection
    raise ValueError(
        f"option 'row_selection' {row_selection!r} is not available for "
        f"{kind!r}; allowed: {list(allowed) or 'none'}"
    )


class RealisticForegroundSourceConfig(SkySourceConfig, frozen=True):
    kind: Literal["realistic_foreground"] = "realistic_foreground"
    diffuse: str = "haslam"
    diffuse_kwargs: SerializableMapping[Any] | None = None
    bright_catalogs: str = "gleam"
    bright_catalog_kwargs: SerializableMapping[Any] | None = None
    #: The bright catalogue's flux floor in Jy, sent to it as ``flux_limit``;
    #: required, with no default.
    bright_catalog_flux_min_jy: NonNegativeFiniteFloat
    #: Lowest and highest source spectral index the floor has to allow for;
    #: required beside a diffuse map subtracted above a flux threshold.
    bright_catalog_spectral_index_range: FinitePair | None = None
    confusion_flux_range_jy: FinitePair | None = None
    confusion_dn_ds: str = "franzen2019_gleam_154mhz"
    confusion_spectral_index_dist: FinitePair = DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST
    #: Required when a drawn index falls outside [-2.5, 0.5].
    confusion_spectral_index_bounds: Literal["clip", "truncate"] | None = None
    nside: int = 128
    include_cmb: bool = False
    seed: int | None = None
    mixed_model_policy: Literal["error", "warn", "allow"] = "error"

    @field_validator("nside")
    @classmethod
    def validate_nside(cls, value: int) -> int:
        return _validate_nside(value)

    @field_validator("diffuse_kwargs", "bright_catalog_kwargs")
    @classmethod
    def freeze_nested_options(
        cls, value: Mapping[str, Any] | None
    ) -> FrozenDict | None:
        return None if value is None else _freeze_dict(value)

    @model_validator(mode="before")
    @classmethod
    def validate_nested_options(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        copied: dict[str, Any] = dict(cast(Mapping[str, Any], data))
        diffuse = cast(str, copied.get("diffuse", "haslam"))
        if copied.get("diffuse_kwargs") is not None:
            copied["diffuse_kwargs"] = _validate_registered_options(
                diffuse,
                copied["diffuse_kwargs"],
                field_name="diffuse_kwargs",
            )
        bright_catalogs = cast(str, copied.get("bright_catalogs", "gleam"))
        if copied.get("bright_catalog_kwargs") is not None:
            copied["bright_catalog_kwargs"] = _validate_registered_options(
                bright_catalogs,
                copied["bright_catalog_kwargs"],
                field_name="bright_catalog_kwargs",
                exempt=("flux_limit",),
            )
        return copied

    @model_validator(mode="after")
    def require_vizier_host(self) -> RealisticForegroundSourceConfig:
        """A VizieR bright catalogue needs its host even when no other option
        is given (``bright_catalog_kwargs`` omitted)."""
        if self.bright_catalog_kwargs is None and _loader_takes_vizier_host(
            self.bright_catalogs
        ):
            _ = validate_vizier_host(
                None, where=f"bright_catalog_kwargs.{_VIZIER_HOST_OPTION}"
            )
        if self.bright_catalog_kwargs is None:
            _require_catalogue_options(
                self.bright_catalogs,
                {},
                field_name="bright_catalog_kwargs",
                exempt=("flux_limit",),
            )
        return self

    @model_validator(mode="after")
    def require_diffuse_output_frame(self) -> RealisticForegroundSourceConfig:
        """A registered diffuse loader needs its output frame chosen."""
        _require_diffuse_output_frame(
            self.diffuse, self.diffuse_kwargs, field_name="diffuse_kwargs"
        )
        _require_diffuse_conventions(
            self.diffuse,
            self.diffuse_kwargs,
            field_name="diffuse_kwargs",
            include_cmb=self.include_cmb,
        )
        return self

    @model_validator(mode="after")
    def check_bright_catalog_spectral_index_range(
        self,
    ) -> RealisticForegroundSourceConfig:
        """The recipe's own rule for the index range, where the document alone
        states the diffuse map's source subtraction."""
        from radiosim.core.sky.recipes.realistic_foreground import (
            check_document_spectral_index_range,
        )

        check_document_spectral_index_range(
            self.diffuse,
            self.diffuse_kwargs,
            self.bright_catalog_spectral_index_range,
        )
        return self

    @override
    def declared_healpix_frame(self) -> str | None:
        frame = (self.diffuse_kwargs or {}).get("output_frame")
        return None if frame is None else str(frame)

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._common_kwargs(
            context, include_frequency_context=True, include_memmap=True
        )
        kwargs.update(
            {
                "diffuse": self.diffuse,
                "bright_catalogs": self.bright_catalogs,
                "bright_catalog_flux_min_jy": self.bright_catalog_flux_min_jy,
                "bright_catalog_spectral_index_range": (
                    self.bright_catalog_spectral_index_range
                ),
                "confusion_flux_range_jy": self.confusion_flux_range_jy,
                "confusion_dn_ds": self.confusion_dn_ds,
                "confusion_spectral_index_dist": self.confusion_spectral_index_dist,
                "confusion_spectral_index_bounds": self.confusion_spectral_index_bounds,
                "nside": self.nside,
                "include_cmb": self.include_cmb,
                "seed": self.seed,
                "mixed_model_policy": self.mixed_model_policy,
            }
        )
        if self.diffuse_kwargs is not None:
            kwargs["diffuse_kwargs"] = dict(self.diffuse_kwargs)
        if self.bright_catalog_kwargs is not None:
            kwargs["bright_catalog_kwargs"] = dict(self.bright_catalog_kwargs)
        scale_nested_flux_options(kwargs, context.flux_multiplier)
        return self.kind, kwargs


class VizierCatalogSourceConfig(FullCatalogPointSourceConfig, frozen=True):
    """A typed VizieR catalogue source: ``vizier_host`` is required, with no
    default, and every request of the load goes there."""

    vizier_host: str
    #: The frame the table's J2000 positions are read in; required, with no
    #: default (VizieR declares FK5, the survey papers say J2000 at most).
    position_frame: Literal["fk5", "icrs"]

    @field_validator("vizier_host", mode="before")
    @classmethod
    def validate_vizier_host_value(cls, value: Any) -> str:
        return validate_vizier_host(value)

    @override
    def _build_catalog_kwargs(self, context: SkyLoaderRequestContext) -> dict[str, Any]:
        kwargs = super()._build_catalog_kwargs(context)
        kwargs[_VIZIER_HOST_OPTION] = self.vizier_host
        kwargs["position_frame"] = self.position_frame
        return kwargs


class GleamSourceConfig(VizierCatalogSourceConfig, frozen=True):
    kind: Literal["gleam"] = "gleam"
    catalog: str = "gleam_egc"

    @override
    def _catalogue_identity(self) -> dict[str, Any]:
        return {"catalog": self.catalog}

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._build_catalog_kwargs(context)
        kwargs["catalog"] = self.catalog
        return self.kind, kwargs


class MalsSourceConfig(VizierCatalogSourceConfig, frozen=True):
    kind: Literal["mals"] = "mals"
    release: str = "dr2"
    #: A named row selection of the release's registry entry (DR1: the
    #: spectral window, ``spw2`` or ``spw9``); required, with no default.
    row_selection: str
    #: The coverage rule's noise ratio; omitted, the release's starting value
    #: (DR1 3, DR2 5), recorded in provenance either way.
    coverage_noise_ratio: PositiveFiniteFloat | None = None
    #: The ``screened`` criteria (DR2); a row's index must pass each one set.
    max_spectral_index_error: NonNegativeFiniteFloat | None = None
    min_signal_to_noise: NonNegativeFiniteFloat | None = None
    max_pointing_distance_arcmin: NonNegativeFiniteFloat | None = None

    _INDEX_CRITERIA: ClassVar[tuple[str, ...]] = (
        "max_spectral_index_error",
        "min_signal_to_noise",
        "max_pointing_distance_arcmin",
    )
    #: DR1: load or drop the flagged pointings' rows; required for DR1.
    flagged_pointings: Literal["include", "exclude"] | None = None
    #: DR1: drop pointings noisier than this sigma20 (uJy/beam); off unless written.
    max_pointing_noise_ujy: PositiveFiniteFloat | None = None
    #: The repeat winner's noise ratio; omitted, the release's (DR1 3, DR2 none).
    winner_noise_ratio: PositiveFiniteFloat | None = None

    @override
    def _catalogue_identity(self) -> dict[str, Any]:
        return {"release": self.release}

    @model_validator(mode="after")
    def validate_row_selection(self) -> MalsSourceConfig:
        from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS

        entry = VIZIER_POINT_CATALOGS.get(f"mals_{self.release.lower()}")
        allowed = sorted(entry.row_selections) if entry is not None else []
        if self.row_selection not in allowed:
            raise ValueError(
                f"row_selection {self.row_selection!r} is not available for MALS "
                f"release {self.release!r}; allowed: {allowed or 'none'}"
            )
        from radiosim.core.sky.loaders.vizier.conventions import (
            pointing_option_messages,
        )

        if entry is not None:
            messages = pointing_option_messages(
                entry,
                {
                    "flagged_pointings": self.flagged_pointings,
                    "max_pointing_noise_ujy": self.max_pointing_noise_ujy,
                    "winner_noise_ratio": self.winner_noise_ratio,
                },
            )
            if messages:
                raise ValueError("'mals' source: " + "; ".join(messages))
        return self

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._build_catalog_kwargs(context)
        kwargs["release"] = self.release
        kwargs["row_selection"] = self.row_selection
        if self.coverage_noise_ratio is not None:
            kwargs["coverage_noise_ratio"] = self.coverage_noise_ratio
        for name in (
            "flagged_pointings",
            "max_pointing_noise_ujy",
            "winner_noise_ratio",
        ):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        return self.kind, kwargs


class LotssSourceConfig(VizierCatalogSourceConfig, frozen=True):
    kind: Literal["lotss"] = "lotss"
    release: str = "dr2"
    #: Deconvolved Gaussian sizes or points; required, with no default.
    source_sizes: Literal["intrinsic", "none"]

    @override
    def _catalogue_identity(self) -> dict[str, Any]:
        return {"release": self.release}

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._build_catalog_kwargs(context)
        kwargs["release"] = self.release
        kwargs["source_sizes"] = self.source_sizes
        return self.kind, kwargs


class RacsSourceConfig(PointCatalogSourceConfig, frozen=True):
    kind: Literal["racs"] = "racs"
    band: str = "low"

    @override
    def _catalogue_identity(self) -> dict[str, Any]:
        return {"band": self.band}

    max_rows: Annotated[int, Field(ge=1)] = 1_000_000
    #: Source or component catalogue; required, with no default.
    table: Literal["sources", "components"]

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        kwargs = self._build_catalog_kwargs(context)
        kwargs.update(
            {"band": self.band, "max_rows": self.max_rows, "table": self.table}
        )
        return self.kind, kwargs


class CustomRegisteredSourceConfig(SkySourceConfig, frozen=True):
    """Strict option envelope for a non-built-in registered loader."""

    options: SerializableMapping[Any] = Field(default_factory=FrozenDict)

    @model_validator(mode="before")
    @classmethod
    def validate_options(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        copied: dict[str, Any] = dict(cast(Mapping[str, Any], data))
        kind = copied.get("kind")
        if isinstance(kind, str):
            copied["options"] = _validate_registered_options(
                kind, copied.get("options")
            )
        return copied

    @field_validator("options")
    @classmethod
    def freeze_options(cls, value: Mapping[str, Any]) -> FrozenDict:
        return _freeze_dict(value)

    @model_validator(mode="after")
    def require_diffuse_output_frame(self) -> CustomRegisteredSourceConfig:
        """A diffuse alias (``gsm2008``, ``haslam``, ...) needs its frame."""
        _require_diffuse_output_frame(self.kind, self.options, field_name="options")
        _require_diffuse_conventions(self.kind, self.options, field_name="options")
        return self

    @override
    def declared_healpix_frame(self) -> str | None:
        from radiosim.core.sky.registry import loader_registry

        canonical = loader_registry.resolve_name(self.kind)
        if canonical in _DIFFUSE_LOADERS:
            frame = self.options.get("output_frame")
            return None if frame is None else str(frame)
        if canonical in _ICRS_HEALPIX_WHEN_REQUESTED:
            representation = self.options.get("representation")
            return "icrs" if representation == "healpix_map" else None
        return None

    @override
    def _build_loader_request(
        self, context: SkyLoaderRequestContext
    ) -> tuple[str, dict[str, Any]]:
        from radiosim.core.sky.registry import loader_registry

        definition = loader_registry.definition(self.kind)
        kwargs = self._common_kwargs(
            context, include_frequency_context=definition.supports_healpix_map
        )
        flux_fields = {"flux_limit", "flux_min", "flux_max"}
        for loader_arg, source_field in definition.config_fields.items():
            if source_field not in self.options:
                continue
            value = self.options[source_field]
            if source_field in flux_fields:
                value = self._scaled_flux(value, context)
            kwargs[loader_arg] = value
        if (
            context.frequencies is not None
            and "report_frequencies_hz"
            in inspect.signature(definition.loader).parameters
        ):
            kwargs["report_frequencies_hz"] = context.frequencies
        return self.kind, kwargs


_SKY_SOURCE_CONFIG_UNION = Annotated[
    GleamSourceConfig
    | MalsSourceConfig
    | LotssSourceConfig
    | RacsSourceConfig
    | DiffuseSkySourceConfig
    | Pysm3SourceConfig
    | PyradioskyFileSourceConfig
    | Skyh5MultifileSourceConfig
    | BbsSourceConfig
    | FitsImageSourceConfig
    | TestSourcesConfig
    | RealisticForegroundSourceConfig,
    Field(discriminator="kind"),
]
_SKY_SOURCE_CONFIG_ADAPTER: TypeAdapter[Any] = TypeAdapter(_SKY_SOURCE_CONFIG_UNION)
_BUILTIN_SKY_SOURCE_KINDS = frozenset(
    {
        "gleam",
        "mals",
        "lotss",
        "racs",
        "diffuse_sky",
        "pysm3",
        "pyradiosky_file",
        "skyh5_multifile",
        "bbs",
        "fits_image",
        "test_sources",
        "realistic_foreground",
    }
)


def parse_sky_source_config(data: Any) -> SkySourceConfig:
    """Parse one strict tagged source specification."""
    if not isinstance(data, Mapping):
        raise TypeError("sky_model.sources entries must be objects with a 'kind' field")
    copied: dict[str, Any] = dict(cast(Mapping[str, Any], data))
    if copied.get("kind") in _BUILTIN_SKY_SOURCE_KINDS:
        return cast(
            SkySourceConfig,
            _SKY_SOURCE_CONFIG_ADAPTER.validate_python(copied),
        )
    return CustomRegisteredSourceConfig.model_validate(copied)


_LEGACY_SKY_MODEL_SECTIONS = frozenset(
    {
        "bbs",
        "fits_image",
        "gleam",
        "gleam_healpix",
        "gsm_healpix",
        "lotss",
        "mals",
        "nvss",
        "pyradiosky",
        "pysm3",
        "racs",
        "sumss",
        "test_sources",
        "test_sources_healpix",
        "tgss",
        "three_c",
        "vlass",
        "vlssr",
        "wenss",
    }
)


#: Source options that are themselves a nested loader's options. Their
#: ``flux_limit`` / ``flux_min`` / ``flux_max`` are in ``sky_model.flux_unit``
#: exactly as the same names are at the top level of a source.
NESTED_LOADER_OPTION_FIELDS: Final = ("diffuse_kwargs", "bright_catalog_kwargs")
SCALED_FLUX_OPTIONS: Final = ("flux_limit", "flux_min", "flux_max")


def scale_nested_flux_options(kwargs: dict[str, Any], multiplier: float) -> None:
    """Scale the flux options of every nested loader-option mapping to Jy.

    ``kwargs`` is a loader request built from one source; each mapping under a
    name in :data:`NESTED_LOADER_OPTION_FIELDS` is replaced by a copy whose
    :data:`SCALED_FLUX_OPTIONS` values are multiplied by ``multiplier`` (the
    ``flux_unit`` factor). Names that state their unit (``..._jy``) are not
    touched.
    """
    for field_name in NESTED_LOADER_OPTION_FIELDS:
        nested = kwargs.get(field_name)
        if not isinstance(nested, Mapping):
            continue
        copied = dict(cast(Mapping[str, Any], nested))
        for name in SCALED_FLUX_OPTIONS:
            value = copied.get(name)
            if value is not None:
                copied[name] = value * multiplier
        kwargs[field_name] = copied


#: The two readings of a stochastic source without a ``seed``.
UnseededRandomSourcesPolicy = Literal["refuse", "draw_and_record"]


def unseeded_random_source(kind: str, options: Mapping[str, Any]) -> bool:
    """Whether a source with these resolved options draws random numbers
    without a seed.

    ``options`` is the source's option mapping as resolved (``test_sources``
    and ``realistic_foreground`` carry ``seed`` in it too). The stochastic
    sources are ``test_sources`` with ``distribution: random``,
    ``poisson_confusion``, ``extragalactic_point_sources`` and
    ``realistic_foreground`` with a confusion band.
    """
    from radiosim.core.sky.registry import loader_registry

    if options.get("seed") is not None:
        return False
    canonical = loader_registry.resolve_name(kind)
    if canonical == "test_sources":
        return options.get("distribution") == "random"
    if canonical in ("poisson_confusion", "extragalactic_point_sources"):
        return True
    if canonical == "realistic_foreground":
        return options.get("confusion_flux_range_jy") is not None
    return False


def _source_option_view(source: SkySourceConfig) -> Mapping[str, Any]:
    if isinstance(source, CustomRegisteredSourceConfig):
        return source.options
    return source.model_dump(mode="python")


class SkyModelConfig(StrictFrozenModel, frozen=True):
    """Strict immutable sky-model input."""

    sources: tuple[SerializeAsAny[SkySourceConfig], ...] = Field(min_length=1)
    flux_unit: Literal["Jy", "mJy", "uJy"] = "Jy"
    brightness_conversion: Literal["planck", "rayleigh-jeans"] = "rayleigh-jeans"
    mixed_model_policy: Literal["error", "warn", "allow"] = "error"
    assume_disjoint: bool = False
    region: SkyRegionInput = None
    #: The D10 frequency-match rule's absolute tolerance in Hz: an observation
    #: channel is a sample of a sampled spectrum or cube when they are at most
    #: this far apart. 1 Hz unless set; ``0`` asks for exact equality. Recorded
    #: in the run's resolved configuration.
    frequency_match_tolerance_hz: NonNegativeFiniteFloat = 1.0
    #: What a stochastic source without a ``seed`` means: ``refuse`` (the
    #: document is refused; every draw is seeded) or ``draw_and_record`` (a
    #: seed is drawn from OS entropy at setup and written into the result's
    #: resolved configuration). Required when such a source exists; left out
    #: of every dump when absent.
    unseeded_random_sources: UnseededRandomSourcesPolicy | None = None

    @model_serializer(mode="wrap")
    def omit_absent_unseeded_policy(
        self, handler: SerializerFunctionWrapHandler
    ) -> Any:
        """Leave an absent ``unseeded_random_sources`` out of every dump."""
        data: Any = handler(self)
        if self.unseeded_random_sources is None and isinstance(data, dict):
            cast(dict[str, Any], data).pop("unseeded_random_sources", None)
        return cast(Any, data)

    @model_validator(mode="after")
    def require_a_seed_or_a_draw_policy(self) -> SkyModelConfig:
        """Refuse an unseeded stochastic source unless the document asks for
        a recorded draw."""
        unseeded = [
            f"sources[{index}] ({source.kind})"
            for index, source in enumerate(self.sources)
            if unseeded_random_source(source.kind, _source_option_view(source))
        ]
        if unseeded and self.unseeded_random_sources != "draw_and_record":
            stated = (
                "sky_model.unseeded_random_sources is 'refuse'"
                if self.unseeded_random_sources == "refuse"
                else "sky_model.unseeded_random_sources is not set"
            )
            raise ValueError(
                f"{', '.join(unseeded)} draw random numbers without a seed, and "
                f"{stated}. Give each a seed, or set "
                "sky_model.unseeded_random_sources: draw_and_record to draw one "
                "at setup and record it in the result's resolved configuration."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_sections(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        mapping = cast(Mapping[str, Any], data)
        legacy_sections = sorted(set(mapping) & _LEGACY_SKY_MODEL_SECTIONS)
        if legacy_sections:
            sections = ", ".join(legacy_sections)
            raise ValueError(
                "sky_model now uses only a 'sources' list. "
                f"Legacy nested section(s) are no longer accepted: {sections}. "
                "Rewrite each enabled section as an entry under sky_model.sources."
            )
        return mapping

    @model_validator(mode="after")
    def require_one_healpix_frame(self) -> SkyModelConfig:
        """Reject HEALPix sources the combination would refuse to sum.

        ``prepare_sky_model`` sums HEALPix maps only in one coordinate frame,
        so two sources whose documents fix different frames would fail after
        loading; they are rejected here instead.
        """
        frames: dict[str, list[str]] = {}
        for index, source in enumerate(self.sources):
            frame = source.declared_healpix_frame()
            if frame is not None:
                frames.setdefault(frame, []).append(f"sources[{index}] ({source.kind})")
        if len(frames) > 1:
            listing = "; ".join(
                f"{frame}: {', '.join(names)}"
                for frame, names in sorted(frames.items())
            )
            raise ValueError(
                "sky_model.sources build HEALPix maps in different coordinate "
                f"frames ({listing}), and maps in different frames cannot be "
                "combined. Give every diffuse source the same output_frame (an "
                "ICRS map such as fits_image without output_frame or a healpix_map "
                "test source needs "
                "output_frame: icrs), or combine in Python after "
                "radiosim.core.sky.convert_healpix_frame."
            )
        return self

    @field_validator("sources", mode="before")
    @classmethod
    def parse_source_specs(cls, sources: Any) -> Any:
        if isinstance(sources, (str, bytes)) or not isinstance(sources, (list, tuple)):
            return sources
        parsed: list[SkySourceConfig] = []
        errors: list[Any] = []
        for index, source in enumerate(cast(Sequence[Any], sources)):
            if isinstance(source, SkySourceConfig):
                parsed.append(source)
                continue
            try:
                parsed.append(parse_sky_source_config(source))
            except ValidationError as error:
                for item in error.errors(include_url=False):
                    item["loc"] = (index, *item.get("loc", ()))
                    errors.append(item)
        if errors:
            raise ValidationError.from_exception_data("SkyModelConfig", errors)
        return tuple(parsed)

    @field_validator("region", mode="before")
    @classmethod
    def copy_region(cls, value: Any) -> Any:
        return _copy_region_sequence(value)


_EXPOSURE_RULE_GUIDANCE = (
    "obs_time.exposure_rule is required (no default): 'full_cadence' makes every "
    "sample time_step_seconds wide, so when duration_seconds is not a whole "
    "number of cadences the last sample runs past the end of the observation; "
    "'clip_last' ends the last sample at the end of the observation, its width "
    "the remaining duration and its centre the midpoint of that exposure.  The "
    "two give the same grid when duration_seconds is a whole number of cadences"
)


class ObsTimeConfig(StrictFrozenModel, frozen=True):
    """Required observation start, duration, cadence, and exposure rule.

    This untagged UTC interval remains the only ``rime`` time input.
    ``start_time`` is the centre of the first sample, an ISO-8601 UTC calendar
    timestamp read exactly; the observation interval is
    ``[start_time - time_step_seconds/2, start_time - time_step_seconds/2 +
    duration_seconds)``.  ``exposure_rule`` decides the last sample when the
    duration is not a whole number of cadences (see
    :data:`radiosim.core.time_grid.ExposureRule`).
    """

    start_time: str
    duration_seconds: PositiveFiniteFloat
    time_step_seconds: PositiveFiniteFloat
    exposure_rule: Literal["full_cadence", "clip_last"]

    @model_validator(mode="wrap")
    @classmethod
    def require_exposure_rule(cls, data: Any, handler: Any) -> Any:
        """Name both readings when ``exposure_rule`` is missing.

        Every other error of the section is kept; only the bare "field
        required" of ``exposure_rule`` is replaced by the guidance.
        """
        try:
            return handler(data)
        except ValidationError as error:
            details = cast(list[dict[str, Any]], error.errors())
            if not any(
                detail["type"] == "missing" and detail["loc"] == ("exposure_rule",)
                for detail in details
            ):
                raise
            rewritten: list[Any] = []
            for detail in details:
                if detail["type"] == "missing" and detail["loc"] == ("exposure_rule",):
                    rewritten.append(
                        {
                            "type": PydanticCustomError(
                                "missing", _EXPOSURE_RULE_GUIDANCE
                            ),
                            "loc": detail["loc"],
                            "input": detail["input"],
                        }
                    )
                else:
                    rewritten.append(
                        {
                            key: detail[key]
                            for key in ("type", "loc", "input", "ctx")
                            if key in detail
                        }
                    )
            raise ValidationError.from_exception_data(error.title, rewritten) from None

    @field_validator("start_time")
    @classmethod
    def validate_start_time(cls, value: str) -> str:
        return _nonblank(value, field_name="start_time")


class FullSiderealObsTimeConfig(StrictFrozenModel, frozen=True):
    """The strict full-sidereal m-mode time variant.

    ``sidereal_samples`` is a strict positive integer and
    ``integration_fraction`` a strict finite float in ``(0, 1]`` that scales the
    top-hat width without removing a sample.  No duration, UTC cadence, explicit
    time list, flag or window weight is accepted in this variant: the sample
    centres are a complete, unflagged, uniformly spaced Earth Rotation Angle
    cycle with no duplicated endpoint, and the exact-turn construction
    owns every centre, boundary and horizon cut.
    """

    mode: Literal["full_sidereal"]
    start_time: str
    sidereal_samples: Annotated[int, Field(strict=True, ge=1)]
    integration_fraction: Annotated[
        float, Field(strict=True, gt=0.0, le=1.0, allow_inf_nan=False)
    ]

    @field_validator("start_time")
    @classmethod
    def validate_start_time(cls, value: str) -> str:
        return _nonblank(value, field_name="start_time")


def _obs_time_variant(value: Any) -> str:
    """Return the ``obs_time`` union tag of one raw or validated value."""
    if isinstance(value, FullSiderealObsTimeConfig):
        return "full_sidereal"
    if isinstance(value, ObsTimeConfig):
        return "utc_interval"
    if isinstance(value, Mapping):
        declared = cast(Mapping[str, object], value).get("mode")
        if declared is not None:
            return str(declared)
    return "utc_interval"


#: The two accepted ``obs_time`` shapes.  A callable discriminator keeps the
#: untagged UTC interval untagged -- adding a ``mode`` field to it would change
#: every existing serialized document -- while still routing a declared
#: ``mode: full_sidereal`` to exactly one model, so a schema failure reports one
#: field path instead of a union of near misses.
ObsTimeInput = Annotated[
    Annotated[ObsTimeConfig, PydanticTag("utc_interval")]
    | Annotated[FullSiderealObsTimeConfig, PydanticTag("full_sidereal")],
    PydanticDiscriminator(_obs_time_variant),
]


class FrequencyGridConfig(StrictFrozenModel, frozen=True):
    """Uniform frequency grid input."""

    mode: Literal["grid"] = "grid"
    starting_frequency: PositiveFiniteFloat
    frequency_interval: PositiveFiniteFloat
    frequency_bandwidth: PositiveFiniteFloat
    channel_width: PositiveFiniteFloat
    frequency_unit: Literal["Hz", "kHz", "MHz", "GHz"] = "MHz"

    @model_validator(mode="after")
    def validate_integral_interval_count(self) -> FrequencyGridConfig:
        ratio = self.frequency_bandwidth / self.frequency_interval
        nearest = round(ratio)
        if not math.isclose(ratio, nearest, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(
                "frequency_bandwidth/frequency_interval must be an integer "
                "within relative tolerance 1e-12"
            )
        return self

    @property
    def n_channels(self) -> int:
        return round(self.frequency_bandwidth / self.frequency_interval) + 1


def _text_number_message(field_name: str, index: int, item: str) -> str:
    """Explain an entry that is text, and how to write the number it spells."""
    message = f"{field_name}[{index}] is the text {item!r}, not a number"
    try:
        number = float(item)
    except ValueError:
        return message
    if not math.isfinite(number):
        return message
    mantissa, marker, exponent = repr(number).partition("e")
    if marker and "." not in mantissa:
        mantissa += ".0"
    return (
        f"{message}; write it as a YAML number, for example "
        f"{mantissa}{marker}{exponent} (YAML reads a number with an exponent "
        "as text unless it has a decimal point and a signed exponent, as in "
        "1.0e+8)"
    )


class ExplicitFrequencyConfig(StrictFrozenModel, frozen=True):
    """Immutable explicit channel frequencies, always expressed in Hz."""

    mode: Literal["explicit"] = "explicit"
    channel_frequencies_hz: tuple[float, ...]
    channel_widths_hz: tuple[float, ...]

    @field_validator("channel_frequencies_hz", mode="before")
    @classmethod
    def copy_and_validate_shape(cls, value: Any) -> tuple[float, ...]:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(
                "channel_frequencies_hz must be a non-string one-dimensional sequence"
            )
        if isinstance(value, np.ndarray):
            if value.ndim != 1:
                raise ValueError("channel_frequencies_hz must be one-dimensional")
            items = value.tolist()
        else:
            try:
                items = list(value)
            except TypeError as exc:
                raise ValueError(
                    "channel_frequencies_hz must be a one-dimensional sequence"
                ) from exc
        if not items:
            raise ValueError("channel_frequencies_hz must be nonempty")
        copied: list[float] = []
        for index, item in enumerate(items):
            if isinstance(item, (bool, np.bool_)):
                raise ValueError("channel frequencies cannot be boolean")
            if isinstance(item, str):
                raise ValueError(
                    _text_number_message("channel_frequencies_hz", index, item)
                )
            if isinstance(item, (bytes, Mapping, Sequence)):
                raise ValueError("channel_frequencies_hz must be one-dimensional")
            try:
                frequency = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError("channel frequencies must be numeric") from exc
            if not math.isfinite(frequency) or frequency <= 0.0:
                raise ValueError("channel frequencies must be finite and positive")
            copied.append(frequency)
        if any(right <= left for left, right in zip(copied, copied[1:], strict=False)):
            raise ValueError("channel frequencies must be strictly increasing")
        return tuple(copied)

    @field_validator("channel_widths_hz", mode="before")
    @classmethod
    def copy_and_validate_widths(cls, value: Any) -> tuple[float, ...]:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(
                "channel_widths_hz must be a non-string one-dimensional sequence"
            )
        if isinstance(value, np.ndarray):
            if value.ndim != 1:
                raise ValueError("channel_widths_hz must be one-dimensional")
            items = value.tolist()
        else:
            try:
                items = list(value)
            except TypeError as exc:
                raise ValueError(
                    "channel_widths_hz must be a one-dimensional sequence"
                ) from exc
        if not items:
            raise ValueError("channel_widths_hz must be nonempty")
        copied: list[float] = []
        for index, item in enumerate(items):
            if isinstance(item, (bool, np.bool_)):
                raise ValueError("channel widths cannot be boolean")
            if isinstance(item, str):
                raise ValueError(_text_number_message("channel_widths_hz", index, item))
            if isinstance(item, (bytes, Mapping, Sequence)):
                raise ValueError("channel_widths_hz must be one-dimensional")
            try:
                width = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError("channel widths must be numeric") from exc
            if not math.isfinite(width) or width <= 0.0:
                raise ValueError("channel widths must be finite and positive")
            copied.append(width)
        return tuple(copied)

    @model_validator(mode="after")
    def validate_coordinate_lengths(self) -> ExplicitFrequencyConfig:
        if len(self.channel_widths_hz) != len(self.channel_frequencies_hz):
            raise ValueError(
                "channel_widths_hz must match channel_frequencies_hz length"
            )
        return self


ObsFrequencyConfig = Annotated[
    FrequencyGridConfig | ExplicitFrequencyConfig,
    Field(discriminator="mode"),
]


class ZenithDriftPhaseCenterConfig(StrictFrozenModel, frozen=True):
    """``visibility.phase_center`` stated explicitly as the fixed zenith drift.

    Equivalent to leaving the block out: the same phase and the same result
    identity.  :class:`VisibilityConfig` drops it from every dump, as it drops
    an absent block, so the document dump, the resolved echo and therefore
    both fingerprints match the run without it.  It exists so a document can
    say so in words.
    """

    kind: Literal["zenith_drift"]


class TrackedPhaseCenterConfig(StrictFrozenModel, frozen=True):
    """``visibility.phase_center`` fixed in right ascension and declination.

    Every field except ``equinox`` is required, and ``equinox`` is required
    exactly when ``frame`` is ``fk5``: which catalogue frame the coordinate is
    meant in is a convention with two legitimate readings, so it is never
    defaulted.  The phase is ``exp(-2 pi i b.(s - s0(t)) / lambda)`` with
    ``s0(t)`` this coordinate carried through the same transform as every
    source; the beam does not move (see
    :class:`radiosim.core.phase_center.TrackedPhaseCenter`).
    """

    kind: Literal["tracked"]
    frame: Literal["icrs", "fk5"]
    ra_deg: Annotated[float, Field(ge=0.0, lt=360.0, allow_inf_nan=False)]
    dec_deg: Annotated[float, Field(ge=-90.0, le=90.0, allow_inf_nan=False)]
    name: Annotated[str, Field(min_length=1)]
    equinox: str | None = None

    @model_validator(mode="after")
    def require_equinox_for_fk5(self) -> TrackedPhaseCenterConfig:
        if self.frame == "fk5" and self.equinox is None:
            raise ValueError(
                "visibility.phase_center.equinox is required for frame 'fk5' "
                "(a Julian epoch such as 'J2000.0')"
            )
        if self.frame == "icrs" and self.equinox is not None:
            raise ValueError(
                "visibility.phase_center.equinox is only valid for frame 'fk5'; "
                "icrs has no equinox"
            )
        if not self.name.strip():
            raise ValueError("visibility.phase_center.name must not be blank")
        from radiosim.core.phase_center import InvalidPhaseCenterError

        try:
            self.to_phase_center()
        except InvalidPhaseCenterError as error:
            # A config issue, not a traceback: Pydantic reports ValueError only.
            raise ValueError(str(error)) from error
        return self

    def to_phase_center(self) -> Any:
        """Return the canonical :class:`TrackedPhaseCenter` this block states."""
        from radiosim.core.phase_center import TrackedPhaseCenter

        return TrackedPhaseCenter(
            frame=self.frame,
            ra_deg=float(self.ra_deg),
            dec_deg=float(self.dec_deg),
            name=self.name,
            equinox=self.equinox,
        )


PhaseCenterConfig = Annotated[
    ZenithDriftPhaseCenterConfig | TrackedPhaseCenterConfig,
    Field(discriminator="kind"),
]


class VisibilityConfig(StrictFrozenModel, frozen=True):
    """Visibility calculation input.

    There is no ``calculation_type`` field.  It was removed before v1.0:
    it validated two values, no module in ``src/radiosim`` ever read it, and
    the strategy it appeared to select is chosen by ``execution.simulator``,
    whose accepted values equal the simulator registry keys.  A document that
    still sets it is rejected with removed-field guidance.
    """

    sky_representation: Literal["point_sources", "healpix_map", "hybrid"] = (
        DEFAULT_SKY_REPRESENTATION
    )
    allow_lossy_point_materialization: bool = False
    #: Opt in to folding point sources into the HEALPix grid under
    #: ``sky_representation: healpix_map``.  Rasterization quantizes source
    #: positions to pixel centers, so it is explicit rather than
    #: silent.  Prefer
    #: ``sky_representation: hybrid``, which sums both components losslessly.
    allow_lossy_point_rasterization: bool = False
    #: The phase centre.  ``None`` -- the block left out -- and an explicit
    #: ``kind: zenith_drift`` are both the fixed zenith drift; either is
    #: dropped from every dump, so the document keeps its
    #: ``provenance_sha256``.
    phase_center: PhaseCenterConfig | None = None
    #: What stays fixed when the direct-sum solver moves a HEALPix pixel to its
    #: apparent direction: ``catalogue_flux`` (the pixel's flux, with the
    #: catalogue pixel area) or ``apparent_brightness`` (its brightness, with
    #: the pixel area in the apparent frame).  Required whenever
    #: ``sky_representation`` has a HEALPix component, under either solver
    #: (``mmode`` accepts only ``catalogue_flux``), refused where no pixel is
    #: solved, and left out of every dump when absent.
    healpix_pixel_measure: Literal["catalogue_flux", "apparent_brightness"] | None = (
        None
    )
    #: How the direct-sum solver evaluates a Gaussian point component:
    #: ``flat_envelope`` (the Fourier transform of the Gaussian on its tangent
    #: plane, Jones response at the centre) or ``sphere_exact`` (the integral
    #: over the sphere the m-mode solver uses).  Required at setup when a
    #: ``rime`` sky has a Gaussian source, and left out of every dump when
    #: absent.
    gaussian_source_model: Literal["flat_envelope", "sphere_exact"] | None = None
    #: The pixel-sum error, as a fraction of the autocorrelation of a uniform
    #: sky as bright as the brightest direction, that the HEALPix sampling
    #: advice aims at.  Required with ``healpix_map`` and ``hybrid`` under
    #: either solver and refused with ``point_sources``, which sums no pixels
    #: (:func:`_pixel_sum_accuracy_semantic_issues`).  The bounds are the range
    #: the error model was measured in
    #: (:func:`radiosim.utils.healpix.derive_beam_sampling_requirement`).  It
    #: changes the advice and its warning, never the NSIDE or a visibility.
    #: ``None`` stays out of every dump.
    pixel_sum_accuracy: Annotated[float, Field(ge=1e-3, le=1e-1)] | None = None

    @model_serializer(mode="wrap")
    def omit_absent_options(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave absent options and a zenith-drift ``phase_center`` out of dumps.

        The absent options are ``healpix_pixel_measure``,
        ``gaussian_source_model`` and ``pixel_sum_accuracy``.
        """
        data: Any = handler(self)
        if isinstance(data, dict):
            fields = cast(dict[str, Any], data)
            if self.phase_center is None or isinstance(
                self.phase_center, ZenithDriftPhaseCenterConfig
            ):
                fields.pop("phase_center", None)
            if self.healpix_pixel_measure is None:
                fields.pop("healpix_pixel_measure", None)
            if self.gaussian_source_model is None:
                fields.pop("gaussian_source_model", None)
            if self.pixel_sum_accuracy is None:
                fields.pop("pixel_sum_accuracy", None)
        return cast(Any, data)


class SkyModelPrecisionInput(StrictFrozenModel, frozen=True):
    """Sky-model storage precision input.

    There is no ``source_positions`` key: source positions are part of the
    phase path and are always stored in ``float64``.
    """

    flux: PrecisionLevel = "float64"
    spectral_index: PrecisionLevel = "float64"
    healpix_maps: PrecisionLevel = "float64"

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_SKY_MODEL_PRECISION_FIELDS
        )


class PrecisionInput(StrictFrozenModel, frozen=True):
    """Preset or complete custom precision input.

    Presets are named by content: ``single``, ``mixed``, ``double`` and
    ``extended``.  The phase path is ``float64`` under every input and has no
    key.  The removed presets ``fast``, ``standard``, ``precise`` and ``ultra``
    and the removed ``coordinates`` and ``jones`` groups are rejected with
    guidance.
    """

    preset: Literal["single", "mixed", "double", "extended"] | None = None
    default: PrecisionLevel = "float64"
    sky_model: SkyModelPrecisionInput = Field(default_factory=SkyModelPrecisionInput)
    accumulation: PrecisionLevel = "float64"
    output: PrecisionLevel = "float64"

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_TOP_LEVEL_PRECISION_FIELDS
        )

    @field_validator("preset", mode="before")
    @classmethod
    def reject_removed_preset(cls, value: Any) -> Any:
        """Name the replacement of a removed preset instead of a bare literal error."""
        if isinstance(value, str) and value in REMOVED_PRESET_REPLACEMENTS:
            raise PydanticCustomError(
                "removed_preset",
                "{message}",
                {"message": removed_preset_message(value)},
            )
        return value

    @property
    def has_preset_custom_contradiction(self) -> bool:
        return self.preset is not None and bool(self.model_fields_set - {"preset"})

    def float128_paths(self) -> tuple[str, ...]:
        paths: list[str] = []
        if self.preset == "extended":
            paths.append(f"preset.{self.preset}")
        for field in ("default", "accumulation", "output"):
            if getattr(self, field) == "float128":
                paths.append(field)
        for field, value in self.sky_model.model_dump().items():
            if value == "float128":
                paths.append(f"sky_model.{field}")
        return tuple(paths)

    def to_precision_config(self):
        """Convert a non-contradictory input into frozen runtime precision."""
        from radiosim.core.precision import PrecisionConfig, SkyModelPrecision

        if self.has_preset_custom_contradiction:
            raise ValueError(
                "precision preset and custom leaves are mutually exclusive"
            )
        if self.preset is not None:
            return {
                "single": PrecisionConfig.single,
                "mixed": PrecisionConfig.mixed,
                "double": PrecisionConfig.double,
                "extended": PrecisionConfig.extended,
            }[self.preset]()
        return PrecisionConfig(
            default=self.default,
            sky_model=SkyModelPrecision(**self.sky_model.model_dump()),
            accumulation=self.accumulation,
            output=self.output,
        )


_SKY_LOADING_MAX_WORKERS_GUIDANCE = (
    "execution.sky_loading.max_workers must be a positive integer or null "
    "(null means auto)."
)
_SOLVER_WORKERS_GUIDANCE = "execution.solver.workers must be a positive integer."
_SOLVER_PROCESS_EXECUTOR_GUIDANCE = (
    "execution.solver.executor=process: unsupported; the solver closure holds "
    "beam handlers and astropy objects that cannot cross a process boundary. "
    "Use execution.solver.executor=thread."
)
_REMOVED_EXECUTION_N_WORKERS_GUIDANCE = (
    "execution.n_workers: not a field; use execution.sky_loading.max_workers "
    "for sky-loader concurrency or execution.solver.workers for solver "
    "concurrency."
)
_REMOVED_EXECUTION_NUMBA_BACKEND_GUIDANCE = (
    "execution.backend=numba: removed before v1.0; the backend never compiled "
    "any kernel. Use execution.backend=dask for the NumPy/Dask backend or "
    "execution.backend=numpy."
)


def _positive_worker_count(value: Any, *, guidance: str) -> int:
    """Return one strictly positive non-boolean integer worker count."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(guidance)
    return value


class SkyLoadingConfig(StrictFrozenModel, frozen=True):
    """Loader-side concurrency policy for sky-model acquisition."""

    max_workers: int | None = None
    executor: Literal["auto", "thread", "process"] = "auto"

    @field_validator("max_workers", mode="before")
    @classmethod
    def validate_max_workers(cls, value: Any) -> Any:
        if value is None:
            return None
        return _positive_worker_count(
            value,
            guidance=_SKY_LOADING_MAX_WORKERS_GUIDANCE,
        )


class SolverExecutionConfig(StrictFrozenModel, frozen=True):
    """Solver-side concurrency policy for visibility computation."""

    workers: int = 1
    executor: Literal["thread"] = "thread"

    @field_validator("workers", mode="before")
    @classmethod
    def validate_workers(cls, value: Any) -> Any:
        return _positive_worker_count(value, guidance=_SOLVER_WORKERS_GUIDANCE)

    @field_validator("executor", mode="before")
    @classmethod
    def reject_process_executor(cls, value: Any) -> Any:
        if value == "process":
            raise ValueError(_SOLVER_PROCESS_EXECUTOR_GUIDANCE)
        return value


#: The retired m-mode harmonic convention and the guidance its use gets.
RETIRED_MMODE_HARMONIC_CONVENTION: Final = "radiosim.shaw-polarized-harmonics.v1"
RETIRED_MMODE_HARMONIC_CONVENTION_MESSAGE: Final = (
    "execution.mmode.harmonic_convention 'radiosim.shaw-polarized-harmonics.v1' "
    "is retired: it expanded Q_H + i U_H in the harmonics this package labels "
    "spin +2, which a smooth polarization field converges in only as 1/l. Write "
    "'radiosim.shaw-polarized-harmonics.v2' (Q_H + i U_H in the package's spin "
    "-2 harmonics, which are Goldberg's and the usual CMB labelling's spin +2)."
)


#: The retired m-mode frame model and the guidance its use gets.
RETIRED_MMODE_FRAME_MODEL: Final = "radiosim.frozen-cirs-rigid-era.v1"
RETIRED_MMODE_FRAME_MODEL_MESSAGE: Final = (
    "execution.mmode.frame_model 'radiosim.frozen-cirs-rigid-era.v1' is retired: "
    "it froze the celestial frame at the first sample and left out diurnal "
    "aberration. Write 'radiosim.frozen-cirs-rigid-era.v2', which freezes it at "
    "the middle of the cycle and applies diurnal aberration in the ground frame."
)


class MModeExecutionConfig(StrictFrozenModel, frozen=True):
    """The strict ``execution.mmode`` block.

    The three convention fields are required exact literals, so a document
    cannot select an unreviewed forward model, frame or harmonic convention by
    spelling a different string.  Integers are strict and booleans are not
    integers.  ``working_memory_bytes`` is used only for deterministic
    scheduling and does not enter ``scientific_sha256``; the resolved chunk
    schedule and the measured peak do enter provenance.

    ``deficit_tolerance`` is the largest difference from the frozen direct sum
    the truncation gate accepts, as a fraction of the largest direct visibility,
    or ``"recorded_only"`` to accept any converging difference and record it.
    It has no default: a source that rises or sets leaves a difference of
    several per cent at a small ``lmax``, and whether that is acceptable is the
    user's decision.
    """

    convention: Literal["radiosim.mmode-forward.v1"]
    frame_model: Literal["radiosim.frozen-cirs-rigid-era.v2"]
    harmonic_convention: Literal["radiosim.shaw-polarized-harmonics.v2"]
    lmax: Annotated[int, Field(strict=True, ge=0)]
    mmax: Annotated[int, Field(strict=True, ge=0)]
    quadrature_nside: Annotated[int, Field(strict=True, ge=2)]
    working_memory_bytes: Annotated[int, Field(strict=True, ge=1)]
    deficit_tolerance: (
        Literal["recorded_only"]
        | Annotated[float, Field(strict=True, gt=0.0, le=1.0, allow_inf_nan=False)]
    )

    @field_validator("frame_model", mode="before")
    @classmethod
    def reject_retired_frame_model(cls, value: Any) -> Any:
        """Name ``v2`` when a document still writes the retired ``v1``."""
        if value == RETIRED_MMODE_FRAME_MODEL:
            raise PydanticCustomError(
                "retired_frame_model",
                "{message}",
                {"message": RETIRED_MMODE_FRAME_MODEL_MESSAGE},
            )
        return value

    @field_validator("harmonic_convention", mode="before")
    @classmethod
    def reject_retired_harmonic_convention(cls, value: Any) -> Any:
        """Name ``v2`` when a document still writes the retired ``v1``."""
        if value == RETIRED_MMODE_HARMONIC_CONVENTION:
            raise PydanticCustomError(
                "retired_harmonic_convention",
                "{message}",
                {"message": RETIRED_MMODE_HARMONIC_CONVENTION_MESSAGE},
            )
        return value

    @model_validator(mode="after")
    def validate_declared_truncation(self) -> MModeExecutionConfig:
        """Enforce the bounds a single block can decide alone."""
        if self.mmax > self.lmax:
            raise ValueError("execution.mmode.mmax must be at most lmax")
        nside = self.quadrature_nside
        if nside & (nside - 1):
            raise ValueError(
                "execution.mmode.quadrature_nside must be a power of two, at least 2"
            )
        return self


class DaskExecutionConfig(StrictFrozenModel, frozen=True):
    """The strict ``execution.dask`` block, required with ``backend: dask``.

    ``backend: dask`` always computes on Dask arrays; this block says how they
    are chunked, and has no default because the choice can change results:
    ``"whole_array"`` makes each array one chunk, a positive integer is the
    largest chunk in bytes, and a reduction spanning several chunks is summed
    in Dask's order, not NumPy's.  The block is echoed into the resolved
    configuration and the backend name (``dask-cpu[...]``) into the result's
    backend provenance; it does not enter ``scientific_sha256``.
    """

    chunks: Literal["whole_array"] | Annotated[int, Field(strict=True, ge=1)]


#: The ``execution.jax.device`` values.  ``cpu``, ``gpu`` and ``tpu`` are strict
#: requirements: the JAX backend refuses the run at ``Simulator.setup()`` when no
#: device of that kind is present and never falls back to another one.
#: ``runtime_default`` takes whatever device the JAX runtime itself defaults to
#: (the GPU in a CUDA build, the CPU otherwise).
JaxDevice = Literal["cpu", "gpu", "tpu", "runtime_default"]


class JaxExecutionConfig(StrictFrozenModel, frozen=True):
    """The strict ``execution.jax`` block, required with ``backend: jax``.

    A document that selects JAX names the device it computes on, because the
    same document otherwise runs on the CPU on one machine and on a GPU on
    another, and the two differ in the last bits.  Validation only reads the
    value: it does not import or probe JAX.  Whether the device exists is
    decided when ``Simulator.setup()`` builds the backend, which raises
    :class:`~radiosim.backends.BackendNotAvailableError` for an absent device.
    The block is echoed into the resolved configuration, and the device the run
    used is named in the result's backend provenance (``actual_backend``, for
    example ``jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]``); it does not enter
    ``scientific_sha256``.

    ``device_index`` says which device of the named kind runs: the JAX ``id``
    of the device (``cuda:1`` is id 1).  It is required with ``gpu`` and
    ``tpu``, because a machine may hold several and they differ in hardware,
    memory and load, and refused with ``cpu`` (the CPU backend computes on the
    first CPU device JAX reports) and ``runtime_default`` (the runtime picks).
    Validation checks only that rule; an id the machine does not have is
    refused at ``Simulator.setup()``, never replaced by another device.  An
    absent index stays out of every dump, so a document without it keeps its
    provenance digest.
    """

    device: JaxDevice
    device_index: Annotated[int, Field(strict=True, ge=0)] | None = None

    @model_serializer(mode="wrap")
    def omit_absent_device_index(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent ``device_index`` out of dumps."""
        data: Any = handler(self)
        if isinstance(data, dict) and self.device_index is None:
            cast(dict[str, Any], data).pop("device_index", None)
        return cast(Any, data)


class ExecutionConfig(StrictFrozenModel, frozen=True):
    """Declared execution strategy; no backend construction occurs here."""

    backend: Literal["auto", "numpy", "jax", "dask"] = "numpy"
    precision: PrecisionInput = Field(
        default_factory=lambda: PrecisionInput(preset="double")
    )
    #: The accepted values here are exactly the simulator registry keys, which
    #: are ``{"rime", "mmode"}``.
    simulator: Literal["rime", "mmode"] = "rime"
    #: Required with ``simulator='mmode'`` and forbidden with ``rime``.  An
    #: absent or default block never changes a direct run.
    mmode: MModeExecutionConfig | None = None
    offline: bool = False
    sky_loading: SkyLoadingConfig = Field(default_factory=SkyLoadingConfig)
    solver: SolverExecutionConfig = Field(default_factory=SolverExecutionConfig)
    #: Required with ``backend='dask'`` and forbidden with any other backend.
    #: ``None`` stays out of every dump, so a document without it keeps its
    #: provenance digest.
    dask: DaskExecutionConfig | None = None
    #: Required with ``backend='jax'`` and forbidden with any other backend.
    #: ``None`` stays out of every dump, so a document without it keeps its
    #: provenance digest.
    jax: JaxExecutionConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_dask(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave absent ``execution.dask`` and ``execution.jax`` blocks out of dumps."""
        data: Any = handler(self)
        if isinstance(data, dict):
            if self.dask is None:
                cast(dict[str, Any], data).pop("dask", None)
            if self.jax is None:
                cast(dict[str, Any], data).pop("jax", None)
        return cast(Any, data)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_worker_field(cls, value: Any) -> Any:
        fields = _document_mapping(value)
        if fields is not None and "n_workers" in fields:
            raise ValueError(_REMOVED_EXECUTION_N_WORKERS_GUIDANCE)
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_removed_numba_backend(cls, value: Any) -> Any:
        """Name the removed backend explicitly instead of listing literals.

        Without this the strict literal set would reject ``numba`` with a
        generic Pydantic enumeration error that never mentions ``dask``.
        """
        fields = _document_mapping(value)
        if fields is not None and fields.get("backend") == "numba":
            raise ValueError(_REMOVED_EXECUTION_NUMBA_BACKEND_GUIDANCE)
        return value

    @field_serializer("precision")
    def serialize_precision(self, value: PrecisionInput, info: Any) -> dict[str, Any]:
        if value.preset is not None and not value.has_preset_custom_contradiction:
            return {"preset": value.preset}
        return value.model_dump(mode=info.mode)


class CliWorkflowConfig(StrictFrozenModel, frozen=True):
    """CLI-only workflow policy kept out of scientific runtime state."""

    output_dir: Path = Path("output")
    run_subdir: str | None = None
    result_filename: str = "visibilities"
    result_format: ResultFormat = ResultFormat.HDF5
    save_results: bool = False
    collision_policy: Literal["error", "replace", "suffix", "prompt"] = "error"
    plot_results: bool = False
    open_plots_in_browser: bool = False
    plotting_backend: Literal["bokeh", "matplotlib"] = "bokeh"
    save_log: bool = False
    visibility_phase_unit: Literal["radians", "degrees"] = "radians"
    #: Measurement Set and UVFITS export convention: ``sum`` stores the
    #: visibilities as computed (Stokes I = XX + YY) and ``avg`` stores every
    #: correlation multiplied by exactly 2 (Stokes I = (XX + YY) / 2).
    #: Required when ``result_format`` is ``ms`` or ``uvfits`` and results are
    #: saved; refused for any other result format.
    export_pol_convention: Literal["sum", "avg"] | None = None
    #: Measurement Set and UVFITS label order of linear feeds: ``x_east``
    #: writes the feed RadioSim calls X as the file's x, ``x_north`` its Y
    #: (XX/YY and XY/YX swapped, the IAU order).  Required when
    #: ``result_format`` is ``ms`` or ``uvfits``, results are saved and the
    #: output feeds are linear; refused for circular feeds and any other
    #: result format.
    export_feed_label_order: Literal["x_east", "x_north"] | None = None
    #: UVFITS export choice: ``keep`` the antenna numbers or ``add_one`` to
    #: each.  Required when ``result_format`` is ``uvfits`` and the numbers
    #: include 0; refused for any other result format.
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None = None
    #: UVFITS export precision, ``float32`` or ``float64``.  Required when
    #: ``result_format`` is ``uvfits`` and the output precision is ``float64``;
    #: refused for any other result format.
    uvfits_precision: Literal["float32", "float64"] | None = None

    @model_validator(mode="after")
    def refuse_uvfits_choices_for_other_formats(self) -> Self:
        for name in ("export_pol_convention", "export_feed_label_order"):
            if getattr(self, name) is not None and self.result_format not in (
                ResultFormat.MS,
                ResultFormat.UVFITS,
            ):
                raise ValueError(
                    f"workflow.{name} applies to result_format ms or "
                    f"uvfits only, not {self.result_format.value}"
                )
        if self.result_format is not ResultFormat.UVFITS:
            for name in ("uvfits_antenna_numbers", "uvfits_precision"):
                if getattr(self, name) is not None:
                    raise ValueError(
                        f"workflow.{name} applies to result_format uvfits only, "
                        f"not {self.result_format.value}"
                    )
        return self

    @model_serializer(mode="wrap")
    def omit_unset_uvfits_choices(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # A document that states neither keeps its configuration snapshot.
        dumped = cast(dict[str, Any], handler(self))
        for name in (
            "export_pol_convention",
            "export_feed_label_order",
            "uvfits_antenna_numbers",
            "uvfits_precision",
        ):
            if getattr(self, name) is None:
                dumped.pop(name, None)
        return dumped

    @model_validator(mode="before")
    @classmethod
    def reject_removed_output_policy(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        mapping = cast(Mapping[str, object], value)
        guidance = {
            "overwrite": (
                "workflow.overwrite: removed before v1.0; use workflow.collision_policy"
            ),
            "skip_overwrite_confirmation": (
                "workflow.skip_overwrite_confirmation: removed before v1.0; "
                "use collision_policy=replace"
            ),
            "prompt_for_output_suffix": (
                "workflow.prompt_for_output_suffix: removed before v1.0; "
                "use collision_policy=suffix"
            ),
            "angle_unit": (
                "workflow.angle_unit: removed before v1.0; "
                "use workflow.visibility_phase_unit"
            ),
            "sky_model_frequency_hz": (
                "workflow.sky_model_frequency_hz: removed before v1.0; "
                "no sky renderer consumes it"
            ),
        }
        for field_name in (
            "overwrite",
            "skip_overwrite_confirmation",
            "prompt_for_output_suffix",
            "angle_unit",
            "sky_model_frequency_hz",
        ):
            if field_name in mapping:
                raise ValueError(guidance[field_name])
        if mapping.get("result_format") == "json":
            raise ValueError(
                "workflow.result_format=json: removed before v1.0; "
                "use summary_json or hdf5"
            )
        return mapping

    @field_validator("run_subdir")
    @classmethod
    def validate_run_subdir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = _nonblank(value, field_name="run_subdir")
        if value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("run_subdir must be one safe path component")
        if Path(value).is_absolute():
            raise ValueError("run_subdir must be one safe path component")
        return value

    @field_validator("result_filename")
    @classmethod
    def validate_result_filename(cls, value: str) -> str:
        value = _nonblank(value, field_name="result_filename")
        if value in {".", ".."} or "/" in value or "\\" in value or Path(value).suffix:
            raise ValueError("result_filename must be a safe filename stem")
        return value


from radiosim.io.beam_config import (  # noqa: E402, I001
    AnalyticBeamChoiceConfig,
    AnalyticBeamsConfig,
    AnalyticalIlluminationBeamModelConfig,
    AperturePhysicsConfig,
    BeamPointingConfig,
    BeamsConfig as _BeamsConfig,
    BeamSquintConfig,
    BeamSurfaceErrorConfig,
    CircularApertureBeamModelConfig,
    EllipticalApertureBeamModelConfig,
    MixedBeamsConfig,
    NumericalIlluminationBeamModelConfig,
    OffsetDualReflectorBeamModelConfig,
    PerAntennaFITSBeamsConfig,
    PointingOffsetConfig,
    RectangularApertureBeamModelConfig,
    SharedFITSBeamsConfig,
    ShortDipoleBeamModelConfig,
    SquintRecordConfig,
    SurfaceErrorConfig,
)
from radiosim.io.instrument_config import (  # noqa: E402
    BaselineSelectionConfig,
    InstrumentConfig,
    InstrumentLocationConfig,
    KnownTelescopeSourceConfig,
    LayoutFileSourceConfig,
)
from radiosim.io.jones_config import (  # noqa: E402
    BandpassTermConfig,
    BaselineErrorTermConfig,
    CableReflectionTermConfig,
    CrosshandTermConfig,
    DelayTermConfig,
    GainTermConfig,
    IonosphereTermConfig,
    JonesConfig,
    LeakageTermConfig,
    SmearingTermConfig,
    TroposphereTermConfig,
)
from radiosim.io.noise_config import (  # noqa: E402
    NoiseConfig,
    ReceiverConfig,
    ReceiverTableConfig,
)
from radiosim.io.receptor_config import (  # noqa: E402
    ReceptorDefinitionConfig,
    ReceptorsConfig,
)

_REMOVED_BEAM_FIELD_GUIDANCE: dict[str, str] = {
    "beam_mode": (
        "Use beams.mode=analytic, shared_fits, per_antenna_fits, or mixed and "
        "select the corresponding complete tagged shape."
    ),
    "per_antenna": (
        "Use beams.mode=per_antenna_fits with beams.assignments[].antenna and "
        "beams.assignments[].beam."
    ),
    "beam_file": (
        "Use beams.mode=shared_fits with beams.beam.kind=fits and beams.beam.path, "
        "or beams.assignments[].beam.path."
    ),
    "antenna_beam_map": (
        "Use ordered beams.assignments[] entries with tagged .antenna and .beam values."
    ),
    "beam_za_max_deg": (
        "Full visible-hemisphere coverage is required; beams.model has no "
        "partial angular-read field."
    ),
    "beam_za_buffer_deg": (
        "Full angular axes are loaded; beams.model has no ZA buffer field."
    ),
    "beam_freq_buffer_hz": (
        "The full frequency axis is loaded; beams.beam has no frequency buffer field."
    ),
    "beam_peak_normalize": (
        "Use beams.beam.normalization=peak as a BeamFITS file requirement; runtime "
        "normalization is not performed."
    ),
    "beam_interp_function": (
        "Use beams.beam.angular_interpolation=bilinear or bicubic and "
        "beams.beam.frequency_interpolation=cubic or linear."
    ),
    "aperture_shape": (
        "Use beams.mode=analytic and beams.model.kind=circular_aperture, "
        "rectangular_aperture, or elliptical_aperture."
    ),
    "taper": (
        "Use beams.model.taper.kind for circular_aperture or "
        "beams.model.taper_profile.kind for analytical_illumination; the old "
        "implementation ignored this value; select an active model."
    ),
    "edge_taper_dB": (
        "Use beams.model.taper.edge_taper_db on Gaussian, parabolic, or "
        "parabolic-squared direct circular tapers; the old implementation ignored "
        "this value; select an active model."
    ),
    "feed_model": (
        "Use beams.model.kind=analytical_illumination or numerical_illumination "
        "and beams.model.illumination.kind."
    ),
    "feed_computation": (
        "Use beams.model.kind=analytical_illumination or numerical_illumination; "
        "the old implementation ignored this value; select an active model."
    ),
    "feed_params": (
        "Use typed beams.model.illumination.focal_ratio and the selected q, "
        "b_over_lambda, or height_wavelengths field; the old implementation "
        "ignored this value; select an active model."
    ),
    "reflector_type": (
        "Use beams.model.reflector.kind only under analytical_illumination or "
        "numerical_illumination; the old implementation ignored this value; select "
        "an active model."
    ),
    "magnification": (
        "Use beams.model.reflector.kind=cassegrain with "
        "beams.model.reflector.magnification greater than 1; the old implementation "
        "ignored this value; select an active model."
    ),
    "aperture_params": (
        "Use beams.model.north_length_m/east_length_m for rectangular_aperture or "
        "north_diameter_m/east_diameter_m for elliptical_aperture; the old "
        "implementation ignored this value; select an active model."
    ),
    "use_beam_file": "Use beams.mode=shared_fits and beams.beam.path.",
    "use_different_beams": (
        "Use beams.mode=per_antenna_fits or mixed with beams.assignments[]."
    ),
    "beam_file_path": "Use beams.beam.path or beams.assignments[].beam.path.",
    "beam_files": "Use ordered beams.assignments[].beam tagged FITS sources.",
    "beams_per_antenna": (
        "Use ordered beams.assignments[].antenna and beams.assignments[].beam."
    ),
    "default_beam_id": (
        "There is no default assignment; use a complete beams.assignments[] list."
    ),
    "beam_freq_interp": "Use beams.beam.frequency_interpolation=cubic or linear.",
    "beam_freq_buffer_mhz": (
        "The full frequency axis is loaded; beams.beam has no frequency buffer field."
    ),
    "all_beam_response": "Use beams.mode and its complete tagged model or source.",
    "beam_assignment": "Use ordered beams.assignments[] tagged entries.",
}


def _legacy_beam_fields(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Mapping):
        return ()
    beams = cast(Mapping[str, object], value).get("beams")
    if not isinstance(beams, Mapping):
        return ()
    authored = set(cast(Mapping[str, object], beams))
    return tuple(sorted(authored & set(_REMOVED_BEAM_FIELD_GUIDANCE)))


def _legacy_beam_error_text(fields: Sequence[str]) -> str:
    return "\n".join(
        f"beams.{field}: removed; {_REMOVED_BEAM_FIELD_GUIDANCE[field]}"
        for field in fields
    )


class RadioSimConfig(StrictFrozenModel, frozen=True):
    """Complete strict and deeply immutable user-authored document."""

    instrument: InstrumentConfig
    beams: _BeamsConfig = Field(default_factory=AnalyticBeamsConfig)
    baseline_selection: BaselineSelectionConfig = Field(
        default_factory=BaselineSelectionConfig
    )
    receptors: ReceptorsConfig = Field(default_factory=ReceptorsConfig)
    #: The Jones-term section.  ``None`` -- not an empty model -- is the
    #: default, because an absent section and a present-but-empty one are
    #: different statements: the first selects the current empty optional-term
    #: inventory, and the second is rejected.  Always-present beam,
    #: receptor, reporting-basis, and geometric factors still apply.  A
    #: ``default_factory`` would collapse the two.
    jones: JonesConfig | None = None
    #: The thermal-noise section.  ``None`` means the run adds no noise; there
    #: is no ``enabled: false``, the same rule as ``jones:``.
    noise: NoiseConfig | None = None
    sky_model: SkyModelConfig
    obs_time: ObsTimeInput
    obs_frequency: ObsFrequencyConfig
    visibility: VisibilityConfig = Field(default_factory=VisibilityConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    workflow: CliWorkflowConfig = Field(default_factory=CliWorkflowConfig)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_beam_fields(cls, value: Any) -> Any:
        fields = _legacy_beam_fields(value)
        if fields:
            raise ValueError(_legacy_beam_error_text(fields))
        return value

    @model_serializer(mode="wrap")
    def omit_absent_noise(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent ``noise:`` section out of every dump.

        The input snapshot is part of the configuration provenance, so a
        document without noise must dump exactly as it did before the section
        existed; ``noise: null`` would change its ``provenance_sha256``.
        """
        data = handler(self)
        if self.noise is not None:
            return data
        if isinstance(data, dict):
            dumped = cast(dict[str, Any], data)
            _ = dumped.pop("noise", None)
            return dumped
        return data

    @field_validator("beams")
    @classmethod
    def require_exact_beams_model(cls, value: _BeamsConfig) -> _BeamsConfig:
        if type(value) not in (
            AnalyticBeamsConfig,
            SharedFITSBeamsConfig,
            PerAntennaFITSBeamsConfig,
            MixedBeamsConfig,
        ):
            raise ValueError("beams must be an exact beam mode model")
        return value


def _provenance_semantic_issues(
    provenance: SkyProvenanceInput | None,
    path: str,
) -> list[ConfigIssue]:
    if provenance is None:
        return []
    issues: list[ConfigIssue] = []
    completeness = provenance.flux_completeness_jy
    if completeness is not None:
        if completeness[0] < 0.0 or completeness[0] > completeness[1]:
            issues.append(
                ConfigIssue(
                    f"{path}.flux_completeness_jy",
                    "invalid_flux_completeness_range",
                    "must satisfy 0 <= minimum <= maximum",
                )
            )
        if provenance.flux_completeness_freq_hz is None:
            issues.append(
                ConfigIssue(
                    f"{path}.flux_completeness_freq_hz",
                    "missing_flux_completeness_frequency",
                    "is required when flux_completeness_jy is present",
                )
            )
    angular = provenance.angular_resolution_rad
    if angular is not None and not (0.0 <= angular[0] <= angular[1] <= math.pi):
        issues.append(
            ConfigIssue(
                f"{path}.angular_resolution_rad",
                "invalid_angular_resolution_range",
                "must satisfy 0 <= minimum <= maximum <= pi",
            )
        )
    threshold = provenance.source_subtraction_threshold_jy
    has_cut = provenance.source_subtraction in (
        SourceSubtractionStatus.ABOVE_THRESHOLD,
        SourceSubtractionStatus.INCOMPLETE,
    )
    status = provenance.source_subtraction.value
    if has_cut and threshold is None:
        issues.append(
            ConfigIssue(
                f"{path}.source_subtraction_threshold_jy",
                "missing_subtraction_threshold",
                f"is required for source_subtraction={status!r}",
            )
        )
    if has_cut and provenance.source_subtraction_gate_mode is None:
        issues.append(
            ConfigIssue(
                f"{path}.source_subtraction_gate_mode",
                "missing_subtraction_gate_mode",
                f"is required for source_subtraction={status!r}: 'reference' (one "
                "decision per source at source_subtraction_freq_hz for every "
                "channel) or 'per_channel' (a separate decision in every channel)",
            )
        )
    if not has_cut and provenance.source_subtraction_gate_mode is not None:
        issues.append(
            ConfigIssue(
                f"{path}.source_subtraction_gate_mode",
                "subtraction_gate_mode_contradiction",
                f"must not be set for source_subtraction={status!r}",
            )
        )
    if threshold is not None and provenance.source_subtraction_freq_hz is None:
        issues.append(
            ConfigIssue(
                f"{path}.source_subtraction_freq_hz",
                "missing_subtraction_frequency",
                "is required when source_subtraction_threshold_jy is present",
            )
        )
    if (
        threshold is not None
        and provenance.source_subtraction == SourceSubtractionStatus.NONE
    ):
        issues.append(
            ConfigIssue(
                f"{path}.source_subtraction",
                "subtraction_threshold_contradiction",
                "cannot be 'none' when a subtraction threshold is present",
            )
        )
    footprint = provenance.coverage_footprint
    if footprint is not None:
        fraction = len(footprint.hpx_inds) / (12 * footprint.nside**2)
        implied = (
            SkyCoverage.FULL_SKY
            if math.isclose(fraction, 1.0)
            else SkyCoverage.PARTIAL_SKY
        )
        if provenance.sky_coverage not in {SkyCoverage.UNKNOWN, implied}:
            issues.append(
                ConfigIssue(
                    f"{path}.sky_coverage",
                    "footprint_coverage_contradiction",
                    f"coverage_footprint implies {implied.value!r}",
                )
            )
        if provenance.coverage_fraction is not None and not math.isclose(
            provenance.coverage_fraction, fraction
        ):
            issues.append(
                ConfigIssue(
                    f"{path}.coverage_fraction",
                    "footprint_fraction_contradiction",
                    "is inconsistent with coverage_footprint",
                )
            )
    return issues


_APERTURE_PHYSICS_PATH = "beams.aperture_physics"
_ZERNIKE_MAX_RADIAL_ORDER = 32
_RESERVED_ZERNIKE_MODES = frozenset({(0, 0), (1, -1), (1, 1)})

#: The two feature labels, rendered verbatim into the exact messages.
_APERTURE_FEATURE = "aperture physics"
_DIAGNOSTIC_FEATURE = "Ruze power diagnostic"

_SUPPORTED_DIRECT_TAPERS = frozenset({"uniform", "parabolic", "parabolic_squared"})
_SUPPORTED_DERIVED_TAPERS = frozenset({"parabolic", "parabolic_squared"})
_DIAGNOSTIC_PRECISION_LEVELS = frozenset({"float32", "float64"})

_UNSUPPORTED_PRECISION_MESSAGE = (
    "Ruze power diagnostics support only float32/complex64 and "
    "float64/complex128 beam precision."
)
_UNSUPPORTED_OBSTRUCTION_MESSAGE = (
    "Ruze power diagnostics v1 require an unobstructed pupil; the "
    "resolved aperture physics declares a blockage."
)


def _unsupported_issue(path: str, code: str, message: str) -> ConfigIssue:
    return ConfigIssue(
        path,
        code,
        message,
        None,
        stage="unsupported",
        category="unsupported",
    )


def _stage1_profile_message(
    feature: str,
    model_kind: str,
    taper_kind: str | None,
) -> str:
    """The exact unsupported-profile message."""
    return (
        f"The {feature} requires a canonical circular pupil; resolved model "
        f"{model_kind!r} with taper {taper_kind!r} has no supported v1 profile."
    )


def _stage1_family_message(feature: str, model_kind: str) -> str:
    """The exact unsupported-family message."""
    return f"The {feature} does not support resolved beam family {model_kind!r}."


@dataclass(frozen=True, slots=True)
class _Stage1Pupil:
    """The resolved beam family and pupil profile one aperture-physics feature sees."""

    model_kind: str
    taper_kind: str | None
    family_supported: bool
    profile_supported: bool


def _stage1_pupil(beams: _BeamsConfig) -> _Stage1Pupil:
    """Classify the resolved beam family and pupil against the supported-profile table.

    Only ``circular_aperture`` with a uniform/parabolic/parabolic-squared taper
    and ``analytical_illumination`` with a parabolic or parabolic-squared taper
    profile have an exact compact aperture-plane profile in v1.  The direct and
    derived Gaussian shortcut does not uniquely specify a compact disk pupil,
    the direct cosine shortcut declares no radial-pupil inverse, and the
    numerical illumination response is a converged numerical Hankel transform
    of the illumination formula, not a retained pupil profile.
    """
    model: object
    if isinstance(beams, (SharedFITSBeamsConfig, PerAntennaFITSBeamsConfig)):
        return _Stage1Pupil("fits", None, False, False)
    if isinstance(beams, MixedBeamsConfig):
        if any(
            not isinstance(assignment.beam, AnalyticBeamChoiceConfig)
            for assignment in beams.assignments
        ):
            return _Stage1Pupil("fits", None, False, False)
        model = beams.analytic_model
    else:
        model = beams.model
    # The closing test reads an unnarrowed alias, so the guard below stays checked.
    subject: object = cast(object, model)
    if isinstance(model, CircularApertureBeamModelConfig):
        taper = model.taper.kind
        return _Stage1Pupil(
            "circular_aperture",
            taper,
            True,
            taper in _SUPPORTED_DIRECT_TAPERS,
        )
    if isinstance(model, AnalyticalIlluminationBeamModelConfig):
        taper = model.taper_profile.kind
        return _Stage1Pupil(
            "analytical_illumination",
            taper,
            True,
            taper in _SUPPORTED_DERIVED_TAPERS,
        )
    if isinstance(model, NumericalIlluminationBeamModelConfig):
        return _Stage1Pupil("numerical_illumination", None, True, False)
    if isinstance(model, RectangularApertureBeamModelConfig):
        return _Stage1Pupil("rectangular_aperture", None, False, False)
    if isinstance(model, EllipticalApertureBeamModelConfig):
        return _Stage1Pupil("elliptical_aperture", None, False, False)
    if isinstance(model, ShortDipoleBeamModelConfig):
        return _Stage1Pupil("short_dipole", None, False, False)
    if isinstance(subject, OffsetDualReflectorBeamModelConfig):
        return _Stage1Pupil("offset_dual_reflector", None, False, False)
    raise TypeError(f"unsupported analytic beam model {type(model).__name__}")


def _authored_diagnostic_paths(beams: _BeamsConfig) -> tuple[str, ...]:
    """Return every authored diagnostic path, default then ascending index.

    This visit order is fixed, so the first rejection recorded in
    evidence is the same on every run.
    """
    surface_error = beams.surface_error
    if surface_error is None:
        return ()
    paths: list[str] = []
    if (
        surface_error.default is not None
        and surface_error.default.error_beam_diagnostic is not None
    ):
        paths.append("beams.surface_error.default.error_beam_diagnostic")
    for index, entry in enumerate(surface_error.per_antenna):
        if entry.error_beam_diagnostic is not None:
            paths.append(
                f"beams.surface_error.per_antenna[{index}].error_beam_diagnostic"
            )
    return tuple(paths)


def _blockage_semantic_issues(aperture: AperturePhysicsConfig) -> list[ConfigIssue]:
    blockage = aperture.blockage
    if blockage is None:
        return []
    base = f"{_APERTURE_PHYSICS_PATH}.blockage"
    issues: list[ConfigIssue] = []
    if not 0.0 < blockage.central_diameter_ratio < 1.0:
        issues.append(
            ConfigIssue(
                f"{base}.central_diameter_ratio",
                "beam.aperture_physics.blockage_ratio_domain",
                "must satisfy 0 < central_diameter_ratio < 1",
            )
        )
    seen_angles: dict[float, int] = {}
    for index, leg in enumerate(blockage.support_legs):
        leg_path = f"{base}.support_legs[{index}]"
        if leg.width_m <= 0.0:
            issues.append(
                ConfigIssue(
                    f"{leg_path}.width_m",
                    "beam.aperture_physics.support_leg_width_domain",
                    "must be a positive finite physical strip width in metres",
                )
            )
        if not -180.0 < leg.position_angle_deg <= 180.0:
            issues.append(
                ConfigIssue(
                    f"{leg_path}.position_angle_deg",
                    "beam.aperture_physics.support_leg_angle_domain",
                    "must lie in the canonical interval (-180, 180]",
                )
            )
        elif leg.position_angle_deg in seen_angles:
            issues.append(
                ConfigIssue(
                    f"{leg_path}.position_angle_deg",
                    "beam.aperture_physics.support_leg_duplicate",
                    "duplicates the resolved angle already authored at index "
                    f"{seen_angles[leg.position_angle_deg]}",
                )
            )
        else:
            seen_angles[leg.position_angle_deg] = index
    return issues


def _zernike_semantic_issues(aperture: AperturePhysicsConfig) -> list[ConfigIssue]:
    zernike = aperture.zernike_surface
    if zernike is None:
        return []
    base = f"{_APERTURE_PHYSICS_PATH}.zernike_surface"
    issues: list[ConfigIssue] = []
    seen: dict[tuple[int, int], int] = {}
    for index, mode in enumerate(zernike.modes):
        mode_path = f"{base}.modes[{index}]"
        pair = (mode.n, mode.m)
        if (
            not 0 <= mode.n <= _ZERNIKE_MAX_RADIAL_ORDER
            or abs(mode.m) > mode.n
            or (mode.n - abs(mode.m)) % 2 != 0
        ):
            issues.append(
                ConfigIssue(
                    mode_path,
                    "beam.aperture_physics.zernike_mode_domain",
                    "must satisfy 0 <= n <= 32, |m| <= n, and n - |m| even",
                )
            )
        elif pair in _RESERVED_ZERNIKE_MODES:
            issues.append(
                ConfigIssue(
                    mode_path,
                    "beam.aperture_physics.zernike_mode_reserved",
                    "piston (0, 0) and tip/tilt (1, -1) and (1, 1) are already "
                    "owned by instrumental delay and deterministic pointing",
                )
            )
        elif pair in seen:
            issues.append(
                ConfigIssue(
                    mode_path,
                    "beam.aperture_physics.zernike_mode_duplicate",
                    f"duplicates the (n, m) pair already authored at index "
                    f"{seen[pair]}",
                )
            )
        else:
            seen[pair] = index
    if not any(mode.surface_height_coefficient_m != 0.0 for mode in zernike.modes):
        issues.append(
            ConfigIssue(
                base,
                "beam.aperture_physics.zernike_identity",
                "every authored coefficient is zero, so the block is an exact "
                "identity; remove it, or give at least one mode a non-zero "
                "surface_height_coefficient_m",
            )
        )
    return issues


def _stage1_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Collect the identity, domain, duplicate, and cross-field rows.

    Every explicitly present block must resolve to a
    real effect, and exact identity blocks are rejected rather than accepted and
    discarded.
    """
    beams = config.beams
    issues: list[ConfigIssue] = []
    aperture = beams.aperture_physics
    if aperture is not None:
        if aperture.blockage is None and aperture.zernike_surface is None:
            issues.append(
                ConfigIssue(
                    _APERTURE_PHYSICS_PATH,
                    "beam.aperture_physics.identity_block",
                    "requires at least one effective blockage or "
                    "zernike_surface child; an aperture block with neither has "
                    "no effect",
                )
            )
        issues.extend(_blockage_semantic_issues(aperture))
        issues.extend(_zernike_semantic_issues(aperture))

    surface_error = beams.surface_error
    if surface_error is not None:
        obstructed = aperture is not None and aperture.blockage is not None
        entries: list[tuple[str, SurfaceErrorConfig | Any]] = []
        if surface_error.default is not None:
            entries.append(("beams.surface_error.default", surface_error.default))
        for index, entry in enumerate(surface_error.per_antenna):
            entries.append((f"beams.surface_error.per_antenna[{index}]", entry))
        for base, entry in entries:
            diagnostic = entry.error_beam_diagnostic
            if diagnostic is None:
                continue
            path = f"{base}.error_beam_diagnostic"
            if obstructed:
                # Within one diagnostic path the obstruction
                # rejection runs before the missing-RMS one, so the path is not
                # also reported as missing a surface error it will never use.
                continue
            if diagnostic.correlation_length_m <= 0.0:
                issues.append(
                    ConfigIssue(
                        f"{path}.correlation_length_m",
                        "beam.ruze_power_diagnostic.correlation_length_domain",
                        "must be a positive finite one-over-e correlation "
                        "length in metres",
                    )
                )
            if entry.rms_surface_error_m <= 0.0:
                issues.append(
                    ConfigIssue(
                        path,
                        "beam.ruze_power_diagnostic.missing_surface_error",
                        "requires a positive rms_surface_error_m on the same "
                        "record; the diagnostic describes the residual random "
                        "surface, not a surface it invents",
                    )
                )
    return issues


_SQUINT_PATH = "beams.squint"

#: The exact identity message.
_SQUINT_IDENTITY_MESSAGE = (
    "A beams.squint block must carry a default record or at least one "
    "per-antenna record."
)


def _squint_unsupported_family_message(mode: str) -> str:
    """The exact unsupported-beams-mode message."""
    return (
        "Beam squint supports only the analytic beams mode; resolved "
        f"beams mode is {mode!r}."
    )


def _authored_squint_records(
    squint: BeamSquintConfig,
) -> tuple[tuple[str, Any], ...]:
    """Return every authored record with its path, default then ascending index.

    This visit order is fixed, so the first rejection recorded in
    evidence is the same on every run.
    """
    records: list[tuple[str, Any]] = []
    if squint.default is not None:
        records.append((f"{_SQUINT_PATH}.default", squint.default))
    for index, entry in enumerate(squint.per_antenna):
        records.append((f"{_SQUINT_PATH}.per_antenna[{index}]", entry))
    return tuple(records)


def _stage2_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Collect the squint identity and value-domain rows.

    Every code, path, and message below is frozen.  The
    identity check precedes the value-domain checks, the value-domain checks
    visit the ``default`` record and then ascending ``per_antenna`` indices, and
    each record's fields are visited in the declared field order.
    """
    squint = config.beams.squint
    if squint is None:
        return []
    if squint.default is None and not squint.per_antenna:
        return [
            ConfigIssue(
                _SQUINT_PATH,
                "beam.squint.identity_block",
                _SQUINT_IDENTITY_MESSAGE,
            )
        ]

    issues: list[ConfigIssue] = []
    for base, record in _authored_squint_records(squint):
        reference_frequency_hz = record.reference_frequency_hz
        if not reference_frequency_hz > 0.0:
            issues.append(
                ConfigIssue(
                    f"{base}.reference_frequency_hz",
                    "beam.squint.reference_frequency_domain",
                    "squint reference_frequency_hz must be a positive finite "
                    f"frequency in Hz; resolved {reference_frequency_hz!r}.",
                )
            )
        offset_deg = record.per_feed_offset_deg_at_reference
        if not 0.0 < offset_deg < 90.0:
            issues.append(
                ConfigIssue(
                    f"{base}.per_feed_offset_deg_at_reference",
                    "beam.squint.offset_domain",
                    "squint per_feed_offset_deg_at_reference must lie in the "
                    f"open interval (0, 90); resolved {offset_deg!r}.",
                )
            )
        mechanical_deg = record.mechanical_feed_position_angle_deg
        if not -180.0 < mechanical_deg <= 180.0:
            # The authored value is required in the canonical
            # interval and is never wrapped for the author.
            issues.append(
                ConfigIssue(
                    f"{base}.mechanical_feed_position_angle_deg",
                    "beam.squint.mechanical_angle_domain",
                    "squint mechanical_feed_position_angle_deg must lie in "
                    f"(-180, 180]; resolved {mechanical_deg!r}.",
                )
            )
        expected = _SQUINT_CONVENTION_BY_FEED[record.positive_native_feed]
        if record.convention != expected:
            # Circular hands squint under the Uson-Cotton law (I into V);
            # linear X/Y feeds under the differential-pointing model (I into
            # Q, no V).  The label states which effect the record models.
            issues.append(
                ConfigIssue(
                    f"{base}.convention",
                    "beam.squint.convention_feed",
                    f"squint convention {record.convention!r} does not apply to "
                    f"positive_native_feed {record.positive_native_feed!r}; "
                    f"{_SQUINT_FEED_FAMILY[expected]} feeds squint under "
                    f"{expected!r}.",
                )
            )
    return issues


#: The convention literal each native feed label belongs to.
_SQUINT_CONVENTION_BY_FEED: dict[str, str] = {
    "r": "cotton_uson_exact_v1",
    "l": "cotton_uson_exact_v1",
    "x": "differential_pointing_exact_v1",
    "y": "differential_pointing_exact_v1",
}
_SQUINT_FEED_FAMILY: dict[str, str] = {
    "cotton_uson_exact_v1": "circular (r, l)",
    "differential_pointing_exact_v1": "linear (x, y)",
}


def _uses_short_dipole(beams: _BeamsConfig) -> bool:
    """Whether any antenna can resolve to the analytic ``short_dipole`` model."""
    if isinstance(beams, AnalyticBeamsConfig):
        return isinstance(beams.model, ShortDipoleBeamModelConfig)
    if isinstance(beams, MixedBeamsConfig):
        return isinstance(beams.analytic_model, ShortDipoleBeamModelConfig) and any(
            isinstance(assignment.beam, AnalyticBeamChoiceConfig)
            for assignment in beams.assignments
        )
    return False


def _short_dipole_unsupported_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Reject the reflector features a short dipole cannot carry.

    Squint displaces a dish's beam by an off-axis feed, and a surface error
    is a reflector's; neither exists for a bare dipole.  ``aperture_physics``
    and the Ruze diagnostic are refused by the pupil-family rule.
    """
    beams = config.beams
    if not _uses_short_dipole(beams):
        return []
    issues: list[ConfigIssue] = []
    for path, present in (
        # Squint outside the analytic mode is already refused by family.
        (
            _SQUINT_PATH,
            beams.squint is not None and isinstance(beams, AnalyticBeamsConfig),
        ),
        ("beams.surface_error", beams.surface_error is not None),
    ):
        if present:
            issues.append(
                _unsupported_issue(
                    path,
                    "beam.short_dipole.unsupported_feature",
                    f"{path} is a reflector feature; the analytic 'short_dipole' "
                    "beam is a bare crossed dipole pair and does not support it.",
                )
            )
    return issues


def _stage2_unsupported_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Collect the one unsupported beams-family row.

    Squint v1 accepts ``beams.squint`` only when the resolved beams mode is
    ``analytic``: a measured file's pattern may already contain the physical
    feed displacement, and the scalar accepted subset provides no metadata by
    which RadioSim could prove it does not.  The rejection is on the resolved
    *mode*, so ``mixed`` is rejected even when every authored assignment happens
    to be analytic, and it runs with no antenna-reference matching.
    """
    beams = config.beams
    dipole = _short_dipole_unsupported_issues(config)
    if beams.squint is None or isinstance(beams, AnalyticBeamsConfig):
        return dipole
    return [
        _unsupported_issue(
            _SQUINT_PATH,
            "beam.squint.unsupported_beam_family",
            _squint_unsupported_family_message(beams.mode),
        ),
        *dipole,
    ]


def _resolved_beam_precision(config: RadioSimConfig) -> str:
    """Return the beam evaluation precision level for the document.

    The beam is evaluated at the compute precision (``default``).
    """
    precision = config.execution.precision
    try:
        return str(precision.to_precision_config().default)
    except (TypeError, ValueError):  # pragma: no cover - preset contradiction
        return str(precision.default)


def _stage1_unsupported_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Collect the unsupported pupil, family, and precision rows.

    The ordering is fixed: aperture-owned family/profile checks run
    before any diagnostic check, family precedes profile, profile precedes
    diagnostic precision, diagnostic paths are visited default-then-ascending,
    and a diagnostic issue already owned by the explicit aperture feature is
    suppressed.
    """
    beams = config.beams
    aperture = beams.aperture_physics
    diagnostic_paths = _authored_diagnostic_paths(beams)
    if aperture is None and not diagnostic_paths:
        # No existing beam with both features absent is
        # re-resolved or changed.
        return []

    pupil = _stage1_pupil(beams)
    issues: list[ConfigIssue] = []
    if aperture is not None:
        if not pupil.family_supported:
            issues.append(
                _unsupported_issue(
                    _APERTURE_PHYSICS_PATH,
                    "beam.aperture_physics.unsupported_beam_family",
                    _stage1_family_message(_APERTURE_FEATURE, pupil.model_kind),
                )
            )
        elif not pupil.profile_supported:
            issues.append(
                _unsupported_issue(
                    _APERTURE_PHYSICS_PATH,
                    "beam.aperture_physics.unsupported_pupil_profile",
                    _stage1_profile_message(
                        _APERTURE_FEATURE,
                        pupil.model_kind,
                        pupil.taper_kind,
                    ),
                )
            )
        if issues:
            return issues

    beam_precision = _resolved_beam_precision(config)
    obstructed = aperture is not None and aperture.blockage is not None
    for path in diagnostic_paths:
        if not pupil.family_supported:
            issues.append(
                _unsupported_issue(
                    path,
                    "beam.ruze_power_diagnostic.unsupported_beam_family",
                    _stage1_family_message(_DIAGNOSTIC_FEATURE, pupil.model_kind),
                )
            )
        elif not pupil.profile_supported:
            issues.append(
                _unsupported_issue(
                    path,
                    "beam.ruze_power_diagnostic.unsupported_pupil_profile",
                    _stage1_profile_message(
                        _DIAGNOSTIC_FEATURE,
                        pupil.model_kind,
                        pupil.taper_kind,
                    ),
                )
            )
        elif obstructed:
            # The v1 narrowing: the paired region of two shifted
            # copies of the blockage mask needs a second boundary and
            # topology-root family this version does not freeze.  Only the
            # optional diagnostic is refused; the coherent surface_error loss
            # and the blockage mask in E keep their accepted behaviour.
            issues.append(
                _unsupported_issue(
                    path,
                    "beam.ruze_power_diagnostic.unsupported_obstruction",
                    _UNSUPPORTED_OBSTRUCTION_MESSAGE,
                )
            )
        elif beam_precision not in _DIAGNOSTIC_PRECISION_LEVELS:
            issues.append(
                _unsupported_issue(
                    path,
                    "beam.ruze_power_diagnostic.unsupported_precision",
                    _UNSUPPORTED_PRECISION_MESSAGE,
                )
            )
    return issues


#: The frozen semantic issue codes and their exact messages.  Every
#: message here is a literal: the strict tests assert the whole string, so a
#: reworded sentence is a contract break rather than a copy edit.
MMODE_ISSUE_MESSAGES: dict[str, str] = {
    "mmode_block_required": (
        "execution.simulator='mmode' requires an explicit execution.mmode block."
    ),
    "mmode_block_forbidden": (
        "execution.mmode is only valid when execution.simulator='mmode'."
    ),
    "mmode_time_grid_required": (
        "execution.simulator='mmode' requires obs_time.mode='full_sidereal'; a "
        "UTC-uniform interval is not an m-mode grid."
    ),
    "rime_time_grid_required": (
        "obs_time.mode='full_sidereal' is only valid when execution.simulator='mmode'."
    ),
    "mmode_exposure_resolution": (
        "obs_time.integration_fraction is too small for distinct canonical "
        "binary64 exposure edges at this sidereal_samples."
    ),
    "mmode_nyquist": (
        "obs_time.sidereal_samples must be at least 2 * execution.mmode.mmax + 1."
    ),
    "mmode_tail_nyquist": (
        "obs_time.sidereal_samples must be at least 2 * resolved mcheck + 1 for "
        "the mandatory m-tail diagnostic."
    ),
    "mmode_quadrature": (
        "execution.mmode.lmax must be at most 2 * execution.mmode.quadrature_nside."
    ),
    "mmode_quadrature_azimuth": (
        "execution.mmode.mmax must be less than 2 * "
        "execution.mmode.quadrature_nside: the transfer quadrature's "
        "4 * quadrature_nside equally spaced azimuths cannot tell m = "
        "2 * quadrature_nside from m = -2 * quadrature_nside."
    ),
    "mmode_time_smearing": (
        "execution.simulator='mmode' owns ERA top-hat integration; "
        "jones.Q.time_smearing must be false."
    ),
    "mmode_static_gain": (
        "execution.simulator='mmode' requires a gain that is constant in time: "
        "jones.G.time_model.kind='constant' (array-wide and per antenna) and no "
        "jones.G.fluctuation."
    ),
    "mmode_phase_center": (
        "execution.simulator='mmode' requires the canonical fixed zenith-drift "
        "phase centre."
    ),
    "mmode_point_morphology_malformed": (
        "execution.simulator='mmode' refuses a malformed point-source shape: a "
        "positive minor axis with a zero major axis, a negative axis, or a "
        "non-finite axis is neither a point nor a Gaussian; correct the shape."
    ),
    "mmode_gaussian_extent": (
        "execution.simulator='mmode' integrates a Gaussian source on its "
        "orthographic tangent plane, and this source is too extended for it: its "
        "quadrature reaches beyond the plane's hemisphere or needs more nodes than "
        "the solver allows; use rime or a smaller source."
    ),
    "mmode_polarization_frame": (
        "polarized m-mode input requires an explicit canonical "
        "tangent-polarization frame."
    ),
    "mmode_start_time_resolution": (
        "execution.simulator='mmode' accepts obs_time.start_time only to the whole "
        "millisecond, because the solver anchors its celestial frame there; round "
        "the start to the millisecond yourself, or use execution.simulator='rime'."
    ),
    "mmode_iers_range": (
        "the full-sidereal UTC mapping is outside the available offline IERS table."
    ),
    "mmode_truncation_check": (
        "execution.mmode.lmax leaves no room for the required harmonic tail check."
    ),
    "mmode_horizon_unresolved": (
        "execution.simulator='mmode' could not certify complete horizon-root "
        "isolation; tangent, identically-zero, and unresolved intervals are "
        "rejected."
    ),
}

#: The ceiling.  ``lmax = 4096``, and every input above ``4088``, is a
#: typed rejection rather than a claim of convergence: the ceiling reserves at
#: least eight additional multipoles inside the fixed 4096 transform ceiling.
MMODE_LMAX_CEILING = 4088
#: The floor: the smallest ``lmax`` for which the tier-2 convergence
#: levels satisfy ``L1 < L2 < lmax``.  Below it the two-tier gate is not
#: well-posed, so the document is rejected here rather than after the frame
#: certificate.
MMODE_LMAX_FLOOR = 4


def _mmode_issue(path: str, code: str, hint: str | None = None) -> ConfigIssue:
    """Return one issue with its exact frozen message.

    The message is the frozen table entry and is never reworded.  A
    ``hint`` is rendered after it and may name the issue code and the remedy,
    which is what makes a typed rejection actionable without touching the
    frozen text.
    """
    return ConfigIssue(path, code, MMODE_ISSUE_MESSAGES[code], hint)


def _is_finer_than_a_millisecond(start_time: str) -> bool:
    """Return whether a start has a nonzero part below the millisecond.

    Judged by value, so ``.1230`` is a whole millisecond.  A start that does not
    parse is left to the ``invalid_start_time`` rule.
    """
    from radiosim.core.result import InvalidTimeGridError
    from radiosim.core.time_grid import parse_utc_start_time

    try:
        instant = parse_utc_start_time(start_time)
    except InvalidTimeGridError:
        return False
    return (instant.seconds_of_day * 1000).denominator != 1


def _mmode_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Collect the cross-field m-mode issues from a valid input model.

    Failure occurs here, before backend allocation, output-path creation, or
    harmonic work.  The expensive grid-dependent checks -- the derived binary64
    exposure edges and the offline IERS coverage -- run only once every cheaper
    rule has passed, so a document with an arithmetic contradiction is rejected
    without first mapping a full sidereal cycle through Astropy.
    """
    from radiosim.core.mmode.types import derive_mmode_dimensions

    issues: list[ConfigIssue] = []
    simulator = config.execution.simulator
    block = config.execution.mmode
    time_input = config.obs_time
    full_sidereal = isinstance(time_input, FullSiderealObsTimeConfig)

    if simulator == "mmode":
        if block is None:
            issues.append(_mmode_issue("execution.mmode", "mmode_block_required"))
        if not full_sidereal:
            issues.append(_mmode_issue("obs_time.mode", "mmode_time_grid_required"))
    else:
        if block is not None:
            issues.append(_mmode_issue("execution.mmode", "mmode_block_forbidden"))
        if full_sidereal:
            issues.append(_mmode_issue("obs_time.mode", "rime_time_grid_required"))

    if simulator != "mmode" or block is None:
        return issues

    if not MMODE_LMAX_FLOOR <= block.lmax <= MMODE_LMAX_CEILING:
        issues.append(_mmode_issue("execution.mmode.lmax", "mmode_truncation_check"))
    if block.lmax > 2 * block.quadrature_nside:
        issues.append(_mmode_issue("execution.mmode.lmax", "mmode_quadrature"))
    aliased = block.mmax >= 2 * block.quadrature_nside
    if aliased:
        issues.append(_mmode_issue("execution.mmode.mmax", "mmode_quadrature_azimuth"))

    if full_sidereal:
        # The frame is anchored at the millisecond label of the ERA grid, which
        # itself uses every digit; a finer start would put the two apart.
        if _is_finer_than_a_millisecond(config.obs_time.start_time):
            issues.append(
                _mmode_issue("obs_time.start_time", "mmode_start_time_resolution")
            )
        samples = time_input.sidereal_samples
        if samples < 2 * block.mmax + 1:
            issues.append(_mmode_issue("obs_time.sidereal_samples", "mmode_nyquist"))
        # An aliased mmax has no derived check levels; it is already refused.
        if not aliased:
            dimensions = derive_mmode_dimensions(
                lmax=block.lmax,
                mmax=block.mmax,
                quadrature_nside=block.quadrature_nside,
            )
            if samples < 2 * dimensions.mcheck + 1:
                issues.append(
                    _mmode_issue("obs_time.sidereal_samples", "mmode_tail_nyquist")
                )

    # Every accepted Jones term must be stationary in the ground
    # frame, and the exact ERA top hat already owns exposure averaging.
    jones = config.jones
    if jones is not None:
        smearing = getattr(jones, "Q", None)
        if smearing is not None and bool(getattr(smearing, "time_smearing", False)):
            issues.append(_mmode_issue("jones.Q.time_smearing", "mmode_time_smearing"))
        gain = getattr(jones, "G", None)
        if gain is not None:
            if gain.time_model.kind != "constant":
                issues.append(
                    _mmode_issue("jones.G.time_model.kind", "mmode_static_gain")
                )
            for index, entry in enumerate(gain.per_antenna):
                if entry.time_model is not None and entry.time_model.kind != "constant":
                    issues.append(
                        _mmode_issue(
                            f"jones.G.per_antenna[{index}].time_model.kind",
                            "mmode_static_gain",
                        )
                    )
            if gain.fluctuation is not None:
                issues.append(_mmode_issue("jones.G.fluctuation", "mmode_static_gain"))

    # A programmatic polarized input without a declared source
    # convention is rejected.  A document that *declares* linear polarization
    # can be judged here, before any loader runs; a payload whose polarization
    # is only known after loading is judged at the container boundary by
    # ``TangentPolarizationFrame.require_for``.  The two checks are the same
    # rule applied at the two points where the answer is knowable.
    for index, source in enumerate(config.sky_model.sources):
        if not source.declares_linear_polarization():
            continue
        if source.tangent_polarization_frame is not None:
            continue
        issues.append(
            _mmode_issue(
                f"sky_model.sources[{index}].tangent_polarization_frame",
                "mmode_polarization_frame",
                "declare the six-key block (schema_version, "
                "coordinate_frame, axes, position_angle, linear_complex, "
                "stokes_v) on this source, or remove its linear polarization; "
                "issue code mmode_polarization_frame.",
            )
        )

    # The phase centre is the existing fixed zenith.  A tracked phase centre
    # moves s0(t) through the sky, so the phase is not
    # stationary in the m-mode solver's frozen frame.
    if isinstance(config.visibility.phase_center, TrackedPhaseCenterConfig):
        issues.append(
            _mmode_issue(
                "visibility.phase_center",
                "mmode_phase_center",
                "a tracked phase centre is not stationary in the m-mode frozen "
                "frame; remove visibility.phase_center or use "
                "execution.simulator='rime'; issue code mmode_phase_center.",
            )
        )

    if issues or not full_sidereal:
        return issues

    resolved_time = time_input
    from radiosim.core.mmode.time import (
        exposure_edges_resolve,
        full_sidereal_iers_covered,
    )

    if not exposure_edges_resolve(
        resolved_time.sidereal_samples, resolved_time.integration_fraction
    ):
        issues.append(
            _mmode_issue("obs_time.integration_fraction", "mmode_exposure_resolution")
        )
        return issues
    if not full_sidereal_iers_covered(resolved_time.start_time):
        issues.append(_mmode_issue("obs_time.start_time", "mmode_iers_range"))
    return issues


def _diffuse_frequency_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """A pygdsm source whose model is not defined at every observation channel.

    The same rule the loader applies at setup (``_require_model_frequencies``),
    from the registry's static ranges, so ``radiosim validate`` reports it.
    """
    from radiosim.core.sky.registry import DIFFUSE_MODELS
    from radiosim.io.config_resolution import (
        _resolve_frequency,  # pyright: ignore[reportPrivateUsage]
    )

    channels = _resolve_frequency(config.obs_frequency).channel_frequencies_hz
    issues: list[ConfigIssue] = []
    for index, source in enumerate(config.sky_model.sources):
        if isinstance(source, DiffuseSkySourceConfig):
            model, path = _diffuse_model(source.kind, {"model": source.model}), "model"
        elif isinstance(source, RealisticForegroundSourceConfig):
            model = _diffuse_model(source.diffuse, source.diffuse_kwargs)
            path = "diffuse"
        elif isinstance(source, CustomRegisteredSourceConfig):
            model, path = _diffuse_model(source.kind, source.options), "kind"
        else:
            continue
        if model is None or model not in DIFFUSE_MODELS:
            continue
        low, high = DIFFUSE_MODELS[model].freq_range
        outside = [f for f in channels if not low <= f <= high]
        if outside:
            issues.append(
                ConfigIssue(
                    f"sky_model.sources[{index}].{path}",
                    "diffuse_model_frequency_range",
                    f"{model} is defined from {low / 1e6:g} to {high / 1e6:g} MHz; "
                    f"{len(outside)} observation channel"
                    f"{'' if len(outside) == 1 else 's'} outside it (first "
                    f"{outside[0] / 1e6:g} MHz)",
                    "Choose a model defined over the band, or observe inside "
                    "its range.",
                )
            )
    return issues


def _noise_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Return the cross-section rules of the ``noise:`` section.

    ``noise.autocorrelations`` is required when the selection can publish an
    autocorrelation and refused when it is ``cross``.  A ``receiver_bias_only``
    autocorrelation has no noise, so its sigma is zero, and an
    ``inverse_variance`` export of it would be an infinite weight: that pair is
    refused whenever autocorrelations can be published.  The OSKAR generator
    takes only what one OSKAR run can hold.
    """
    noise = config.noise
    if noise is None:
        return []
    from radiosim.io.noise_config import (
        OSKAR_NOISE_GENERATOR_ID,
        oskar_generator_conflicts,
    )

    issues = [ConfigIssue(*conflict) for conflict in oskar_generator_conflicts(noise)]
    correlations = config.baseline_selection.correlations
    if correlations == "cross" and noise.autocorrelations is not None:
        issues.append(
            ConfigIssue(
                "noise.autocorrelations",
                "noise_autocorrelations_unused",
                "must be absent when baseline_selection.correlations is 'cross'; "
                "no autocorrelation is published",
            )
        )
    if correlations != "cross" and noise.autocorrelations is None:
        issues.append(
            ConfigIssue(
                "noise.autocorrelations",
                "noise_autocorrelations_required",
                "is required when the selection publishes autocorrelations: "
                + (
                    "'oskar_noise_and_bias' or 'oskar_noise_only'"
                    if noise.generator == OSKAR_NOISE_GENERATOR_ID
                    else "'noise_and_receiver_bias' or 'receiver_bias_only'"
                ),
            )
        )
    if (
        correlations != "cross"
        and noise.autocorrelations == "receiver_bias_only"
        and noise.weights_export == "inverse_variance"
    ):
        issues.append(
            ConfigIssue(
                "noise.weights_export",
                "noise_inverse_variance_without_auto_noise",
                "'inverse_variance' needs a nonzero sigma on every published "
                "visibility, but 'receiver_bias_only' autocorrelations carry no "
                "noise; use 'sample_count' or 'noise_and_receiver_bias'",
            )
        )
    return issues


def _healpix_pixel_measure_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Return the cross-section rules of ``visibility.healpix_pixel_measure``."""
    path = "visibility.healpix_pixel_measure"
    measure = config.visibility.healpix_pixel_measure
    if config.visibility.sky_representation == "point_sources":
        if measure is None:
            return []
        return [
            ConfigIssue(
                path,
                "healpix_pixel_measure_unused",
                "must be absent when visibility.sky_representation is "
                "'point_sources'; no HEALPix pixel is solved",
            )
        ]
    if config.execution.simulator == "mmode":
        if measure is None:
            return [
                ConfigIssue(
                    path,
                    "healpix_pixel_measure_required",
                    "is required when visibility.sky_representation has a "
                    "HEALPix component: 'catalogue_flux' keeps each pixel's "
                    "flux (brightness times the catalogue pixel area) when "
                    "aberration moves it, 'apparent_brightness' keeps its "
                    "brightness and uses the pixel's area in the apparent "
                    "frame; execution.simulator='mmode' supports only "
                    "'catalogue_flux'",
                )
            ]
        if measure != "apparent_brightness":
            return []
        return [
            ConfigIssue(
                path,
                "healpix_pixel_measure_mmode",
                "'apparent_brightness' is not available under "
                "execution.simulator='mmode', which keeps the catalogue pixel "
                "area; use 'catalogue_flux' or execution.simulator='rime'",
            )
        ]
    if measure is not None:
        return []
    return [
        ConfigIssue(
            path,
            "healpix_pixel_measure_required",
            "is required when visibility.sky_representation has a HEALPix "
            "component: 'catalogue_flux' keeps each pixel's flux (brightness "
            "times the catalogue pixel area) when aberration moves it, "
            "'apparent_brightness' keeps its brightness and uses the pixel's "
            "area in the apparent frame",
        )
    ]


def _gaussian_source_model_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Return the rules of ``visibility.gaussian_source_model`` a document decides.

    Whether the field is required depends on the loaded catalogue and is
    checked at setup.
    """
    path = "visibility.gaussian_source_model"
    model = config.visibility.gaussian_source_model
    if model is None:
        return []
    if config.visibility.sky_representation == "healpix_map":
        return [
            ConfigIssue(
                path,
                "gaussian_source_model_unused",
                "must be absent when visibility.sky_representation is "
                "'healpix_map'; no point component is solved",
            )
        ]
    if config.execution.simulator == "mmode" and model != "sphere_exact":
        return [
            ConfigIssue(
                path,
                "gaussian_source_model_mmode",
                "'flat_envelope' is not available under "
                "execution.simulator='mmode', which integrates a Gaussian source "
                "over the sphere; use 'sphere_exact' or execution.simulator='rime'",
            )
        ]
    return []


def _dask_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """``execution.dask`` is required with ``backend: dask``, refused otherwise."""
    execution = config.execution
    if execution.backend == "dask" and execution.dask is None:
        return [
            ConfigIssue(
                "execution.dask",
                "dask_block_required",
                "execution.backend='dask' requires an explicit execution.dask "
                "block naming its chunks.",
                "Set execution.dask.chunks to 'whole_array' (one chunk per "
                "array) or to the largest chunk in bytes; the choice can change "
                "the last bits of a result, so it has no default.",
            )
        ]
    if execution.backend != "dask" and execution.dask is not None:
        return [
            ConfigIssue(
                "execution.dask",
                "dask_block_forbidden",
                "execution.dask is only valid when execution.backend='dask'.",
            )
        ]
    return []


def _jax_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """``execution.jax`` is required with ``backend: jax``, refused otherwise.

    ``mmode`` takes only ``device: cpu``.  ``device_index`` is required with
    ``gpu`` and ``tpu`` and refused with ``cpu`` and ``runtime_default``, so it
    is refused with ``mmode`` too.

    Pure: the device and index are checked by value only.  Its presence is decided by the
    JAX backend at ``Simulator.setup()``, so ``radiosim validate`` never imports
    or probes JAX.
    """
    execution = config.execution
    if execution.backend == "jax" and execution.jax is None:
        return [
            ConfigIssue(
                "execution.jax",
                "jax_block_required",
                "execution.backend='jax' requires an explicit execution.jax "
                "block naming its device.",
                "Set execution.jax.device to 'cpu', 'gpu' or 'tpu' (a strict "
                "requirement: the run is refused if no such device is present, "
                "never moved to another; 'gpu' and 'tpu' also need "
                "execution.jax.device_index) or to 'runtime_default' (the device "
                "the JAX runtime defaults to: the GPU in a CUDA build, the CPU "
                "otherwise). The two can differ in the last bits of a result, "
                "so there is no default.",
            )
        ]
    if execution.backend != "jax" and execution.jax is not None:
        return [
            ConfigIssue(
                "execution.jax",
                "jax_block_forbidden",
                "execution.jax is only valid when execution.backend='jax'; "
                f"execution.backend={execution.backend!r} never reads it.",
                "Set execution.backend to 'jax' (on the command line, add "
                "--backend jax beside --jax-device), or remove execution.jax "
                "(--jax-device) to run on another backend.",
            )
        ]
    if (
        execution.jax is not None
        and execution.simulator == "mmode"
        and execution.jax.device != "cpu"
    ):
        return [
            ConfigIssue(
                "execution.jax.device",
                "mmode_jax_device",
                "execution.simulator='mmode' computes on NumPy on the host "
                "whatever backend is selected; the JAX backend only receives "
                "the finished cube, so execution.jax.device="
                f"{execution.jax.device!r} would not be where the work ran.",
                "Use execution.jax.device='cpu' with mmode, or "
                "execution.simulator='rime' to compute on a GPU or TPU.",
            )
        ]
    if execution.jax is not None:
        device = execution.jax.device
        if device in ("gpu", "tpu") and execution.jax.device_index is None:
            return [
                ConfigIssue(
                    "execution.jax.device_index",
                    "jax_device_index_required",
                    f"execution.jax.device={device!r} requires "
                    "execution.jax.device_index, the JAX id of the "
                    f"{device} to use (0 for cuda:0 on a GPU).",
                    "A machine may hold several devices of one kind, and they "
                    "differ in hardware, memory and load, so which one runs has "
                    "no default. On the command line: --jax-device-index. An id "
                    "the machine does not have is refused at setup, never "
                    "replaced by another device.",
                )
            ]
        if device in ("cpu", "runtime_default") and (
            execution.jax.device_index is not None
        ):
            meaning = (
                "the CPU backend computes on the first CPU device JAX reports"
                if device == "cpu"
                else "the JAX runtime, not the document, picks that device"
            )
            return [
                ConfigIssue(
                    "execution.jax.device_index",
                    "jax_device_index_forbidden",
                    "execution.jax.device_index is only valid with "
                    f"execution.jax.device='gpu' or 'tpu'; with {device!r} "
                    f"{meaning}.",
                    "Remove execution.jax.device_index (--jax-device-index), or "
                    "set execution.jax.device to 'gpu' or 'tpu'.",
                )
            ]
    return []


#: What the target means and buys, for the refusal and the CLI.  The NSIDE values
#: are those of ``derive_beam_sampling_requirement``.
PIXEL_SUM_ACCURACY_GUIDANCE: Final = (
    "It is the largest acceptable error of the sum over HEALPix pixels, as a "
    "fraction of the autocorrelation, from 0.001 to 0.1. RadioSim warns when the "
    "map is coarser than that target needs; it never changes the NSIDE or the "
    "visibilities. The horizon cut alone asks for NSIDE 4 at 0.1, 64 at 0.01 and "
    "512 at 0.001, whatever the array; autocorrelations of dishes 14 wavelengths "
    "across ask for 64, 128 and 512, and long baselines for more"
)


def _pixel_sum_accuracy_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """``visibility.pixel_sum_accuracy`` is stated exactly where it is used.

    Both solvers sum HEALPix pixels, so the field is required with
    ``healpix_map`` and ``hybrid`` under ``rime`` and ``mmode`` alike.
    """
    visibility = config.visibility
    representation = visibility.sky_representation
    path = "visibility.pixel_sum_accuracy"
    if representation == "point_sources":
        if visibility.pixel_sum_accuracy is None:
            return []
        return [
            ConfigIssue(
                path,
                "pixel_sum_accuracy_unused",
                "must be absent with visibility.sky_representation='point_sources'; "
                "a point-source run sums no pixels",
            )
        ]
    if visibility.pixel_sum_accuracy is None:
        return [
            ConfigIssue(
                path,
                "pixel_sum_accuracy_required",
                "is required (no default) with "
                f"visibility.sky_representation={representation!r}. "
                f"{PIXEL_SUM_ACCURACY_GUIDANCE}.",
                "Set visibility.pixel_sum_accuracy, for example to 0.01.",
            )
        ]
    return []


def collect_semantic_issues(config: RadioSimConfig) -> tuple[ConfigIssue, ...]:
    """Collect every pure cross-field issue from a valid input model."""
    issues: list[ConfigIssue] = _stage1_semantic_issues(config)
    # Squint document checks run after every aperture
    # and diagnostic check, in a fixed order.
    issues.extend(_stage2_semantic_issues(config))
    # The m-mode contract, including the two rules that
    # decide which time variant belongs to which simulator.
    issues.extend(_mmode_semantic_issues(config))
    issues.extend(_noise_semantic_issues(config))
    issues.extend(_healpix_pixel_measure_issues(config))
    issues.extend(_gaussian_source_model_issues(config))
    issues.extend(_dask_semantic_issues(config))
    issues.extend(_jax_semantic_issues(config))
    issues.extend(_pixel_sum_accuracy_semantic_issues(config))
    issues.extend(_diffuse_frequency_issues(config))
    if isinstance(config.obs_time, ObsTimeConfig) and (
        config.obs_time.time_step_seconds > config.obs_time.duration_seconds
    ):
        issues.append(
            ConfigIssue(
                "obs_time.time_step_seconds",
                "cadence_exceeds_duration",
                "must be <= obs_time.duration_seconds",
            )
        )
    from radiosim.core.result import InvalidTimeGridError
    from radiosim.core.time_grid import parse_utc_start_time

    try:
        _ = parse_utc_start_time(config.obs_time.start_time)
    except InvalidTimeGridError as error:
        issues.append(
            ConfigIssue(
                "obs_time.start_time",
                "invalid_start_time",
                str(error),
            )
        )

    precision = config.execution.precision
    if precision.has_preset_custom_contradiction:
        issues.append(
            ConfigIssue(
                "execution.precision",
                "preset_custom_contradiction",
                "preset and explicit precision leaves are mutually exclusive",
            )
        )
    if config.execution.backend in {"jax", "dask"}:
        for field in precision.float128_paths():
            issues.append(
                ConfigIssue(
                    f"execution.precision.{field}",
                    "backend_precision_incompatible",
                    f"float128 is not supported by explicit {config.execution.backend!r}",
                )
            )

    source = config.instrument.source
    if (
        isinstance(source, KnownTelescopeSourceConfig)
        and source.registry_policy == "allow_network"
        and config.execution.offline
    ):
        issues.append(
            ConfigIssue(
                "instrument.source.registry_policy",
                "registry_policy_conflicts_with_offline_execution",
                "registry_policy='allow_network' requires execution.offline=false",
                "Use registry_policy='offline' or permit application network access.",
            )
        )

    for index, source in enumerate(config.sky_model.sources):
        base = f"sky_model.sources[{index}]"
        issues.extend(
            _provenance_semantic_issues(
                source.provenance_override, f"{base}.provenance_override"
            )
        )
        if isinstance(source, Skyh5MultifileSourceConfig):
            if (source.file_glob is None) == (source.filenames is None):
                issues.append(
                    ConfigIssue(
                        base,
                        "skyh5_source_contradiction",
                        "specify exactly one of file_glob or filenames",
                    )
                )
            elif source.filenames == ():
                issues.append(
                    ConfigIssue(
                        f"{base}.filenames",
                        "empty_skyh5_filenames",
                        "must be nonempty",
                    )
                )
        if isinstance(source, TestSourcesConfig):
            if source.spectral_index and source.reference_frequency_hz is None:
                issues.append(
                    ConfigIssue(
                        f"{base}.reference_frequency_hz",
                        "missing_test_source_reference_frequency",
                        "is required with a nonzero spectral_index: the frequency "
                        "in Hz at which the source fluxes are defined",
                        "Set reference_frequency_hz, or spectral_index: 0 for a "
                        "flat spectrum.",
                    )
                )
            if (source.flux_min is None) != (source.flux_max is None):
                missing = "flux_max" if source.flux_max is None else "flux_min"
                given = "flux_min" if source.flux_max is None else "flux_max"
                issues.append(
                    ConfigIssue(
                        f"{base}.{missing}",
                        "incomplete_test_source_flux_range",
                        f"must be given with {given}; give both bounds or neither",
                    )
                )
            if (
                source.flux_min is not None
                and source.flux_max is not None
                and source.flux_min > source.flux_max
            ):
                issues.append(
                    ConfigIssue(
                        f"{base}.flux_max",
                        "invalid_test_source_flux_range",
                        "must be >= flux_min",
                    )
                )
        if isinstance(source, RealisticForegroundSourceConfig):
            pair = source.confusion_flux_range_jy
            if pair is not None and not (0.0 <= pair[0] < pair[1]):
                issues.append(
                    ConfigIssue(
                        f"{base}.confusion_flux_range_jy",
                        "invalid_confusion_flux_range",
                        "must satisfy 0 <= minimum < maximum",
                    )
                )
            if source.confusion_spectral_index_dist[1] < 0.0:
                issues.append(
                    ConfigIssue(
                        f"{base}.confusion_spectral_index_dist",
                        "invalid_spectral_index_sigma",
                        "sigma must be >= 0",
                    )
                )
    issues.extend(_healpix_nside_semantic_issues(config))
    issues.extend(_healpix_frame_semantic_issues(config))
    return _ordered_issues(issues)


@dataclass(frozen=True, slots=True)
class SkySourceNsideFacts:
    """What a ``sky_model.sources`` entry says about its HEALPix NSIDE.

    ``option_path`` is the key that sets the source's NSIDE (``None`` for a
    kind without an ``nside`` option, such as ``pyradiosky_file``);
    ``requested_nside`` is the value only when the document writes it;
    ``static_nside`` is the NSIDE the source will load at when the document
    alone fixes both that it produces a HEALPix map and at which NSIDE
    (``None`` otherwise, e.g. for a file whose NSIDE is known only after it is
    read).
    """

    label: str
    option_path: str | None
    requested_nside: int | None
    static_nside: int | None


def sky_source_nside_facts(source: SkySourceConfig, index: int) -> SkySourceNsideFacts:
    """Return the NSIDE facts of one ``sky_model.sources`` entry.

    The rule that combines them is :mod:`radiosim.core.healpix_nside`.
    """
    from radiosim.core.healpix_nside import static_healpix_nside
    from radiosim.core.sky.registry import loader_registry

    base = f"sky_model.sources[{index}]"
    canonical, _ = loader_registry.resolve_request(source.kind, {})
    definition = loader_registry.definition(canonical)
    label = f"{base} ({source.kind})"

    loader_options: dict[str, Any]
    if isinstance(source, CustomRegisteredSourceConfig):
        source_to_loader = {
            source_name: loader_arg
            for loader_arg, source_name in definition.config_fields.items()
        }
        if "nside" not in source_to_loader:
            return SkySourceNsideFacts(label, None, None, None)
        option_path = f"{base}.options.nside"
        requested = cast(int | None, source.options.get("nside"))
        loader_options = {
            source_to_loader[name]: value for name, value in source.options.items()
        }
    elif "nside" in type(source).model_fields:
        option_path = f"{base}.nside"
        loader_options = source.model_dump(include={"nside", "representation"})
        requested = (
            cast(int | None, loader_options["nside"])
            if "nside" in source.model_fields_set
            else None
        )
    else:
        return SkySourceNsideFacts(label, None, None, None)

    determinable, static_nside = static_healpix_nside(source.kind, loader_options)
    return SkySourceNsideFacts(
        label,
        option_path,
        requested,
        static_nside if determinable else None,
    )


def _healpix_frame_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Reject polarized points binned into a polarized non-ICRS PySM3 map.

    Under ``visibility.sky_representation: healpix_map`` the combination bins
    point sources into the HEALPix map, and ``prepare_sky_model`` refuses to
    bin linearly polarized point sources into a polarized map in another
    frame than ICRS. Only a document that fixes both sides is checked here.
    """
    if config.visibility.sky_representation != "healpix_map":
        return []
    polarized_galactic = [
        index
        for index, source in enumerate(config.sky_model.sources)
        if isinstance(source, Pysm3SourceConfig)
        and source.include_polarization
        and source.output_frame != "icrs"
    ]
    polarized_points = [
        index
        for index, source in enumerate(config.sky_model.sources)
        if source.declares_linear_polarization()
        and source.declared_healpix_frame() is None
    ]
    if not polarized_galactic or not polarized_points:
        return []
    return [
        ConfigIssue(
            "sky_model.sources",
            "healpix_frame_polarized_binning",
            f"sources {polarized_points} are linearly polarized point sources and "
            f"sources {polarized_galactic} a polarized PySM3 map with "
            "output_frame: galactic; binning ICRS point Q/U into a Galactic "
            "polarized map is refused under sky_representation: healpix_map. Use "
            "output_frame: icrs, or sky_representation: hybrid.",
        )
    ]


def _healpix_nside_semantic_issues(config: RadioSimConfig) -> list[ConfigIssue]:
    """Report an NSIDE conflict the document alone already determines."""
    from radiosim.core.healpix_nside import (
        HealpixNsideConflictError,
        NsideInput,
        decide_healpix_nside,
    )

    requests: list[NsideInput] = []
    inputs: list[NsideInput] = []
    for index, source in enumerate(config.sky_model.sources):
        facts = sky_source_nside_facts(source, index)
        if facts.requested_nside is not None:
            requests.append(
                NsideInput(
                    facts.label, facts.requested_nside, facts.option_path, "requested"
                )
            )
        if facts.static_nside is not None:
            inputs.append(
                NsideInput(
                    facts.label,
                    facts.static_nside,
                    facts.option_path,
                    "requested" if facts.requested_nside is not None else "default",
                )
            )
    try:
        _ = decide_healpix_nside(
            sky_representation=config.visibility.sky_representation,
            requests=requests,
            inputs=inputs,
        )
    except HealpixNsideConflictError as error:
        return [
            ConfigIssue(
                "sky_model.sources",
                "healpix_nside_conflict",
                str(error),
            )
        ]
    return []


def collect_unsupported_issues(config: RadioSimConfig) -> tuple[ConfigIssue, ...]:
    """Collect every declared setting not implemented by the current runtime.

    Its former entry rejected ``visibility.calculation_type:
    spherical_harmonic``, and that field was removed rather than implemented: a
    value nothing read is not a capability gap.  The function and its
    ``unsupported`` issue stage stay because they are part of the validator
    contract that ``collect_config_issues`` composes, and a later capability
    gap declares itself here.

    Live entries are an aperture-physics block or a Ruze power diagnostic
    attached to a beam family or pupil profile that is excluded, and a
    diagnostic requested under extended beam precision; these are
    declared-but-unsupported combinations rather than domain errors.  One more
    entry rejects ``beams.squint`` on a resolved beams mode other than
    ``analytic``.
    """
    issues: list[ConfigIssue] = _stage1_unsupported_issues(config)
    # The unsupported-family check runs last.
    issues.extend(_stage2_unsupported_issues(config))
    return _ordered_issues(issues)


def collect_config_issues(config: RadioSimConfig) -> tuple[ConfigIssue, ...]:
    """Return semantic and unsupported issues in stable stage/path/code order."""
    return _ordered_issues(
        (*collect_semantic_issues(config), *collect_unsupported_issues(config))
    )


_REMOVED_FIELD_GUIDANCE: dict[str, tuple[str, str]] = {
    "telescope": (
        "top-level 'telescope' was removed before v1.0",
        "Use 'instrument.source' for telescope identity and source selection.",
    ),
    "telescope_name": (
        "top-level 'telescope_name' was removed before v1.0",
        "Use 'instrument.source.telescope_name' for local layouts or 'instrument.source.name' for a known telescope.",
    ),
    "antenna_layout": (
        "top-level 'antenna_layout' was removed before v1.0",
        "Use 'instrument.source' with kind='layout_file'.",
    ),
    "location": (
        "top-level 'location' was removed before v1.0",
        "Use 'instrument.location' with longitude_deg, latitude_deg, and height_m.",
    ),
    "feeds": (
        "top-level 'feeds' was replaced by the receptor model",
        "Use the 'receptors' section with 'default.basis', 'default.feed_rotation_deg', and 'output_basis'.",
    ),
    "receptors.default.feed_type": (
        "removed before v1.0; use 'basis'",
        "Set receptors.default.basis to 'linear' or 'circular'.",
    ),
    "receptors.default.n_feeds": (
        "removed before v1.0; every antenna has exactly two feeds",
        "Single-feed and multi-feed antennas are rejected until they are implemented.",
    ),
    "receptors.default.feed_angle_deg": (
        "removed before v1.0; use 'feed_rotation_deg'",
        "feed_rotation_deg is an offset from the nominal orientation for the selected basis.",
    ),
    "all_antenna_diameter": (
        "all_antenna_diameter was removed before v1.0",
        "Use 'instrument.default_diameter_m'.",
    ),
    "use_different_diameters": (
        "use_different_diameters was removed before v1.0",
        "Use typed entries under 'instrument.diameter_overrides'.",
    ),
    "diameters": (
        "the legacy diameters mapping was removed before v1.0",
        "Use typed entries under 'instrument.diameter_overrides'.",
    ),
    "compute": (
        "top-level 'compute' was removed",
        "Move backend/offline values to 'execution'.",
    ),
    "precision": (
        "top-level 'precision' was removed",
        "Move it to 'execution.precision'.",
    ),
    "simulators": (
        "top-level 'simulators' was removed",
        "Use 'execution.simulator: rime'; cross-check behavior remains unsupported.",
    ),
    "output": (
        "top-level 'output' was removed",
        "Move CLI-only output policy to 'workflow'.",
    ),
    "jones.P": (
        "jones.P was removed: the receptor-frame rotation is set by "
        "'receptors.frame' and applied by the solver",
        "Delete the block and set 'receptors.frame'. 'az_za' reproduces what "
        "jones.P applied (the per-direction parallactic rotation); 'ludwig3' is "
        "the ground-fixed frame of a parked dish; 'celestial' applies no "
        "rotation.",
    ),
    "visibility.calculation_type": (
        "visibility.calculation_type was removed before v1.0; the solver "
        "strategy is selected by 'execution.simulator' ('rime' or 'mmode').",
        "Delete the key; 'execution.simulator: rime' already selects the "
        "direct-sum RIME solver, and 'mmode' selects the m-mode solver.",
    ),
    "execution.precision.coordinates": (
        "execution.precision.coordinates was removed before v1.0; nothing read it",
        "Delete the block. The phase path (baseline vectors, source positions, "
        "direction cosines, phase and phasor) is always float64.",
    ),
    "execution.precision.jones": (
        "execution.precision.jones was removed before v1.0; only its 'beam' "
        "field was read",
        "Delete the block. The Jones chain is composed at the 'accumulation' "
        "precision and the beam is evaluated at the 'default' precision.",
    ),
    "execution.precision.sky_model.source_positions": (
        "execution.precision.sky_model.source_positions was removed before v1.0",
        "Delete the key. Source positions are part of the phase path and are "
        "always stored in float64.",
    ),
    "workflow.overwrite": (
        "workflow.overwrite: removed before v1.0; use workflow.collision_policy",
        "Use collision_policy=error, replace, suffix, or prompt.",
    ),
    "workflow.skip_overwrite_confirmation": (
        "workflow.skip_overwrite_confirmation: removed before v1.0; "
        "use collision_policy=replace",
        "Use collision_policy=replace.",
    ),
    "workflow.prompt_for_output_suffix": (
        "workflow.prompt_for_output_suffix: removed before v1.0; "
        "use collision_policy=suffix",
        "Use collision_policy=suffix.",
    ),
    "antenna_layout.fixed_HPBW": (
        "fixed_HPBW was removed because it had no live runtime reader",
        "Configure an analytic beam under 'beams'.",
    ),
    "instrument.location.ra": (
        "instrument.location.ra is not a geodetic location field",
        "Phase-center configuration belongs to the result contract.",
    ),
    "instrument.location.dec": (
        "instrument.location.dec is not a geodetic location field",
        "Phase-center configuration belongs to the result contract.",
    ),
}

for _removed_instrument_field in (
    "use_pyuvdata_telescope",
    "use_pyuvdata_location",
    "use_pyuvdata_antennas",
    "use_pyuvdata_diameters",
):
    _REMOVED_FIELD_GUIDANCE[_removed_instrument_field] = (
        f"{_removed_instrument_field} was removed before v1.0",
        "Select exactly one 'instrument.source.kind' instead of combining boolean field sources.",
    )

for _removed_baseline_field in (
    "use_autocorrelations",
    "use_crosscorrelations",
    "only_selective_baseline_length",
    "selective_baseline_lengths",
    "selective_baseline_tolerance_meters",
    "trim_by_angle_ranges",
    "selective_angle_ranges_deg",
):
    _REMOVED_FIELD_GUIDANCE[f"baseline_selection.{_removed_baseline_field}"] = (
        f"baseline_selection.{_removed_baseline_field} was removed before v1.0",
        "Use correlations, a typed length_filter, and azimuth_ranges_deg.",
    )

_KNOWN_FIELDS_BY_PARENT: dict[str, tuple[str, ...]] = {
    "": tuple(RadioSimConfig.model_fields),
    "instrument": tuple(InstrumentConfig.model_fields),
    "instrument.source": tuple(
        sorted(
            set(LayoutFileSourceConfig.model_fields)
            | set(KnownTelescopeSourceConfig.model_fields)
        )
    ),
    "instrument.location": tuple(InstrumentLocationConfig.model_fields),
    "beams": (
        "mode",
        "model",
        "beam",
        "assignments",
        "analytic_model",
        "pointing",
        "surface_error",
        "squint",
    ),
    "beams.pointing": tuple(BeamPointingConfig.model_fields),
    "beams.pointing.default": tuple(PointingOffsetConfig.model_fields),
    "beams.squint": tuple(BeamSquintConfig.model_fields),
    "beams.squint.default": tuple(SquintRecordConfig.model_fields),
    "beams.surface_error": tuple(BeamSurfaceErrorConfig.model_fields),
    "beams.surface_error.default": tuple(SurfaceErrorConfig.model_fields),
    "baseline_selection": tuple(BaselineSelectionConfig.model_fields),
    "receptors": tuple(ReceptorsConfig.model_fields),
    "receptors.default": tuple(ReceptorDefinitionConfig.model_fields),
    "jones": tuple(JonesConfig.model_fields),
    "jones.G": tuple(GainTermConfig.model_fields),
    "jones.B": tuple(BandpassTermConfig.model_fields),
    "jones.Rc": tuple(CableReflectionTermConfig.model_fields),
    "jones.Kd": tuple(DelayTermConfig.model_fields),
    "jones.X": tuple(CrosshandTermConfig.model_fields),
    "jones.D": tuple(LeakageTermConfig.model_fields),
    "jones.T": tuple(TroposphereTermConfig.model_fields),
    "jones.Z": tuple(IonosphereTermConfig.model_fields),
    "jones.M": tuple(BaselineErrorTermConfig.model_fields),
    "jones.Q": tuple(SmearingTermConfig.model_fields),
    "noise": tuple(NoiseConfig.model_fields),
    "noise.receiver": tuple(ReceiverConfig.model_fields),
    "noise.receiver.sefd_per_receptor_jy": tuple(ReceiverTableConfig.model_fields),
    "noise.receiver.t_rx_k": tuple(ReceiverTableConfig.model_fields),
    "noise.receiver.effective_area_m2": tuple(ReceiverTableConfig.model_fields),
    "sky_model": tuple(SkyModelConfig.model_fields),
    "obs_time": tuple(
        sorted(
            set(ObsTimeConfig.model_fields)
            | set(FullSiderealObsTimeConfig.model_fields)
        )
    ),
    "workflow": tuple(CliWorkflowConfig.model_fields),
    "execution": tuple(ExecutionConfig.model_fields),
    "execution.mmode": tuple(MModeExecutionConfig.model_fields),
    "execution.dask": tuple(DaskExecutionConfig.model_fields),
    "execution.jax": tuple(JaxExecutionConfig.model_fields),
    "execution.precision": tuple(PrecisionInput.model_fields),
    "visibility": tuple(VisibilityConfig.model_fields),
}


_BEAM_UNION_BRANCH_TAGS = frozenset(
    {
        "analytic",
        "shared_fits",
        "per_antenna_fits",
        "mixed",
        "fits",
        "uniform",
        "gaussian",
        "parabolic",
        "parabolic_squared",
        "cosine",
        "corrugated_horn",
        "open_waveguide",
        "dipole_ground_plane",
        "prime_focus",
        "cassegrain",
        "circular_aperture",
        "rectangular_aperture",
        "elliptical_aperture",
        "analytical_illumination",
        "numerical_illumination",
        "short_dipole",
        "offset_dual_reflector",
        "cosine_power",
        "mizuguchi_dragone",
        "not_claimed",
        "conic",
        "uniform_gaussian",
    }
)


#: The ``obs_time`` union tags.  The m-mode solver adds one tagged variant beside the
#: untagged UTC interval, so the same branch-label stripping the beam unions
#: already need applies here: an authored ``obs_time.duration_seconds`` failure
#: must report that path, not ``obs_time.utc_interval.duration_seconds``.
_OBS_TIME_UNION_BRANCH_TAGS = frozenset({"utc_interval", "full_sidereal"})


def _logical_schema_location(
    location: Sequence[str | int],
) -> tuple[str | int, ...]:
    """Remove Pydantic discriminator branch labels from logical issue paths."""
    if not location:
        return tuple(location)
    if location[0] == "obs_time":
        return tuple(
            item
            for index, item in enumerate(location)
            if index == 0
            or not (isinstance(item, str) and item in _OBS_TIME_UNION_BRANCH_TAGS)
        )
    if location[0] != "beams":
        return tuple(location)
    return tuple(
        item
        for index, item in enumerate(location)
        if index == 0 or not (isinstance(item, str) and item in _BEAM_UNION_BRANCH_TAGS)
    )


def _removed_beam_schema_issues(data: Mapping[str, Any]) -> tuple[ConfigIssue, ...]:
    return tuple(
        ConfigIssue(
            f"beams.{field}",
            "removed_field",
            "removed; old flat and BeamManager inputs are not accepted",
            _REMOVED_BEAM_FIELD_GUIDANCE[field],
            stage="schema",
            category="schema",
        )
        for field in _legacy_beam_fields(data)
    )


def _removed_workflow_schema_issues(
    data: Mapping[str, Any],
) -> tuple[ConfigIssue, ...]:
    workflow = data.get("workflow")
    if not isinstance(workflow, Mapping):
        return ()
    workflow_mapping = cast(Mapping[str, object], workflow)
    messages = {
        "overwrite": (
            "workflow.overwrite: removed before v1.0; use workflow.collision_policy"
        ),
        "skip_overwrite_confirmation": (
            "workflow.skip_overwrite_confirmation: removed before v1.0; "
            "use collision_policy=replace"
        ),
        "prompt_for_output_suffix": (
            "workflow.prompt_for_output_suffix: removed before v1.0; "
            "use collision_policy=suffix"
        ),
    }
    issues = [
        ConfigIssue(
            f"workflow.{field_name}",
            "removed_field",
            message,
            stage="schema",
            category="schema",
        )
        for field_name, message in messages.items()
        if field_name in workflow_mapping
    ]
    if workflow_mapping.get("result_format") == "json":
        issues.append(
            ConfigIssue(
                "workflow.result_format",
                "removed_value",
                "workflow.result_format=json: removed before v1.0; "
                "use summary_json or hdf5",
                stage="schema",
                category="schema",
            )
        )
    return _ordered_issues(issues)


_RECEPTOR_BASIS_GUIDANCE = (
    "input should be 'linear' or 'circular'",
    "Exactly two receptor bases are supported; elliptical and mixed-feed "
    "receptors are not yet supported.",
)
_RECEPTOR_OUTPUT_BASIS_GUIDANCE = (
    "input should be 'auto', 'linear' or 'circular'",
    "Use 'auto' for a homogeneous array; name a basis explicitly for a mixed array.",
)


def _receptor_literal_guidance(path: str) -> tuple[str, str] | None:
    """Return the exact message and hint for one receptor literal path."""
    if path == "receptors.output_basis":
        return _RECEPTOR_OUTPUT_BASIS_GUIDANCE
    if path == "receptors.default.basis":
        return _RECEPTOR_BASIS_GUIDANCE
    if path.startswith("receptors.overrides[") and path.endswith("].basis"):
        return _RECEPTOR_BASIS_GUIDANCE
    return None


def _dotted_path(location: Sequence[str | int]) -> str:
    path = ""
    for item in location:
        if isinstance(item, int):
            path += f"[{item}]"
        else:
            path += f".{item}" if path else item
    return path


def schema_issues_from_validation_error(
    error: ValidationError,
) -> tuple[ConfigIssue, ...]:
    """Convert Pydantic failures into actionable immutable schema issues."""
    issues: list[ConfigIssue] = []
    for item in error.errors(include_url=False):
        location = _logical_schema_location(tuple(item.get("loc", ())))
        path = _dotted_path(location)
        code = str(item.get("type", "schema_error"))
        message = str(item.get("msg", "invalid value"))
        hint: str | None = None
        if (
            path == "beams.beam_mode"
            and code == "literal_error"
            and item.get("input") in {"shared", "per_antenna"}
        ):
            message = f"legacy beam_mode={item['input']!r} is not accepted"
            hint = (
                "Use the strict tagged beams.mode values: analytic, shared_fits, "
                "per_antenna_fits, or mixed."
            )
            code = "removed_value"
        if (
            path == "execution.precision.preset"
            and code == "removed_preset"
            and item.get("input") in REMOVED_PRESET_REPLACEMENTS
        ):
            removed = str(item["input"])
            message = (
                f"precision preset {removed!r} was renamed before v1.0; use "
                f"{REMOVED_PRESET_REPLACEMENTS[removed]!r}"
            )
            hint = removed_preset_message(removed)
            code = "removed_value"
        if code == "literal_error":
            receptor_guidance = _receptor_literal_guidance(path)
            if receptor_guidance is not None:
                message, hint = receptor_guidance
        if code == "removed_precision_field":
            # Reported at the field's own path, with the document's guidance.
            message, hint = _REMOVED_FIELD_GUIDANCE[path]
            code = "removed_field"
        if code == "extra_forbidden":
            message = "unknown or removed field"
            if path in _REMOVED_FIELD_GUIDANCE:
                message, hint = _REMOVED_FIELD_GUIDANCE[path]
                code = "removed_field"
            else:
                field = str(location[-1]) if location else ""
                parent = _dotted_path(location[:-1])
                normalized_parent = parent
                if ".sources[" in normalized_parent:
                    normalized_parent = ""
                candidates = _KNOWN_FIELDS_BY_PARENT.get(normalized_parent, ())
                matches = difflib.get_close_matches(field, candidates, n=2, cutoff=0.72)
                if len(matches) == 1:
                    hint = f"Did you mean '{matches[0]}'?"
        if message.startswith("Value error, "):
            message = message.removeprefix("Value error, ")
        if (
            hint is None
            and _looks_sexagesimal(item.get("input"))
            and "sexagesimal" not in message
        ):
            hint = _SEXAGESIMAL_HINT
        issues.append(
            ConfigIssue(
                path,
                code,
                message,
                hint,
                stage="schema",
                category="schema",
            )
        )
    return _ordered_issues(issues)


#: A YAML 1.1 sexagesimal number (``21:25``, ``-30:43:17.5``).  RadioSim's YAML
#: loader leaves these as text rather than reading them in base 60.
_SEXAGESIMAL_TEXT = re.compile(r"[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+(?:\.[0-9_]*)?")

_SEXAGESIMAL_HINT = (
    "This value is written in sexagesimal (base-60) form, which RadioSim does "
    "not read as a number. Write it as a decimal number -- an angle in decimal "
    "degrees, for example 21:25 -> 21.416667 and -30:43:17.5 -> -30.721528."
)


def _looks_sexagesimal(value: object) -> bool:
    return isinstance(value, str) and _SEXAGESIMAL_TEXT.fullmatch(value) is not None


def collect_schema_issues(data: Mapping[str, Any]) -> tuple[ConfigIssue, ...]:
    """Validate a complete document without constructing a partial model."""
    removed_beams = _removed_beam_schema_issues(data)
    removed_workflow = _removed_workflow_schema_issues(data)
    validation_data: Mapping[str, Any] = data
    if removed_beams or removed_workflow:
        validation_copy = dict(data)
        beams = data.get("beams")
        if isinstance(beams, Mapping):
            beam_mapping = cast(Mapping[str, object], beams)
            sanitized_beams = {
                key: value
                for key, value in beam_mapping.items()
                if key not in _REMOVED_BEAM_FIELD_GUIDANCE
            }
            if "mode" not in sanitized_beams:
                sanitized_beams = {"mode": "analytic"}
            validation_copy["beams"] = sanitized_beams
        workflow = data.get("workflow")
        if isinstance(workflow, Mapping):
            workflow_mapping = cast(Mapping[str, object], workflow)
            sanitized_workflow = {
                key: value
                for key, value in workflow_mapping.items()
                if key
                not in {
                    "overwrite",
                    "skip_overwrite_confirmation",
                    "prompt_for_output_suffix",
                }
            }
            if sanitized_workflow.get("result_format") == "json":
                sanitized_workflow["result_format"] = "hdf5"
            validation_copy["workflow"] = sanitized_workflow
        validation_data = validation_copy
    try:
        _ = RadioSimConfig.model_validate(dict(validation_data))
    except ValidationError as error:
        return _ordered_issues(
            (
                *removed_beams,
                *removed_workflow,
                *schema_issues_from_validation_error(error),
            )
        )
    return _ordered_issues((*removed_beams, *removed_workflow))


_ENVIRONMENT_PATH = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")


def _yaml_parse_issue(
    path: Path,
    code: str,
    message: str,
    hint: str | None = None,
) -> ConfigIssue:
    return ConfigIssue(
        "configuration_source.config_path",
        code,
        f"{message}: {path}",
        hint,
        stage="source",
        category="source",
    )


def load_config(
    path: str | Path,
    *,
    overrides: SimulationOverrides | None = None,
    workflow_overrides: WorkflowOverrides | None = None,
    check_input_paths: bool = True,
) -> ResolvedConfiguration:
    """Load YAML and resolve it through the shared configuration pipeline."""
    from radiosim.io.config_resolution import (
        ConfigParseError,
        ConfigurationSource,
        resolve_config,
    )
    from radiosim.io.yaml_loader import safe_load as radiosim_yaml_safe_load

    invocation_dir = Path.cwd().resolve(strict=False)
    source = ConfigurationSource.for_yaml(
        path,
        invocation_dir=invocation_dir,
        label=f"yaml:{path}",
    )
    config_path = source.config_path
    assert config_path is not None
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            # RadioSim's loader: SafeLoader without YAML 1.1 sexagesimal and
            # leading-zero octal numbers, which silently changed values.
            loaded: object = radiosim_yaml_safe_load(stream)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        problem = getattr(error, "problem", None) or "invalid YAML syntax"
        location = ""
        if mark is not None:
            location = f" at line {mark.line + 1}, column {mark.column + 1}"
        raise ConfigParseError(
            [
                _yaml_parse_issue(
                    config_path,
                    "yaml_syntax_error",
                    f"could not parse YAML{location} ({problem})",
                    "Correct the YAML syntax and load the file again.",
                )
            ]
        ) from error
    except UnicodeError as error:
        raise ConfigParseError(
            [
                _yaml_parse_issue(
                    config_path,
                    "config_decode_error",
                    "configuration file is not valid UTF-8 text",
                )
            ]
        ) from error
    except OSError as error:
        detail = error.strerror or type(error).__name__
        raise ConfigParseError(
            [
                _yaml_parse_issue(
                    config_path,
                    "config_read_error",
                    f"could not read configuration file ({detail})",
                )
            ]
        ) from error

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, Mapping):
        raise ConfigParseError(
            [
                _yaml_parse_issue(
                    config_path,
                    "yaml_root_not_mapping",
                    "configuration YAML root must be a mapping",
                    "Use top-level sections such as instrument, sky_model, and obs_time.",
                )
            ]
        )
    return resolve_config(
        cast(Mapping[str, object], loaded),
        source=source,
        overrides=overrides,
        workflow_overrides=workflow_overrides,
        check_input_paths=check_input_paths,
    )


def _require_input_config(config: object) -> RadioSimConfig:
    if type(config) is not RadioSimConfig:
        raise TypeError("dump_config accepts only RadioSimConfig input models")
    return config


def dump_config(config: RadioSimConfig, path: str | Path) -> None:
    """Atomically serialize one user-input model as deterministic safe YAML."""
    from radiosim.io.config_resolution import ConfigPathError

    input_config = _require_input_config(config)

    invocation_dir = Path.cwd().resolve(strict=False)
    original = str(path)
    if _ENVIRONMENT_PATH.search(original):
        raise ConfigPathError(
            [
                ConfigIssue(
                    "path",
                    "environment_path_syntax",
                    "environment-variable syntax is not allowed in dump paths",
                    "Expand the variable before calling dump_config.",
                    stage="path",
                    category="path",
                )
            ]
        )
    destination = Path(path).expanduser()
    if not destination.is_absolute():
        destination = invocation_dir / destination
    destination = destination.resolve(strict=False)
    parent = destination.parent
    if not parent.exists():
        raise FileNotFoundError(
            f"dump_config destination parent does not exist: {parent}"
        )
    if not parent.is_dir():
        raise NotADirectoryError(
            f"dump_config destination parent is not a directory: {parent}"
        )
    if destination.exists() and not destination.is_file():
        raise IsADirectoryError(
            f"dump_config destination is not a regular file: {destination}"
        )

    document = input_config.model_dump(mode="json")
    serialized = yaml.safe_dump(
        document,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=False,
    )
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            _ = stream.write(serialized)
        _ = temporary_path.replace(destination)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


#: File name of the antenna layout ``radiosim init`` writes next to its template.
DEFAULT_TEMPLATE_LAYOUT_NAME: Final = "antenna_layout.txt"

#: The five-antenna HERA-like layout the template names, in native RadioSim
#: format.  It is written beside the template rather than read from the
#: repository's ``antenna_layout_examples/``, which an installed package does
#: not ship, so the template runs wherever it is created.
_DEFAULT_TEMPLATE_LAYOUT: Final = (
    "# HERA-like 5-antenna layout written by `radiosim init`\n"
    "# East-North-Up offsets in metres from the array centre; 14 m dishes\n"
    "\n"
    "Name    Number  BeamID  E       N       U       Diameter\n"
    "HH000   0       0       0.00    0.00    0.0     14.0\n"
    "HH001   1       0       14.60   0.00    0.0     14.0\n"
    "HH002   2       0       29.20   0.00    0.0     14.0\n"
    "HH003   3       0       7.30    12.64   0.0     14.0\n"
    "HH004   4       0       21.90   12.64   0.0     14.0\n"
)

#: Run directory the template's workflow publishes under ``output_dir``.
_DEFAULT_TEMPLATE_RUN_SUBDIR: Final = "starter"


@dataclass(frozen=True, slots=True)
class DefaultConfigFiles:
    """The files ``create_default_config`` wrote and where a run publishes."""

    config_path: Path
    layout_path: Path
    #: The run directory a first run of the unedited template creates.
    result_dir: Path


def create_default_config(output_path: str | Path) -> DefaultConfigFiles:
    """Write a runnable starter configuration and the layout it names.

    The template is a complete, valid document: a five-antenna HERA-like
    array at the HERA site, ten synthetic ``test_sources`` with a flat
    spectrum (no download), two 60 s integrations in three 1 MHz channels at 100-102 MHz, the
    ``rime`` solver on the NumPy backend, and ``offline: true``.  Its
    layout is written next to it as ``antenna_layout.txt``, and its workflow
    saves an HDF5 result, so running it unedited writes
    ``output/starter/visibilities.h5`` beside the template (a later run
    takes the next free ``starter-NNN`` directory).

    Parameters
    ----------
    output_path : str or Path
        Path of the YAML template to write.

    Returns
    -------
    DefaultConfigFiles
        The written template and layout, and the first run's result directory.
    """
    config_path = Path(output_path)
    layout_path = config_path.parent / DEFAULT_TEMPLATE_LAYOUT_NAME
    template = {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": DEFAULT_TEMPLATE_LAYOUT_NAME,
                "format": "radiosim",
                "telescope_name": "HERA-like starter array",
            },
            "location": {
                "longitude_deg": 21.4283,
                "latitude_deg": -30.72152,
                "height_m": 1051.69,
            },
            "default_diameter_m": 14.0,
        },
        "baseline_selection": {"correlations": "all"},
        "sky_model": {
            "sources": [
                {
                    "kind": "test_sources",
                    "num_sources": 10,
                    "distribution": "random",
                    "seed": 42,
                    "flux_min": 1.0,
                    "flux_max": 5.0,
                    "dec_deg": -30.72,
                    "dec_range_deg": 10.0,
                    "spectral_index": 0.0,
                }
            ]
        },
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 120.0,
            "time_step_seconds": 60.0,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [100_000_000.0, 101_000_000.0, 102_000_000.0],
            "channel_widths_hz": [1_000_000.0, 1_000_000.0, 1_000_000.0],
        },
        "execution": {
            "backend": "numpy",
            "precision": {"preset": "double"},
            "simulator": "rime",
            "offline": True,
        },
        "workflow": {
            "output_dir": "output",
            "run_subdir": _DEFAULT_TEMPLATE_RUN_SUBDIR,
            "result_filename": "visibilities",
            "result_format": "hdf5",
            "collision_policy": "suffix",
            "save_results": True,
            "plot_results": False,
            "open_plots_in_browser": False,
            "save_log": False,
            "visibility_phase_unit": "radians",
        },
    }
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(template, stream, default_flow_style=False, sort_keys=False)
    _ = layout_path.write_text(_DEFAULT_TEMPLATE_LAYOUT, encoding="utf-8")
    return DefaultConfigFiles(
        config_path=config_path,
        layout_path=layout_path,
        result_dir=config_path.parent / "output" / _DEFAULT_TEMPLATE_RUN_SUBDIR,
    )


__all__ = [
    "BaselineSelectionConfig",
    "BbsSourceConfig",
    "CliWorkflowConfig",
    "ConfigIssue",
    "CustomRegisteredSourceConfig",
    "DEFAULT_TEMPLATE_LAYOUT_NAME",
    "DefaultConfigFiles",
    "DiffuseSkySourceConfig",
    "ExecutionConfig",
    "ExplicitFrequencyConfig",
    "FitsImageSourceConfig",
    "FrequencyGridConfig",
    "FrozenDict",
    "GleamSourceConfig",
    "InstrumentConfig",
    "InstrumentLocationConfig",
    "JaxExecutionConfig",
    "LotssSourceConfig",
    "MalsSourceConfig",
    "ObsFrequencyConfig",
    "ObsTimeConfig",
    "PrecisionInput",
    "PyradioskyFileSourceConfig",
    "Pysm3SourceConfig",
    "RacsSourceConfig",
    "RadioSimConfig",
    "RealisticForegroundSourceConfig",
    "SkyFootprintInput",
    "SkyLoadingConfig",
    "SkyModelConfig",
    "SkyModelPrecisionInput",
    "SkyProvenanceInput",
    "CoordinateRangeRegionConfig",
    "SkyCircleRegionConfig",
    "SkyRectangleRegionConfig",
    "SkyRegionEntryConfig",
    "SkySourceConfig",
    "Skyh5MultifileSourceConfig",
    "SolverExecutionConfig",
    "StrictFrozenModel",
    "TestSourcesConfig",
    "VisibilityConfig",
    "build_sky_region",
    "collect_config_issues",
    "collect_schema_issues",
    "collect_semantic_issues",
    "collect_unsupported_issues",
    "create_default_config",
    "dump_config",
    "load_config",
    "parse_sky_source_config",
    "schema_issues_from_validation_error",
]
