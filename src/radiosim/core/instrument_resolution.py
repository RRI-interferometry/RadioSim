"""Instrument-source normalization and final metadata resolution.

Source loading first produces a diameter-incomplete staging inventory.  The
resolution step then applies identity and diameter precedence and freezes a
complete canonical instrument for baseline generation and Simulator integration.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib import import_module
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.instrument import (
    AntennaFieldSource,
    AntennaId,
    AntennaProvenance,
    ResolvedAntenna,
    ResolvedEarthLocation,
    ResolvedInstrument,
    _create_resolved_instrument,  # pyright: ignore[reportPrivateUsage]
)
from radiosim.io.instrument_config import (
    AntennaNumberReference,
    InstrumentConfig,
    KnownTelescopeSourceConfig,
)
from radiosim.utils.geodesy import (
    SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M,
    SiteCoordinateError,
    SiteHeightError,
    validate_site_height_m,
    validate_site_latitude_deg,
    validate_site_longitude_deg,
)

if TYPE_CHECKING:
    from radiosim.io.instrument_sources import (
        DatasetTelescopeLoader,
        InternetConfiguration,
        KnownTelescopeLoader,
        LoadedInstrumentSource,
        ModuleImporter,
    )

_MAX_ANTENNA_NUMBER = 2_147_483_647
_LOCATION_MATCH_THRESHOLD_M = 1.0
PositionFrame = Literal["enu", "relative_ecef"]


class InstrumentResolutionError(ValueError):
    """Base class for instrument-resolution failures."""


class InstrumentSourceError(InstrumentResolutionError):
    """The selected source could not provide coherent instrument metadata."""


class InstrumentFormatError(InstrumentSourceError):
    """A retained source format is malformed or structurally incoherent."""


class TelescopeNotFoundError(InstrumentSourceError):
    """A requested known telescope is absent from pyuvdata/Astropy metadata."""


class OptionalInstrumentDependencyError(InstrumentSourceError):
    """A dependency needed by the selected source is unavailable."""


class InstrumentLocationMismatchError(InstrumentResolutionError):
    """Explicit and embedded Earth locations describe different references."""


class AntennaIdentifierError(InstrumentResolutionError):
    """An antenna number, name, or repeated-record identity is invalid."""


class DuplicateAntennaError(AntennaIdentifierError):
    """Two source records share a canonical name or number."""


class CoordinateFrameError(InstrumentResolutionError):
    """A source coordinate frame is unsupported or conversion failed."""


class InvalidAntennaPositionError(InstrumentResolutionError):
    """An antenna position is malformed or non-finite."""


class EmptyInstrumentError(InstrumentResolutionError):
    """The selected source contains no antennas."""


class DiameterResolutionError(InstrumentResolutionError):
    """A present source diameter is malformed, non-finite, or non-positive."""


class UnknownDiameterOverrideError(DiameterResolutionError):
    """A diameter override is unknown or repeats a canonical antenna target."""


class UnknownMountOverrideError(InstrumentResolutionError):
    """A mount override is unknown or repeats a canonical antenna target."""


class _Quantity(Protocol):
    def to_value(self, unit: str) -> object: ...


class _EarthLocationValue(Protocol):
    x: _Quantity
    y: _Quantity
    z: _Quantity
    lon: _Quantity
    lat: _Quantity
    height: _Quantity


class _EarthLocationType(Protocol):
    def from_geodetic(
        self, longitude: float, latitude: float, height: float
    ) -> _EarthLocationValue: ...


class _CoordinatesModule(Protocol):
    EarthLocation: _EarthLocationType


class _AntennaIdentity(Protocol):
    @property
    def number(self) -> int: ...

    @property
    def name(self) -> str: ...

    @property
    def source_record(self) -> str: ...


@dataclass(frozen=True, slots=True)
class StagedAntenna:
    """One normalized antenna before diameter precedence is applied."""

    number: int
    name: str
    position_enu_m: tuple[float, float, float]
    source_diameter_m: float | None
    mount_type: str | None
    beam_id: int | str | None
    number_source: AntennaFieldSource
    name_source: AntennaFieldSource
    position_source: AntennaFieldSource
    diameter_source: AntennaFieldSource | None
    mount_source: AntennaFieldSource | None
    beam_id_source: AntennaFieldSource | None
    source_record: str


@dataclass(frozen=True, slots=True)
class StagedInstrumentProvenance:
    """Stable source and location facts retained for final resolution."""

    source_kind: str
    source_reference: str
    source_format: str | None
    registry_policy: str | None
    explicit_telescope_name: str | None
    embedded_telescope_name: str | None
    embedded_location_itrs_xyz_m: tuple[float, float, float] | None
    explicit_location_itrs_xyz_m: tuple[float, float, float] | None
    location_separation_m: float | None
    pyuvdata_version: str | None
    source_sha256: str | None
    antenna_numbering: str | None = None
    tile_height: str | None = None


@dataclass(frozen=True, slots=True)
class StagedInstrument:
    """Owned, deterministic, diameter-incomplete staging result."""

    location: ResolvedEarthLocation
    antennas: tuple[StagedAntenna, ...]
    provenance: StagedInstrumentProvenance


def _require_instrument_config(config: object) -> InstrumentConfig:
    if type(config) is not InstrumentConfig:
        raise TypeError("config must be an InstrumentConfig")
    return config


def _normalize_instrument_identity(value: object, *, reference: str) -> str:
    if not isinstance(value, str):
        raise InstrumentSourceError(
            f"{reference}: instrument identity must be a nonblank string"
        )
    normalized = unicodedata.normalize("NFC", value.strip())
    if not normalized:
        raise InstrumentSourceError(
            f"{reference}: instrument identity must be a nonblank string"
        )
    return str(normalized)


def _resolve_instrument_identity(
    config: InstrumentConfig,
    staged: StagedInstrument,
) -> tuple[str, AntennaFieldSource]:
    """Apply the exact known/local/dataset instrument-identity precedence."""
    canonical_config = _require_instrument_config(config)
    source = canonical_config.source
    provenance = staged.provenance

    if isinstance(source, KnownTelescopeSourceConfig):
        return source.name, AntennaFieldSource.KNOWN_TELESCOPE

    explicit = provenance.explicit_telescope_name
    embedded = provenance.embedded_telescope_name
    if source.format in {"radiosim", "casa_loc", "mwa_metafits"}:
        if explicit is None:
            raise InstrumentSourceError(
                f"{provenance.source_reference}: local layout instrument identity "
                "is missing"
            )
        return (
            _normalize_instrument_identity(
                explicit,
                reference=provenance.source_reference,
            ),
            AntennaFieldSource.EXPLICIT_CONFIG,
        )

    canonical_explicit = (
        _normalize_instrument_identity(
            explicit,
            reference=provenance.source_reference,
        )
        if explicit is not None
        else None
    )
    canonical_embedded = (
        _normalize_instrument_identity(
            embedded,
            reference=provenance.source_reference,
        )
        if embedded is not None
        else None
    )
    if canonical_explicit is not None and canonical_embedded is not None:
        if canonical_explicit != canonical_embedded:
            raise InstrumentSourceError(
                f"{provenance.source_reference}: explicit instrument identity "
                f"{canonical_explicit!r} does not match embedded telescope name "
                f"{canonical_embedded!r}"
            )
        return canonical_explicit, AntennaFieldSource.EXPLICIT_CONFIG
    if canonical_explicit is not None:
        return canonical_explicit, AntennaFieldSource.EXPLICIT_CONFIG
    if canonical_embedded is not None:
        return canonical_embedded, AntennaFieldSource.EMBEDDED_DATASET
    raise InstrumentSourceError(
        f"{provenance.source_reference}: dataset instrument identity is missing "
        "from both explicit configuration and embedded telescope metadata"
    )


def _index_diameter_overrides(
    config: InstrumentConfig,
    staged: StagedInstrument,
) -> dict[int, float]:
    """Resolve tagged overrides into a fresh canonical-number index."""
    canonical_config = _require_instrument_config(config)
    by_number = {antenna.number: antenna for antenna in staged.antennas}
    by_name = {antenna.name: antenna for antenna in staged.antennas}
    resolved: dict[int, float] = {}
    first_reference: dict[int, str] = {}
    source_reference = staged.provenance.source_reference

    for override in canonical_config.diameter_overrides:
        reference = override.antenna
        if isinstance(reference, AntennaNumberReference):
            shown = f"number {reference.number}"
            antenna = by_number.get(reference.number)
        else:
            shown = f"name {reference.name!r}"
            antenna = by_name.get(reference.name)
        if antenna is None:
            raise UnknownDiameterOverrideError(
                f"{source_reference}: unknown diameter override antenna {shown}"
            )
        prior = first_reference.get(antenna.number)
        if prior is not None:
            raise UnknownDiameterOverrideError(
                f"{source_reference}: multiple diameter overrides target antenna "
                f"{antenna.number}/{antenna.name!r}: {prior} and {shown}"
            )
        resolved[antenna.number] = float(override.diameter_m)
        first_reference[antenna.number] = shown
    return resolved


def _resolve_final_mounts(
    config: InstrumentConfig,
    staged: StagedInstrument,
) -> dict[int, tuple[str | None, AntennaFieldSource | None]]:
    """Apply override, configured array-wide, then source mount precedence.

    The configuration admits a mount only for the layout formats that record
    none, so a configured mount never replaces one a source carries.
    """
    canonical_config = _require_instrument_config(config)
    source_reference = staged.provenance.source_reference
    resolved: dict[int, tuple[str | None, AntennaFieldSource | None]] = {
        antenna.number: (
            (antenna.mount_type, antenna.mount_source)
            if canonical_config.mount_type is None
            else (canonical_config.mount_type, AntennaFieldSource.EXPLICIT_CONFIG)
        )
        for antenna in staged.antennas
    }
    by_name = {antenna.name: antenna.number for antenna in staged.antennas}
    first_reference: dict[int, str] = {}
    for override in canonical_config.mount_overrides:
        reference = override.antenna
        if isinstance(reference, AntennaNumberReference):
            shown = f"number {reference.number}"
            number = reference.number if reference.number in resolved else None
        else:
            shown = f"name {reference.name!r}"
            number = by_name.get(reference.name)
        if number is None:
            raise UnknownMountOverrideError(
                f"{source_reference}: unknown mount override antenna {shown}"
            )
        prior = first_reference.get(number)
        if prior is not None:
            raise UnknownMountOverrideError(
                f"{source_reference}: multiple mount overrides target antenna "
                f"{number}: {prior} and {shown}"
            )
        first_reference[number] = shown
        resolved[number] = (
            override.mount_type,
            AntennaFieldSource.EXPLICIT_OVERRIDE,
        )
    return resolved


def _resolve_final_diameters(
    config: InstrumentConfig,
    staged: StagedInstrument,
) -> dict[int, tuple[float, AntennaFieldSource]]:
    """Apply override, source, then configured-default diameter precedence."""
    canonical_config = _require_instrument_config(config)
    overrides = _index_diameter_overrides(canonical_config, staged)
    resolved: dict[int, tuple[float, AntennaFieldSource]] = {}
    incomplete: list[StagedAntenna] = []

    for antenna in sorted(staged.antennas, key=lambda item: item.number):
        source_diameter = normalize_source_diameter(
            antenna.source_diameter_m,
            reference=(f"{staged.provenance.source_reference} {antenna.source_record}"),
        )
        override = overrides.get(antenna.number)
        if override is not None:
            resolved[antenna.number] = (
                override,
                AntennaFieldSource.EXPLICIT_OVERRIDE,
            )
        elif source_diameter is not None:
            if antenna.diameter_source is None:
                raise DiameterResolutionError(
                    f"{staged.provenance.source_reference} "
                    f"{antenna.source_record}: present source diameter has no "
                    "source provenance"
                )
            resolved[antenna.number] = (
                source_diameter,
                antenna.diameter_source,
            )
        elif canonical_config.default_diameter_m is not None:
            resolved[antenna.number] = (
                float(canonical_config.default_diameter_m),
                AntennaFieldSource.CONFIG_DEFAULT,
            )
        else:
            incomplete.append(antenna)

    if incomplete:
        missing = ", ".join(
            f"{antenna.number}/{antenna.name!r}" for antenna in incomplete
        )
        raise DiameterResolutionError(
            f"{staged.provenance.source_reference}: incomplete antenna diameters: "
            f"{missing}"
        )
    return resolved


def normalize_antenna_number(value: object, *, reference: str) -> int:
    """Copy one semantically integral source value to a bounded built-in int."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise AntennaIdentifierError(
            f"{reference}: antenna number must be an integer in "
            f"0..{_MAX_ANTENNA_NUMBER}"
        )
    number = int(value)
    if not 0 <= number <= _MAX_ANTENNA_NUMBER:
        raise AntennaIdentifierError(
            f"{reference}: antenna number {number} is outside 0..{_MAX_ANTENNA_NUMBER}"
        )
    return number


def normalize_identity(value: object, *, reference: str, label: str) -> str:
    """Normalize a source identity using the accepted NFC/case-sensitive rule."""
    if not isinstance(value, str):
        raise AntennaIdentifierError(f"{reference}: {label} must be a string")
    normalized = unicodedata.normalize("NFC", value.strip())
    if not normalized:
        raise AntennaIdentifierError(f"{reference}: {label} must be nonblank")
    return str(normalized)


def normalize_mount(value: object | None, *, reference: str) -> str | None:
    """Normalize an optional mount name.

    The vocabulary is checked where the mount is used: by the receptor frame
    and by the beam body frame.
    """
    if value is None:
        return None
    try:
        return normalize_identity(value, reference=reference, label="mount type")
    except AntennaIdentifierError as error:
        raise InstrumentFormatError(str(error)) from error


def normalize_beam_id(value: object | None, *, reference: str) -> int | str | None:
    """Normalize an optional inert RadioSim BeamID."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise InstrumentFormatError(
            f"{reference}: BeamID must be a nonblank string or integer"
        )
    if isinstance(value, Integral):
        return int(value)
    if not isinstance(value, str):
        raise InstrumentFormatError(
            f"{reference}: BeamID must be a nonblank string or integer"
        )
    normalized = unicodedata.normalize("NFC", value.strip())
    if normalized in {"", "''", '""'}:
        raise InstrumentFormatError(
            f"{reference}: BeamID must be a nonblank string or integer"
        )
    return str(normalized)


def normalize_finite_float(
    value: object,
    *,
    reference: str,
    label: str,
    error_type: type[InstrumentResolutionError] = InvalidAntennaPositionError,
) -> float:
    """Copy one real source value to a finite float64-derived built-in float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise error_type(f"{reference}: {label} must be a real number")
    try:
        normalized = float(np.float64(value))
    except (OverflowError, TypeError, ValueError) as error:
        raise error_type(
            f"{reference}: {label} must be representable as float64"
        ) from error
    if not math.isfinite(normalized):
        raise error_type(f"{reference}: {label} must be finite")
    return 0.0 if normalized == 0.0 else normalized


def normalize_position(
    value: object,
    *,
    reference: str,
) -> tuple[float, float, float]:
    """Validate and own one exact three-component position."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise InvalidAntennaPositionError(
            f"{reference}: antenna position must contain exactly three values"
        )
    try:
        copied = tuple(cast(Iterable[object], value))
    except TypeError as error:
        raise InvalidAntennaPositionError(
            f"{reference}: antenna position must contain exactly three values"
        ) from error
    if len(copied) != 3:
        raise InvalidAntennaPositionError(
            f"{reference}: antenna position must contain exactly three values"
        )
    result = tuple(
        normalize_finite_float(
            component,
            reference=reference,
            label=f"position component {index}",
        )
        for index, component in enumerate(copied)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        norm = float(np.linalg.norm(np.asarray(result, dtype=np.float64)))
    if not math.isfinite(norm):
        raise InvalidAntennaPositionError(
            f"{reference}: antenna position has a non-finite derived norm"
        )
    return (result[0], result[1], result[2])


def normalize_source_diameter(
    value: object | None,
    *,
    reference: str,
) -> float | None:
    """Validate a present source diameter without filling missing values."""
    if value is None:
        return None
    diameter = normalize_finite_float(
        value,
        reference=reference,
        label="source diameter",
        error_type=DiameterResolutionError,
    )
    if diameter <= 0.0:
        raise DiameterResolutionError(
            f"{reference}: source diameter must be finite and positive"
        )
    return diameter


def validate_unique_antennas(
    antennas: Iterable[_AntennaIdentity],
    *,
    source_reference: str,
) -> None:
    """Reject duplicate canonical names and numbers in one selected source."""
    numbers: dict[int, str] = {}
    names: dict[str, str] = {}
    count = 0
    for antenna in antennas:
        count += 1
        number = antenna.number
        name = antenna.name
        record = antenna.source_record
        prior_number = numbers.get(number)
        if prior_number is not None:
            raise DuplicateAntennaError(
                f"{source_reference}: duplicate antenna number {number} at "
                f"{record}; first seen at {prior_number}"
            )
        prior_name = names.get(name)
        if prior_name is not None:
            raise DuplicateAntennaError(
                f"{source_reference}: duplicate antenna name {name!r} at "
                f"{record}; first seen at {prior_name}"
            )
        numbers[number] = record
        names[name] = record
    if count == 0:
        raise EmptyInstrumentError(
            f"{source_reference}: selected instrument source contains zero antennas"
        )


def _coordinates_module(
    module_importer: Callable[[str], object] = import_module,
    *,
    reference: str,
) -> _CoordinatesModule:
    try:
        return cast(_CoordinatesModule, module_importer("astropy.coordinates"))
    except (ImportError, ModuleNotFoundError) as error:
        raise OptionalInstrumentDependencyError(
            f"{reference}: instrument coordinates require astropy; "
            "install RadioSim dependencies"
        ) from error


def earth_location_facts(
    value: object,
    *,
    reference: str,
    module_importer: Callable[[str], object] = import_module,
) -> tuple[float, float, float, tuple[float, float, float]]:
    """Copy exact geodetic and ITRS facts from an EarthLocation only."""
    coordinates = _coordinates_module(module_importer, reference=reference)
    earth_location_type = cast(type[object], coordinates.EarthLocation)
    if not isinstance(value, earth_location_type):
        raise CoordinateFrameError(
            f"{reference}: embedded location must be astropy.coordinates.EarthLocation"
        )
    location = cast(_EarthLocationValue, value)
    longitude = normalize_finite_float(
        location.lon.to_value("deg"),
        reference=reference,
        label="longitude",
        error_type=CoordinateFrameError,
    )
    latitude = normalize_finite_float(
        location.lat.to_value("deg"),
        reference=reference,
        label="latitude",
        error_type=CoordinateFrameError,
    )
    height = normalize_finite_float(
        location.height.to_value("m"),
        reference=reference,
        label="height",
        error_type=CoordinateFrameError,
    )
    xyz = normalize_position(
        (
            location.x.to_value("m"),
            location.y.to_value("m"),
            location.z.to_value("m"),
        ),
        reference=f"{reference} ITRS",
    )
    return longitude, latitude, height, xyz


def _explicit_location(
    config: InstrumentConfig,
    *,
    module_importer: Callable[[str], object],
) -> tuple[float, float, float, tuple[float, float, float]] | None:
    """Return the configured geodetic triple, unchanged, and its ITRS position.

    The triple is what the user wrote, so it is the resolved location; reading
    it back from the geocentric position it generates would return it changed by
    up to about 2e-9 m in height and an ulp or so in the angles.
    """
    if config.location is None:
        return None
    coordinates = _coordinates_module(
        module_importer,
        reference="instrument.location",
    )
    try:
        location = coordinates.EarthLocation.from_geodetic(
            config.location.longitude_deg,
            config.location.latitude_deg,
            config.location.height_m,
        )
    except Exception as error:
        raise CoordinateFrameError(
            "instrument.location: could not construct the explicit Earth location"
        ) from error
    *_, xyz = earth_location_facts(
        location,
        reference="instrument.location",
        module_importer=module_importer,
    )
    return (
        config.location.longitude_deg,
        config.location.latitude_deg,
        config.location.height_m,
        xyz,
    )


def enu_from_relative_ecef(
    relative_ecef_m: npt.NDArray[np.float64],
    *,
    longitude_deg: float,
    latitude_deg: float,
    origin_offset_ecef_m: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Rotate ECEF vectors into the local east, north, up frame of a site.

    The vectors are never added to the site's geocentric position: near 5e6 m
    float64 values are 9e-10 m apart, so that sum (and the subtraction that
    undoes it) would round away digits the short vectors hold.

    Parameters
    ----------
    relative_ecef_m
        Vectors of shape ``(n, 3)`` along the ECEF axes, in metres, relative to
        the point they are stored about.
    longitude_deg, latitude_deg
        Geodetic coordinates of the site whose vertical is Up.
    origin_offset_ecef_m
        ECEF vector from the site to the point ``relative_ecef_m`` is stored
        about; omitted when the two are the same point.

    Returns
    -------
    numpy.ndarray
        Positions about the site, of shape ``(n, 3)``: east, north, up in metres.
    """
    longitude = math.radians(longitude_deg)
    latitude = math.radians(latitude_deg)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    vectors = np.asarray(relative_ecef_m, dtype=np.float64)
    if origin_offset_ecef_m is not None:
        vectors = vectors + np.asarray(origin_offset_ecef_m, dtype=np.float64)
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    # Written out, not as a matrix product, so no BLAS kernel sets the rounding.
    return np.stack(
        (
            -sin_lon * x + cos_lon * y,
            -sin_lat * cos_lon * x - sin_lat * sin_lon * y + cos_lat * z,
            cos_lat * cos_lon * x + cos_lat * sin_lon * y + sin_lat * z,
        ),
        axis=1,
    )


def _field_source(loaded: LoadedInstrumentSource) -> AntennaFieldSource:
    if loaded.source_kind == "known_telescope":
        return AntennaFieldSource.KNOWN_TELESCOPE
    if loaded.position_frame == "relative_ecef":
        return AntennaFieldSource.EMBEDDED_DATASET
    return AntennaFieldSource.LAYOUT_FILE


def resolve_instrument_source(
    config: InstrumentConfig,
    *,
    dataset_loader: DatasetTelescopeLoader | None = None,
    known_telescope_loader: KnownTelescopeLoader | None = None,
    module_importer: ModuleImporter = import_module,
    internet_config: InternetConfiguration | None = None,
    pyuvdata_version: str | None = None,
) -> StagedInstrument:
    """Resolve one typed source into deterministic diameter-incomplete ENU state."""
    # Imported here so source adapters can depend on this module's stable error
    # taxonomy without creating an import cycle.
    from radiosim.io.instrument_sources import load_instrument_source

    loaded = load_instrument_source(
        config.source,
        dataset_loader=dataset_loader,
        known_telescope_loader=known_telescope_loader,
        module_importer=module_importer,
        internet_config=internet_config,
        pyuvdata_version=pyuvdata_version,
    )
    explicit = _explicit_location(config, module_importer=module_importer)
    embedded = loaded.embedded_location
    separation: float | None = None

    if explicit is None and embedded is None:
        raise CoordinateFrameError(
            f"{loaded.source_reference}: selected source has no Earth location"
        )
    if explicit is not None:
        longitude, latitude, height, canonical_xyz = explicit
        location_source = AntennaFieldSource.EXPLICIT_CONFIG
        location_reference = "instrument.location"
    else:
        assert embedded is not None
        canonical_xyz = embedded.itrs_xyz_m
        location_source = _field_source(loaded)
        location_reference = embedded.reference
        longitude = embedded.longitude_deg
        latitude = embedded.latitude_deg
        height = embedded.height_m

    explicit_xyz = explicit[3] if explicit is not None else None
    embedded_xyz = embedded.itrs_xyz_m if embedded is not None else None
    if explicit_xyz is not None and embedded_xyz is not None:
        difference = np.asarray(explicit_xyz, dtype=np.float64) - np.asarray(
            embedded_xyz, dtype=np.float64
        )
        separation = float(np.linalg.norm(difference))
        if not math.isfinite(separation):
            raise CoordinateFrameError(
                f"{loaded.source_reference}: location separation is non-finite"
            )
        if separation > _LOCATION_MATCH_THRESHOLD_M:
            raise InstrumentLocationMismatchError(
                f"{loaded.source_reference}: explicit and embedded locations differ "
                f"by {separation:.9g} m, exceeding the 1.0 m threshold"
            )

    # Every resolved height passes the one site-height rule. An explicit height
    # is the configured value itself, already checked exactly; one embedded in a
    # dataset or registry entry was read back from geocentric coordinates, and
    # the round-trip tolerance keeps that conversion from turning an accepted
    # value (``0.0`` comes back as about ``-3e-10 m``) into a rejection.
    # The same rule governs the site latitude and longitude, whichever source
    # supplied them: an out-of-range value is rejected here, with the source
    # named, rather than wrapped onto another meridian.
    try:
        height = validate_site_height_m(
            height,
            field_name="height_m",
            round_trip_tolerance_m=SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M,
        )
        latitude = validate_site_latitude_deg(latitude, field_name="latitude_deg")
        longitude = validate_site_longitude_deg(longitude, field_name="longitude_deg")
    except (SiteHeightError, SiteCoordinateError) as error:
        raise CoordinateFrameError(f"{location_reference}: {error}") from error
    resolved_location = ResolvedEarthLocation(
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
        itrs_xyz_m=canonical_xyz,
        source=location_source,
        reference=location_reference,
    )

    positions: tuple[tuple[float, float, float], ...]
    if loaded.position_frame == "enu":
        positions = tuple(antenna.position_m for antenna in loaded.antennas)
    else:
        if embedded is None:
            raise CoordinateFrameError(
                f"{loaded.source_reference}: relative-ECEF positions require an "
                "embedded Earth location"
            )
        relative = np.asarray(
            [antenna.position_m for antenna in loaded.antennas], dtype=np.float64
        )
        # An explicit location is the origin of the local frame: the antennas
        # keep their places on the Earth and their positions are restated about
        # it, along its own east, north and up.
        offset = (
            np.asarray(embedded.itrs_xyz_m, dtype=np.float64)
            - np.asarray(explicit_xyz, dtype=np.float64)
            if explicit_xyz is not None
            else None
        )
        with np.errstate(over="ignore", invalid="ignore"):
            converted = enu_from_relative_ecef(
                relative,
                longitude_deg=resolved_location.longitude_deg,
                latitude_deg=resolved_location.latitude_deg,
                origin_offset_ecef_m=offset,
            )
        positions = tuple(
            normalize_position(
                converted[index],
                reference=(
                    f"{loaded.source_reference} {loaded.antennas[index].source_record}"
                ),
            )
            for index in range(len(loaded.antennas))
        )

    selected_source = _field_source(loaded)
    staged_antennas = tuple(
        StagedAntenna(
            number=antenna.number,
            name=antenna.name,
            position_enu_m=positions[index],
            source_diameter_m=antenna.source_diameter_m,
            mount_type=antenna.mount_type,
            beam_id=antenna.beam_id,
            number_source=(
                AntennaFieldSource.GENERATED
                if antenna.number_generated
                else selected_source
            ),
            name_source=(
                AntennaFieldSource.GENERATED
                if antenna.name_generated
                else selected_source
            ),
            position_source=selected_source,
            diameter_source=(
                selected_source if antenna.source_diameter_m is not None else None
            ),
            mount_source=(selected_source if antenna.mount_type is not None else None),
            beam_id_source=(selected_source if antenna.beam_id is not None else None),
            source_record=antenna.source_record,
        )
        for index, antenna in enumerate(loaded.antennas)
    )
    return StagedInstrument(
        location=resolved_location,
        antennas=staged_antennas,
        provenance=StagedInstrumentProvenance(
            source_kind=loaded.source_kind,
            source_reference=loaded.source_reference,
            source_format=loaded.source_format,
            registry_policy=loaded.registry_policy,
            explicit_telescope_name=loaded.explicit_telescope_name,
            embedded_telescope_name=loaded.embedded_telescope_name,
            embedded_location_itrs_xyz_m=embedded_xyz,
            explicit_location_itrs_xyz_m=explicit_xyz,
            location_separation_m=separation,
            pyuvdata_version=loaded.pyuvdata_version,
            source_sha256=loaded.source_sha256,
            antenna_numbering=loaded.antenna_numbering,
            tile_height=loaded.tile_height,
        ),
    )


def _finalize_staged_instrument(
    config: InstrumentConfig,
    staged: StagedInstrument,
) -> ResolvedInstrument:
    """Finalize accepted staging without repeating source or coordinate work."""
    canonical_config = _require_instrument_config(config)
    name, name_source = _resolve_instrument_identity(canonical_config, staged)
    diameters = _resolve_final_diameters(canonical_config, staged)
    mounts = _resolve_final_mounts(canonical_config, staged)
    resolved_antennas: list[ResolvedAntenna] = []
    for antenna in sorted(staged.antennas, key=lambda item: item.number):
        diameter, diameter_source = diameters[antenna.number]
        mount_type, mount_source = mounts[antenna.number]
        identity_source = (
            AntennaFieldSource.GENERATED
            if AntennaFieldSource.GENERATED
            in {antenna.number_source, antenna.name_source}
            else antenna.number_source
        )
        resolved_antennas.append(
            ResolvedAntenna(
                id=AntennaId(number=antenna.number, name=antenna.name),
                position_enu_m=antenna.position_enu_m,
                diameter_m=diameter,
                mount_type=mount_type,
                beam_id=antenna.beam_id,
                provenance=AntennaProvenance(
                    identity_source=identity_source,
                    position_source=antenna.position_source,
                    diameter_source=diameter_source,
                    source_diameter_m=antenna.source_diameter_m,
                    mount_source=mount_source,
                    beam_id_source=antenna.beam_id_source,
                    source_record=antenna.source_record,
                ),
            )
        )

    provenance = staged.provenance
    return _create_resolved_instrument(
        name=name,
        location=staged.location,
        antennas=resolved_antennas,
        source_kind=provenance.source_kind,
        source_reference=provenance.source_reference,
        source_format=provenance.source_format,
        registry_policy=provenance.registry_policy,
        telescope_name_source=name_source,
        location_source=staged.location.source,
        source_location_itrs_xyz_m=provenance.embedded_location_itrs_xyz_m,
        location_separation_m=provenance.location_separation_m,
        pyuvdata_version=provenance.pyuvdata_version,
        source_sha256=provenance.source_sha256,
        antenna_numbering=provenance.antenna_numbering,
        tile_height=provenance.tile_height,
    )


def resolve_instrument(
    config: InstrumentConfig,
    *,
    dataset_loader: DatasetTelescopeLoader | None = None,
    known_telescope_loader: KnownTelescopeLoader | None = None,
    module_importer: ModuleImporter = import_module,
    internet_config: InternetConfiguration | None = None,
    pyuvdata_version: str | None = None,
) -> ResolvedInstrument:
    """Resolve one strict typed input into a complete canonical instrument."""
    canonical_config = _require_instrument_config(config)
    staged = resolve_instrument_source(
        canonical_config,
        dataset_loader=dataset_loader,
        known_telescope_loader=known_telescope_loader,
        module_importer=module_importer,
        internet_config=internet_config,
        pyuvdata_version=pyuvdata_version,
    )
    return _finalize_staged_instrument(canonical_config, staged)


__all__ = [
    "AntennaIdentifierError",
    "CoordinateFrameError",
    "DiameterResolutionError",
    "DuplicateAntennaError",
    "EmptyInstrumentError",
    "InstrumentFormatError",
    "InstrumentLocationMismatchError",
    "InstrumentResolutionError",
    "InstrumentSourceError",
    "InvalidAntennaPositionError",
    "OptionalInstrumentDependencyError",
    "TelescopeNotFoundError",
    "UnknownDiameterOverrideError",
    "UnknownMountOverrideError",
    "resolve_instrument",
    "resolve_instrument_source",
]
