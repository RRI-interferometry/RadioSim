"""Frozen container dataclasses for sky payloads.

Public surface — re-exports every container so callers don't need to
know which sub-module each class lives in. The dedicated modules
(``footprint``, ``provenance``, ``point``, ``healpix``) are still
importable directly when stricter dependency hygiene is wanted.
"""

from .footprint import (
    DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    MonopoleConvention,
    SkyCoverage,
    SkyFootprint,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from .healpix import HealpixData
from .point import (
    PointMetadata,
    PointMorphology,
    PointPolarization,
    PointSourceData,
    PointSpectrum,
    SourceArrays,
    TangentPolarizationFrame,
    empty_source_arrays,
)
from .polarization_materialization import (
    PolarizationMaterialization,
    PolarizationMaterializationEvidence,
    PolarizationOperation,
)
from .provenance import SkyProvenance
from .subtraction_report import SourceSubtractionReport, UnremovedSource

__all__ = [
    "DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME",
    "DEFAULT_COVERAGE_FOOTPRINT_NSIDE",
    "HealpixData",
    "MonopoleConvention",
    "PolarizationOperation",
    "PolarizationMaterialization",
    "PolarizationMaterializationEvidence",
    "PointMetadata",
    "PointMorphology",
    "PointPolarization",
    "PointSourceData",
    "PointSpectrum",
    "SkyCoverage",
    "SkyFootprint",
    "SkyProvenance",
    "TangentPolarizationFrame",
    "SourceArrays",
    "SourceSubtractionReport",
    "SourceSubtractionStatus",
    "SubtractionGateMode",
    "UnremovedSource",
    "empty_source_arrays",
]
