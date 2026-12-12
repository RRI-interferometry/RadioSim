"""Frozen container dataclasses for sky payloads.

Public surface — re-exports every container so callers don't need to
know which sub-module each class lives in. The dedicated modules
(``footprint``, ``provenance``, ``point``, ``healpix``) are still
importable directly when stricter dependency hygiene is wanted.
"""

from .footprint import (
    DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    CmbBrightness,
    InpaintMethod,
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
    PointPiecewiseSpectrum,
    PointPolarization,
    PointPolarizationTable,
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
from .subtraction_report import (
    InpaintSettings,
    SourceSubtractionReport,
    UnremovedSource,
)

__all__ = [
    "DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME",
    "DEFAULT_COVERAGE_FOOTPRINT_NSIDE",
    "CmbBrightness",
    "HealpixData",
    "InpaintMethod",
    "InpaintSettings",
    "MonopoleConvention",
    "PolarizationOperation",
    "PolarizationMaterialization",
    "PolarizationMaterializationEvidence",
    "PointMetadata",
    "PointMorphology",
    "PointPiecewiseSpectrum",
    "PointPolarization",
    "PointPolarizationTable",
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
