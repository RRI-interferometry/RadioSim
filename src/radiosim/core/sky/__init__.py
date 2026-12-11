"""Unified sky model package for RadioSim.

Use :func:`prepare_sky_model` as the canonical user entry point for combining
and materialising sky models.  The lower-level ``_combine_models`` engine
lives in :mod:`radiosim.core.sky.combine` and is intended for advanced /
internal use.

Sparse :class:`HealpixData` is the canonical form for partial-sky inputs and
propagates losslessly through load → combine → simulate.  Operations that
genuinely need a full-sky array (plotting, harmonic regridding, lightcurves,
observability projections, bright-source subtraction) raise — densify
explicitly with ``sky.replace(healpix=sky.healpix.to_dense())`` rather than
relying on implicit densification.

Subpackages :mod:`.support`, :mod:`.recipes`, and :mod:`.io` expose selective
re-exports of their most useful helpers; the imports below remain the canonical
top-level public surface.
"""

from .combine.options import PrepareSkyOptions
from .combine.pipeline import prepare_sky_model
from .combine.regrid import regrid_healpix_model
from .containers import (
    CmbBrightness,
    HealpixData,
    InpaintMethod,
    InpaintSettings,
    MonopoleConvention,
    PointPiecewiseSpectrum,
    PointPolarizationTable,
    PointSourceData,
    PointSpectrum,
    SkyCoverage,
    SkyFootprint,
    SkyProvenance,
    SourceArrays,
    SourceSubtractionReport,
    SourceSubtractionStatus,
    SubtractionGateMode,
    UnremovedSource,
)
from .containers.constants import (
    C_LIGHT,
    H_PLANCK,
    K_BOLTZMANN,
    BrightnessConversion,
    SpectralType,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
)
from .containers.model import (
    SkyFormat,
    SkyModel,
)
from .containers.spectral import apply_faraday_rotation, compute_spectral_scale
from .diagnostics.discovery import (
    estimate_healpix_memory,
    get_catalog_info,
    list_all_models,
)
from .diagnostics.polarization import compute_linear_polarization
from .io import load_skyh5, save_skyh5, to_pyradiosky
from .loaders import (
    load_3c,
    load_bbs,
    load_diffuse_sky,
    load_extragalactic_point_sources,
    load_fits_image,
    load_gleam,
    load_lotss,
    load_mals,
    load_nvss,
    load_poisson_confusion,
    load_pyradiosky_file,
    load_pysm3,
    load_racs,
    load_skyh5_multifile,
    load_sumss,
    load_test_sources,
    load_tgss,
    load_vlass,
    load_vlssr,
    load_wenss,
)
from .loaders.bbs import write_bbs
from .operations.factories import create_empty, create_from_arrays, create_test_sources
from .operations.frame_conversion import (
    convert_healpix_frame,
    frame_rotation_matrix,
    galactic_to_icrs_matrix,
    rotate_linear_polarization,
    rotate_scalar_map,
)
from .operations.frequency_grid import (
    conform_sky_frequencies,
    resample_sky_frequencies,
)
from .operations.operations import (
    materialize_healpix_model,
    materialize_point_sources_model,
    with_memmap_backing,
    with_monopole,
    with_monopole_subtracted,
)
from .operations.region import (
    CoordinateRangeRegion,
    SkyCircleRegion,
    SkyRectangleRegion,
    SkyRegion,
    UnionRegion,
)
from .operations.subtraction import subtract_bright_sources
from .recipes import realistic_foreground_sky

__all__ = [
    "SkyModel",
    "convert_healpix_frame",
    "frame_rotation_matrix",
    "galactic_to_icrs_matrix",
    "rotate_linear_polarization",
    "rotate_scalar_map",
    "SkyRegion",
    "create_empty",
    "create_from_arrays",
    "create_test_sources",
    "compute_linear_polarization",
    "materialize_healpix_model",
    "materialize_point_sources_model",
    "subtract_bright_sources",
    "with_memmap_backing",
    "with_monopole",
    "with_monopole_subtracted",
    "to_pyradiosky",
    "save_skyh5",
    "load_skyh5",
    "write_bbs",
    "SkyCircleRegion",
    "CoordinateRangeRegion",
    "SkyRectangleRegion",
    "UnionRegion",
    "realistic_foreground_sky",
    "K_BOLTZMANN",
    "C_LIGHT",
    "H_PLANCK",
    "BrightnessConversion",
    "SpectralType",
    "brightness_temp_to_flux_density",
    "flux_density_to_brightness_temp",
    "compute_spectral_scale",
    "apply_faraday_rotation",
    "SkyFormat",
    "SourceArrays",
    "PointSourceData",
    "PointSpectrum",
    "PointPiecewiseSpectrum",
    "PointPolarizationTable",
    "HealpixData",
    "SkyProvenance",
    "SkyCoverage",
    "SkyFootprint",
    "MonopoleConvention",
    "CmbBrightness",
    "InpaintMethod",
    "InpaintSettings",
    "SourceSubtractionReport",
    "SourceSubtractionStatus",
    "SubtractionGateMode",
    "UnremovedSource",
    "estimate_healpix_memory",
    "list_all_models",
    "get_catalog_info",
    "rayleigh_jeans_factor",
    # Loaders (typed re-exports)
    "load_gleam",
    "load_3c",
    "load_mals",
    "load_lotss",
    "load_nvss",
    "load_racs",
    "load_sumss",
    "load_tgss",
    "load_vlass",
    "load_vlssr",
    "load_wenss",
    "load_diffuse_sky",
    "load_pysm3",
    "load_fits_image",
    "load_pyradiosky_file",
    "load_bbs",
    "load_test_sources",
    "load_poisson_confusion",
    "load_extragalactic_point_sources",
    "load_skyh5_multifile",
    # Orchestration
    "PrepareSkyOptions",
    "prepare_sky_model",
    "regrid_healpix_model",
    "conform_sky_frequencies",
    "resample_sky_frequencies",
]
