"""Mutation-free sky-model operations.

Groups the functional transforms, factory constructors, spatial region
filters, and conversion/subtraction helpers that operate on
:class:`~radiosim.core.sky.SkyModel` without mutating stored payloads.

The parallel-loading machinery lives in :mod:`.parallel`; the linear
polarisation diagnostic now lives in
:mod:`radiosim.core.sky.diagnostics.polarization`.
"""

from __future__ import annotations

from .convert import (
    bin_per_channel_flux,
    bin_scaled_flux,
    healpix_map_to_point_arrays,
    point_sources_to_healpix_maps,
)
from .factories import (
    create_empty,
    create_from_arrays,
    create_from_freq_dict_maps,
    create_test_sources,
)
from .frame_conversion import (
    convert_healpix_frame,
    frame_rotation_matrix,
    galactic_to_icrs_matrix,
    rotate_linear_polarization,
    rotate_scalar_map,
)
from .frequency_grid import (
    conform_sky_frequencies,
    resample_frequency_planes,
    resample_sky_frequencies,
)
from .operations import (
    materialize_healpix_model,
    materialize_point_sources_model,
    with_memmap_backing,
    with_monopole,
    with_monopole_subtracted,
)
from .parallel import (
    LOADER_EXECUTION_HISTORY_PREFIX,
    LoaderExecutionRecord,
    SkyLoadAggregateError,
    SkyLoadError,
    WorkerPolicyError,
    load_models_parallel,
    recommend_executor_for_loaders,
)
from .region import (
    CoordinateRangeRegion,
    SkyCircleRegion,
    SkyRectangleRegion,
    SkyRegion,
    UnionRegion,
)
from .subtraction import subtract_bright_sources

__all__ = [
    # factories
    "create_empty",
    "create_from_arrays",
    "create_from_freq_dict_maps",
    "create_test_sources",
    # transforms
    "materialize_healpix_model",
    "materialize_point_sources_model",
    "with_memmap_backing",
    "with_monopole",
    "with_monopole_subtracted",
    # frequency grids (D10)
    "conform_sky_frequencies",
    "resample_frequency_planes",
    "resample_sky_frequencies",
    # conversion
    "bin_per_channel_flux",
    "bin_scaled_flux",
    "healpix_map_to_point_arrays",
    "point_sources_to_healpix_maps",
    # regions
    "SkyRegion",
    "SkyCircleRegion",
    "CoordinateRangeRegion",
    "SkyRectangleRegion",
    "UnionRegion",
    # subtraction
    "subtract_bright_sources",
    # frame conversion
    "convert_healpix_frame",
    "frame_rotation_matrix",
    "galactic_to_icrs_matrix",
    "rotate_linear_polarization",
    "rotate_scalar_map",
    # parallel loading
    "SkyLoadError",
    "SkyLoadAggregateError",
    "WorkerPolicyError",
    "LoaderExecutionRecord",
    "LOADER_EXECUTION_HISTORY_PREFIX",
    "load_models_parallel",
    "recommend_executor_for_loaders",
]
