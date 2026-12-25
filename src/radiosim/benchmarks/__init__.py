"""Reproducible backend benchmarks.

RadioSim publishes no speed claim without a record. This package is the record:
:mod:`radiosim.benchmarks.record` defines the schema, which is complete or it is
an error, and :mod:`radiosim.benchmarks.harness` defines the measurement
discipline that fills it in.

The benchmarks themselves live in ``tests/performance/`` behind the
``performance`` and ``slow`` markers, so they never gate CI. Run them with::

    pixi run bench

Output lands in ``output/benchmarks/<UTC timestamp>-<host tag>.json``.

Importing this package pulls in NumPy and the standard library only; no backend,
no solver, and no optional dependency is imported at module load, so the
package-level import laziness the rest of RadioSim maintains is preserved.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from radiosim.benchmarks.harness import (
    DEFAULT_STEADY_STATE_ITERATIONS,
    BackendFacts,
    BenchmarkBackendSelection,
    Deviation,
    EnvironmentFacts,
    TimingMeasurement,
    WorkloadShape,
    benchmark_backend_selection,
    benchmark_filename,
    benchmark_output_directory,
    build_perf001_workload_record,
    build_record,
    compare_to_reference,
    describe_backend,
    describe_environment,
    describe_perf001_provenance,
    measure_kernel_memory_scaling,
    measure_perf001_backend_resolution,
    measure_perf001_memory_scaling_pair,
    measure_perf001_solver_memory_pair,
    measure_perf001_solver_retracing_pair,
    measure_perf001_synthetic_retracing_pair,
    measure_retracing,
    perf001_control_identity_sha256,
    perf001_input_identity_sha256,
    time_backend_call,
    verify_required_benchmark_accelerator,
)
from radiosim.benchmarks.record import (
    BENCHMARK_SCHEMA_VERSION,
    MEMORY_SCALING_SCHEMA_VERSION,
    PERF001_BACKEND_RESOLUTION_SCHEMA_VERSION,
    PERF001_MEMORY_SCALING_SCHEMA_VERSION,
    PERF001_PROVENANCE_SCHEMA_VERSION,
    PERF001_RETRACING_SCHEMA_VERSION,
    PERF001_SOLVER_MEMORY_SCHEMA_VERSION,
    PERF001_TARGET_KERNEL_PAIRS_BY_BUCKET_POLICY,
    PERF001_WORKLOAD_SCHEMA_VERSION,
    RETRACING_SCHEMA_VERSION,
    AcceleratorFacts,
    BackendResolutionRecord,
    BenchmarkDocument,
    BenchmarkRecord,
    BenchmarkRecordError,
    ContractionSignatureObservation,
    DeviceMemoryMeasurement,
    MeasurementContext,
    MemoryScalingRecord,
    MemoryScalingRecordV2,
    Perf001Provenance,
    RetracingRecord,
    RetracingRecordV2,
    SolverMemoryRecord,
    WorkloadBenchmarkRecordV2,
    records_are_complete,
    write_benchmark_document,
)

__all__ = [
    "BENCHMARK_SCHEMA_VERSION",
    "DEFAULT_STEADY_STATE_ITERATIONS",
    "MEMORY_SCALING_SCHEMA_VERSION",
    "PERF001_BACKEND_RESOLUTION_SCHEMA_VERSION",
    "PERF001_MEMORY_SCALING_SCHEMA_VERSION",
    "PERF001_PROVENANCE_SCHEMA_VERSION",
    "PERF001_RETRACING_SCHEMA_VERSION",
    "PERF001_SOLVER_MEMORY_SCHEMA_VERSION",
    "PERF001_TARGET_KERNEL_PAIRS_BY_BUCKET_POLICY",
    "PERF001_WORKLOAD_SCHEMA_VERSION",
    "RETRACING_SCHEMA_VERSION",
    "AcceleratorFacts",
    "BackendFacts",
    "BenchmarkBackendSelection",
    "BackendResolutionRecord",
    "BenchmarkDocument",
    "BenchmarkRecord",
    "BenchmarkRecordError",
    "ContractionSignatureObservation",
    "Deviation",
    "DeviceMemoryMeasurement",
    "EnvironmentFacts",
    "MeasurementContext",
    "MemoryScalingRecord",
    "MemoryScalingRecordV2",
    "Perf001Provenance",
    "RetracingRecord",
    "SCI004_BACKEND_PREDICATE_ID",
    "SCI004_BACKENDS",
    "SCI004_BENCHMARK_SCHEMA_VERSION",
    "SCI004_DIRECT_PREDICATE_ID",
    "SCI004_FIXTURE_IDS",
    "SCI004_PROVENANCE_SCHEMA_VERSION",
    "SCI004_SKY_REPRESENTATIONS",
    "SCI004_TOP_LEVEL_KEYS",
    "SCI004_WORKLOAD_INVENTORY",
    "SCI004_WORKLOAD_KEYS",
    "Sci004WorkloadIdentity",
    "sci004_claims_not_licensed",
    "RetracingRecordV2",
    "SolverMemoryRecord",
    "TimingMeasurement",
    "WorkloadShape",
    "WorkloadBenchmarkRecordV2",
    "benchmark_filename",
    "benchmark_output_directory",
    "benchmark_backend_selection",
    "build_record",
    "build_perf001_workload_record",
    "compare_to_reference",
    "describe_backend",
    "describe_environment",
    "describe_perf001_provenance",
    "measure_perf001_memory_scaling_pair",
    "measure_perf001_backend_resolution",
    "measure_perf001_solver_memory_pair",
    "measure_perf001_solver_retracing_pair",
    "measure_perf001_synthetic_retracing_pair",
    "measure_kernel_memory_scaling",
    "measure_retracing",
    "perf001_control_identity_sha256",
    "perf001_input_identity_sha256",
    "records_are_complete",
    "time_backend_call",
    "verify_required_benchmark_accelerator",
    "write_benchmark_document",
]


# ---------------------------------------------------------------------------
# The non-gating m-mode benchmark record surface
# ---------------------------------------------------------------------------

#: Top-level and provenance schema literals of the m-mode benchmark record.  It
#: defines its own schema rather than extending the v2 benchmark records: every
#: m-mode row joins a frame certificate, scientific identity, deterministic block
#: schedule, and direct/backend comparison that those records have no analogue
#: for.
SCI004_BENCHMARK_SCHEMA_VERSION: Final = "radiosim.benchmark.sci004.v1"
SCI004_PROVENANCE_SCHEMA_VERSION: Final = "radiosim.benchmark.sci004.provenance.v1"

#: The record's exact top-level key set.
SCI004_TOP_LEVEL_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "provenance",
    "workloads",
)

#: The fixed fixture and backend axes, in record order.
#:
#: Only the three point-family groups are measured: the m-mode solver refuses
#: HEALPix-bearing and hybrid skies at ``run()``, so a row naming either would
#: record a run that characterizes nothing.
SCI004_FIXTURE_IDS: Final[tuple[str, ...]] = (
    "mmode_single_scalar_mode",
    "mmode_point_stokes_i",
    "mmode_point_full_stokes",
)
SCI004_BACKENDS: Final[tuple[str, ...]] = ("numpy", "jax", "dask")

#: The sky representation each fixture group carries: ``point`` for all three
#: groups, with positive point counts, zero for the absent HEALPix
#: representation, and distinct input identities across groups.
SCI004_SKY_REPRESENTATIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mmode_single_scalar_mode": "point",
        "mmode_point_stokes_i": "point",
        "mmode_point_full_stokes": "point",
    }
)

#: The exact ordered workload-row key set.
SCI004_WORKLOAD_KEYS: Final[tuple[str, ...]] = (
    "workload_id",
    "comparison_group_id",
    "fixture_id",
    "input_identity_sha256",
    "frame_certificate_sha256",
    "scientific_sha256",
    "result_cube_sha256",
    "source_sha",
    "working_tree_clean",
    "backend",
    "backend_runtime",
    "device_kind",
    "precision",
    "accumulation_dtype",
    "result_dtype",
    "workers",
    "n_antennas",
    "n_baselines",
    "n_frequencies",
    "sidereal_samples",
    "lmax",
    "mmax",
    "quadrature_nside",
    "n_point_sources",
    "n_healpix_pixels",
    "sky_representation",
    "working_memory_bytes",
    "resolved_block_dimensions",
    "timings",
    "memory",
    "direct_comparison",
    "backend_comparison",
    # ``dense_execution`` is the literal
    # ``numpy_host_v1`` on every row because the public solve path's dense
    # stages are backend-invariant -- ``contract_and_synthesize`` takes no
    # backend and ``request.backend`` reaches no dense array work -- and
    # ``kernel_backend_block`` is the status-discriminated object where the two
    # backend-routed kernel stages carry a real JAX or Dask measurement.  Together
    # they keep a row from reporting a NumPy run under another runtime's label.
    "dense_execution",
    "kernel_backend_block",
    "claims_not_licensed",
)

#: The two comparison predicate literals.
SCI004_DIRECT_PREDICATE_ID: Final = "sci004_two_tier_direct.v6"
SCI004_BACKEND_PREDICATE_ID: Final = "sci004_backend_complex128.v1"

#: The exact lexicographically sorted per-row array of claims a record does not
#: make.  A record describes only its nine measured CPU rows; timing values never
#: gate CI and imply neither a speedup nor a memory/accelerator advantage.
#: ``mmode_end_to_end_backend_execution`` is listed because ``request.backend``
#: does not reach the public dense stages, so no row may imply that it does.
_SCI004_CLAIMS_NOT_LICENSED: Final[tuple[str, ...]] = (
    "general_speedup",
    "gpu_or_accelerator_support",
    "mmode_end_to_end_backend_execution",
    "perf001_evidence_or_closure",
    "performance_regression_gate",
    "unmeasured_workloads",
)


def sci004_claims_not_licensed() -> tuple[str, ...]:
    """Return the sorted, unique per-row claim array."""
    return _SCI004_CLAIMS_NOT_LICENSED


@dataclass(frozen=True, slots=True)
class Sci004WorkloadIdentity:
    """One row of the fixed nine-row ``v1`` inventory."""

    fixture_id: str
    backend: str
    workload_id: str
    comparison_group_id: str
    sky_representation: str
    device_kind: str = "cpu"
    precision: str = "double"
    accumulation_dtype: str = "complex128"
    result_dtype: str = "complex128"


def _build_sci004_inventory() -> tuple[Sci004WorkloadIdentity, ...]:
    """Return the exact fixture-by-backend Cartesian product, in record order."""
    rows: list[Sci004WorkloadIdentity] = []
    for fixture in SCI004_FIXTURE_IDS:
        for backend in SCI004_BACKENDS:
            rows.append(
                Sci004WorkloadIdentity(
                    fixture_id=fixture,
                    backend=backend,
                    workload_id=f"{fixture}:{backend}:double",
                    comparison_group_id=fixture,
                    sky_representation=SCI004_SKY_REPRESENTATIONS[fixture],
                )
            )
    return tuple(rows)


#: Exactly nine rows, fixture-major then backend.
SCI004_WORKLOAD_INVENTORY: Final[tuple[Sci004WorkloadIdentity, ...]] = (
    _build_sci004_inventory()
)
