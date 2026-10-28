"""Schema and inventory checks for the non-gating m-mode benchmark record.

The m-mode benchmark record carries its own top-level schema literal
``radiosim.benchmark.sci004.v1`` rather than extending the v2 benchmark records:
every m-mode row joins a frame certificate, scientific identity, deterministic
block schedule, and direct/backend comparison those records have no analogue
for.

The ``v1`` record is a fixed Cartesian product -- fixtures
``mmode_single_scalar_mode``, ``mmode_point_stokes_i``,
``mmode_point_full_stokes`` crossed with backends ``numpy``, ``jax``, ``dask``
-- so ``comparison_group_id == fixture_id``,
``workload_id == fixture_id + ":" + backend + ":standard"``, and the array has
exactly nine rows.

**This module measures nothing and gates nothing.**  Timing values never gate
CI, so the module is marked ``performance`` and ``slow`` and the standard
``-m "not slow"`` gate never collects it.  What it binds is the record *schema
and inventory*, not any measured number.  Imports are function-local so each
test reports its own import failure.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.performance, pytest.mark.slow]

#: The exact top-level and provenance schema literals.
SCI004_BENCHMARK_SCHEMA = "radiosim.benchmark.sci004.v1"
SCI004_PROVENANCE_SCHEMA = "radiosim.benchmark.sci004.provenance.v1"

#: The exact top-level key set.
TOP_LEVEL_KEYS: tuple[str, ...] = ("schema_version", "provenance", "workloads")

#: The fixed fixture and backend axes, in record order.  Only the three
#: point-family groups are measured: the m-mode solver refuses HEALPix-bearing
#: and hybrid skies at ``run()``.
FIXTURE_IDS: tuple[str, ...] = (
    "mmode_single_scalar_mode",
    "mmode_point_stokes_i",
    "mmode_point_full_stokes",
)
BACKENDS: tuple[str, ...] = ("numpy", "jax", "dask")
WORKLOAD_COUNT = len(FIXTURE_IDS) * len(BACKENDS)

#: The exact workload-row key set, in order.
WORKLOAD_KEYS: tuple[str, ...] = (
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
    # ``dense_execution`` is the literal ``numpy_host_v1`` on every row, because
    # the public solve path's dense stages are backend-invariant --
    # ``contract_and_synthesize`` takes no backend and ``request.backend``
    # reaches no dense array work; the status-discriminated ``kernel_backend_block`` is where a real JAX or Dask
    # computation is retained, so a backend row states a measured kernel fact
    # instead of a NumPy run wearing another runtime's label.
    "dense_execution",
    "kernel_backend_block",
    "claims_not_licensed",
)

#: The exact lexicographically sorted claim array on every row.
#: ``mmode_end_to_end_backend_execution`` names a claim this record must never
#: make.
CLAIMS_NOT_LICENSED: tuple[str, ...] = (
    "general_speedup",
    "gpu_or_accelerator_support",
    "mmode_end_to_end_backend_execution",
    "perf001_evidence_or_closure",
    "performance_regression_gate",
    "unmeasured_workloads",
)

#: The two comparison predicate literals.
DIRECT_PREDICATE_ID = "sci004_two_tier_direct.v3"
BACKEND_PREDICATE_ID = "sci004_backend_complex128.v1"

# --- surface checks -----------------------------------------------------------


def test_the_perf001_record_surface_and_non_gating_markers_hold_today() -> None:
    """The general benchmark surface is intact and this module never gates.

    The m-mode schema is distinct from the general benchmark schema; and the
    ``performance``/``slow`` markers this module carries keep the standard
    ``-m "not slow"`` gate from collecting it.
    """
    from radiosim.benchmarks import (
        BENCHMARK_SCHEMA_VERSION,
        BenchmarkRecord,
        benchmark_output_directory,
    )

    assert BENCHMARK_SCHEMA_VERSION.startswith("radiosim.benchmark")
    assert BENCHMARK_SCHEMA_VERSION != SCI004_BENCHMARK_SCHEMA
    assert isinstance(BenchmarkRecord, type)
    assert callable(benchmark_output_directory)

    marks = {mark.name for mark in pytestmark}
    assert marks == {"performance", "slow"}


# --- record schema and inventory ----------------------------------------------


def test_the_sci004_record_declares_its_own_schema_literals() -> None:
    """The record uses ``radiosim.benchmark.sci004.v1``, its own schema."""
    from radiosim.benchmarks import (
        SCI004_BENCHMARK_SCHEMA_VERSION,
        SCI004_PROVENANCE_SCHEMA_VERSION,
        SCI004_TOP_LEVEL_KEYS,
    )

    assert SCI004_BENCHMARK_SCHEMA_VERSION == SCI004_BENCHMARK_SCHEMA
    assert SCI004_PROVENANCE_SCHEMA_VERSION == SCI004_PROVENANCE_SCHEMA
    assert tuple(SCI004_TOP_LEVEL_KEYS) == TOP_LEVEL_KEYS


def test_the_official_v1_inventory_is_the_exact_nine_row_product() -> None:
    """The fixed fixture-by-backend Cartesian product, in order."""
    from radiosim.benchmarks import SCI004_WORKLOAD_INVENTORY

    inventory = tuple(SCI004_WORKLOAD_INVENTORY)
    assert len(inventory) == WORKLOAD_COUNT

    expected = tuple(
        (fixture, backend, f"{fixture}:{backend}:standard")
        for fixture in FIXTURE_IDS
        for backend in BACKENDS
    )
    observed = tuple(
        (row.fixture_id, row.backend, row.workload_id) for row in inventory
    )
    assert observed == expected
    for row in inventory:
        assert row.comparison_group_id == row.fixture_id
        assert row.device_kind == "cpu"
        assert row.precision == "standard"

    # The sky representation is ``point`` for all three fixture groups.
    for row in inventory:
        assert row.sky_representation == "point"


def test_every_workload_row_carries_its_exact_fields_and_claim_array() -> None:
    """The exact ordered field set and the sorted claim array."""
    from radiosim.benchmarks import SCI004_WORKLOAD_KEYS, sci004_claims_not_licensed

    assert tuple(SCI004_WORKLOAD_KEYS) == WORKLOAD_KEYS
    claims = tuple(sci004_claims_not_licensed())
    assert claims == CLAIMS_NOT_LICENSED
    assert list(claims) == sorted(set(claims))
    # The claim array is what keeps a timing number from becoming a claim.
    assert "general_speedup" in claims
    assert "gpu_or_accelerator_support" in claims


def test_the_two_comparison_predicates_are_the_section_11_literals() -> None:
    """``sci004_two_tier_direct.v3`` and ``sci004_backend_complex128.v1``."""
    from radiosim.benchmarks import (
        SCI004_BACKEND_PREDICATE_ID,
        SCI004_DIRECT_PREDICATE_ID,
    )

    assert SCI004_DIRECT_PREDICATE_ID == DIRECT_PREDICATE_ID
    assert SCI004_BACKEND_PREDICATE_ID == BACKEND_PREDICATE_ID
    assert SCI004_DIRECT_PREDICATE_ID != SCI004_BACKEND_PREDICATE_ID
