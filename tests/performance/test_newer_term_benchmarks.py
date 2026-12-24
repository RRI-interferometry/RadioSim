"""Benchmark rows for the tracked phase centre and the newer terms (queue row 18).

One row per backend for each of: a reference run with no optional term, the
gain draws and fluctuation processes, a gain table, a turbulent ionosphere with
frozen-flow drift, an IONEX ionosphere, general and single and tabulated feeds,
and the tracked phase centre; the first, the draws, the turbulent screen and the
tracked centre on a HEALPix sky as well.

What is timed is the selected strategy's ``solve(request)`` with the request a
set-up ``Simulator`` builds (``Simulator.build_solve_request()``), the one call
``Simulator.run()`` makes between setup and result assembly.  Sky loading,
resolution of the blocks and result assembly are outside the clock; everything
the solver does per run, host-side Jones evaluation included, is inside it.
The timing discipline is ``radiosim.benchmarks.time_backend_call``: one setup
call, which carries JAX's compilation, then at least five steady-state calls,
``synchronize`` before every clock stop.

The rows are small on purpose (the test fixture's two antennas, three channels,
two integrations; 1024 point sources drawn on the whole sphere, or a HEALPix
``nside: 8`` map), so they run in minutes beside the other benchmarks.  At this
size the host-side work per time step dominates, and that is what these rows
show: what each term adds to a run, and whether JAX recovers it.  No time is
asserted.  The tests assert completeness and correctness against NumPy only.

The document is written next to the main benchmark document, under
``output/benchmarks/``, with ``-newer-terms`` before the extension.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.benchmarks import (
    BenchmarkDocument,
    BenchmarkRecord,
    WorkloadShape,
    benchmark_filename,
    benchmark_output_directory,
    build_record,
    compare_to_reference,
    describe_backend,
    describe_environment,
    records_are_complete,
    time_backend_call,
    verify_required_benchmark_accelerator,
    write_benchmark_document,
)
from radiosim.core.precision import PrecisionConfig
from tests.fixtures.configs import (
    backend_execution,
    frame_section,
    valid_config_mapping,
    visibility_section,
)
from tests.performance.test_backend_benchmarks import (
    BACKEND_SELECTION,
    MEASURED_BACKENDS,
    _benchmark_gpu_index,
)
from tests.unit.test_backends import test_public_path_parity as cases

pytestmark = [pytest.mark.performance, pytest.mark.slow]

#: Point sources drawn uniformly on the sphere (about half above the horizon).
POINT_SOURCES = 1024
#: The HEALPix row's map resolution and the synthetic sources binned into it.
HEALPIX_NSIDE = 8
HEALPIX_SOURCES = 256


def _quiet(call: Callable[[], Any]) -> Any:
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return call()


def _sky(representation: str) -> list[dict[str, Any]]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": representation,
        "num_sources": POINT_SOURCES
        if representation == "point_sources"
        else HEALPIX_SOURCES,
        "distribution": "uniform",
        "seed": 11,
        "polarization_fraction": 0.3,
        "stokes_v_fraction": 0.1,
    }
    if representation == "healpix_map":
        source["nside"] = HEALPIX_NSIDE
    return [source]


@dataclass(frozen=True, slots=True)
class TermRow:
    """One benchmark row: its name, sky and the blocks it adds to the document."""

    name: str
    representation: str
    blocks: Callable[[Path], dict[str, Any]]


def _none(_work: Path) -> dict[str, Any]:
    return {}


ROWS: tuple[TermRow, ...] = (
    TermRow("point_no_optional_term", "point_sources", _none),
    TermRow("point_gain_draws_and_ou", "point_sources", cases._draws),
    TermRow("point_gain_table", "point_sources", cases._gain_table),
    TermRow(
        "point_ionosphere_turbulent_drift", "point_sources", cases._turbulent_drift
    ),
    TermRow("point_ionosphere_ionex", "point_sources", cases._ionex),
    TermRow(
        "point_general_feed_pairs",
        "point_sources",
        cases._receptors(cases._feed_pairs, "celestial"),
    ),
    TermRow(
        "point_single_feeds",
        "point_sources",
        cases._receptors(cases._single_feeds("x and y, general optics"), "celestial"),
    ),
    TermRow(
        "point_tabulated_feeds",
        "point_sources",
        cases._receptors(cases._tabulated_feeds("linear_response"), "celestial"),
    ),
    TermRow(
        "point_tracked_phase_centre",
        "point_sources",
        lambda _work: {"phase_center": _tracked()},
    ),
    TermRow("healpix_no_optional_term", "healpix_map", _none),
    TermRow("healpix_gain_draws_and_ou", "healpix_map", cases._draws),
    TermRow(
        "healpix_ionosphere_turbulent_drift", "healpix_map", cases._turbulent_drift
    ),
    TermRow(
        "healpix_tracked_phase_centre",
        "healpix_map",
        lambda _work: {"phase_center": _tracked()},
    ),
)


def _tracked() -> dict[str, Any]:
    from tests.unit.test_core.test_tracked_phase_center import _tracked_block

    return _tracked_block()


def _simulator(work: Path, row: TermRow, backend: str, blocks: dict[str, Any]):
    work.mkdir(parents=True, exist_ok=True)
    visibility = visibility_section(row.representation)
    if "phase_center" in blocks:
        visibility["phase_center"] = blocks["phase_center"]
    mapping = valid_config_mapping(
        work,
        sky_sources=_sky(row.representation),
        visibility=visibility,
        execution=(
            {
                "backend": "jax",
                "jax": {"device": "gpu", "device_index": _benchmark_gpu_index()},
            }
            if backend == "gpu"
            else backend_execution(backend)
        ),
    )
    if "jones" in blocks:
        mapping["jones"] = blocks["jones"]
    mapping["receptors"] = blocks.get("receptors", frame_section("celestial"))
    simulator = Simulator.from_mapping(mapping, base_dir=work)
    _quiet(simulator.setup)
    return simulator


def _shape(row: TermRow, request: Any) -> WorkloadShape:
    n_points = 0
    n_pixels = 0
    if row.representation == "point_sources":
        n_points = len(request.source_arrays["ra_rad"])
    else:
        n_pixels = int(np.asarray(request.sky_model.healpix.maps).shape[-1])
    return WorkloadShape(
        workload=row.name,
        n_antennas=len(request.instrument.antenna_numbers),
        n_baselines=len(request.instrument.selected_pairs),
        n_point_sources=n_points,
        n_healpix_pixels=n_pixels,
        n_times=len(request.time_grid.as_astropy()),
        n_frequencies=len(request.frequencies),
        sky_representation=row.representation,
        solver_workers=1,
        loader_max_workers=0,
    )


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkDocument:
    """Run every row once on every selected backend and write the document."""
    environment = describe_environment()
    precision = PrecisionConfig.double()
    records: list[BenchmarkRecord] = []
    for row in ROWS:
        work = tmp_path_factory.mktemp(row.name)
        blocks = row.blocks(work)
        reference: np.ndarray | None = None
        for requested in MEASURED_BACKENDS:
            # The document selects the backend, so the timed backend is the one
            # setup resolved; the requested name is checked against it.
            simulator = _simulator(work / requested, row, requested, blocks)
            request = simulator.build_solve_request()
            backend = request.backend
            verify_required_benchmark_accelerator(
                backend,
                requested=requested,
                required_accelerator=BACKEND_SELECTION.required_accelerator,
            )
            strategy = simulator._simulator

            def solve(strategy=strategy, request=request) -> Any:
                return strategy.solve(request).receptor_visibilities

            timing = time_backend_call(solve, backend=backend)
            if reference is None:
                reference = timing.host_result
            records.append(
                build_record(
                    environment=environment,
                    backend_facts=describe_backend(
                        backend, requested=requested, timing=timing
                    ),
                    shape=_shape(row, request),
                    timing=timing,
                    deviation=compare_to_reference(reference, timing.host_result),
                    precision=precision,
                    precision_preset="double",
                )
            )
    document = BenchmarkDocument(
        records=tuple(records), retracing=(), memory_scaling=()
    )
    write_benchmark_document(
        document,
        directory=benchmark_output_directory(),
        filename=benchmark_filename().replace(".json", "-newer-terms.json"),
    )
    return document


def test_every_row_has_a_complete_record_per_backend(
    measured: BenchmarkDocument,
) -> None:
    assert records_are_complete(measured.records)
    assert len(measured.records) == len(ROWS) * len(MEASURED_BACKENDS)
    assert len({row.name for row in ROWS}) == len(ROWS)


def test_the_rows_state_their_real_size(measured: BenchmarkDocument) -> None:
    for record in measured.records:
        assert record.n_antennas == 2
        assert record.n_baselines == 3
        assert record.n_times == 2
        assert record.n_frequencies == 3
        if record.sky_representation == "point_sources":
            assert record.n_point_sources == POINT_SOURCES
        else:
            assert record.n_healpix_pixels == 12 * HEALPIX_NSIDE**2


def test_jax_rows_are_within_tolerance_and_dask_rows_identical(
    measured: BenchmarkDocument,
) -> None:
    for record in measured.records:
        assert record.reference_backend == "numpy"
        if record.backend_requested == "numpy":
            assert record.max_absolute_deviation == 0.0
        elif record.backend_requested == "dask":
            assert record.max_absolute_deviation == 0.0, record.workload
        else:
            assert record.within_tolerance, (
                f"{record.workload}: max |dV| = {record.max_absolute_deviation:.3e}"
            )


def test_only_the_jax_rows_report_compilation(measured: BenchmarkDocument) -> None:
    for record in measured.records:
        assert record.compilation_used is record.backend_actual.startswith("jax")
