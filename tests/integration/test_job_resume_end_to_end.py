"""Resume per time block (row J2): a resumed result is bit-identical.

Every case runs one document three ways: uninterrupted without the job layer
(the reference), interrupted under a checkpointing job, and resumed from that
job's checkpoints.  The resumed result must hold the same cube bytes, flags,
weights, noise arrays, Earth-orientation record, backend record and both
fingerprints as the reference, and the run id of the run it resumed.

Interruptions are real: a cancel requested at a block boundary (after a count
of finished steps) or in the middle of a block (from inside the kernel call of
a block), on point, HEALPix and hybrid skies, polarized and not, with and
without a ``jones:`` section (a time-varying ``G`` and a ``Q`` term), with
independent and correlated thermal noise, with one and two workers, on NumPy,
JAX-CPU and Dask; and a run interrupted, resumed, interrupted and resumed again.
The process-level interruptions (``radiosim runs cancel`` and ``kill -9``) are in
``test_job_resume_cli.py``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import radiosim.core.visibility as point_solver
import radiosim.core.visibility_healpix as healpix_solver
from radiosim.api.simulator import Simulator
from radiosim.core.result import SimulationResult
from radiosim.jobs import RunCancelled, job
from radiosim.jobs.checkpoint import CheckpointStore
from tests.fixtures.configs import (
    backend_execution,
    valid_config_mapping,
    visibility_section,
)

pytestmark = pytest.mark.integration

N_TIMES = 18
#: 150 sources on 3 baselines and 3 channels: NumPy batches 3 time steps per
#: kernel call, so a share holds several multi-step blocks and a mid-block
#: cancel lands inside one.
N_SOURCES = 150


def _point_source(polarized: bool) -> dict[str, Any]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": "point_sources",
        "num_sources": N_SOURCES,
        "distribution": "uniform",
        "seed": 11,
        "spectral_index": 0.0,
    }
    if polarized:
        source |= {
            "polarization_fraction": 0.3,
            "polarization_angle_deg": 25.0,
            "stokes_v_fraction": 0.05,
        }
    return source


def _healpix_source(polarized: bool) -> dict[str, Any]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": "healpix_map",
        "nside": 4,
        "num_sources": 40,
        "distribution": "uniform",
        "seed": 5,
        "spectral_index": 0.0,
    }
    if polarized:
        source |= {"polarization_fraction": 0.2, "polarization_angle_deg": 40.0}
    return source


JONES = {
    "value_convention": "casa_disk",
    "G": {
        "amplitude_error": 0.08,
        "phase_error_rad": 0.2,
        "time_model": {"kind": "linear_drift", "rate_per_hour": 0.5},
    },
    "Q": {"bandwidth_smearing": True, "time_smearing": True},
}


def _noise(model: str) -> dict[str, Any]:
    return {
        "seed": 7,
        "generator": "radiosim.philox4x32-10.box-muller.v1",
        "model": model,
        "receiver": {"sefd_per_receptor_jy": 400.0},
        "sky_temperature": "run_autocorrelations",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }


def _mapping(
    tmp_path: Path,
    *,
    sky: str,
    polarized: bool = False,
    jones: bool = False,
    noise: str | None = None,
    workers: int = 1,
    backend: str = "numpy",
    n_times: int = N_TIMES,
    correlations: str = "all",
) -> dict[str, Any]:
    sources = {
        "point_sources": [_point_source(polarized)],
        "healpix_map": [_healpix_source(polarized)],
        "hybrid": [_point_source(polarized), _healpix_source(polarized)],
    }[sky]
    sections: dict[str, Any] = {
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": float(n_times),
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        "sky_model": {
            "flux_unit": "Jy",
            "mixed_model_policy": "allow",
            "sources": sources,
        },
        "visibility": visibility_section(sky),
        "execution": {**backend_execution(backend), "solver": {"workers": workers}},
        "baseline_selection": {"correlations": correlations},
    }
    if jones:
        sections["jones"] = JONES
    if polarized:
        sections["receptors"] = {"frame": "az_za", "antenna_geometry": "per_antenna"}
    mapping = valid_config_mapping(tmp_path, **sections)
    if noise is not None:
        mapping["noise"] = _noise(noise)
        if correlations == "cross":
            del mapping["noise"]["autocorrelations"]
    return mapping


def _run(mapping: dict[str, Any], base: Path) -> SimulationResult:
    return Simulator.from_mapping(mapping, base_dir=base).run(progress=False)


def _cancel_after_steps(handle: Any, steps: int) -> None:
    """Stop the run at the block that brings the finished steps to ``steps``.

    The count, the comparison and the cancel are one step under a lock, and the
    cancel is set before the job takes the report, so the reporting share stops
    at this very block boundary and any other share at its own next report.
    Cancelling after the job took the report left a window in which another
    worker reported a block, saw no cancel and went on: with two blocks per
    share both shares could then finish, and the resume had nothing to solve.
    """
    original = handle.time_steps_done
    lock = threading.Lock()
    done = 0

    def counted(count: int) -> None:
        nonlocal done
        with lock:
            done += count
            if done >= steps:
                handle.cancel()
        original(count)

    handle.time_steps_done = counted


def _cancel_inside_block(
    monkeypatch: pytest.MonkeyPatch, handle: Any, call: int
) -> None:
    """Request a cancel from inside the ``call``-th kernel call (mid-block)."""
    calls = {"n": 0}
    lock = threading.Lock()  # worker shares count their calls together
    for module in (point_solver, healpix_solver):
        original = module.contract_channel_block

        def wrapped(
            *args: Any, _original: Callable[..., Any] = original, **kwargs: Any
        ):
            with lock:
                calls["n"] += 1
                if calls["n"] == call:
                    handle.cancel()
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, "contract_channel_block", wrapped)


def _interrupt(
    mapping: dict[str, Any],
    base: Path,
    runs: Path,
    *,
    monkeypatch: pytest.MonkeyPatch,
    after_steps: int | None = None,
    inside_call: int | None = None,
    resume: str | None = None,
) -> str:
    with monkeypatch.context() as patch:
        with pytest.raises(RunCancelled):
            with job(
                runs_dir=runs,
                checkpoint_every=None if resume else 0.0,
                resume=resume,
            ) as handle:
                if after_steps is not None:
                    _cancel_after_steps(handle, after_steps)
                if inside_call is not None:
                    _cancel_inside_block(patch, handle, inside_call)
                _run(mapping, base)
    assert handle.record.state == "cancelled"
    return handle.run_id


def _resume(
    mapping: dict[str, Any], base: Path, runs: Path, run_id: str
) -> tuple[SimulationResult, CheckpointStore]:
    with job(runs_dir=runs, resume=run_id) as handle:
        result = _run(mapping, base)
    assert handle.checkpoints is not None
    return result, handle.checkpoints


def _assert_identical(resumed: SimulationResult, reference: SimulationResult) -> None:
    for name in (
        "visibilities",
        "flags",
        "weights",
        "noise_sigma",
        "noiseless_visibilities",
    ):
        left, right = getattr(resumed, name), getattr(reference, name)
        if right is None:
            assert left is None, name
            continue
        assert left.dtype == right.dtype, name
        assert left.shape == right.shape, name
        assert (
            np.ascontiguousarray(left).tobytes()
            == np.ascontiguousarray(right).tobytes()
        ), name
    assert dict(resumed.earth_orientation) == dict(reference.earth_orientation)
    assert resumed.backend == reference.backend
    assert resumed.scientific_sha256 == reference.scientific_sha256
    assert resumed.provenance_sha256 == reference.provenance_sha256


CASES = [
    # id, sky, polarized, jones, noise, workers, backend, interruption
    ("point-boundary", "point_sources", False, False, None, 1, "numpy", ("steps", 7)),
    (
        "point-pol-jones-midblock-2w",
        "point_sources",
        True,
        True,
        None,
        2,
        "numpy",
        ("call", 1),
    ),
    ("healpix-midblock", "healpix_map", False, False, None, 1, "numpy", ("call", 2)),
    ("healpix-pol-jones-2w", "healpix_map", True, True, None, 2, "numpy", ("steps", 5)),
    ("hybrid-boundary-2w", "hybrid", False, False, None, 2, "numpy", ("steps", 25)),
    (
        "hybrid-pol-jones-noise-independent",
        "hybrid",
        True,
        True,
        "independent",
        1,
        "numpy",
        ("call", 4),
    ),
    # Cross-correlations only: the noise needs the autocorrelations, which an
    # internal second pass solves.  Interrupt inside that pass.
    (
        "point-noise-baseline-covariance-in-noise-pass",
        "point_sources",
        True,
        False,
        "baseline_covariance",
        1,
        "numpy",
        ("steps", N_TIMES + 4),
    ),
    ("point-jax-cpu", "point_sources", True, True, None, 1, "jax", ("steps", 8)),
    ("point-dask-2w", "point_sources", False, True, None, 2, "dask", ("call", 1)),
]


@pytest.mark.parametrize(
    ("sky", "polarized", "jones", "noise", "workers", "backend", "interruption"),
    [pytest.param(*case[1:], id=case[0]) for case in CASES],
)
def test_a_resumed_run_is_bit_identical(
    tmp_path,
    monkeypatch,
    sky,
    polarized,
    jones,
    noise,
    workers,
    backend,
    interruption,
):
    if backend == "jax":
        pytest.importorskip("jax")
    if backend == "dask":
        pytest.importorskip("dask")
    internal_noise_pass = noise == "baseline_covariance"
    mapping = _mapping(
        tmp_path,
        sky=sky,
        polarized=polarized,
        jones=jones,
        noise=noise,
        workers=workers,
        backend=backend,
        correlations="cross" if internal_noise_pass else "all",
    )
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    kind, value = interruption
    run_id = _interrupt(
        mapping,
        tmp_path,
        runs,
        monkeypatch=monkeypatch,
        after_steps=value if kind == "steps" else None,
        inside_call=value if kind == "call" else None,
    )
    partial = runs / f"{run_id}.partial"
    assert sorted(partial.glob("*.rsck")), "the interrupted run wrote no checkpoint"
    resumed, store = _resume(mapping, tmp_path, runs, run_id)
    passes = 2 if sky == "hybrid" else 1
    total = N_TIMES * passes + (N_TIMES if internal_noise_pass else 0)
    # A real partial resume: some steps restored, some computed.
    assert 0 < store.restored_steps < total
    assert resumed.run_id == run_id
    _assert_identical(resumed, reference)
    # The finished run removed its checkpoints; the record ended finished.
    assert not partial.exists()


def test_a_run_resumed_twice_is_bit_identical(tmp_path, monkeypatch):
    mapping = _mapping(tmp_path, sky="hybrid", polarized=True, jones=True)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    run_id = _interrupt(mapping, tmp_path, runs, monkeypatch=monkeypatch, after_steps=6)
    first = len(list((runs / f"{run_id}.partial").glob("*.rsck")))
    again = _interrupt(
        mapping, tmp_path, runs, monkeypatch=monkeypatch, inside_call=2, resume=run_id
    )
    assert again == run_id
    assert len(list((runs / f"{run_id}.partial").glob("*.rsck"))) > first
    resumed, store = _resume(mapping, tmp_path, runs, run_id)
    assert 0 < store.restored_steps < 2 * N_TIMES
    assert resumed.run_id == run_id
    _assert_identical(resumed, reference)
    from radiosim.jobs.record import read_record

    record = read_record(runs / f"{run_id}.json")
    assert record.state == "finished"
    assert [entry["previous_state"] for entry in record.resume["resumes"]] == [
        "cancelled",
        "cancelled",
    ]


def test_an_uninterrupted_checkpointing_run_matches_and_cleans_up(tmp_path):
    mapping = _mapping(tmp_path, sky="hybrid", polarized=True, jones=True, workers=2)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    with job(runs_dir=runs, checkpoint_every=0.0) as handle:
        result = _run(mapping, tmp_path)
    _assert_identical(result, reference)
    assert not (runs / f"{handle.run_id}.partial").exists()


def test_a_run_whose_solve_finished_resumes_without_computing(tmp_path, monkeypatch):
    """A crash after the solve (here: in the result builder) keeps every step."""
    mapping = _mapping(tmp_path, sky="point_sources", workers=2)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"

    import radiosim.core.result as result_module

    def explode(**_: Any) -> Any:
        raise RuntimeError("crash after the solve")

    with monkeypatch.context() as patch:
        patch.setattr(result_module, "build_simulation_result", explode)
        with pytest.raises(RuntimeError, match="crash after the solve"):
            with job(runs_dir=runs, checkpoint_every=3600.0) as handle:
                _run(mapping, tmp_path)
    calls = {"n": 0}
    original = point_solver.contract_channel_block

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(point_solver, "contract_channel_block", counting)
    resumed, store = _resume(mapping, tmp_path, runs, handle.run_id)
    assert calls["n"] == 0
    assert store.restored_steps == N_TIMES
    _assert_identical(resumed, reference)


def _crash_after_solve(
    mapping: dict[str, Any], base: Path, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    import radiosim.core.result as result_module

    def explode(**_: Any) -> Any:
        raise RuntimeError("crash after the solve")

    with monkeypatch.context() as patch:
        patch.setattr(result_module, "build_simulation_result", explode)
        with pytest.raises(RuntimeError, match="crash after the solve"):
            with job(runs_dir=runs, checkpoint_every=3600.0) as handle:
                _run(mapping, base)
    return handle.run_id


def test_a_jax_run_resumed_without_computing_keeps_its_compiled_record(
    tmp_path, monkeypatch
):
    """``compilation_used`` comes back from the blocks, not from the resume.

    The resume calls no kernel, so only the restored flag can tell the result
    that the compiled kernel ran; without it ``provenance_sha256`` differs.
    """
    pytest.importorskip("jax")
    mapping = _mapping(tmp_path, sky="point_sources", backend="jax")
    reference = _run(mapping, tmp_path)
    assert reference.backend.compilation_used is True
    runs = tmp_path / "runs"
    run_id = _crash_after_solve(mapping, tmp_path, runs, monkeypatch)
    calls = {"n": 0}
    original = point_solver.contract_channel_block

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(point_solver, "contract_channel_block", counting)
    resumed, store = _resume(mapping, tmp_path, runs, run_id)
    assert calls["n"] == 0
    assert store.restored_kernel_called is True
    assert resumed.backend.compilation_used is True
    _assert_identical(resumed, reference)


@pytest.mark.parametrize(("backend", "workers"), [("numpy", 2), ("jax", 1)])
def test_a_resumed_share_keeps_its_own_length_for_block_sizes(
    tmp_path, monkeypatch, backend, workers
):
    """A resume groups the rest of a share as the uninterrupted run did.

    ``time_block_limit`` sees the share's whole length, not what is left of it
    (on a compiling backend that length picks the block size), and the blocks
    the resume forms are the tail of the uninterrupted run's blocks.
    """
    if backend == "jax":
        pytest.importorskip("jax")
    import radiosim.core.contraction as contraction

    mapping = _mapping(
        tmp_path, sky="point_sources", backend=backend, workers=workers, n_times=20
    )
    seen: dict[str, list[Any]] = {"n_times": [], "blocks": []}
    original_limit = contraction.time_block_limit
    original_blocks = point_solver.time_blocks

    def limit(*args: Any, **kwargs: Any) -> int:
        seen["n_times"].append(kwargs["n_times"])
        return original_limit(*args, **kwargs)

    def blocks(steps: Any, **kwargs: Any) -> Any:
        # One call per share: its sequence of block sizes (0 for a None step).
        sizes: list[int] = []
        seen["blocks"].append(sizes)
        for block in original_blocks(steps, **kwargs):
            sizes.append(0 if block is None else len(block))
            yield block

    def recorded(run: Callable[[], Any]) -> tuple[set[int], list[list[int]]]:
        seen["n_times"].clear()
        seen["blocks"].clear()
        with monkeypatch.context() as patch:
            patch.setattr(contraction, "time_block_limit", limit)
            patch.setattr(point_solver, "time_blocks", blocks)
            run()
        return set(seen["n_times"]), [list(sizes) for sizes in seen["blocks"]]

    reference_lengths, reference_blocks = recorded(lambda: _run(mapping, tmp_path))
    shares = {20 // workers}
    assert reference_lengths == shares
    runs = tmp_path / "runs"
    run_id = _interrupt(mapping, tmp_path, runs, monkeypatch=monkeypatch, after_steps=5)
    resumed_lengths, resumed_blocks = recorded(
        lambda: _resume(mapping, tmp_path, runs, run_id)
    )
    assert resumed_lengths == shares
    # Each share the resume continued forms the tail of the blocks the
    # uninterrupted run formed for it, and at least one was cut short.
    for sizes in resumed_blocks:
        assert any(
            reference[len(reference) - len(sizes) :] == sizes
            for reference in reference_blocks
        ), (sizes, reference_blocks)
    assert sum(map(sum, resumed_blocks)) < sum(map(sum, reference_blocks))
