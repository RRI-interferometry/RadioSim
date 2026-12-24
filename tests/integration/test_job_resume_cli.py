"""``radiosim runs resume`` on real processes (row J2).

- a CLI run cancelled from another process (``radiosim runs cancel``) and one
  killed with ``SIGKILL`` in the middle of its solve are resumed with
  ``radiosim runs resume``; the published HDF5 result holds the same cube bytes
  and both fingerprints as an uninterrupted CLI run of the same document from
  the same directory to the same paths, and the run id of the interrupted run;
- every refusal of ``runs resume`` exits with its own status.
"""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from radiosim.io.hdf5 import load_result_hdf5
from radiosim.jobs.record import read_record, write_record
from tests.fixtures.configs import valid_config_mapping

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and flock"),
]


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "radiosim.cli.main", *args]


def _config(tmp_path: Path, *, n_times: int, workers: int = 1) -> Path:
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={"duration_seconds": float(n_times), "time_step_seconds": 1.0},
        sky_sources=[
            {
                "kind": "test_sources",
                "representation": "point_sources",
                "num_sources": 300,
                "distribution": "uniform",
                "seed": 3,
            }
        ],
        workflow={"save_results": True},
        execution={"solver": {"workers": workers}},
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(mapping))
    return path


def _run(
    tmp_path: Path, *args: str, timeout: float = 600
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _cli(*args), cwd=tmp_path, capture_output=True, text=True, timeout=timeout
    )


def _result(tmp_path: Path) -> Any:
    return load_result_hdf5(tmp_path / "output" / "run" / "visibilities.h5")


def _reference(tmp_path: Path, config: Path) -> Any:
    """An uninterrupted, unrecorded-checkpoint run, moved out of the way."""
    done = _run(
        tmp_path, "--runs-dir", str(tmp_path / "runs-ref"), "--config", str(config)
    )
    assert done.returncode == 0, done.stdout + done.stderr
    reference = _result(tmp_path)
    (tmp_path / "output").rename(tmp_path / "output-reference")
    return reference


def _assert_same(resumed: Any, reference: Any) -> None:
    assert resumed.visibilities.dtype == reference.visibilities.dtype
    assert resumed.visibilities.tobytes() == reference.visibilities.tobytes()
    assert np.array_equal(resumed.flags, reference.flags)
    assert np.array_equal(resumed.weights, reference.weights)
    assert resumed.scientific_sha256 == reference.scientific_sha256
    assert resumed.provenance_sha256 == reference.provenance_sha256


def _wait_for_checkpoints(
    runs: Path, process: subprocess.Popen[bytes], count: int
) -> str:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        assert process.poll() is None, "the run ended before it was interrupted"
        for partial in runs.glob("*.partial"):
            if len(list(partial.glob("*.rsck"))) >= count:
                return partial.name.removesuffix(".partial")
        time.sleep(0.05)
    raise AssertionError("the run wrote no checkpoint")


@pytest.mark.slow
@pytest.mark.parametrize("how", ["cancel", "kill"])
def test_an_interrupted_cli_run_resumes_bit_identical(tmp_path, how):
    config = _config(tmp_path, n_times=400, workers=2)
    reference = _reference(tmp_path, config)
    runs = tmp_path / "runs"
    run = subprocess.Popen(
        _cli(
            "--runs-dir", str(runs), "--checkpoint-every", "0", "--config", str(config)
        ),
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        run_id = _wait_for_checkpoints(runs, run, 3)
        if how == "kill":
            run.send_signal(signal.SIGKILL)
            assert run.wait(timeout=60) == -signal.SIGKILL
        else:
            cancel = _run(
                tmp_path,
                "runs",
                "--runs-dir",
                str(runs),
                "cancel",
                run_id,
                "--wait",
                "120",
            )
            assert cancel.returncode == 0, cancel.stdout + cancel.stderr
            assert run.wait(timeout=120) == 130
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()
    record = read_record(runs / f"{run_id}.json")
    assert record.state == ("running" if how == "kill" else "cancelled")
    assert not (tmp_path / "output" / "run").exists()
    written = len(list((runs / f"{run_id}.partial").glob("*.rsck")))
    assert written >= 3
    resumed = _run(tmp_path, "runs", "--runs-dir", str(runs), "resume", run_id)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert f"Resuming run {run_id}" in resumed.stdout
    result = _result(tmp_path)
    assert result.run_id == run_id
    _assert_same(result, reference)
    record = read_record(runs / f"{run_id}.json")
    assert record.state == "finished"
    assert record.resume["resumes"][0]["previous_state"] == record_state_before(how)
    assert not (runs / f"{run_id}.partial").exists()


def record_state_before(how: str) -> str:
    return "running" if how == "kill" else "cancelled"


# ---------------------------------------------------------------- refusals


@pytest.fixture
def cancelled_run(tmp_path) -> tuple[Path, Path, str, Path]:
    """A small checkpointed CLI run, killed after its first checkpoint."""
    config = _config(tmp_path, n_times=400)
    runs = tmp_path / "runs"
    run = subprocess.Popen(
        _cli(
            "--runs-dir", str(runs), "--checkpoint-every", "0", "--config", str(config)
        ),
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        run_id = _wait_for_checkpoints(runs, run, 2)
        run.send_signal(signal.SIGKILL)
        run.wait(timeout=60)
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()
    return tmp_path, runs, run_id, config


def _resume(
    tmp_path: Path, runs: Path, run_id: str
) -> subprocess.CompletedProcess[str]:
    return _run(tmp_path, "runs", "--runs-dir", str(runs), "resume", run_id)


def test_resume_refuses_a_malformed_id(tmp_path):
    done = _resume(tmp_path, tmp_path / "runs", "not-a-run-id")
    assert done.returncode == 2


def test_resume_refuses_an_unknown_run(tmp_path):
    done = _resume(tmp_path, tmp_path / "runs", "20261223T101530123Z-7k3m9q2xa4b8c1d0")
    assert done.returncode == 3
    assert "no record of run" in done.stderr


def test_resume_refuses_a_finished_run_and_one_without_checkpoints(tmp_path):
    config = _config(tmp_path, n_times=3)
    runs = tmp_path / "runs"
    done = _run(tmp_path, "--runs-dir", str(runs), "--config", str(config))
    assert done.returncode == 0, done.stdout + done.stderr
    (run_id,) = [path.stem for path in runs.glob("*.json")]
    finished = _resume(tmp_path, runs, run_id)
    assert finished.returncode == 4
    assert "already finished" in finished.stderr
    # The same run made to look cancelled still has no checkpoint.
    record = read_record(runs / f"{run_id}.json")
    write_record(runs, record.updated(state="cancelled"), sync_directory=False)
    none = _resume(tmp_path, runs, run_id)
    assert none.returncode == 6
    assert "without --checkpoint-every" in none.stderr


@pytest.mark.slow
def test_resume_refuses_a_live_run_a_held_lock_and_another_host(tmp_path):
    config = _config(tmp_path, n_times=3000)
    runs = tmp_path / "runs"
    run = subprocess.Popen(
        _cli(
            "--runs-dir", str(runs), "--checkpoint-every", "0", "--config", str(config)
        ),
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        run_id = _wait_for_checkpoints(runs, run, 1)
        alive = _resume(tmp_path, runs, run_id)
        assert alive.returncode == 5
        assert "still running" in alive.stderr
        # Record says the process is gone, but the live process still holds
        # the run's lock: refused by the lock.
        path = runs / f"{run_id}.json"
        record = read_record(path)
        write_record(
            runs,
            record.updated(pid=2**22 + 12345, process_start="x"),
            sync_directory=False,
        )
        locked = _resume(tmp_path, runs, run_id)
        assert locked.returncode == 5
        assert "another process" in locked.stderr
    finally:
        run.kill()
        run.wait()
    record = read_record(path)
    write_record(
        runs,
        record.updated(host=socket.gethostname() + "-elsewhere"),
        sync_directory=False,
    )
    other = _resume(tmp_path, runs, run_id)
    assert other.returncode == 5
    assert "not on this machine" in other.stderr


def test_resume_refuses_a_changed_document(cancelled_run):
    tmp_path, runs, run_id, config = cancelled_run
    config.write_text(config.read_text() + "\n# edited\n")
    done = _resume(tmp_path, runs, run_id)
    assert done.returncode == 7
    assert "changed since the run started" in done.stderr
    assert len(list((runs / f"{run_id}.partial").glob("*.rsck"))) >= 2


def test_resume_refuses_a_changed_input_file(cancelled_run):
    """The antenna file is an input the result hashes: the identity differs."""
    tmp_path, runs, run_id, _ = cancelled_run
    antennas = tmp_path / "antennas.txt"
    antennas.write_text(antennas.read_text().replace("14.0 0.0 0.0", "14.5 0.0 0.0"))
    done = _resume(tmp_path, runs, run_id)
    assert done.returncode == 7, done.stdout + done.stderr
    # The resolved instrument (and the beam assigned to it) carry the file's
    # content; the document and its provenance did not change.
    assert "beam, instrument differ" in done.stderr
    record = read_record(runs / f"{run_id}.json")
    # A refused resume leaves a resumable record and every checkpoint.
    assert record.state == "failed"
    assert len(list((runs / f"{run_id}.partial").glob("*.rsck"))) >= 2


def test_resume_refuses_a_missing_working_directory(cancelled_run):
    tmp_path, runs, run_id, _ = cancelled_run
    path = runs / f"{run_id}.json"
    record = read_record(path)
    block = dict(record.resume)
    block["working_directory"] = str(tmp_path / "gone")
    write_record(runs, record.updated(resume=block), sync_directory=False)
    done = _resume(tmp_path, runs, run_id)
    assert done.returncode == 7
    assert "no longer exists" in done.stderr


def test_resume_refuses_a_damaged_checkpoint_and_ignores_a_torn_write(cancelled_run):
    tmp_path, runs, run_id, _ = cancelled_run
    partial = runs / f"{run_id}.partial"
    # A temporary file a killed writer left behind is ignored and removed.
    torn = partial / ".p00-s000-t00000099-00000100.rsck.deadbeef.tmp"
    torn.write_bytes(b"RADIOSIM-CHECKPOINT-BLOCK\n\x00\x00")
    blocks = sorted(partial.glob("*.rsck"))
    last = blocks[-1]
    data = last.read_bytes()
    last.write_bytes(data[: len(data) // 2])  # truncated
    done = _resume(tmp_path, runs, run_id)
    assert done.returncode == 8, done.stdout + done.stderr
    assert str(last) in done.stderr
    assert not torn.exists()


def test_resume_refuses_a_python_api_run(tmp_path):
    from radiosim.api.simulator import Simulator
    from radiosim.jobs import RunCancelled, job

    config = _config(tmp_path, n_times=40)
    runs = tmp_path / "runs"
    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, checkpoint_every=0.0) as handle:
            original = handle.time_steps_done

            def cancel_soon(count: int) -> None:
                original(count)
                handle.cancel()

            handle.time_steps_done = cancel_soon
            Simulator.from_yaml(config).run(progress=False)
    done = _resume(tmp_path, runs, handle.run_id)
    assert done.returncode == 6
    assert "not started from the radiosim command line" in done.stderr


def test_a_cli_mmode_run_refuses_checkpoints(tmp_path):
    """m-mode has no time-block loop: --checkpoint-every is refused (exit 9)."""
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            "simulator": "mmode",
            "sky_loading": {"executor": "thread", "max_workers": 1},
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": 4,
                "mmax": 4,
                "quadrature_nside": 8,
                "working_memory_bytes": 1073741824,
                "deficit_tolerance": "recorded_only",
            },
        },
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    mapping["receptors"] = {**(mapping.get("receptors") or {}), "frame": "celestial"}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(mapping))
    runs = tmp_path / "runs"
    done = _run(
        tmp_path,
        "--runs-dir",
        str(runs),
        "--checkpoint-every",
        "0",
        "--config",
        str(config),
    )
    assert done.returncode == 9, done.stdout + done.stderr
    assert "rime only" in done.stderr
    (record_path,) = runs.glob("*.json")
    record = json.loads(record_path.read_text())
    assert record["state"] == "failed"
    resumed = _resume(tmp_path, runs, record["run_id"])
    assert resumed.returncode == 6
