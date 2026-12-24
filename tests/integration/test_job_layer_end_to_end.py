"""The job layer on real simulations.

- a run started in one process is cancelled from another (``radiosim runs
  cancel``), with one and with two solver workers: the process exits, the
  record ends ``cancelled``, nothing is published and no staging directory is
  left;
- a cancel requested while the run directory is staged stops before
  publication and removes the staging directory;
- a run's cube and both fingerprints are identical with and without the job
  layer, for point, HEALPix and hybrid skies.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from radiosim.api.simulator import Simulator
from radiosim.jobs import RunCancelled, job
from radiosim.jobs.record import read_record
from tests.fixtures.configs import hybrid_config_mapping, valid_config_mapping

pytestmark = pytest.mark.integration


def _long_config(tmp_path: Path, *, workers: int) -> Path:
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={"duration_seconds": 4000.0, "time_step_seconds": 1.0},
        sky_sources=[
            {
                "kind": "test_sources",
                "representation": "point_sources",
                "num_sources": 300,
                "distribution": "uniform",
                "seed": 1,
            }
        ],
        workflow={"save_results": True},
        execution={"solver": {"workers": workers}},
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(mapping))
    return path


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "radiosim.cli.main", *args]


def _wait_for_progress(runs: Path, process: subprocess.Popen[bytes]) -> Path:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        assert process.poll() is None, "the run ended before it could be cancelled"
        for path in runs.glob("*.json"):
            record = json.loads(path.read_text())
            progress = record.get("progress") or {}
            if record["state"] == "running" and (progress.get("done") or 0) > 0:
                return path
        time.sleep(0.1)
    raise AssertionError("the run never reported progress")


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("workers", [1, 2])
def test_a_run_is_cancelled_from_another_process(tmp_path, workers):
    config = _long_config(tmp_path, workers=workers)
    runs = tmp_path / "runs"
    output_root = tmp_path / "output"
    run = subprocess.Popen(
        _cli("--runs-dir", str(runs), "--config", str(config)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        record_path = _wait_for_progress(runs, run)
        run_id = record_path.stem
        requested = time.monotonic()
        cancel = subprocess.run(
            _cli("runs", "--runs-dir", str(runs), "cancel", run_id, "--wait", "120"),
            capture_output=True,
            text=True,
            timeout=300,
        )
        status = run.wait(timeout=300)
        stop_seconds = time.monotonic() - requested
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()
    assert cancel.returncode == 0, cancel.stdout + cancel.stderr
    assert f"Run {run_id} ended: cancelled" in cancel.stdout
    assert status == 130
    assert stop_seconds < 60
    record = read_record(record_path)
    assert record.state == "cancelled"
    assert record.cancel_requested_utc is not None
    assert record.error == {"type": "RunCancelled", "message": "cancelled on request"}
    assert 0 < record.progress["done"] < record.progress["planned"] == 4000
    # Nothing was published and nothing was staged: the run directory is made
    # only after the solve, which never finished.
    assert not output_root.exists() or list(output_root.iterdir()) == []
    listed = subprocess.run(
        _cli("runs", "--runs-dir", str(runs), "list", "--state", "cancelled"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run_id in listed.stdout


def test_a_cancel_while_staging_publishes_nothing(tmp_path, monkeypatch):
    from radiosim.cli import workflow as workflow_module
    from radiosim.io.config import load_config

    mapping = valid_config_mapping(tmp_path, workflow={"save_results": True})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(mapping))
    bundle = load_config(path)
    simulator = Simulator.from_resolved(bundle)
    plan = workflow_module.preflight_cli_workflow(
        bundle.workflow, runtime=bundle.runtime
    )

    real_manifest = workflow_module.write_workflow_manifest

    with pytest.raises(RunCancelled), job(runs_dir=tmp_path / "runs") as handle:
        simulator.run(progress=False)

        def manifest_then_cancel(staging, artifacts):
            written = real_manifest(staging, artifacts)
            handle.cancel()  # arrives while the run directory is staged
            return written

        monkeypatch.setattr(
            workflow_module, "write_workflow_manifest", manifest_then_cancel
        )
        workflow_module.run_cli_workflow(
            simulator,
            bundle.workflow,
            runtime=bundle.runtime,
            provenance=bundle.provenance,
            plan=plan,
        )
    record = read_record(handle.record_path)
    assert record.state == "cancelled"
    assert record.output_path == str(plan.target)
    assert plan.target is not None and not plan.target.exists()
    # No staging sibling is left beside the target.
    assert list(plan.target.parent.iterdir()) == []


@pytest.mark.parametrize(
    "component, workers",
    [("point", 1), ("healpix", 1), ("hybrid", 1), ("hybrid", 2)],
)
def test_the_result_and_both_fingerprints_do_not_depend_on_the_job_layer(
    tmp_path, monkeypatch, component, workers
):
    """Same document, same working directory, same paths: one run plain, one
    inside a job.  The run ids differ; nothing else may."""
    monkeypatch.chdir(tmp_path)
    mapping = hybrid_config_mapping(
        tmp_path, component=component, execution={"solver": {"workers": workers}}
    )

    def simulator() -> Simulator:
        return Simulator.from_mapping(mapping, base_dir=tmp_path)

    plain = simulator().run(progress=False)
    with job(runs_dir=tmp_path / "runs") as handle:
        recorded = simulator().run(progress=False)
    assert recorded.run_id == handle.run_id != plain.run_id
    assert recorded.visibilities.dtype == plain.visibilities.dtype
    assert recorded.visibilities.tobytes() == plain.visibilities.tobytes()
    assert np.array_equal(recorded.flags, plain.flags)
    assert np.array_equal(recorded.weights, plain.weights)
    assert recorded.scientific_sha256 == plain.scientific_sha256
    assert recorded.provenance_sha256 == plain.provenance_sha256
    record = read_record(handle.record_path)
    assert record.state == "finished"
    steps = len(recorded.time_grid) * (2 if component == "hybrid" else 1)
    assert record.progress == {"unit": "time_step", "done": steps, "planned": steps}
    assert record.resume["n_times"] == len(recorded.time_grid)
