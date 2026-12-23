"""``radiosim runs list | show | cancel`` against records written here."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from radiosim.jobs.ids import new_run_id
from radiosim.jobs.process import process_start_identity
from radiosim.jobs.record import RunRecord, utc_now, write_record


def _record(index: int, **changes) -> RunRecord:
    now = utc_now()
    values = {
        "run_id": new_run_id(
            now=datetime(2026, 12, 1, tzinfo=UTC) + timedelta(minutes=index)
        ),
        "state": "finished",
        "phase": "ended",
        "command_line": ("radiosim", "--config", f"/w/c{index}.yaml"),
        "config_path": f"/w/c{index}.yaml",
        "config_sha256": "a" * 64,
        "host": socket.gethostname(),
        "pid": 1,
        "process_start": "ps:never",
        "radiosim_version": "0.5.0",
        "runs_dir": "/runs",
        "started_utc": now,
        "updated_utc": now,
        "ended_utc": now,
        "progress": {"unit": "time_step", "done": 10, "planned": 10},
    }
    values.update(changes)
    return RunRecord(**values)


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


@pytest.fixture
def populated(tmp_path):
    records = {
        "finished": _record(0),
        "failed": _record(
            1,
            state="failed",
            error={"type": "BeamLoadError", "message": "no such beam file"},
        ),
        "cancelled": _record(2, state="cancelled"),
        "stale": _record(
            3,
            state="running",
            ended_utc=None,
            pid=_dead_pid(),
            progress={"unit": "time_step", "done": 4, "planned": 10},
        ),
        "remote": _record(4, state="running", ended_utc=None, host="far-away-node"),
    }
    for record in records.values():
        write_record(tmp_path, record, sync_directory=False)
    return tmp_path, records


def _invoke(*args: str):
    return CliRunner().invoke(cli, ["runs", *args], catch_exceptions=False)


def test_list_shows_every_run_oldest_first_with_the_directory(populated):
    directory, records = populated
    result = _invoke("--runs-dir", str(directory), "list")
    assert result.exit_code == 0, result.output
    assert f"Runs directory: {directory} (from --runs-dir)" in result.output
    lines = [line for line in result.output.splitlines() if line[:2] == "20"]
    assert [line.split()[0] for line in lines] == [r.run_id for r in records.values()]
    stale_line = next(line for line in lines if records["stale"].run_id in line)
    assert "stale (running, process gone)" in stale_line
    assert "4/10 time steps" in stale_line
    remote_line = next(line for line in lines if records["remote"].run_id in line)
    assert "running? (on far-away-node, not checked)" in remote_line


@pytest.mark.parametrize(
    "state, expected",
    [
        ("finished", {"finished"}),
        ("failed", {"failed"}),
        ("stale", {"stale"}),
        ("running", {"remote"}),
    ],
)
def test_list_filters_by_state(populated, state, expected):
    directory, records = populated
    result = _invoke("--runs-dir", str(directory), "list", "--state", state)
    assert result.exit_code == 0
    shown = {name for name, record in records.items() if record.run_id in result.output}
    assert shown == expected


def test_list_says_when_there_are_no_runs(tmp_path):
    result = _invoke("--runs-dir", str(tmp_path / "empty"), "list")
    assert result.exit_code == 0
    assert "No runs." in result.output


def test_list_uses_the_environment_variable_and_says_so(populated, monkeypatch):
    directory, _ = populated
    monkeypatch.setenv("RADIOSIM_RUNS_DIR", str(directory))
    result = _invoke("list")
    assert f"{directory} (from RADIOSIM_RUNS_DIR)" in result.output


def test_runs_refuses_an_ambiguous_default(monkeypatch):
    monkeypatch.delenv("RADIOSIM_RUNS_DIR", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    result = CliRunner().invoke(cli, ["runs", "list"])
    assert result.exit_code == 1
    assert "RADIOSIM_RUNS_DIR" in result.output


def test_show_prints_the_record_and_the_error(populated):
    directory, records = populated
    failed = records["failed"]
    result = _invoke("--runs-dir", str(directory), "show", failed.run_id)
    assert result.exit_code == 0
    assert "State             failed" in result.output
    assert "BeamLoadError: no such beam file" in result.output
    assert str(directory / f"{failed.run_id}.json") in result.output


def test_show_json_adds_the_derived_liveness(populated):
    directory, records = populated
    result = _invoke(
        "--runs-dir", str(directory), "show", "--json", records["stale"].run_id
    )
    payload = json.loads(result.output)
    assert payload["state"] == "running"
    assert payload["liveness"] == "gone"


def test_show_refuses_an_unknown_or_malformed_id(populated):
    directory, _ = populated
    missing = CliRunner().invoke(
        cli, ["runs", "--runs-dir", str(directory), "show", new_run_id()]
    )
    assert missing.exit_code == 1 and "no record of run" in missing.output
    malformed = CliRunner().invoke(
        cli, ["runs", "--runs-dir", str(directory), "show", "../../etc/passwd"]
    )
    assert malformed.exit_code == 2 and "not a RadioSim run id" in malformed.output


@pytest.mark.parametrize(
    "name, message",
    [
        ("finished", "already ended: finished"),
        ("stale", "is stale"),
        ("remote", "runs on far-away-node"),
    ],
)
def test_cancel_refuses_what_it_cannot_cancel(populated, name, message):
    directory, records = populated
    result = CliRunner().invoke(
        cli, ["runs", "--runs-dir", str(directory), "cancel", records[name].run_id]
    )
    assert result.exit_code == 1
    assert message in result.output


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_cancel_signals_the_recorded_process_and_waits_for_its_record(tmp_path):
    """A stand-in for a run in another terminal: a process that, on SIGTERM,
    writes its record as cancelled and exits."""
    run_id = new_run_id()
    script = tmp_path / "fake_run.py"
    script.write_text(
        "import os, signal, socket, sys, time\n"
        "from radiosim.jobs.process import process_start_identity\n"
        "from radiosim.jobs.record import RunRecord, utc_now, write_record\n"
        "from pathlib import Path\n"
        f"directory = Path({str(tmp_path)!r})\n"
        "now = utc_now()\n"
        "record = RunRecord(run_id=%r, state='running', phase='solving (rime)',\n"
        "    command_line=('fake',), config_path=None, config_sha256=None,\n"
        "    host=socket.gethostname(), pid=os.getpid(),\n"
        "    process_start=process_start_identity(os.getpid()),\n"
        "    radiosim_version='0.5.0', runs_dir=str(directory),\n"
        "    started_utc=now, updated_utc=now)\n"
        "def stop(signum, frame):\n"
        "    write_record(directory, record.updated(state='cancelled', ended_utc=utc_now()),\n"
        "                 sync_directory=True)\n"
        "    sys.exit(130)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "write_record(directory, record, sync_directory=True)\n"
        "while True:\n"
        "    time.sleep(0.05)\n" % run_id
    )
    child = subprocess.Popen([sys.executable, str(script)])
    try:
        record_path = tmp_path / f"{run_id}.json"
        deadline = time.monotonic() + 60
        while not record_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process_start_identity(child.pid) is not None
        result = _invoke("--runs-dir", str(tmp_path), "cancel", run_id, "--wait", "60")
        assert result.exit_code == 0, result.output
        assert f"SIGTERM to pid {child.pid}" in result.output
        assert f"Run {run_id} ended: cancelled" in result.output
        assert child.wait(timeout=60) == 130
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_a_config_mode_run_is_recorded_and_notifies(tmp_path):
    """``radiosim --config`` prints its run id and record, writes the record
    with the config hash and output path, stamps the result with the same id,
    and runs the notification with the run id, the state and the record."""
    import hashlib

    import yaml

    from radiosim.io.hdf5 import load_result_hdf5
    from radiosim.jobs.record import read_record
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(tmp_path, workflow={"save_results": True})
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(mapping))
    seen = tmp_path / "notified.txt"
    notify = tmp_path / "notify.py"
    notify.write_text(
        f"import sys; open({str(seen)!r}, 'w').write(' '.join(sys.argv[1:]))"
    )
    runs = tmp_path / "runs"
    result = CliRunner().invoke(
        cli,
        [
            "--runs-dir",
            str(runs),
            "--notify-command",
            f"{sys.executable} {notify}",
            "--config",
            str(config),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    run_id, state, record_path = seen.read_text().split(" ")
    assert state == "finished"
    assert f"Run id {run_id}" in " ".join(result.output.split())
    record = read_record(runs / f"{run_id}.json")
    assert str(runs / f"{run_id}.json") == record_path
    assert record.config_path == str(config)
    assert record.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()
    assert record.output_path == str(tmp_path / "output" / "run")
    assert record.notification["outcome"] == "succeeded"
    loaded = load_result_hdf5(tmp_path / "output" / "run" / "visibilities.h5")
    assert loaded.run_id == run_id


def test_a_refused_config_is_recorded_as_failed_with_its_issues(tmp_path):
    from radiosim.jobs.record import iter_records

    config = tmp_path / "bad.yaml"
    config.write_text("instrument: {}\n")
    runs = tmp_path / "runs"
    result = CliRunner().invoke(cli, ["--runs-dir", str(runs), "--config", str(config)])
    assert result.exit_code == 1
    [(_, record)] = list(iter_records(runs))
    assert record.state == "failed"
    assert "Configuration invalid" in record.error["message"]
