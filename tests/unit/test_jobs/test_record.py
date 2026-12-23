"""The status record: atomic writes, strict reads, and crash cases."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading

import pytest

from radiosim.jobs.ids import new_run_id
from radiosim.jobs.process import process_alive, process_start_identity
from radiosim.jobs.record import (
    RECORD_SCHEMA,
    InvalidRunRecordError,
    RunRecord,
    describe_liveness,
    displayed_state,
    iter_records,
    read_record,
    utc_now,
    write_record,
)


def _record(**changes) -> RunRecord:
    pid = os.getpid()
    now = utc_now()
    values = {
        "run_id": new_run_id(),
        "state": "running",
        "phase": "solving (rime)",
        "command_line": ("radiosim", "--config", "c.yaml"),
        "config_path": "/abs/c.yaml",
        "config_sha256": "0" * 64,
        "host": socket.gethostname(),
        "pid": pid,
        "process_start": process_start_identity(pid) or "unknown",
        "radiosim_version": "0.5.0",
        "runs_dir": "/runs",
        "started_utc": now,
        "updated_utc": now,
    }
    values.update(changes)
    return RunRecord(**values)


def _dead_pid() -> int:
    """The pid of a process that has exited and been reaped."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_a_record_round_trips_through_its_file(tmp_path):
    record = _record(progress={"unit": "time_step", "done": 3, "planned": 10})
    path = write_record(tmp_path, record, sync_directory=True)
    assert path == tmp_path / f"{record.run_id}.json"
    assert read_record(path) == record
    payload = json.loads(path.read_text())
    assert payload["schema"] == RECORD_SCHEMA
    assert oct(path.stat().st_mode & 0o777) == "0o600"


def test_a_replacement_leaves_no_temporary_file(tmp_path):
    record = _record()
    for done in range(20):
        record = record.updated(
            progress={"unit": "time_step", "done": done, "planned": 20}
        )
        write_record(tmp_path, record, sync_directory=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{record.run_id}.json"]
    assert read_record(tmp_path / f"{record.run_id}.json").progress["done"] == 19


def test_a_reader_never_sees_a_torn_record_while_a_writer_replaces_it(tmp_path):
    record = _record()
    write_record(tmp_path, record, sync_directory=False)
    path = tmp_path / f"{record.run_id}.json"
    stop = threading.Event()
    errors: list[BaseException] = []

    def writer() -> None:
        current = record
        done = 0
        while not stop.is_set():
            done += 1
            current = current.updated(
                progress={"unit": "time_step", "done": done, "planned": 10**9},
                phase="x" * (done % 997),  # records of changing length
            )
            write_record(tmp_path, current, sync_directory=False)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for _ in range(2000):
            try:
                read_record(path)
            except BaseException as exc:  # pragma: no cover - the failure case
                errors.append(exc)
    finally:
        stop.set()
        thread.join()
    assert errors == []


def test_a_left_over_temporary_file_from_a_crashed_writer_is_ignored(tmp_path):
    record = _record()
    write_record(tmp_path, record, sync_directory=False)
    (tmp_path / f".{record.run_id}.deadbeef0000.tmp").write_text('{"half": ')
    listed = list(iter_records(tmp_path))
    assert [entry for _, entry in listed] == [record]


def test_an_unreadable_record_is_reported_and_the_walk_continues(tmp_path):
    good = _record()
    write_record(tmp_path, good, sync_directory=False)
    bad = tmp_path / f"{new_run_id()}.json"
    bad.write_text("{not json")
    entries = dict(iter_records(tmp_path))
    assert entries[tmp_path / f"{good.run_id}.json"] == good
    assert isinstance(entries[bad], InvalidRunRecordError)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda d: d.update(schema="radiosim.run-record.v0"),
            "unknown run record schema",
        ),
        (lambda d: d.pop("pid"), "missing"),
        (lambda d: d.update(extra=1), "unexpected"),
        (lambda d: d.update(state="paused"), "unknown run state"),
        (lambda d: d.update(run_id="not-an-id"), "not a RadioSim run id"),
        (lambda d: d.update(pid="12"), "pid must be an integer"),
    ],
)
def test_a_malformed_record_is_refused(tmp_path, mutate, message):
    record = _record()
    payload = record.to_json()
    mutate(payload)
    path = tmp_path / f"{record.run_id}.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(InvalidRunRecordError, match=message):
        read_record(path)


def test_a_record_under_another_run_ids_name_is_refused(tmp_path):
    record = _record()
    path = tmp_path / f"{new_run_id()}.json"
    path.write_text(json.dumps(record.to_json()))
    with pytest.raises(InvalidRunRecordError, match="holds the record of run"):
        read_record(path)


def test_this_process_is_alive_under_its_own_identity():
    record = _record()
    assert process_alive(record.pid, record.process_start)
    assert describe_liveness(record) == "alive"
    assert displayed_state(record, "alive") == "running"


def test_a_running_record_whose_process_died_is_shown_stale_not_running():
    record = _record(pid=_dead_pid(), process_start="ps:gone")
    liveness = describe_liveness(record)
    assert liveness == "gone"
    shown = displayed_state(record, liveness)
    assert shown.startswith("stale")
    assert "running" in shown and shown != "running"


def test_a_reused_pid_with_another_start_time_is_not_the_run():
    """A crash, then the kernel hands the pid to an unrelated process: the
    start time differs, so the record is stale."""
    record = _record(process_start="linux:other-boot:1")
    assert record.pid == os.getpid()
    assert describe_liveness(record) == "gone"


def test_a_queued_record_whose_process_died_is_stale_too():
    record = _record(state="queued", pid=_dead_pid(), process_start="ps:gone")
    assert displayed_state(record, describe_liveness(record)).startswith(
        "stale (queued"
    )


def test_a_record_from_another_host_is_not_checked_from_here():
    record = _record(host="some-other-machine")
    assert describe_liveness(record) == "other_host"
    assert "not checked" in displayed_state(record, "other_host")


@pytest.mark.parametrize("state", ["finished", "failed", "cancelled"])
def test_an_ended_record_needs_no_process(state):
    record = _record(state=state, pid=_dead_pid(), process_start="ps:gone")
    assert describe_liveness(record) == "ended"
    assert displayed_state(record, "ended") == state
