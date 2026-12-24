"""The per-run status record: one small JSON file, written atomically.

Schema ``radiosim.run-record.v1``.  The file is replaced whole (temporary
sibling, ``fsync``, ``os.replace``), so a reader sees the previous or the next
record and never a torn one.  Readers never rewrite a record: whether a
``queued`` or ``running`` record is still alive is *derived* at read time
(:func:`describe_liveness`) from the pid and its start time.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from radiosim.jobs.ids import validate_run_id
from radiosim.jobs.process import process_alive

__all__ = [
    "ACTIVE_STATES",
    "RECORD_SCHEMA",
    "RUN_STATES",
    "TERMINAL_STATES",
    "InvalidRunRecordError",
    "Liveness",
    "RunRecord",
    "RunState",
    "describe_liveness",
    "displayed_state",
    "iter_records",
    "read_record",
    "utc_now",
    "write_record",
]

RECORD_SCHEMA = "radiosim.run-record.v1"
RunState = Literal["queued", "running", "finished", "failed", "cancelled"]
RUN_STATES: tuple[RunState, ...] = (
    "queued",
    "running",
    "finished",
    "failed",
    "cancelled",
)
ACTIVE_STATES: frozenset[str] = frozenset({"queued", "running"})
TERMINAL_STATES: frozenset[str] = frozenset({"finished", "failed", "cancelled"})
#: A record is a few kilobytes; anything far larger is not one.
_MAX_RECORD_BYTES = 1_048_576
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class InvalidRunRecordError(ValueError):
    """A file in the runs directory is not a valid run record."""


def utc_now() -> str:
    """The current UTC instant as ISO 8601 with milliseconds and ``Z``."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One run's record.  Every field is written; ``None`` is JSON ``null``."""

    run_id: str
    state: RunState
    phase: str
    command_line: tuple[str, ...]
    config_path: str | None
    config_sha256: str | None
    host: str
    pid: int
    process_start: str
    radiosim_version: str
    runs_dir: str
    started_utc: str
    updated_utc: str
    ended_utc: str | None = None
    #: ``{"unit": "time_step" | "phase", "done": int | None, "planned": int | None}``
    progress: Mapping[str, Any] | None = None
    output_path: str | None = None
    #: ``{"type": str, "message": str}`` on failure.
    error: Mapping[str, str] | None = None
    cancel_requested_utc: str | None = None
    #: ``{"command": [...], "outcome": str, "exit_status": int | None}``
    notification: Mapping[str, Any] | None = None
    #: What a resume (row J2) reads: ``{"n_times": int, "time_grid_sha256": str,
    #: "partial_dir": str}``, written when the solve starts.
    resume: Mapping[str, Any] | None = None
    schema: str = field(default=RECORD_SCHEMA)

    def updated(self, **changes: Any) -> RunRecord:
        return replace(self, updated_utc=utc_now(), **changes)

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["command_line"] = list(self.command_line)
        for key in ("progress", "error", "notification", "resume"):
            if payload[key] is not None:
                payload[key] = dict(payload[key])
        return payload

    @classmethod
    def from_json(cls, payload: object) -> RunRecord:
        if not isinstance(payload, dict):
            raise InvalidRunRecordError("a run record must be a JSON object")
        data = cast(dict[str, Any], payload)
        if data.get("schema") != RECORD_SCHEMA:
            raise InvalidRunRecordError(
                f"unknown run record schema {data.get('schema')!r}; "
                f"this RadioSim reads {RECORD_SCHEMA}"
            )
        expected = set(cls.__dataclass_fields__)
        if set(data) != expected:
            missing = sorted(expected - set(data))
            extra = sorted(set(data) - expected)
            raise InvalidRunRecordError(
                f"run record keys differ from {RECORD_SCHEMA}: missing {missing}, "
                f"unexpected {extra}"
            )
        try:
            _ = validate_run_id(data["run_id"])
        except ValueError as exc:
            raise InvalidRunRecordError(str(exc)) from exc
        if data["state"] not in RUN_STATES:
            raise InvalidRunRecordError(f"unknown run state {data['state']!r}")
        if type(data["pid"]) is not int:
            raise InvalidRunRecordError("run record pid must be an integer")
        for name in ("host", "process_start", "started_utc", "updated_utc", "phase"):
            if not isinstance(data[name], str):
                raise InvalidRunRecordError(f"run record {name} must be a string")
        command = data["command_line"]
        if not isinstance(command, list) or not all(
            isinstance(item, str) for item in cast(list[object], command)
        ):
            raise InvalidRunRecordError("run record command_line must be strings")
        data = dict(data)
        data["command_line"] = tuple(cast(list[str], command))
        return cls(**data)


def _encode(record: RunRecord) -> bytes:
    return (
        json.dumps(record.to_json(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def write_record(directory: Path, record: RunRecord, *, sync_directory: bool) -> Path:
    """Atomically replace ``directory/<run_id>.json`` with ``record``.

    ``sync_directory`` also fsyncs the directory, so the new name survives a
    power loss; the job does it on state changes, not on progress updates.
    """
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = directory / f"{record.run_id}.json"
    temporary = directory / f".{record.run_id}.{secrets.token_hex(6)}.tmp"
    payload = _encode(record)
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    os.close(descriptor)
    try:
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    if sync_directory:
        _fsync_directory(directory)
    return target


def read_record(path: Path) -> RunRecord:
    """Read and validate one record file."""
    descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
    try:
        payload = os.read(descriptor, _MAX_RECORD_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(payload) > _MAX_RECORD_BYTES:
        raise InvalidRunRecordError(f"{path} is too large to be a run record")
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidRunRecordError(f"{path} is not JSON: {exc}") from exc
    record = RunRecord.from_json(parsed)
    if path.name != f"{record.run_id}.json":
        raise InvalidRunRecordError(
            f"{path.name} holds the record of run {record.run_id}"
        )
    return record


def iter_records(
    directory: Path,
) -> Iterator[tuple[Path, RunRecord | InvalidRunRecordError]]:
    """Every ``*.json`` record in ``directory``, oldest run id first.

    An unreadable file is yielded with its error instead of stopping the walk.
    """
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        try:
            yield path, read_record(path)
        except (OSError, InvalidRunRecordError) as exc:
            error = (
                exc
                if isinstance(exc, InvalidRunRecordError)
                else InvalidRunRecordError(f"{path}: {exc}")
            )
            yield path, error


Liveness = Literal["ended", "alive", "gone", "other_host"]


def describe_liveness(record: RunRecord, *, host: str | None = None) -> Liveness:
    """Whether an active record's process is still the one running.

    ``ended``: the record is in a terminal state.  ``alive``: same host, and
    the pid exists with the recorded start time.  ``gone``: same host, and it
    does not (a crash, a ``kill -9``, a reboot).  ``other_host``: written on
    another machine; not checked from here.
    """
    if record.state in TERMINAL_STATES:
        return "ended"
    this_host = socket.gethostname() if host is None else host
    if record.host != this_host:
        return "other_host"
    return "alive" if process_alive(record.pid, record.process_start) else "gone"


def displayed_state(record: RunRecord, liveness: Liveness) -> str:
    """The state a person is shown: an active record whose process is gone is
    never shown as running."""
    if liveness == "gone":
        return f"stale ({record.state}, process gone)"
    if liveness == "other_host":
        return f"{record.state}? (on {record.host}, not checked)"
    return record.state
