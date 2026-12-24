"""Which recorded runs may be resumed, and the exit status of every refusal.

A run is resumable when it ended ``cancelled`` or ``failed``, or when it is
recorded ``queued``/``running`` on this host but its process is gone (a crash
or ``kill -9``), and when it wrote checkpoints (``--checkpoint-every``).  Every
other case is refused with a typed error carrying a distinct exit status, so a
script can tell them apart.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeGuard, cast

from radiosim.jobs.checkpoint import (
    CheckpointDamagedError,
    CheckpointError,
    CheckpointLockedError,
    CheckpointMismatchError,
    CheckpointUnsupportedError,
    NoCheckpointError,
)
from radiosim.jobs.paths import RunsDirectory
from radiosim.jobs.record import (
    InvalidRunRecordError,
    RunRecord,
    describe_liveness,
    read_record,
)

__all__ = [
    "EXIT_ALIVE",
    "EXIT_DAMAGED",
    "EXIT_FINISHED",
    "EXIT_MISMATCH",
    "EXIT_NO_CHECKPOINTS",
    "EXIT_UNKNOWN_RUN",
    "EXIT_UNSUPPORTED",
    "ResumeRefusedError",
    "check_replayable",
    "check_resumable",
    "checkpoint_exit_status",
    "resume_block",
]

EXIT_UNKNOWN_RUN = 3
EXIT_FINISHED = 4
EXIT_ALIVE = 5
EXIT_NO_CHECKPOINTS = 6
EXIT_MISMATCH = 7
EXIT_DAMAGED = 8
EXIT_UNSUPPORTED = 9


class ResumeRefusedError(RuntimeError):
    """A resume was refused before anything ran; ``exit_status`` says why."""

    def __init__(self, message: str, *, exit_status: int) -> None:
        super().__init__(message)
        self.exit_status = exit_status


def checkpoint_exit_status(error: CheckpointError) -> int:
    """The ``runs resume`` exit status of a checkpoint refusal."""
    if isinstance(error, CheckpointLockedError):
        return EXIT_ALIVE
    if isinstance(error, CheckpointMismatchError):
        return EXIT_MISMATCH
    if isinstance(error, CheckpointDamagedError):
        return EXIT_DAMAGED
    if isinstance(error, CheckpointUnsupportedError):
        return EXIT_UNSUPPORTED
    if isinstance(error, NoCheckpointError):
        return EXIT_NO_CHECKPOINTS
    return 1


def resume_block(record: RunRecord) -> Mapping[str, Any]:
    return record.resume or {}


def check_resumable(directory: RunsDirectory, run_id: str) -> RunRecord:
    """Return the record of a resumable run, or raise :class:`ResumeRefusedError`."""
    path = directory.record_path(run_id)
    if not path.exists():
        raise ResumeRefusedError(
            f"no record of run {run_id} in {directory.describe()}",
            exit_status=EXIT_UNKNOWN_RUN,
        )
    try:
        record = read_record(path)
    except (OSError, InvalidRunRecordError) as exc:
        raise ResumeRefusedError(
            f"cannot read {path}: {exc}", exit_status=EXIT_UNKNOWN_RUN
        ) from exc
    if record.state == "finished":
        raise ResumeRefusedError(
            f"run {run_id} already finished; there is nothing to resume",
            exit_status=EXIT_FINISHED,
        )
    liveness = describe_liveness(record)
    if liveness == "alive":
        raise ResumeRefusedError(
            f"run {run_id} is still running (pid {record.pid}); cancel it first "
            f"with 'radiosim runs cancel {run_id}'",
            exit_status=EXIT_ALIVE,
        )
    if liveness == "other_host":
        raise ResumeRefusedError(
            f"run {run_id} was recorded on {record.host}, not on this machine; "
            "whether it still runs cannot be checked from here. Resume it there",
            exit_status=EXIT_ALIVE,
        )
    block = resume_block(record)
    every = block.get("checkpoint_every_seconds")
    if every is None:
        raise ResumeRefusedError(
            f"run {run_id} was made without --checkpoint-every, so it wrote no "
            "checkpoint to resume from",
            exit_status=EXIT_NO_CHECKPOINTS,
        )
    partial = directory.partial_path(run_id)
    if not (partial / "identity.json").exists():
        raise ResumeRefusedError(
            f"run {run_id} has no checkpoint in {partial}: it stopped before its "
            "first solve began, or the checkpoint directory was removed",
            exit_status=EXIT_NO_CHECKPOINTS,
        )
    return record


def _is_str_list(value: object) -> TypeGuard[list[str]]:
    if not isinstance(value, list):
        return False
    items = cast(list[object], value)
    return all(isinstance(item, str) for item in items)


def check_replayable(record: RunRecord) -> tuple[list[str], Path]:
    """The recorded CLI arguments and working directory of ``record``."""
    block = resume_block(record)
    arguments = block.get("cli_args")
    if not _is_str_list(arguments):
        raise ResumeRefusedError(
            f"run {record.run_id} was not started from the radiosim command line, "
            "so 'radiosim runs resume' cannot replay it; resume it in Python with "
            f"radiosim.jobs.job(resume={record.run_id!r}) around the same code",
            exit_status=EXIT_NO_CHECKPOINTS,
        )
    working = block.get("working_directory")
    if not isinstance(working, str) or not os.path.isdir(working):
        raise ResumeRefusedError(
            f"run {record.run_id}'s working directory {working!r} no longer exists; "
            "its relative paths and provenance depend on it",
            exit_status=EXIT_MISMATCH,
        )
    return list(arguments), Path(working)
