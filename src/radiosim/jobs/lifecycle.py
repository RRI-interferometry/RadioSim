"""One run under the job layer: its record, progress, cancel token and ending.

:func:`job` is the one entry point.  It writes the ``queued`` record, makes the
job the active one for the current context (so ``Simulator.run()`` and the
solvers find it), installs ``SIGTERM``/``SIGINT`` handlers when entered on the
main thread, and on exit writes the final state and runs the notification.

Cancellation has two kinds of phase:

- **cooperative** (the direct-sum solve, saving and publishing the run): a
  signal only sets the cancel token; the solver threads raise
  :class:`~radiosim.jobs.hooks.RunCancelled` at their next time step, and the
  workflow checks the token right before it publishes the run directory;
- **interruptible** (everything else: resolution, setup, sky and beam loading,
  the m-mode solve): the signal handler raises ``RunCancelled`` in the main
  thread at once, like Ctrl-C.  It raises once; later signals only record.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

from typing_extensions import override

from radiosim.jobs.hooks import _ACTIVE_JOB, RunCancelled
from radiosim.jobs.ids import new_run_id
from radiosim.jobs.notify import parse_notify_command, run_notification
from radiosim.jobs.paths import RunsDirectory, resolve_runs_directory
from radiosim.jobs.process import process_start_identity
from radiosim.jobs.record import RunRecord, RunState, utc_now, write_record

__all__ = ["CANCELLED_EXIT_STATUS", "RunJob", "job", "run_cli_job"]

#: The exit status of a cancelled CLI run (the shell's code for an interrupt).
CANCELLED_EXIT_STATUS = 130
#: Progress is written at most this often; state changes are written at once.
PROGRESS_WRITE_INTERVAL_SECONDS = 1.0
_MAX_ERROR_CHARS = 4000


class _ExitStatus(Exception):
    """A CLI entry point returned a nonzero status; its error was noted."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error_summary(error: BaseException | str) -> dict[str, str]:
    if isinstance(error, str):
        return {"type": "message", "message": error[:_MAX_ERROR_CHARS]}
    message = str(error) or repr(error)
    return {"type": type(error).__name__, "message": message[:_MAX_ERROR_CHARS]}


class RunJob:
    """The live state of one recorded run.  Thread safe."""

    def __init__(
        self,
        *,
        runs_dir: RunsDirectory,
        record: RunRecord,
        notify_command: tuple[str, ...] | None,
    ) -> None:
        self.runs_dir = runs_dir
        self.record_path = runs_dir.record_path(record.run_id)
        self._record = record
        self._notify_command = notify_command
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._cooperative = False
        self._cancel_raised = False
        self._cancel_observed = False
        self._run_claimed = False
        self._last_progress_write = 0.0
        #: Finished time steps, or ``None`` before a time-step solve begins.
        self._steps_done: int | None = None
        self._noted_error: dict[str, str] | None = None

    # ------------------------------------------------------------------ record
    @property
    def run_id(self) -> str:
        return self._record.run_id

    @property
    def record(self) -> RunRecord:
        """The record as it stands, with the step count not yet written."""
        with self._lock:
            if self._steps_done is None:
                return self._record
            return dataclasses.replace(
                self._record,
                progress={**(self._record.progress or {}), "done": self._steps_done},
            )

    def _write(self, *, sync: bool, **changes: Any) -> None:
        with self._lock:
            if self._steps_done is not None and "progress" not in changes:
                # The step counter lives outside the record between writes.
                changes["progress"] = {
                    **(self._record.progress or {}),
                    "done": self._steps_done,
                }
            self._record = self._record.updated(**changes)
            write_record(self.runs_dir.path, self._record, sync_directory=sync)

    # ------------------------------------------------------------------ phases
    def claim_run(self) -> str:
        """Bind one ``Simulator.run()`` to this job; return the run id."""
        with self._lock:
            if self._run_claimed:
                raise RuntimeError(
                    f"job {self.run_id} already ran a simulation; one job records "
                    "one run"
                )
            self._run_claimed = True
        self.check_cancel()
        self._write(sync=True, state="running", phase="setup")
        return self.run_id

    def set_phase(self, phase: str, *, cooperative: bool) -> None:
        """Enter a phase; ``cooperative`` says how a cancel is delivered."""
        with self._lock:
            self._cooperative = cooperative
        self._write(sync=False, phase=phase)
        self.check_cancel()

    def begin_progress(self, *, unit: str, planned: int | None) -> None:
        with self._lock:
            self._steps_done = 0 if unit == "time_step" else None
            self._write(
                sync=False,
                progress={"unit": unit, "done": self._steps_done, "planned": planned},
            )

    def extend_planned(self, steps: int) -> None:
        with self._lock:
            if self._steps_done is None:
                return
            progress = dict(self._record.progress or {})
            progress["planned"] = int(progress.get("planned") or 0) + int(steps)
            progress["done"] = self._steps_done
            self._write(sync=False, progress=progress)

    def time_steps_done(self, count: int) -> None:
        """Count finished time steps (any thread); a cooperative cancel point.

        The hot path is an integer add under a lock; the record is written at
        most once per :data:`PROGRESS_WRITE_INTERVAL_SECONDS`.
        """
        write = False
        with self._lock:
            if self._steps_done is not None:
                self._steps_done += count
                now = time.monotonic()
                if now - self._last_progress_write >= PROGRESS_WRITE_INTERVAL_SECONDS:
                    self._last_progress_write = now
                    write = True
            if write:
                self._write(sync=False)
        if self._cancel.is_set():
            self.check_cancel()

    def set_output_path(self, path: Path) -> None:
        self._write(sync=False, output_path=str(path))

    def set_resume(self, **values: Any) -> None:
        self._write(sync=False, resume=dict(values))

    def note_error(self, error: BaseException | str) -> None:
        """Keep the error a failing run reports (the last one noted wins)."""
        with self._lock:
            self._noted_error = _error_summary(error)

    # ------------------------------------------------------------------ cancel
    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    @property
    def cancel_observed(self) -> bool:
        """Whether a :class:`RunCancelled` was raised for this job."""
        return self._cancel_observed

    def cancel(self, reason: str = "cancel requested") -> None:
        """Ask the run to stop (from a signal handler or another thread)."""
        first = not self._cancel.is_set()
        self._cancel.set()
        if first:
            try:
                self._write(sync=True, cancel_requested_utc=utc_now())
            except OSError:
                pass  # the token is set; the final write records it

    def check_cancel(self) -> None:
        if self._cancel.is_set():
            self._cancel_observed = True
            raise RunCancelled(f"run {self.run_id} was cancelled")

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        self.cancel(f"signal {signal.Signals(signum).name}")
        with self._lock:
            interruptible = not self._cooperative and not self._cancel_raised
            if interruptible:
                self._cancel_raised = True
        if interruptible:
            self._cancel_observed = True
            raise RunCancelled(
                f"run {self.run_id} was cancelled by {signal.Signals(signum).name}"
            )

    # ------------------------------------------------------------------ ending
    def finish(self, state: RunState, error: BaseException | str | None = None) -> None:
        """Write the final state, then run the notification (never decisive)."""
        with self._lock:
            self._cooperative = True  # nothing may be interrupted from here
            summary = None
            if state == "failed":
                summary = (
                    _error_summary(error) if error is not None else self._noted_error
                ) or {
                    "type": "unknown",
                    "message": "the run failed; no error text "
                    "was captured (see the terminal output or the run log)",
                }
            elif state == "cancelled":
                summary = {"type": "RunCancelled", "message": "cancelled on request"}
            self._write(
                sync=True,
                state=state,
                phase="ended",
                ended_utc=utc_now(),
                error=summary,
            )
        if self._notify_command is None:
            return
        outcome = run_notification(
            self._notify_command,
            run_id=self.run_id,
            state=state,
            record_path=self.record_path,
        )
        try:
            self._write(sync=True, notification=outcome)
        except OSError:
            pass
        from radiosim.utils.logging import print_info

        print_info(f"Notification: {outcome['outcome']}")


def _resolve_config(
    config_path: str | os.PathLike[str] | None,
) -> tuple[str | None, str | None]:
    if config_path is None:
        return None, None
    path = Path(os.path.abspath(os.fspath(config_path)))
    try:
        return str(path), _file_sha256(path)
    except OSError:
        return str(path), None


@contextmanager
def job(
    *,
    runs_dir: str | os.PathLike[str] | RunsDirectory | None = None,
    notify_command: str | Sequence[str] | None = None,
    config_path: str | os.PathLike[str] | None = None,
    command_line: Sequence[str] | None = None,
    announce: Callable[[str], None] | None = None,
) -> Iterator[RunJob]:
    """Record the run made inside this block.

    ``runs_dir`` follows :func:`radiosim.jobs.paths.resolve_runs_directory`.
    ``notify_command`` is run once at the end with the run id, the final state
    and the record path appended.  ``announce`` receives one line naming the
    run id and the record path (the CLI prints it).
    """
    directory = (
        runs_dir
        if isinstance(runs_dir, RunsDirectory)
        else resolve_runs_directory(runs_dir)
    )
    notify = (
        None
        if notify_command is None
        else parse_notify_command(
            notify_command if isinstance(notify_command, str) else tuple(notify_command)
        )
    )
    resolved_path, config_sha = _resolve_config(config_path)
    pid = os.getpid()
    from radiosim.__about__ import __version__

    now = utc_now()
    record = RunRecord(
        run_id=new_run_id(),
        state="queued",
        phase="starting",
        command_line=tuple(sys.argv if command_line is None else command_line),
        config_path=resolved_path,
        config_sha256=config_sha,
        host=socket.gethostname(),
        pid=pid,
        process_start=process_start_identity(pid) or "unknown",
        radiosim_version=__version__,
        runs_dir=str(directory.path),
        started_utc=now,
        updated_utc=now,
    )
    handle = RunJob(runs_dir=directory, record=record, notify_command=notify)
    write_record(directory.path, record, sync_directory=True)
    if announce is not None:
        announce(
            f"Run id {handle.run_id}; record {handle.record_path} "
            f"(runs directory {directory.describe()})"
        )
    token = _ACTIVE_JOB.set(handle)
    previous: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, handle._on_signal)
    try:
        try:
            yield handle
        except RunCancelled:
            handle.finish("cancelled")
            raise
        except BaseException as exc:
            if handle.cancel_observed:
                handle.finish("cancelled")
            else:
                handle.finish("failed", None if isinstance(exc, _ExitStatus) else exc)
            raise
        else:
            handle.finish("finished")
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)
        _ACTIVE_JOB.reset(token)


def run_cli_job(
    body: Callable[[RunJob], int],
    *,
    runs_dir: str | os.PathLike[str] | None,
    notify_command: str | None,
    config_path: str | os.PathLike[str] | None,
) -> int:
    """Run a CLI entry point that returns an exit status under a job.

    The status decides the final state: a raised or observed cancel is
    ``cancelled`` (exit status :data:`CANCELLED_EXIT_STATUS`), any other nonzero
    status is ``failed`` with the error the run noted, zero is ``finished``.
    """
    import click

    from radiosim.utils.logging import print_info

    try:
        directory = resolve_runs_directory(runs_dir)
    except RuntimeError as exc:
        click.echo(f"Run record refused: {exc}", err=True)
        return 1

    run_id = "unknown"
    capture = _LastErrorHandler()
    root = logging.getLogger()
    root.addHandler(capture)
    try:
        with job(
            runs_dir=directory,
            notify_command=notify_command,
            config_path=config_path,
            announce=print_info,
        ) as handle:
            run_id = handle.run_id
            capture.job = handle
            status = body(handle)
            if handle.cancel_observed:
                raise RunCancelled(f"run {handle.run_id} was cancelled")
            if status != 0:
                raise _ExitStatus(status)
    except RunCancelled:
        print_info(f"Run {run_id} cancelled.")
        return CANCELLED_EXIT_STATUS
    except _ExitStatus as failed:
        return int(failed.args[0])
    except OSError as exc:
        click.echo(f"Run record could not be written: {exc}", err=True)
        return 1
    finally:
        root.removeHandler(capture)
    return 0


class _LastErrorHandler(logging.Handler):
    """Hands every ERROR record logged during a CLI job to the job, so a
    failing run's record carries the message the terminal showed."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.job: RunJob | None = None

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if self.job is not None:
            try:
                self.job.note_error(record.getMessage())
            except Exception:
                pass
