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
from contextvars import ContextVar
from pathlib import Path
from types import FrameType
from typing import Any

from typing_extensions import override

from radiosim.jobs.checkpoint import CheckpointError, CheckpointStore
from radiosim.jobs.hooks import RunCancelled, bind_active_job, unbind_active_job
from radiosim.jobs.ids import new_run_id
from radiosim.jobs.notify import parse_notify_command, run_notification
from radiosim.jobs.paths import RunsDirectory, resolve_runs_directory
from radiosim.jobs.process import process_start_identity
from radiosim.jobs.record import RunRecord, RunState, utc_now, write_record

__all__ = [
    "CANCELLED_EXIT_STATUS",
    "RESUME_REQUEST",
    "RunJob",
    "job",
    "run_cli_job",
]

#: The exit status of a cancelled CLI run (the shell's code for an interrupt).
CANCELLED_EXIT_STATUS = 130
#: Progress is written at most this often; state changes are written at once.
PROGRESS_WRITE_INTERVAL_SECONDS = 1.0
_MAX_ERROR_CHARS = 4000


class _ExitStatus(Exception):
    """A CLI entry point returned a nonzero status; its error was noted."""


def file_sha256(path: Path) -> str:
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
        checkpoints: CheckpointStore | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        #: The run's checkpoints (row J2), or ``None`` when it writes none.
        self.checkpoints = checkpoints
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
        #: The planned steps the solve declared, and the floor a resume's stored
        #: passes put under the planned count shown.
        self._planned_declared = 0
        self._planned_floor = 0
        self._noted_error: dict[str, str] | None = None
        #: Set once the final state is being written: nothing counts after it.
        self._ended = False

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
            _ = write_record(self.runs_dir.path, self._record, sync_directory=sync)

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
        """Start counting; a resume starts from every step its checkpoint holds.

        The stored steps are counted at once, not as each share restores them.
        While the run goes on, ``done`` counts the steps handed to the
        checkpoint; when it stops, :meth:`finish` replaces it with the steps the
        block files hold.
        """
        with self._lock:
            self._steps_done = None
            if unit == "time_step":
                store = self.checkpoints
                self._steps_done = 0 if store is None else store.stored_steps
                self._planned_floor = 0 if store is None else store.stored_pass_steps
                self._planned_declared = int(planned or 0)
                if planned is not None:
                    planned = max(self._planned_declared, self._planned_floor)
            self._write(
                sync=False,
                progress={"unit": unit, "done": self._steps_done, "planned": planned},
            )

    def extend_planned(self, steps: int) -> None:
        with self._lock:
            if self._steps_done is None:
                return
            self._planned_declared += int(steps)
            progress = dict(self._record.progress or {})
            progress["planned"] = max(self._planned_declared, self._planned_floor)
            progress["done"] = self._steps_done
            self._write(sync=False, progress=progress)

    def time_steps_done(self, count: int) -> None:
        """Count finished time steps (any thread); a cooperative cancel point.

        The hot path is an integer add under a lock; the record is written at
        most once per :data:`PROGRESS_WRITE_INTERVAL_SECONDS`.
        """
        write = False
        with self._lock:
            if self._ended:
                # A worker that outlived its pass (a signal handler that is not
                # the job's raised while the pass waited): it neither counts
                # nor goes on computing.
                raise RunCancelled(f"run {self.run_id} has ended")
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
        """Add ``values`` to the record's ``resume`` block (kept keys stay)."""
        with self._lock:
            merged = {**(self._record.resume or {}), **values}
            self._write(sync=False, resume=merged)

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

    def on_signal(self, signum: int, frame: FrameType | None) -> None:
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
            self._ended = True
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
            changes: dict[str, Any] = {}
            if self.checkpoints is not None and state != "finished":
                # Close the store (no share writes from here, a worker still
                # running included), then count what its block files hold:
                # the stopped run's ``done`` is exactly what a resume restores.
                stored = self.checkpoints.close()
                if self._steps_done is not None:
                    self._steps_done = stored
                elif self._record.progress is not None or stored:
                    changes["progress"] = {
                        "unit": "time_step",
                        "planned": None,
                        **(self._record.progress or {}),
                        "done": stored,
                    }
            unsaved = [] if self.checkpoints is None else self.checkpoints.unsaved
            if unsaved:
                # Finished steps the stopping run could not write (a full disk,
                # say): kept beside the error, which they do not replace.
                changes["resume"] = {
                    **(self._record.resume or {}),
                    "unsaved_steps": [dict(entry) for entry in unsaved],
                }
            self._write(
                sync=True,
                state=state,
                phase="ended",
                ended_utc=utc_now(),
                error=summary,
                **changes,
            )
            if self.checkpoints is not None:
                # A finished run needs no resume: its checkpoints go.  Any
                # other ending keeps them for ``radiosim runs resume``.
                if state == "finished":
                    self.checkpoints.remove()
                else:
                    self.checkpoints.release()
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
        return str(path), file_sha256(path)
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
    checkpoint_every: float | None = None,
    resume: str | None = None,
    cli_args: Sequence[str] | None = None,
) -> Iterator[RunJob]:
    """Record the run made inside this block.

    ``runs_dir`` follows :func:`radiosim.jobs.paths.resolve_runs_directory`.
    ``notify_command`` is run once at the end with the run id, the final state
    and the record path appended.  ``announce`` receives one line naming the
    run id and the record path (the CLI prints it).

    ``checkpoint_every`` (seconds, ``0`` for after every block) makes the
    direct-sum solvers write per-time-block checkpoints next to the record;
    without it none are written.  ``resume`` continues the recorded run with
    that id from its checkpoints, under the same record and run id; refusals
    raise :class:`~radiosim.jobs.resume.ResumeRefusedError` (before the block
    runs) or a :class:`~radiosim.jobs.checkpoint.CheckpointError` (from
    ``Simulator.run``).  ``cli_args`` are the ``radiosim`` arguments the CLI
    parsed, recorded so that ``radiosim runs resume`` can replay them.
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
    if checkpoint_every is not None and not (
        0.0 <= float(checkpoint_every) < float("inf")
    ):
        raise ValueError("checkpoint_every must be a finite number of seconds >= 0")
    pid = os.getpid()
    from radiosim.__about__ import __version__

    now = utc_now()
    checkpoints: CheckpointStore | None = None
    if resume is not None:
        from radiosim.jobs.resume import (
            EXIT_ALIVE,
            ResumeRefusedError,
            check_resumable,
        )

        previous = check_resumable(directory, resume)
        recorded_every = float(previous.resume["checkpoint_every_seconds"])  # type: ignore[index]
        if checkpoint_every is not None and float(checkpoint_every) != recorded_every:
            raise ValueError(
                f"run {resume} checkpoints every {recorded_every:g} s; a resume "
                f"keeps that interval (got {checkpoint_every})"
            )
        handle_store = CheckpointStore(
            directory.partial_path(resume),
            every_seconds=recorded_every,
            resuming=True,
            cancel_requested=lambda: False,
        )
        try:
            handle_store.acquire()
        except CheckpointError as exc:
            raise ResumeRefusedError(str(exc), exit_status=EXIT_ALIVE) from exc
        checkpoints = handle_store
        # The steps the verified files hold, recorded before anything can stop
        # this resume: a killed run's record counted progress, not files.
        stored = handle_store.census()
        progress = (
            None
            if previous.progress is None and not stored
            else {
                "unit": "time_step",
                "planned": None,
                **(previous.progress or {}),
                "done": stored,
            }
        )
        block = dict(previous.resume or {})
        # Steps the previous process could not write are its history, kept in
        # its ``resumes`` entry; this process names only what it fails to write.
        previous_unsaved = block.pop("unsaved_steps", None)
        block["resumes"] = [
            *list(block.get("resumes") or []),
            {
                "utc": now,
                "pid": pid,
                "host": socket.gethostname(),
                "previous_state": previous.state,
                "previous_error": (
                    None if previous.error is None else dict(previous.error)
                ),
                "previous_cancel_requested_utc": previous.cancel_requested_utc,
                "previous_unsaved_steps": previous_unsaved,
            },
        ]
        record = dataclasses.replace(
            previous,
            state="queued",
            phase="resuming",
            host=socket.gethostname(),
            pid=pid,
            process_start=process_start_identity(pid) or "unknown",
            radiosim_version=__version__,
            updated_utc=now,
            ended_utc=None,
            error=None,
            cancel_requested_utc=None,
            notification=None,
            progress=progress,
            resume=block,
        )
    else:
        resolved_path, config_sha = _resolve_config(config_path)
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
            resume={
                "cli_args": None if cli_args is None else list(cli_args),
                "working_directory": os.getcwd(),
                "checkpoint_every_seconds": (
                    None if checkpoint_every is None else float(checkpoint_every)
                ),
                "resumes": [],
            },
        )
    handle = RunJob(
        runs_dir=directory,
        record=record,
        notify_command=notify,
        checkpoints=checkpoints,
    )
    if checkpoints is not None:
        checkpoints.bind_cancel(lambda: handle.cancel_requested)
    elif checkpoint_every is not None:
        checkpoints = CheckpointStore(
            directory.partial_path(record.run_id),
            every_seconds=float(checkpoint_every),
            resuming=False,
            cancel_requested=lambda: handle.cancel_requested,
        )
        checkpoints.acquire()
        handle.checkpoints = checkpoints
    try:
        _ = write_record(directory.path, record, sync_directory=True)
    except BaseException:
        if checkpoints is not None:
            checkpoints.release()
        raise
    if announce is not None:
        verb = "Resuming run" if resume is not None else "Run id"
        announce(
            f"{verb} {handle.run_id}; record {handle.record_path} "
            f"(runs directory {directory.describe()})"
        )
    token = bind_active_job(handle)
    previous_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, handle.on_signal)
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
        for signum, old in previous_handlers.items():
            _ = signal.signal(signum, old)
        unbind_active_job(token)
        if handle.checkpoints is not None:
            handle.checkpoints.release()


#: Set by ``radiosim runs resume`` around its replay of the recorded command:
#: the run id the replayed CLI run continues instead of starting a new one.
RESUME_REQUEST: ContextVar[tuple[str, RunsDirectory] | None] = ContextVar(
    "radiosim_resume_request", default=None
)


def run_cli_job(
    body: Callable[[RunJob], int],
    *,
    runs_dir: str | os.PathLike[str] | None,
    notify_command: str | None,
    config_path: str | os.PathLike[str] | None,
    checkpoint_every: float | None = None,
    cli_args: Sequence[str] | None = None,
) -> int:
    """Run a CLI entry point that returns an exit status under a job.

    The status decides the final state: a raised or observed cancel is
    ``cancelled`` (exit status :data:`CANCELLED_EXIT_STATUS`), any other nonzero
    status is ``failed`` with the error the run noted, zero is ``finished``.
    Inside ``radiosim runs resume`` (:data:`RESUME_REQUEST`) the job continues
    the recorded run; a refused resume returns its own exit status
    (:mod:`radiosim.jobs.resume`).
    """
    import click

    from radiosim.jobs.resume import ResumeRefusedError, checkpoint_exit_status
    from radiosim.utils.logging import print_info

    request = RESUME_REQUEST.get()
    resume: str | None = None
    if request is not None:
        # The resumed run's record stays where it is, whatever runs directory
        # the replayed arguments or the environment would name now.
        resume, directory = request
    else:
        try:
            directory = resolve_runs_directory(runs_dir)
        except RuntimeError as exc:
            click.echo(f"Run record refused: {exc}", err=True)
            return 1

    run_id = "unknown" if resume is None else resume
    capture = _LastErrorHandler()
    root = logging.getLogger()
    root.addHandler(capture)
    handle: RunJob | None = None
    try:
        with job(
            runs_dir=directory,
            notify_command=notify_command,
            config_path=config_path,
            announce=print_info,
            checkpoint_every=checkpoint_every,
            resume=resume,
            cli_args=cli_args,
        ) as handle:
            run_id = handle.run_id
            capture.job = handle
            status = body(handle)
            if handle.cancel_observed:
                raise RunCancelled(f"run {handle.run_id} was cancelled")
            if status != 0:
                raise _ExitStatus(status)
    except ResumeRefusedError as refused:
        click.echo(f"Resume refused: {refused}", err=True)
        return refused.exit_status
    except RunCancelled:
        print_info(f"Run {run_id} cancelled.")
        return CANCELLED_EXIT_STATUS
    except CheckpointError as refused:
        click.echo(f"Checkpoint refused: {refused}", err=True)
        return checkpoint_exit_status(refused)
    except _ExitStatus as failed:
        store = None if handle is None else handle.checkpoints
        if store is not None and store.refusal is not None:
            click.echo(f"Checkpoint refused: {store.refusal}", err=True)
            return checkpoint_exit_status(store.refusal)
        return int(failed.args[0])
    except OSError as exc:
        click.echo(f"Run record could not be written: {exc}", err=True)
        return 1
    finally:
        root.removeHandler(capture)
        _echo_unsaved(handle)
    return 0


def _echo_unsaved(handle: RunJob | None) -> None:
    """Name on stderr the finished steps a stopping run could not write."""
    import click

    from radiosim.jobs.checkpoint import unsaved_message

    store = None if handle is None else handle.checkpoints
    for entry in [] if store is None else store.unsaved:
        click.echo(
            unsaved_message(
                int(entry["pass"]),
                int(entry["first"]),
                int(entry["stop"]),
                str(entry["error"]),
            ),
            err=True,
        )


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
