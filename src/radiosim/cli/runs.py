"""``radiosim runs``: list, show and cancel recorded runs on this machine.

The records live in the runs directory (:mod:`radiosim.jobs.paths`), one JSON
file per run, written by the run itself.  These commands only read them, apart
from ``cancel``, which signals the run's process.  A run on another machine is
listed, shown and cancelled by running these commands there, over SSH.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import signal
import socket
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar, cast

import click
from typing_extensions import override

from radiosim.jobs.ids import InvalidRunIdError, validate_run_id
from radiosim.jobs.paths import (
    RunsDirectory,
    RunsDirectoryAmbiguousError,
    resolve_runs_directory,
)
from radiosim.jobs.record import (
    ACTIVE_STATES,
    RUN_STATES,
    InvalidRunRecordError,
    RunRecord,
    describe_liveness,
    displayed_state,
    iter_records,
    read_record,
)

__all__ = [
    "CLI_ARGS_META_KEY",
    "InvocationRecordingGroup",
    "job_options",
    "recorded_run",
    "runs",
]

_F = TypeVar("_F", bound=Callable[..., Any])


#: Where :class:`InvocationRecordingGroup` keeps the arguments it parsed.
CLI_ARGS_META_KEY = "radiosim.cli_args"


class InvocationRecordingGroup(click.Group):
    """A click group that keeps the arguments it was invoked with.

    ``sys.argv`` names the interpreter or a wrapper and is empty under a test
    runner; the arguments click parsed are what ``radiosim runs resume``
    replays.
    """

    @override
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[CLI_ARGS_META_KEY] = tuple(args)
        return super().parse_args(ctx, args)


def job_options(function: _F) -> _F:
    """The run options a recorded CLI run takes (``--runs-dir``,
    ``--notify-command``, ``--checkpoint-every``); the command stores them in
    ``ctx.obj``."""
    function = click.option(
        "--checkpoint-every",
        type=click.FloatRange(min=0.0),
        default=None,
        help=(
            "Write a checkpoint of the finished time steps at most this many "
            "seconds apart (0: after every block of steps), so a cancelled or "
            "crashed run can be continued with 'radiosim runs resume'. Without "
            "it no checkpoint is written. Direct-sum (rime) runs only"
        ),
    )(function)
    function = click.option(
        "--notify-command",
        default=None,
        help=(
            "Command run once when the run ends in any state, with the run id, "
            "the final state and the record path appended as arguments (split "
            "like a shell line, run without a shell, 30 s limit). Its failure "
            "never changes the run's outcome"
        ),
    )(function)
    function = click.option(
        "--runs-dir",
        type=click.Path(file_okay=False, path_type=Path),
        default=None,
        help=(
            "Directory for this run's status record (see 'radiosim runs'). "
            "Without it: RADIOSIM_RUNS_DIR, else $XDG_STATE_HOME/radiosim/runs, "
            "else ~/.local/state/radiosim/runs; the run prints the one it uses"
        ),
    )(function)
    return function


def recorded_run(*, config_argument: str | None) -> Callable[[_F], _F]:
    """Run a CLI entry point (one that returns an exit status) under a job.

    The runs directory and notification command come from the click context
    (:func:`job_options`); ``config_argument`` names the parameter holding the
    configuration path, whose bytes the record hashes.
    """

    def decorate(function: _F) -> _F:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> int:
            from radiosim.jobs.lifecycle import run_cli_job

            context = click.get_current_context(silent=True)
            # click types ``obj`` as Any and ``isinstance`` narrows it to a
            # dict of unknown types; the job options are keyed by name.
            obj: object = context.obj if context is not None else None
            options: dict[str, Any] = (
                cast(dict[str, Any], obj) if isinstance(obj, dict) else {}
            )
            config_path = None
            if config_argument is not None:
                bound = signature.bind_partial(*args, **kwargs)
                config_path = bound.arguments.get(config_argument)
            cli_args = (
                None
                if context is None
                else context.find_root().meta.get(CLI_ARGS_META_KEY)
            )
            return run_cli_job(
                lambda _job: function(*args, **kwargs),
                runs_dir=options.get("runs_dir"),
                notify_command=options.get("notify_command"),
                config_path=config_path,
                checkpoint_every=options.get("checkpoint_every"),
                cli_args=cli_args,
            )

        return wrapper  # type: ignore[return-value]

    return decorate


#: ``--state`` values: the five recorded states plus ``stale``, an active
#: record whose process is gone.
_STATE_FILTERS = (*RUN_STATES, "stale")


def _directory(ctx: click.Context) -> RunsDirectory:
    directory = ctx.obj.get("runs_directory") if ctx.obj else None
    if directory is None:
        raise click.ClickException("internal error: no runs directory")
    return directory


def _progress_text(record: RunRecord) -> str:
    progress = record.progress
    if not progress:
        return "-"
    if progress.get("unit") == "time_step" and progress.get("planned"):
        done, planned = int(progress["done"] or 0), int(progress["planned"])
        return f"{done}/{planned} time steps ({100.0 * done / planned:.0f}%)"
    return record.phase


def _load(directory: RunsDirectory, run_id: str) -> RunRecord:
    try:
        _ = validate_run_id(run_id)
    except InvalidRunIdError as exc:
        raise click.BadParameter(str(exc), param_hint="RUN_ID") from exc
    path = directory.record_path(run_id)
    if not path.exists():
        raise click.ClickException(
            f"no record of run {run_id} in {directory.describe()}"
        )
    try:
        return read_record(path)
    except (OSError, InvalidRunRecordError) as exc:
        raise click.ClickException(f"cannot read {path}: {exc}") from exc


@click.group()
@click.option(
    "--runs-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Directory of run records. Without it: RADIOSIM_RUNS_DIR, else "
        "$XDG_STATE_HOME/radiosim/runs, else ~/.local/state/radiosim/runs "
        "(refused when HOME is unset or belongs to another user)"
    ),
)
@click.pass_context
def runs(ctx: click.Context, runs_dir: Path | None) -> None:
    """List, show and cancel runs recorded on this machine.

    Every CLI run writes a record here; a run on another machine is managed
    by running these commands there (for example over SSH).
    """
    _ = cast(dict[str, Any], ctx.ensure_object(dict))
    try:
        ctx.obj["runs_directory"] = resolve_runs_directory(runs_dir)
    except RunsDirectoryAmbiguousError as exc:
        raise click.ClickException(str(exc)) from exc


@runs.command("list")
@click.option(
    "--state",
    "states",
    type=click.Choice(_STATE_FILTERS),
    multiple=True,
    help="Show only runs in this state (repeatable). 'stale': recorded as "
    "queued or running, but its process is gone",
)
@click.pass_context
def list_runs(ctx: click.Context, states: tuple[str, ...]) -> None:
    """List recorded runs, oldest first."""
    directory = _directory(ctx)
    click.echo(f"Runs directory: {directory.describe()}")
    host = socket.gethostname()
    rows: list[tuple[str, str, str, str, str]] = []
    for path, entry in iter_records(directory.path):
        if isinstance(entry, InvalidRunRecordError):
            click.echo(f"  unreadable record {path.name}: {entry}", err=True)
            continue
        liveness = describe_liveness(entry, host=host)
        state_key = "stale" if liveness == "gone" else entry.state
        if states and state_key not in states:
            continue
        rows.append(
            (
                entry.run_id,
                displayed_state(entry, liveness),
                _progress_text(entry),
                entry.started_utc,
                entry.config_path or " ".join(entry.command_line[1:])[:60],
            )
        )
    if not rows:
        click.echo("No runs.")
        return
    header = ("RUN ID", "STATE", "PROGRESS", "STARTED (UTC)", "CONFIG")
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(4)]
    for row in (header, *rows):
        click.echo(
            "  ".join(
                value.ljust(width) for value, width in zip(row, widths, strict=False)
            )
            + "  "
            + row[4]
        )


@runs.command("show")
@click.argument("run_id")
@click.option("--json", "as_json", is_flag=True, help="Print the record as JSON")
@click.pass_context
def show_run(ctx: click.Context, run_id: str, as_json: bool) -> None:
    """Show one run's record."""
    directory = _directory(ctx)
    record = _load(directory, run_id)
    liveness = describe_liveness(record)
    if as_json:
        payload = record.to_json()
        payload["liveness"] = liveness
        click.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    lines = [
        ("Run id", record.run_id),
        ("State", displayed_state(record, liveness)),
        ("Phase", record.phase),
        ("Progress", _progress_text(record)),
        ("Config", record.config_path or "-"),
        ("Config SHA-256", record.config_sha256 or "-"),
        ("Command", " ".join(record.command_line)),
        ("Host / pid", f"{record.host} / {record.pid}"),
        ("RadioSim", record.radiosim_version),
        ("Started (UTC)", record.started_utc),
        ("Updated (UTC)", record.updated_utc),
        ("Ended (UTC)", record.ended_utc or "-"),
        ("Output", record.output_path or "-"),
        ("Cancel requested", record.cancel_requested_utc or "-"),
    ]
    if record.error:
        lines.append(("Error", f"{record.error['type']}: {record.error['message']}"))
    unsaved = cast(
        list[Mapping[str, Any]], (record.resume or {}).get("unsaved_steps") or []
    )
    for entry in unsaved:
        lines.append(
            (
                "Not saved",
                f"time steps [{entry['first']}, {entry['stop']}) of pass "
                f"{entry['pass']}: {entry['error']}",
            )
        )
    if record.notification:
        lines.append(("Notification", str(record.notification.get("outcome"))))
    lines.append(("Record", str(directory.record_path(record.run_id))))
    width = max(len(name) for name, _ in lines)
    for name, value in lines:
        click.echo(f"{name.ljust(width)}  {value}")


@runs.command("cancel")
@click.argument("run_id")
@click.option(
    "--wait",
    "wait_seconds",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Wait up to this many seconds for the run to end, then report its state",
)
@click.pass_context
def cancel_run(ctx: click.Context, run_id: str, wait_seconds: float | None) -> None:
    """Cancel a queued or running run on this machine.

    Sends SIGTERM to the run's process after checking that the process is the
    one the record names (same host, same pid and start time). The run stops
    at its next cancel point, removes its staged run directory and ends
    'cancelled'; nothing incomplete is published.
    """
    directory = _directory(ctx)
    record = _load(directory, run_id)
    if record.state not in ACTIVE_STATES:
        raise click.ClickException(f"run {run_id} already ended: {record.state}")
    liveness = describe_liveness(record)
    if liveness == "other_host":
        raise click.ClickException(
            f"run {run_id} runs on {record.host}, not on this machine "
            f"({socket.gethostname()}); run 'radiosim runs cancel {run_id}' there, "
            "for example over SSH"
        )
    if liveness == "gone":
        raise click.ClickException(
            f"run {run_id} is stale: its process ({record.pid}) is gone, so there "
            "is nothing to cancel; the record keeps its last state"
        )
    try:
        os.kill(record.pid, signal.SIGTERM)
    except ProcessLookupError as exc:
        raise click.ClickException(
            f"run {run_id}'s process {record.pid} ended before it was signalled"
        ) from exc
    except PermissionError as exc:
        raise click.ClickException(
            f"not allowed to signal process {record.pid} of run {run_id}: {exc}"
        ) from exc
    click.echo(f"Cancel requested for run {run_id} (SIGTERM to pid {record.pid}).")
    if wait_seconds is None:
        click.echo(f"Check it with: radiosim runs show {run_id}")
        return
    deadline = time.monotonic() + wait_seconds
    path = directory.record_path(run_id)
    while time.monotonic() < deadline:
        try:
            current = read_record(path)
        except (OSError, InvalidRunRecordError):
            current = record
        if current.state not in ACTIVE_STATES:
            click.echo(f"Run {run_id} ended: {current.state}")
            return
        if describe_liveness(current) == "gone":
            click.echo(f"Run {run_id}'s process ended without a final record")
            sys.exit(1)
        time.sleep(0.2)
    click.echo(f"Run {run_id} has not ended after {wait_seconds:g} s")
    sys.exit(1)


@runs.command("resume")
@click.argument("run_id")
@click.pass_context
def resume_run(ctx: click.Context, run_id: str) -> None:
    """Continue a cancelled, failed or crashed run from its checkpoints.

    Replays the run's recorded radiosim command from its recorded working
    directory, under the same record and run id. Time steps a checkpoint
    holds are restored, not recomputed; the result is bit-identical to an
    uninterrupted run. Needs a run made with --checkpoint-every.

    Exit status: 0 finished; 130 cancelled again; 1 the resumed run failed;
    2 malformed run id; 3 unknown run; 4 already finished; 5 still running
    (or on another host, or another process holds it); 6 no checkpoints;
    7 the checkpoint does not belong to this run's inputs; 8 a checkpoint file
    is damaged; 9 the solver (m-mode) has no checkpoints.
    """
    from radiosim.jobs.lifecycle import RESUME_REQUEST, file_sha256
    from radiosim.jobs.resume import (
        EXIT_MISMATCH,
        ResumeRefusedError,
        check_replayable,
        check_resumable,
    )

    directory = _directory(ctx)
    try:
        _ = validate_run_id(run_id)
    except InvalidRunIdError as exc:
        raise click.BadParameter(str(exc), param_hint="RUN_ID") from exc
    try:
        record = check_resumable(directory, run_id)
        arguments, working = check_replayable(record)
        if record.config_path is not None:
            try:
                current = file_sha256(Path(record.config_path))
            except OSError as exc:
                raise ResumeRefusedError(
                    f"run {run_id}'s configuration {record.config_path} cannot be "
                    f"read: {exc}",
                    exit_status=EXIT_MISMATCH,
                ) from exc
            if current != record.config_sha256:
                raise ResumeRefusedError(
                    f"run {run_id}'s configuration {record.config_path} changed "
                    f"since the run started (SHA-256 {record.config_sha256} then, "
                    f"{current} now); a resume needs the same document",
                    exit_status=EXIT_MISMATCH,
                )
    except ResumeRefusedError as refused:
        click.echo(f"Resume refused: {refused}", err=True)
        ctx.exit(refused.exit_status)
    click.echo(
        f"Resuming run {run_id} ({record.state}): radiosim {' '.join(arguments)} "
        f"in {working}"
    )
    from radiosim.cli.main import cli

    previous_directory = os.getcwd()
    token = RESUME_REQUEST.set((run_id, directory))
    os.chdir(working)
    status: int
    try:
        try:
            returned = cli.main(
                args=list(arguments), prog_name="radiosim", standalone_mode=False
            )
            status = int(returned or 0)
        except SystemExit as exited:
            code = exited.code
            status = code if isinstance(code, int) else (0 if code is None else 1)
    finally:
        os.chdir(previous_directory)
        RESUME_REQUEST.reset(token)
    ctx.exit(status)
