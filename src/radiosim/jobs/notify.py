"""Finish notification: one user-named command, run once, never decisive.

The command is split with :func:`shlex.split` (no shell) and run with three
arguments appended: the run id, the final state and the record path.  It runs
after the record has reached its final state, with stdin closed and a timeout.
Its outcome is reported back to the caller, which writes it into the record;
nothing it does changes the run's state or exit status.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any, cast

__all__ = ["NOTIFY_TIMEOUT_SECONDS", "parse_notify_command", "run_notification"]

#: How long the notification command may run before it is killed.
NOTIFY_TIMEOUT_SECONDS = 30.0


def parse_notify_command(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """A command line as an argument vector; refuses an empty one."""
    argv = tuple(shlex.split(value)) if isinstance(value, str) else tuple(value)
    # A caller outside the type checker may pass non-strings: test an
    # unnarrowed view so the checker keeps the guard.
    items = cast(tuple[object, ...], argv)
    if not argv or not all(isinstance(item, str) and item for item in items):
        raise ValueError("the notification command is empty")
    return argv


def run_notification(
    command: tuple[str, ...],
    *,
    run_id: str,
    state: str,
    record_path: Path,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run the command; return ``{"command", "outcome", "exit_status"}``.

    ``timeout`` defaults to :data:`NOTIFY_TIMEOUT_SECONDS`.
    """
    if timeout is None:
        timeout = NOTIFY_TIMEOUT_SECONDS
    argv = [*command, run_id, state, str(record_path)]
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "command": list(command),
            "outcome": f"timed out after {timeout:g} s and was killed",
            "exit_status": None,
        }
    except OSError as exc:
        return {
            "command": list(command),
            "outcome": f"could not start: {exc}",
            "exit_status": None,
        }
    outcome = "succeeded" if completed.returncode == 0 else "failed"
    stderr = completed.stderr.decode("utf-8", "replace").strip()
    if completed.returncode != 0 and stderr:
        outcome += f": {stderr.splitlines()[-1][:500]}"
    return {
        "command": list(command),
        "outcome": outcome,
        "exit_status": completed.returncode,
    }
