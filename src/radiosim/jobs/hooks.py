"""The solver-side end of the job layer: cheap to import, a no-op without a job.

The solvers call :func:`report_time_steps` after each finished block of time
steps and nothing else.  Without an active job that is one
:class:`~contextvars.ContextVar` lookup.  With one, the job counts the steps,
writes progress at most once a second, and raises :class:`RunCancelled` in the
calling thread when a cancel was requested -- the cooperative cancel point of
the direct-sum solvers.

The active job travels in a ``ContextVar``; :func:`radiosim.core.solver_partition.execute_time_blocks`
copies the caller's context into each worker thread, so worker shares report
to the same job.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from radiosim.jobs.lifecycle import RunJob

__all__ = ["RunCancelled", "active_job", "check_cancel", "report_time_steps"]


class RunCancelled(Exception):
    """The run was cancelled (``radiosim runs cancel``, ``SIGTERM`` or Ctrl-C).

    An :class:`Exception`, not a :class:`BaseException`, so every existing
    ``except Exception`` cleanup path (the staged run directory's removal
    among them) runs for it exactly as for a failure.
    """


_ACTIVE_JOB: ContextVar[RunJob | None] = ContextVar("radiosim_active_job", default=None)


def active_job() -> RunJob | None:
    """The job the current context runs under, or ``None``."""
    return _ACTIVE_JOB.get()


def report_time_steps(count: int) -> None:
    """Report ``count`` finished time steps; a cooperative cancel point."""
    job = _ACTIVE_JOB.get()
    if job is not None:
        job.time_steps_done(count)


def check_cancel() -> None:
    """Raise :class:`RunCancelled` if the active job was asked to cancel."""
    job = _ACTIVE_JOB.get()
    if job is not None:
        job.check_cancel()
