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

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from radiosim.jobs.checkpoint import PassCheckpoint, ShareCheckpoint
    from radiosim.jobs.lifecycle import RunJob

__all__ = [
    "RunCancelled",
    "active_job",
    "bind_active_job",
    "check_cancel",
    "checkpoint_pass",
    "checkpoint_share",
    "report_time_steps",
    "unbind_active_job",
]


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


def bind_active_job(job: RunJob) -> Token[RunJob | None]:
    """Make ``job`` the current context's job; undo with :func:`unbind_active_job`."""
    return _ACTIVE_JOB.set(job)


def unbind_active_job(token: Token[RunJob | None]) -> None:
    """Restore the job the context had before :func:`bind_active_job`."""
    _ACTIVE_JOB.reset(token)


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


# --------------------------------------------------------------- checkpoints
# The solvers' end of row J2's checkpoints (``radiosim.jobs.checkpoint``).
# ``execute_time_blocks`` enters :func:`checkpoint_pass` around one solver
# pass; each worker share asks :func:`checkpoint_share` for its finished
# prefix.  Both are one ``ContextVar`` lookup without a checkpointing job.

_ACTIVE_PASS: ContextVar[PassCheckpoint | None] = ContextVar(
    "radiosim_checkpoint_pass", default=None
)


@contextmanager
def checkpoint_pass(*, label: str, n_times: int, workers: int) -> Iterator[None]:
    """Open the next checkpoint pass of the active job, if it checkpoints.

    When the pass ends with an exception (a cancel, a signal or a failure), the
    finished blocks of every share are committed before the exception goes on,
    so a stopped run loses no block that finished before the stop was observed.
    """
    job = _ACTIVE_JOB.get()
    store = None if job is None else job.checkpoints
    if store is None:
        yield
        return
    pass_ = store.open_pass(label=label, n_times=n_times, workers=workers)
    token = _ACTIVE_PASS.set(pass_)
    try:
        yield
    except GeneratorExit:
        raise
    except BaseException as error:
        # A cancel or a failure ends the pass.  ``execute_time_blocks`` has
        # waited for its workers (unless a signal handler that is not the
        # job's raised during that wait), so each share's finished blocks that
        # the checkpoint interval had not yet written are written here.
        pass_.commit_finished(error)
        raise
    finally:
        # From here no share of this pass writes, even a worker still running:
        # its write is refused under the store's lock and dropped.
        pass_.close()
        _ACTIVE_PASS.reset(token)


def checkpoint_share(
    start: int,
    stop: int,
    *,
    backend: Any,
    step_shape: tuple[int, ...],
    dtype: Any,
) -> ShareCheckpoint | None:
    """The checkpoint of time share ``[start, stop)``, or ``None``."""
    pass_ = _ACTIVE_PASS.get()
    if pass_ is None:
        return None
    return pass_.share(start, stop, backend=backend, step_shape=step_shape, dtype=dtype)
