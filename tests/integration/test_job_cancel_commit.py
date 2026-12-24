"""A block finished before a cancel is observed is committed (row J2c).

``test_job_resume_end_to_end.py`` checkpoints with ``checkpoint_every=0.0``, so
the interval commit saves every finished block and a lost block could not show
there.  Here the interval is an hour, which no run in this file reaches, so
the only path that can write a block is the commit made when the run stops.

The cancel is requested inside the job's step report, which a solver makes
after it has handed its finished block to the checkpoint and before it asks
for the next one: the window in which a cancel used to raise without writing
that block.  Each case then checks that the record's ``progress.done`` equals
the steps the resume restores (not more: nothing the record claims is lost;
not fewer: no finished step is recomputed), and that the resumed result is
bit-identical to an uninterrupted run with the interrupted run's id.

A failure raised in the same window (not a cancel) is checked the same way.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from radiosim.jobs import RunCancelled, job
from tests.integration.test_job_resume_end_to_end import (
    N_TIMES,
    _assert_identical,
    _mapping,
    _resume,
    _run,
)

pytestmark = pytest.mark.integration

#: Longer than any run here: the interval commit never fires.
INTERVAL_SECONDS = 3600.0


class _InjectedFailure(RuntimeError):
    pass


def _stop_inside_report(handle: Any, steps: int, *, fail: bool = False) -> None:
    """Cancel (or fail) inside the report that brings the steps to ``steps``.

    The cancel is set before the job takes the report, so the job's own check
    raises for this very report; a failure is raised in place of the report.
    """
    original = handle.time_steps_done
    lock = threading.Lock()
    done = 0

    def counted(count: int) -> None:
        nonlocal done
        with lock:
            done += count
            reached = done >= steps
            if reached and not fail:
                handle.cancel()
        if reached and fail:
            # Count the steps first, as the job does before its cancel check.
            original(count)
            raise _InjectedFailure("injected failure inside the step report")
        original(count)

    handle.time_steps_done = counted


def _interrupted(
    mapping: dict[str, Any], base: Path, runs: Path, *, fail: bool = False
) -> tuple[str, int]:
    expected = _InjectedFailure if fail else RunCancelled
    with pytest.raises(expected):
        with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as handle:
            _stop_inside_report(handle, 5, fail=fail)
            _run(mapping, base)
    assert handle.record.state == ("failed" if fail else "cancelled")
    done = int(handle.record.progress["done"])
    assert 0 < done < N_TIMES
    return handle.run_id, done


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_a_cancel_commits_the_block_it_interrupts(tmp_path, sky, workers):
    mapping = _mapping(tmp_path, sky=sky, workers=workers)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    run_id, done = _interrupted(mapping, tmp_path, runs)
    assert sorted((runs / f"{run_id}.partial").glob("*.rsck"))

    resumed, checkpoints = _resume(mapping, tmp_path, runs, run_id)
    assert checkpoints.restored_steps == done
    assert resumed.run_id == run_id
    _assert_identical(resumed, reference)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failure_commits_the_finished_blocks(tmp_path, workers):
    mapping = _mapping(tmp_path, sky="point_sources", workers=workers)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    run_id, done = _interrupted(mapping, tmp_path, runs, fail=True)

    resumed, checkpoints = _resume(mapping, tmp_path, runs, run_id)
    assert checkpoints.restored_steps == done
    assert resumed.run_id == run_id
    _assert_identical(resumed, reference)
