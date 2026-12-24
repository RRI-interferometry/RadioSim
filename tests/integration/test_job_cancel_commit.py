"""A block finished before a cancel is observed is committed (row J2c).

``test_job_resume_end_to_end.py`` checkpoints with ``checkpoint_every=0.0``, so
the interval commit saves every finished block and a lost block could not show
there.  Here the interval is an hour, which no run in this file reaches, so
the only path that can write a block is the commit made when the run stops.

The cancel is requested inside the job's step report, which a solver makes
after it has handed its finished block to the checkpoint and before it asks
for the next one: the window in which a cancel used to raise without writing
that block.  Each case then checks that the record's ``progress.done`` equals
the steps the resume restores (the stopped run counts its block files), and
that the resumed result is bit-identical to an uninterrupted run with the
interrupted run's id.

A failure raised in the same window (not a cancel) is checked the same way,
for an ``Exception``, ``MemoryError``, ``KeyboardInterrupt`` and
``SystemExit``.  Further cases: a cancel in each share of a two-worker pass
(each share's blocks must be written), a resume stopped again before it has
restored every share and pass (its record must still count every stored step),
a write that fails at the stop (the run's own error stays, the steps are named
in the record and on the terminal), a write that fails once and succeeds when
retried at the stop (counted once), a resume through the CLI after a failed
write (the finished run names nothing as unsaved) and a checkpoint refused
mid-pass (nothing is written).  The accounting itself is tested as a model
over every short order of events in ``tests/unit/test_jobs/test_checkpoint_accounting.py``.
"""

from __future__ import annotations

import errno
import re
import threading
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from radiosim.jobs import CANCELLED_EXIT_STATUS, RunCancelled, job
from radiosim.jobs import checkpoint as checkpoint_module
from radiosim.jobs.checkpoint import CheckpointDamagedError, ShareCheckpoint
from radiosim.jobs.lifecycle import run_cli_job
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


def _stop_inside_report(
    handle: Any,
    steps: int,
    *,
    fail: bool = False,
    error: type[BaseException] | None = None,
) -> None:
    """Cancel (or fail) inside the report that brings the steps to ``steps``.

    The cancel is set before the job takes the report, so the job's own check
    raises for this very report; a failure (``error``, or ``_InjectedFailure``
    with ``fail``) is raised in place of the report.
    """
    if fail and error is None:
        error = _InjectedFailure
    original = handle.time_steps_done
    lock = threading.Lock()
    done = 0

    def counted(count: int) -> None:
        nonlocal done
        with lock:
            done += count
            reached = done >= steps
            if reached and error is None:
                handle.cancel()
        if reached and error is not None:
            # Count the steps first, as the job does before its cancel check.
            original(count)
            raise error("injected failure inside the step report")
        original(count)

    handle.time_steps_done = counted


def _interrupted(
    mapping: dict[str, Any],
    base: Path,
    runs: Path,
    *,
    fail: bool = False,
    error: type[BaseException] | None = None,
) -> tuple[str, int]:
    if fail and error is None:
        error = _InjectedFailure
    expected = RunCancelled if error is None else error
    with pytest.raises(expected):
        with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as handle:
            _stop_inside_report(handle, 5, error=error)
            _run(mapping, base)
    assert handle.record.state == ("cancelled" if error is None else "failed")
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


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt, SystemExit])
def test_every_stated_exception_type_commits_the_finished_blocks(
    tmp_path, error, workers
):
    """``checkpoint_pass`` writes on any exception, not only ``Exception``."""
    mapping = _mapping(tmp_path, sky="point_sources", workers=workers)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    run_id, done = _interrupted(mapping, tmp_path, runs, error=error)

    resumed, checkpoints = _resume(mapping, tmp_path, runs, run_id)
    assert checkpoints.restored_steps == done
    _assert_identical(resumed, reference)


def _track_shares(monkeypatch: pytest.MonkeyPatch) -> threading.local:
    """Record, per thread, the share whose block was last handed over."""
    current = threading.local()
    original = ShareCheckpoint.advanced

    def advanced(self: ShareCheckpoint, outputs: Any) -> None:
        current.share = self.share_index
        original(self, outputs)

    monkeypatch.setattr(ShareCheckpoint, "advanced", advanced)
    return current


@pytest.mark.parametrize("share", [0, 1])
@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_a_cancel_in_either_share_commits_that_share(tmp_path, monkeypatch, sky, share):
    """Two workers, the cancel observed in the report of share ``share``.

    That share's last block was handed over and not written (the interval is an
    hour), so only the write at the stop can save it: a stop that skipped that
    share would leave its files missing and the resume short.
    """
    mapping = _mapping(tmp_path, sky=sky, workers=2)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    with monkeypatch.context() as patch:
        current = _track_shares(patch)
        with pytest.raises(RunCancelled):
            with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as handle:
                original = handle.time_steps_done

                def counted(count: int) -> None:
                    if getattr(current, "share", None) == share:
                        handle.cancel()
                    original(count)

                handle.time_steps_done = counted
                _run(mapping, tmp_path)
    done = int(handle.record.progress["done"])
    partial = runs / f"{handle.run_id}.partial"
    assert sorted(partial.glob(f"p00-s{share:03d}-*.rsck"))

    resumed, checkpoints = _resume(mapping, tmp_path, runs, handle.run_id)
    assert checkpoints.restored_steps == done
    _assert_identical(resumed, reference)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("when", ["solve_start", "first_report"])
def test_a_resume_stopped_early_counts_every_stored_step(tmp_path, workers, when):
    """Hybrid sky: two passes.  The first run stops in the second pass, so both
    passes have files; the resume is stopped again before it has restored them
    all (when its solve begins, or at its first computed block).  Its record
    must count every stored step, which the next resume restores.
    """
    mapping = _mapping(tmp_path, sky="hybrid", workers=workers)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as first:
            _stop_inside_report(first, N_TIMES + 5)
            _run(mapping, tmp_path)
    run_id = first.run_id
    stored = int(first.record.progress["done"])
    assert N_TIMES < stored < 2 * N_TIMES

    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, resume=run_id) as again:
            if when == "solve_start":
                begin = again.begin_progress

                def begin_then_cancel(**kwargs: Any) -> None:
                    begin(**kwargs)
                    again.cancel()

                again.begin_progress = begin_then_cancel
            else:
                _stop_inside_report(again, 1)
            _run(mapping, tmp_path)
    record = again.record
    assert record.state == "cancelled"
    assert record.progress["planned"] == 2 * N_TIMES
    done = int(record.progress["done"])
    if when == "solve_start":
        assert done == stored
    else:
        assert stored < done <= 2 * N_TIMES

    resumed, checkpoints = _resume(mapping, tmp_path, runs, run_id)
    assert checkpoints.restored_steps == done
    assert resumed.run_id == run_id
    _assert_identical(resumed, reference)


def _fail_block_writes(monkeypatch: pytest.MonkeyPatch, *, times: int = -1) -> None:
    """Block-file writes fail as on a full disk: the first ``times`` of them, or
    every one (the identity still goes)."""
    original = checkpoint_module._write_temporary
    lock = threading.Lock()
    remaining = {"n": times}

    def write(path: Path, chunks: Any) -> Path:
        if path.name.endswith(".rsck"):
            with lock:
                fail = remaining["n"] != 0
                remaining["n"] -= 1 if remaining["n"] > 0 else 0
            if fail:
                raise OSError(errno.ENOSPC, "No space left on device (injected)")
        return original(path, chunks)

    monkeypatch.setattr(checkpoint_module, "_write_temporary", write)


_UNSAVED = re.compile(
    r"checkpoint: time steps \[(\d+), (\d+)\) of pass 0 finished but could not "
    r"be written \(OSError: .*No space left on device \(injected\)\); a resume "
    r"computes them again"
)


@pytest.mark.parametrize(
    ("error", "workers"),
    [(None, 1), (None, 2), (_InjectedFailure, 1)],
    ids=["cancel-1", "cancel-2", "failure-1"],
)
def test_a_failed_final_write_keeps_the_error_and_names_the_steps(
    tmp_path, monkeypatch, error, workers
):
    mapping = _mapping(tmp_path, sky="point_sources", workers=workers)
    runs = tmp_path / "runs"
    expected = RunCancelled if error is None else error
    with monkeypatch.context() as patch:
        _fail_block_writes(patch)
        with pytest.raises(expected) as raised:
            with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as handle:
                _stop_inside_report(handle, 5, error=error)
                _run(mapping, tmp_path)
    assert type(raised.value) is expected
    notes = getattr(raised.value, "__notes__", [])
    assert notes and all(_UNSAVED.fullmatch(note) for note in notes)
    record = handle.record
    assert record.state == ("cancelled" if error is None else "failed")
    assert record.error is not None
    assert record.error["type"] == (
        "RunCancelled" if error is None else "_InjectedFailure"
    )
    unsaved = record.resume["unsaved_steps"]
    assert len(unsaved) == len(notes)
    # Handed over, not written: named, and not counted (no file holds them).
    assert sum(entry["stop"] - entry["first"] for entry in unsaved) >= 5
    assert int(record.progress["done"]) == 0
    assert not sorted((runs / f"{handle.run_id}.partial").glob("*.rsck"))

    shown = CliRunner().invoke(
        cli, ["runs", "--runs-dir", str(runs), "show", handle.run_id]
    )
    assert shown.exit_code == 0
    for entry in unsaved:
        assert (
            f"time steps [{entry['first']}, {entry['stop']}) of pass 0: OSError"
            in shown.output
        )


def test_the_cli_names_steps_it_could_not_write(tmp_path, monkeypatch, capsys):
    """``run_cli_job``: the exit status stays 130 (cancelled), and stderr
    names the steps that were not written."""
    mapping = _mapping(tmp_path, sky="point_sources")
    runs = tmp_path / "runs"

    def body(handle: Any) -> int:
        _stop_inside_report(handle, 5)
        _run(mapping, tmp_path)
        return 0

    with monkeypatch.context() as patch:
        _fail_block_writes(patch)
        status = run_cli_job(
            body,
            runs_dir=runs,
            notify_command=None,
            config_path=None,
            checkpoint_every=INTERVAL_SECONDS,
        )
    assert status == CANCELLED_EXIT_STATUS
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if _UNSAVED.fullmatch(line)]
    assert len(lines) == 1


def test_a_checkpoint_refused_mid_pass_writes_nothing(tmp_path, monkeypatch):
    """A refusal raised while finished blocks are unwritten (as a share's
    restore raises when a file changed after verification) writes no block:
    the directory belongs to other inputs."""
    mapping = _mapping(tmp_path, sky="point_sources")
    runs = tmp_path / "runs"
    original = ShareCheckpoint.advanced
    calls = {"n": 0}

    def advanced(self: ShareCheckpoint, outputs: Any) -> None:
        original(self, outputs)
        calls["n"] += 1
        if calls["n"] == 2:
            raise self._store.refuse(CheckpointDamagedError("injected refusal"))

    with monkeypatch.context() as patch:
        patch.setattr(ShareCheckpoint, "advanced", advanced)
        with pytest.raises(CheckpointDamagedError):
            with job(runs_dir=runs, checkpoint_every=INTERVAL_SECONDS) as handle:
                _run(mapping, tmp_path)
    assert calls["n"] == 2
    partial = runs / f"{handle.run_id}.partial"
    assert (partial / "identity.json").is_file()
    assert not sorted(partial.glob("*.rsck"))


@pytest.mark.parametrize("workers", [1, 2])
def test_a_write_retried_at_the_stop_is_counted_once(tmp_path, monkeypatch, workers):
    """Every block is due (``checkpoint_every=0``).  The first write fails, so
    the run fails with that error before the block is reported; the write made
    at the stop succeeds.  The record counts the stored steps exactly."""
    mapping = _mapping(tmp_path, sky="point_sources", workers=workers)
    reference = _run(mapping, tmp_path)
    runs = tmp_path / "runs"
    with monkeypatch.context() as patch:
        _fail_block_writes(patch, times=1)
        with pytest.raises(OSError, match="injected"):
            with job(runs_dir=runs, checkpoint_every=0.0) as handle:
                _run(mapping, tmp_path)
    record = handle.record
    assert record.state == "failed"
    assert "unsaved_steps" not in record.resume
    names = [
        checkpoint_module._BLOCK_NAME.fullmatch(path.name)
        for path in (runs / f"{handle.run_id}.partial").glob("*.rsck")
    ]
    stored = sum(int(name.group(4)) - int(name.group(3)) for name in names if name)
    assert 0 < stored < N_TIMES
    assert int(record.progress["done"]) == stored

    resumed, checkpoints = _resume(mapping, tmp_path, runs, handle.run_id)
    assert checkpoints.restored_steps == stored
    _assert_identical(resumed, reference)


def test_a_finished_resume_names_nothing_unsaved(tmp_path, monkeypatch):
    """Through the CLI: a cancelled run whose writes failed names its steps;
    ``radiosim runs resume`` finishes it, and ``runs show`` then names nothing
    as not saved (the old list moves to the resume's history)."""
    import yaml

    from radiosim.jobs.lifecycle import RunJob
    from radiosim.jobs.record import read_record

    monkeypatch.chdir(tmp_path)
    mapping = _mapping(tmp_path, sky="point_sources")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(mapping))
    runs = tmp_path / "runs"
    original = RunJob.time_steps_done

    def cancel_at_five(self: RunJob, count: int) -> None:
        done = (self.record.progress or {}).get("done") or 0
        if int(done) + count >= 5:
            self.cancel()
        original(self, count)

    with monkeypatch.context() as patch:
        _fail_block_writes(patch)
        patch.setattr(RunJob, "time_steps_done", cancel_at_five)
        stopped = CliRunner().invoke(
            cli,
            [
                "--runs-dir",
                str(runs),
                "--checkpoint-every",
                "3600",
                "--config",
                str(config),
            ],
        )
    assert stopped.exit_code == CANCELLED_EXIT_STATUS, stopped.output
    (record_path,) = runs.glob("*.json")
    run_id = record_path.stem
    assert read_record(record_path).resume["unsaved_steps"]
    shown = CliRunner().invoke(cli, ["runs", "--runs-dir", str(runs), "show", run_id])
    assert "Not saved" in shown.output

    resumed = CliRunner().invoke(
        cli, ["runs", "--runs-dir", str(runs), "resume", run_id]
    )
    assert resumed.exit_code == 0, resumed.output
    record = read_record(record_path)
    assert record.state == "finished"
    assert "unsaved_steps" not in record.resume
    assert record.resume["resumes"][-1]["previous_unsaved_steps"]
    shown = CliRunner().invoke(cli, ["runs", "--runs-dir", str(runs), "show", run_id])
    assert shown.exit_code == 0
    assert "finished" in shown.output
    assert "Not saved" not in shown.output
