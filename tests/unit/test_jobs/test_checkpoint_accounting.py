"""The checkpoint accounting, as a model tested over every short event order.

The model (row J2c):

- ``S``, the stored steps: the steps the named block files of
  ``<run id>.partial/`` hold.  It changes only when a block file is moved into
  place, which happens only under the store's lock, only while the block's
  pass is open and the store is not closed.
- ``D``, the record's ``progress.done``.  While a run goes on it counts the
  steps handed to the checkpoint (seeded with the verified ``S`` when a resume's
  solve begins).  A resume first sets it to the verified ``S`` before anything
  can stop it.  When a run stops (any exception, a resume included), the store
  is closed and ``D`` is set to ``S`` as the files then hold it.
- ``U``, ``resume.unsaved_steps``: steps this process handed over and no file
  holds when it stopped.  Never counted in ``D``; a resume moves the previous
  process's list into its ``resumes`` entry.

The invariant: after every stop, ``D == S``, and ``S`` is what the next resume
restores; ``U`` is disjoint from the stored steps; ``D <= planned``; a finished
run's cube equals the uninterrupted one and its record names nothing unsaved.

The solver here is a stand-in that keeps the direct-sum solvers' protocol
(restore, then per block: extend the outputs, hand them to the checkpoint,
report the steps) and runs through the real ``execute_time_blocks``, job,
store and threads, so every order of the events below runs in milliseconds.
Events, consumed one per handover of the target share, in order, across
processes (each stop starts a resume that continues the sequence):

``ok`` nothing; ``cancel`` a cancel request; ``fail`` an exception before the
report; ``wfail`` the share's next write fails once; ``wfail_always`` all its
later writes in this process fail; ``wint`` its next write raises
``KeyboardInterrupt``; ``early`` (at the start of a resume) the resume stops
before its solve begins, (elsewhere) a cancel.
"""

from __future__ import annotations

import errno
import itertools
import signal
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
from radiosim.core.solver_partition import execute_time_blocks
from radiosim.jobs import RunCancelled, job, lifecycle
from radiosim.jobs import checkpoint as checkpoint_module
from radiosim.jobs.hooks import checkpoint_share, report_time_steps
from radiosim.jobs.record import read_record, write_record

N_TIMES = 6
PASSES = 2
STEP_SHAPE = (3,)
EVENTS = ("ok", "cancel", "fail", "wfail", "wfail_always", "wint", "early")


class _Injected(RuntimeError):
    pass


class _Reads:
    """The Earth-orientation read log ``begin_run`` merges rows into."""

    def __init__(self) -> None:
        self._rows: dict[str, set[int]] = {}

    def add(self, quantity: str, rows: list[int]) -> None:
        self._rows.setdefault(quantity, set()).update(rows)

    def rows(self, quantity: str) -> list[int]:
        return sorted(self._rows.get(quantity, ()))


def _step(pass_index: int, time_index: int) -> np.ndarray:
    return np.full(STEP_SHAPE, complex(pass_index + 1, time_index), np.complex128)


class _Script:
    """The events of one scenario, consumed by the target share's handovers."""

    def __init__(self, events: tuple[str, ...], target: int) -> None:
        self.events = list(events)
        self.target = target
        self.lock = threading.Lock()
        self.write_fail_once = False
        self.write_fail_always = False
        self.write_interrupt = False

    def take(self) -> str:
        with self.lock:
            return self.events.pop(0) if self.events else "ok"

    def begin_process(self) -> None:
        self.write_fail_once = self.write_fail_always = self.write_interrupt = False

    def write(self, share: int) -> None:
        """Called before a block-file write of share ``share``."""
        if share != self.target:
            return
        with self.lock:
            if self.write_interrupt:
                self.write_interrupt = False
                raise KeyboardInterrupt("injected write interrupt")
            if self.write_fail_always or self.write_fail_once:
                self.write_fail_once = False
                raise OSError(errno.ENOSPC, "No space left on device (injected)")


def _share(
    pass_index: int, script: _Script, handle: Any, start: int, stop: int
) -> list[Any]:
    backend = get_backend("numpy")
    checkpoint = checkpoint_share(
        start, stop, backend=backend, step_shape=STEP_SHAPE, dtype=np.complex128
    )
    assert checkpoint is not None
    outputs: list[Any] = list(checkpoint.restored())
    for time_index in range(start + len(outputs), stop):
        outputs.append(backend.asarray(_step(pass_index, time_index)))
        checkpoint.advanced(outputs)
        if checkpoint.share_index == script.target:
            event = script.take()
            if event in ("cancel", "early"):
                handle.cancel()
            elif event == "fail":
                raise _Injected("injected failure before the report")
            elif event == "wfail":
                script.write_fail_once = True
            elif event == "wfail_always":
                script.write_fail_always = True
            elif event == "wint":
                script.write_interrupt = True
        report_time_steps(1)
    checkpoint.finished(outputs)
    return outputs


def _solve(handle: Any, workers: int, script: _Script) -> list[list[Any]]:
    """The stand-in for ``Simulator.run``'s checkpointing protocol."""
    store = handle.checkpoints
    store.begin_run(
        {"solver": "stand-in", "workers": str(workers)},
        earth_orientation_reads=_Reads(),
        compiled_calls=lambda: 0,
    )
    handle.begin_progress(unit="time_step", planned=N_TIMES)
    handle.set_phase("solving (stand-in)", cooperative=True)
    cubes: list[list[Any]] = []
    for pass_index in range(PASSES):
        if pass_index:
            handle.extend_planned(N_TIMES)
        cubes.append(
            execute_time_blocks(
                partial(_share, pass_index, script, handle),
                n_times=N_TIMES,
                solver_execution=ResolvedSolverExecutionConfig(
                    workers=workers, executor="thread"
                ),
                thread_name_prefix=f"stand-in-{pass_index}",
            )
        )
    return cubes


def _file_ranges(partial_dir: Path) -> list[tuple[int, int, int]]:
    """``(pass, first, stop)`` of every named block file."""
    ranges = []
    for path in partial_dir.glob("*.rsck"):
        match = checkpoint_module._BLOCK_NAME.fullmatch(path.name)
        assert match is not None, path
        ranges.append((int(match.group(1)), int(match.group(3)), int(match.group(4))))
    return ranges


def _run_scenario(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events: tuple[str, ...],
    *,
    workers: int,
    every: float,
    target: int,
) -> None:
    runs = tmp_path / "runs"
    script = _Script(events, target)
    original_write = checkpoint_module._write_temporary

    def write(target_path: Path, chunks: Any) -> Path:
        match = checkpoint_module._BLOCK_NAME.fullmatch(target_path.name)
        if match is not None:
            script.write(int(match.group(2)))
        return original_write(target_path, chunks)

    monkeypatch.setattr(checkpoint_module, "_write_temporary", write)
    # Every record here ends in a terminal state, so its process identity is
    # never compared; reading it costs a ``ps`` call per process.
    monkeypatch.setattr(lifecycle, "process_start_identity", lambda pid: "stand-in")
    run_id: str | None = None
    previous_stored: int | None = None
    for _process in range(len(events) + 2):
        script.begin_process()
        resumable = (
            run_id is not None
            and (runs / f"{run_id}.partial" / "identity.json").is_file()
        )
        options: dict[str, Any] = (
            {"resume": run_id} if resumable else {"checkpoint_every": every}
        )
        outcome: BaseException | None = None
        cubes = None
        try:
            with job(runs_dir=runs, **options) as handle:
                if resumable:
                    # Recorded before anything can stop the resume.
                    assert read_record(handle.record_path).progress is None or (
                        read_record(handle.record_path).progress["done"]
                        == previous_stored
                    )
                if script.events and script.events[0] == "early":
                    script.take()
                    handle.cancel()
                    handle.check_cancel()
                cubes = _solve(handle, workers, script)
        except AssertionError:
            raise
        except BaseException as stop:  # every stop the events can cause
            outcome = stop
        run_id = handle.run_id
        record = read_record(handle.record_path)
        partial_dir = runs / f"{run_id}.partial"
        if outcome is None:
            assert record.state == "finished"
            assert cubes is not None
            for pass_index, cube in enumerate(cubes):
                assert len(cube) == N_TIMES
                for time_index, step in enumerate(cube):
                    assert np.array_equal(step, _step(pass_index, time_index))
            assert record.progress["done"] == record.progress["planned"]
            assert record.progress["done"] == PASSES * N_TIMES
            assert "unsaved_steps" not in (record.resume or {})
            assert not partial_dir.exists()
            if resumable and previous_stored is not None:
                assert handle.checkpoints.restored_steps == previous_stored
            return
        assert record.state in ("cancelled", "failed"), (events, outcome)
        ranges = _file_ranges(partial_dir) if partial_dir.exists() else []
        stored = sum(stop - first for _, first, stop in ranges)
        progress = record.progress
        done = 0 if progress is None else int(progress["done"])
        assert done == stored, (events, outcome, record.progress, ranges)
        if progress is not None and progress.get("planned") is not None:
            assert done <= int(progress["planned"])
        for entry in (record.resume or {}).get("unsaved_steps") or []:
            for pass_index, first, stop in ranges:
                if pass_index == entry["pass"]:
                    assert entry["stop"] <= first or stop <= entry["first"], (
                        events,
                        entry,
                        ranges,
                    )
        previous_stored = stored
    raise AssertionError(f"{events}: the run never finished")


def _sequences(length: int) -> list[tuple[str, ...]]:
    return list(itertools.product(EVENTS, repeat=length))


SCENARIOS = [
    (workers, every, target)
    for workers in (1, 2)
    for every in (0.0, 3600.0)
    for target in range(workers)
]


@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize(
    ("workers", "every", "target"),
    SCENARIOS,
    ids=[f"w{w}-every{int(e)}-share{t}" for w, e, t in SCENARIOS],
)
def test_the_stopped_record_counts_exactly_what_the_resume_restores(
    tmp_path, monkeypatch, length, workers, every, target
):
    for number, events in enumerate(_sequences(length)):
        with monkeypatch.context() as patch:
            _run_scenario(
                tmp_path / f"s{number}",
                patch,
                events,
                workers=workers,
                every=every,
                target=target,
            )


# ------------------------------------------------------------ explicit cases


def _fast_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle, "process_start_identity", lambda pid: "stand-in")


class _Foreign(Exception):
    """Raised by a signal handler that is not the job's."""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs SIGALRM")
@pytest.mark.parametrize("released", ["after_the_pass", "after_the_job"])
def test_a_worker_that_outlives_its_pass_writes_nothing(
    tmp_path, monkeypatch, released
):
    """Real threads, the real ``execute_time_blocks``: share 0 fails, and while
    the pass waits for share 1 a foreign ``SIGALRM`` handler raises, so the
    pass ends with share 1 still running.  Released once the pass has ended
    (the job still open), or once the job has ended too, share 1 finishes a
    block and tries to write it: the write is refused under the store's lock,
    nothing reaches the directory, and the record counts no step."""
    _fast_identity(monkeypatch)
    runs = tmp_path / "runs"
    blocked, release, done = threading.Event(), threading.Event(), threading.Event()
    refused: list[Path] = []
    original_publish = checkpoint_module.CheckpointStore.publish

    def publish(self: Any, pass_index: int, temporary: Path, target: Path) -> bool:
        published = original_publish(self, pass_index, temporary, target)
        if not published:
            refused.append(target)
        return published

    monkeypatch.setattr(checkpoint_module.CheckpointStore, "publish", publish)

    def share(start: int, stop: int) -> list[Any]:
        backend = get_backend("numpy")
        checkpoint = checkpoint_share(
            start, stop, backend=backend, step_shape=STEP_SHAPE, dtype=np.complex128
        )
        assert checkpoint is not None
        if start == 0:
            assert blocked.wait(30)
            raise _Injected("share 0 fails")
        try:
            blocked.set()
            assert release.wait(30)
            outputs = [backend.asarray(_step(0, start))]
            checkpoint.advanced(outputs)  # every block is due: a write attempt
            report_time_steps(1)
            return outputs
        finally:
            done.set()

    def foreign(signum: int, frame: Any) -> None:
        raise _Foreign("a foreign signal handler raised")

    previous = signal.signal(signal.SIGALRM, foreign)
    try:
        with pytest.raises(_Foreign):
            with job(runs_dir=runs, checkpoint_every=0.0) as handle:
                handle.checkpoints.begin_run(
                    {"solver": "stand-in"},
                    earth_orientation_reads=_Reads(),
                    compiled_calls=lambda: 0,
                )
                handle.begin_progress(unit="time_step", planned=N_TIMES)
                handle.set_phase("solving (stand-in)", cooperative=True)
                signal.setitimer(signal.ITIMER_REAL, 0.5)
                try:
                    execute_time_blocks(
                        share,
                        n_times=N_TIMES,
                        solver_execution=ResolvedSolverExecutionConfig(
                            workers=2, executor="thread"
                        ),
                        thread_name_prefix="stand-in",
                    )
                finally:
                    if released == "after_the_pass":
                        assert not done.is_set(), "share 1 had to outlive the pass"
                        release.set()
                        assert done.wait(30)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    stopped = read_record(handle.record_path)
    if released == "after_the_job":
        assert not done.is_set(), "share 1 had to outlive the job"
        release.set()
        assert done.wait(30)
    partial_dir = runs / f"{handle.run_id}.partial"
    assert [path.name[:8] for path in refused] == ["p00-s001"]
    assert not list(partial_dir.glob("*.rsck"))
    assert not list(partial_dir.glob(".*.tmp"))
    final = read_record(handle.record_path)
    assert final.state == "failed"
    assert final.progress == stopped.progress
    assert final.progress["done"] == 0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_an_interruption_of_the_stop_write_keeps_the_original_error(
    tmp_path, monkeypatch, workers, interruption
):
    """Every block write raises ``interruption``; the run stops on a failure,
    so the first write is the one made at the stop.  The failure stays the
    run's error, the interrupted share and the ones after it are named as not
    saved, and the record counts the files (none)."""
    _fast_identity(monkeypatch)
    runs = tmp_path / "runs"
    original_write = checkpoint_module._write_temporary

    def write(target_path: Path, chunks: Any) -> Path:
        if target_path.name.endswith(".rsck"):
            raise interruption("injected interruption of the write")
        return original_write(target_path, chunks)

    monkeypatch.setattr(checkpoint_module, "_write_temporary", write)
    script = _Script(("ok", "fail"), target=0)
    with pytest.raises(_Injected) as raised:
        with job(runs_dir=runs, checkpoint_every=3600.0) as handle:
            _solve(handle, workers, script)
    record = read_record(handle.record_path)
    assert record.state == "failed"
    assert record.error is not None and record.error["type"] == "_Injected"
    unsaved = record.resume["unsaved_steps"]
    assert unsaved and all(
        entry["error"] == f"interrupted by {interruption.__name__}" for entry in unsaved
    )
    assert {entry["share"] for entry in unsaved} >= {0}
    assert len(raised.value.__notes__) == len(unsaved)
    assert record.progress["done"] == 0
    assert not list((runs / f"{handle.run_id}.partial").glob("*.rsck"))


def test_the_planned_count_covers_every_stored_pass(tmp_path, monkeypatch):
    """A resume stopped before it declares its second pass still shows that
    pass as planned: the stored steps of both passes never exceed it."""
    _fast_identity(monkeypatch)
    runs = tmp_path / "runs"
    script = _Script(("ok",) * (N_TIMES + 1) + ("cancel",), target=0)
    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, checkpoint_every=3600.0) as first:
            _solve(first, 1, script)
    stored = int(read_record(first.record_path).progress["done"])
    assert N_TIMES < stored < PASSES * N_TIMES

    with pytest.raises(_Injected):
        with job(runs_dir=runs, resume=first.run_id) as again:

            def refuse_second_pass(steps: int) -> None:
                raise _Injected("stopped before the second pass is declared")

            again.extend_planned = refuse_second_pass
            _solve(again, 1, _Script((), target=0))
    record = read_record(again.record_path)
    assert record.progress["done"] == stored
    assert record.progress["planned"] == PASSES * N_TIMES


def test_a_resume_recounts_a_killed_runs_record_before_it_runs(tmp_path, monkeypatch):
    """A killed run's record counted progress, not files.  The resume records
    the verified files' count first, and a resume stopped before its solve
    keeps that count."""
    _fast_identity(monkeypatch)
    runs = tmp_path / "runs"
    script = _Script(("ok", "ok", "cancel"), target=0)
    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, checkpoint_every=3600.0) as first:
            _solve(first, 1, script)
    path = first.record_path
    stored = int(read_record(path).progress["done"])
    assert stored == 3
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    killed = read_record(path).updated(
        state="running",
        phase="solving (stand-in)",
        ended_utc=None,
        error=None,
        pid=finished.pid,
        progress={"unit": "time_step", "done": stored + 5, "planned": N_TIMES},
    )
    write_record(runs, killed, sync_directory=True)

    with pytest.raises(RunCancelled):
        with job(runs_dir=runs, resume=first.run_id) as again:
            assert read_record(path).progress["done"] == stored
            again.cancel()
            again.check_cancel()
    record = read_record(path)
    assert record.state == "cancelled"
    assert record.progress["done"] == stored
