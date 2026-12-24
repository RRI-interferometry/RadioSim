"""Whether a result used predicted Earth-orientation values.

The pinned IERS table (``finals2000A.all``) holds measured Bulletin A rows and,
after them, Bulletin A predictions, flagged per quantity: ``UT1Flag`` for
UT1-UTC and ``PolPMFlag`` for polar motion.  A run inside the predicted part is
accepted, and its result says so: the record is built from the reads the run
made, observed on the table (:class:`radiosim.core.iers.EarthOrientationReads`).

The public-path tests observe the reads independently, with a hook on astropy's
``IERS._interpolate`` class method over ``setup()`` and ``run()``, and compare
the result's flag with them: a quantity used a prediction exactly when some read
of it lay strictly after the last measured row (the predicted rows follow the
measured ones without a gap, which a test checks).  That oracle does not share
the recorder's code or any list of instants a solver is assumed to read.

Every date here is derived from the installed table's own boundary, so the tests
follow a table update.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.time import Time
from astropy.utils import iers as astropy_iers

from radiosim import Simulator
from radiosim.core.iers import (
    EarthOrientationReads,
    installed_iers,
    pinned_earth_orientation_for_discarded_values,
    recording_earth_orientation_reads,
    validate_earth_orientation_use,
)
from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5
from radiosim.io.summary_json import write_result_summary_json
from tests.unit.test_core import test_mmode_receptor_frames as frames
from tests.unit.test_core.test_result import _mapping

QUANTITIES = ("ut1_utc", "polar_motion")
_COLUMNS = {"UT1_UTC": "ut1_utc", "PM_x": "polar_motion", "PM_y": "polar_motion"}
#: The smallest m-mode grid the fixture's ``mmax`` admits.
SAMPLES = 49
SECOND = 1.0 / 86400.0


def _plain(record: Any) -> Any:
    """The record as plain JSON values."""
    if hasattr(record, "items"):
        return {str(key): _plain(value) for key, value in record.items()}
    if isinstance(record, (list, tuple)):
        return [_plain(value) for value in record]
    return record


def _last_measured_mjd(table: Any, column: str) -> float:
    flags = np.asarray(table[column]).astype(str)
    first_predicted = int(np.flatnonzero(flags == "P")[0])
    return float(np.asarray(table["MJD"].value)[first_predicted - 1])


def _boundary() -> float:
    return _last_measured_mjd(installed_iers().table, "UT1Flag")


def _iso(mjd: float) -> str:
    return str(Time(mjd, format="mjd", scale="utc").isot)


# --- the independent observer --------------------------------------------------------


class _Observed:
    """Every instant each quantity was interpolated at, as (whole day, fraction)."""

    def __init__(self) -> None:
        self.reads: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            quantity: [] for quantity in QUANTITIES
        }
        self._lock = threading.Lock()

    def note(self, table: Any, jd1: Any, jd2: Any, columns: Any) -> None:
        day, fraction = table.mjd_utc(jd1, jd2)
        pair = (
            np.atleast_1d(np.asarray(day, dtype=np.float64)).ravel(),
            np.atleast_1d(np.asarray(fraction, dtype=np.float64)).ravel(),
        )
        with self._lock:
            for quantity in {_COLUMNS[c] for c in columns if c in _COLUMNS}:
                self.reads[quantity].append(pair)

    def clear(self) -> None:
        with self._lock:
            for reads in self.reads.values():
                reads.clear()

    def count(self, quantity: str) -> int:
        return sum(day.size for day, _ in self.reads[quantity])

    def after(self, quantity: str, boundary: float) -> int:
        """How many reads lay strictly after the row at ``boundary``."""
        return sum(
            int(np.count_nonzero((day > boundary) | ((day == boundary) & (fr > 0))))
            for day, fr in self.reads[quantity]
        )


@pytest.fixture
def observed(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Observed]:
    log = _Observed()
    original = astropy_iers.IERS._interpolate

    def interpolate(self: Any, jd1: Any, jd2: Any, columns: Any, source: Any = None):
        log.note(self, jd1, jd2, columns)
        return original(self, jd1, jd2, columns, source)

    monkeypatch.setattr(astropy_iers.IERS, "_interpolate", interpolate)
    yield log


def _check_against_observed(record: Any, observed: _Observed) -> dict[str, bool]:
    """Assert the record's flags are the observed reads'; return the flags."""
    validate_earth_orientation_use(_plain(record))
    table = installed_iers().table
    flags = {}
    for quantity, column in (("ut1_utc", "UT1Flag"), ("polar_motion", "PolPMFlag")):
        assert observed.count(quantity) > 0
        boundary = _last_measured_mjd(table, column)
        late = observed.after(quantity, boundary)
        assert record[quantity]["predicted"] is (late > 0), (quantity, late)
        assert record[quantity]["last_unpredicted_row_mjd"] == boundary
        flags[quantity] = late > 0
    return flags


def test_the_predicted_rows_follow_the_measured_ones_without_a_gap() -> None:
    """The oracle's premise: past the last measured row every row is predicted,
    and in the pinned table both columns turn on the same row, so a public run
    cannot tell them apart (the copy below does)."""
    table = installed_iers().table
    for column in ("UT1Flag", "PolPMFlag"):
        flags = np.asarray(table[column]).astype(str)
        first = int(np.flatnonzero(flags == "P")[0])
        assert set(flags[:first].tolist()) <= {"B", "I"}
        later = flags[first:]
        assert (later == "P").all() or set(later.tolist()) <= {"P", ""}
    assert _last_measured_mjd(table, "UT1Flag") == _last_measured_mjd(
        table, "PolPMFlag"
    )


# --- the recorder --------------------------------------------------------------------


def _read(table: Any, mjd: np.ndarray, *, quantities=QUANTITIES) -> dict[str, Any]:
    reads = EarthOrientationReads()
    times = Time(np.asarray(mjd, dtype=np.float64), format="mjd", scale="utc")
    with recording_earth_orientation_reads(reads, table):
        if "ut1_utc" in quantities:
            table.ut1_utc(times.jd1, times.jd2)
        if "polar_motion" in quantities:
            table.pm_xy(times.jd1, times.jd2)
    return reads.record(table)


def test_each_flag_column_is_read_on_its_own() -> None:
    """A table copy whose polar motion turns predicted 20 days before UT1-UTC."""
    table = installed_iers().table.copy()
    ut1_boundary = _last_measured_mjd(table, "UT1Flag")
    rows = np.asarray(table["MJD"].value)
    moved = (rows > ut1_boundary - 20.0) & (rows <= ut1_boundary)
    table["PolPMFlag"][moved] = "P"
    assert _last_measured_mjd(table, "PolPMFlag") == ut1_boundary - 20.0

    cases = {
        "final": (ut1_boundary - 25.5, (False, False)),
        "polar_motion_only": (ut1_boundary - 10.5, (False, True)),
        "both": (ut1_boundary + 10.5, (True, True)),
    }
    for start, (ut1_expected, pm_expected) in cases.values():
        record = _read(table, start + np.arange(4) / 24.0)
        validate_earth_orientation_use(record)
        assert record["ut1_utc"]["predicted"] is ut1_expected
        assert record["polar_motion"]["predicted"] is pm_expected
    straddle = _read(table, ut1_boundary - 20.0 + (np.arange(6) - 2.5) / 24.0)
    assert straddle["polar_motion"]["row_kinds"] == [
        "bulletin_a_measured",
        "bulletin_a_predicted",
    ]
    assert straddle["polar_motion"]["last_unpredicted_row_mjd"] == ut1_boundary - 20
    assert not straddle["ut1_utc"]["predicted"]
    # A read of one quantity says nothing about the other.
    ut1_only = _read(table, np.array([ut1_boundary + 3.5]), quantities=("ut1_utc",))
    assert ut1_only["ut1_utc"]["predicted"]
    assert ut1_only["polar_motion"]["row_kinds"] == []
    assert ut1_only["polar_motion"]["last_row_mjd"] is None


def test_a_row_of_zero_weight_is_not_read() -> None:
    """Exactly on the last measured row the predicted row above weighs zero;
    one second later it weighs a little, and the read is predicted."""
    table = installed_iers().table
    boundary = _boundary()
    on_row = _read(table, np.array([boundary]))
    after = _read(table, np.array([boundary + SECOND]))
    before = _read(table, np.array([boundary - SECOND]))
    for quantity in QUANTITIES:
        assert not on_row[quantity]["predicted"]
        assert on_row[quantity]["first_row_mjd"] == boundary
        assert on_row[quantity]["last_row_mjd"] == boundary
        assert not before[quantity]["predicted"]
        assert before[quantity]["first_row_mjd"] == boundary - 1.0
        assert after[quantity]["predicted"]
        assert after[quantity]["last_row_mjd"] == boundary + 1.0
        assert after[quantity]["row_kinds"] == [
            "bulletin_a_measured",
            "bulletin_a_predicted",
        ]


def test_recordings_nest_unhook_and_skip_discarded_reads() -> None:
    table = installed_iers().table
    boundary = _boundary()
    late = Time(boundary + 2.5, format="mjd", scale="utc")
    early = Time(boundary - 2.5, format="mjd", scale="utc")
    outer, inner = EarthOrientationReads(), EarthOrientationReads()
    with recording_earth_orientation_reads(outer):
        table.ut1_utc(early.jd1, early.jd2)
        with recording_earth_orientation_reads(inner):
            table.ut1_utc(late.jd1, late.jd2)
        with pinned_earth_orientation_for_discarded_values():
            table.pm_xy(late.jd1, late.jd2)
    assert "_interpolate" not in vars(table)
    table.ut1_utc(late.jd1, late.jd2)
    assert outer.record()["ut1_utc"]["first_row_mjd"] == boundary - 3.0
    assert outer.record()["ut1_utc"]["predicted"]
    assert inner.record()["ut1_utc"]["first_row_mjd"] == boundary + 2.0
    # The discarded-values read and the read after both recordings closed.
    assert outer.record()["polar_motion"]["row_kinds"] == []
    assert len(outer.rows("ut1_utc")) == 4
    assert set(inner.rows("ut1_utc")) < set(outer.rows("ut1_utc"))


def test_reads_in_worker_threads_are_recorded() -> None:
    table = installed_iers().table
    boundary = _boundary()
    reads = EarthOrientationReads()

    def work(offset: float) -> None:
        times = Time(boundary + offset, format="mjd", scale="utc")
        table.pm_xy(times.jd1, times.jd2)

    with recording_earth_orientation_reads(reads):
        workers = [
            threading.Thread(target=work, args=(offset,)) for offset in (-4.5, 4.5)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    record = reads.record()
    assert record["polar_motion"]["first_row_mjd"] == boundary - 5.0
    assert record["polar_motion"]["last_row_mjd"] == boundary + 5.0
    assert record["polar_motion"]["predicted"]


# --- whose reads a record holds ------------------------------------------------------


def _read_at(table: Any, mjd: float) -> None:
    times = Time(mjd, format="mjd", scale="utc")
    table.ut1_utc(times.jd1, times.jd2)
    table.pm_xy(times.jd1, times.jd2)


def test_two_open_recordings_in_two_threads_each_hold_only_their_own_reads() -> None:
    """Both recordings are open while both threads read (a barrier on each
    side of the reads), and each record holds only its own thread's rows."""
    table = installed_iers().table
    boundary = _boundary()
    offsets = {"early": -4.5, "late": 4.5}
    reads = {name: EarthOrientationReads() for name in offsets}
    barrier = threading.Barrier(len(offsets), timeout=30.0)

    def run(name: str) -> None:
        with recording_earth_orientation_reads(reads[name]):
            barrier.wait()
            _read_at(table, boundary + offsets[name])
            barrier.wait()

    workers = [threading.Thread(target=run, args=(name,)) for name in offsets]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    for name, offset in offsets.items():
        record = reads[name].record()
        for quantity in QUANTITIES:
            lower = boundary + math.floor(offset)
            assert reads[name].rows(quantity) == tuple(
                int(row)
                for row in np.flatnonzero(
                    np.isin(np.asarray(table["MJD"].value), [lower, lower + 1.0])
                )
            )
            assert record[quantity]["predicted"] is (offset > 0)


def test_a_reader_that_is_not_part_of_the_run_stays_out_of_its_record(
    tmp_path: Path,
) -> None:
    """Another thread, started before the run, interpolates a predicted
    instant in a loop for the whole run, as a second ``Simulator`` or an export
    would.  The run's own reads were all measured rows, and its record says so:
    it is the record of the same run made alone."""
    boundary = _boundary()
    alone = _rime(tmp_path / "alone", boundary - 30.0, samples=2)
    assert alone.earth_orientation["polar_motion"]["predicted"] is False

    table = installed_iers().table
    late = Time(boundary + 2.5, format="mjd", scale="utc")
    stop = threading.Event()
    other_reads = [0]

    def other_caller() -> None:
        while not stop.is_set():
            table.pm_xy(late.jd1, late.jd2)
            other_reads[0] += 1

    worker = threading.Thread(target=other_caller)
    worker.start()
    try:
        crowded = _rime(tmp_path / "crowded", boundary - 30.0, samples=2)
    finally:
        stop.set()
        worker.join()
    assert other_reads[0] > 0
    assert crowded.earth_orientation == alone.earth_orientation
    assert np.array_equal(crowded.visibilities, alone.visibilities)


def test_pool_work_is_recorded_for_the_run_that_submitted_it() -> None:
    """A pool made before any recording serves two submitters: work the
    recording thread submits enters its record, work that a thread started
    before the recording submits to the same pool while it is open does not."""
    from concurrent.futures import ThreadPoolExecutor

    table = installed_iers().table
    boundary = _boundary()
    reads = EarthOrientationReads()
    go, done = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:

        def outsider_work() -> None:
            go.wait(30.0)
            pool.submit(_read_at, table, boundary + 6.5).result()
            done.set()

        outsider = threading.Thread(target=outsider_work)
        outsider.start()
        pool.submit(_read_at, table, boundary - 40.5).result()
        with recording_earth_orientation_reads(reads):
            pool.submit(_read_at, table, boundary - 10.5).result()
            go.set()
            assert done.wait(30.0)
            list(pool.map(_read_at, [table], [boundary - 12.5]))
        outsider.join()
    record = reads.record()
    for quantity in QUANTITIES:
        assert record[quantity]["first_row_mjd"] == boundary - 13.0
        assert record[quantity]["last_row_mjd"] == boundary - 10.0
        assert record[quantity]["predicted"] is False


def _callback_reads(
    pool: Any, table: Any, mjd: float
) -> tuple[threading.Thread, threading.Thread]:
    """Register a done callback that reads ``mjd`` while the work item is still
    running, so the pool's worker runs the callback; return the registering
    thread and the thread the callback ran in."""
    release, called = threading.Event(), threading.Event()
    ran_in: list[threading.Thread] = []

    def callback(_future: Any) -> None:
        ran_in.append(threading.current_thread())
        _read_at(table, mjd)
        called.set()

    future = pool.submit(release.wait, 30.0)
    future.add_done_callback(callback)
    release.set()
    assert called.wait(30.0)
    return threading.current_thread(), ran_in[0]


def test_a_done_callback_is_recorded_for_the_run_that_registered_it() -> None:
    """Run C grows a shared pool and stays open; run B registers a done callback
    on work it submits to that pool.  The callback runs in the worker C started,
    and its read enters B's record and not C's."""
    from concurrent.futures import ThreadPoolExecutor

    table = installed_iers().table
    boundary = _boundary()
    reads_c, reads_b = EarthOrientationReads(), EarthOrientationReads()
    c_open, c_close = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:

        def run_c() -> None:
            with recording_earth_orientation_reads(reads_c):
                pool.submit(int).result()
                c_open.set()
                c_close.wait(30.0)

        thread_c = threading.Thread(target=run_c)
        thread_c.start()
        assert c_open.wait(30.0)
        try:
            with recording_earth_orientation_reads(reads_b):
                registered_in, ran_in = _callback_reads(pool, table, boundary - 15.5)
        finally:
            c_close.set()
            thread_c.join()
    assert ran_in is not registered_in
    for quantity in QUANTITIES:
        assert reads_c.rows(quantity) == ()
        assert reads_b.record()[quantity]["first_row_mjd"] == boundary - 16.0
        assert reads_b.record()[quantity]["last_row_mjd"] == boundary - 15.0


def test_a_run_s_done_callback_on_a_worker_it_did_not_start_is_recorded() -> None:
    """A pool grown before any recording; the run's own done callback, run in
    that pool's worker, enters the run's record."""
    from concurrent.futures import ThreadPoolExecutor

    table = installed_iers().table
    boundary = _boundary()
    reads = EarthOrientationReads()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(int).result()
        with recording_earth_orientation_reads(reads):
            registered_in, ran_in = _callback_reads(pool, table, boundary - 25.5)
    assert ran_in is not registered_in
    for quantity in QUANTITIES:
        assert reads.record()[quantity]["first_row_mjd"] == boundary - 26.0
        assert reads.record()[quantity]["last_row_mjd"] == boundary - 25.0


def test_a_refused_second_start_leaves_the_thread_as_it_was() -> None:
    reads = EarthOrientationReads()
    with recording_earth_orientation_reads(reads):
        worker = threading.Thread(target=int)
        worker.start()
        worker.join()
        with pytest.raises(RuntimeError):
            worker.start()
        assert "run" not in vars(worker)


def test_a_hook_wrapped_by_other_code_is_left_in_place() -> None:
    """Another library wraps ``ThreadPoolExecutor.submit`` while a recording is
    open and unwinds after it closes: closing the recording does not clobber
    that wrapper, and recording still works afterwards."""
    from concurrent.futures import ThreadPoolExecutor

    original = ThreadPoolExecutor.__dict__["submit"]
    table = installed_iers().table
    boundary = _boundary()
    with recording_earth_orientation_reads(EarthOrientationReads()):
        inner = ThreadPoolExecutor.submit

        def other_submit(self: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            return inner(self, fn, *args, **kwargs)

        ThreadPoolExecutor.submit = other_submit  # type: ignore[method-assign]
    try:
        assert ThreadPoolExecutor.__dict__["submit"] is other_submit
        reads = EarthOrientationReads()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with recording_earth_orientation_reads(reads):
                pool.submit(_read_at, table, boundary - 30.5).result()
            pool.submit(_read_at, table, boundary + 3.5).result()
        for quantity in QUANTITIES:
            assert reads.record()[quantity]["first_row_mjd"] == boundary - 31.0
            assert reads.record()[quantity]["last_row_mjd"] == boundary - 30.0
    finally:
        ThreadPoolExecutor.submit = original  # type: ignore[method-assign]


def test_a_thread_left_over_from_a_closed_recording_records_nothing() -> None:
    """A thread started inside a recording that outlives it adds nothing to
    the record once the recording has closed."""
    table = installed_iers().table
    boundary = _boundary()
    reads = EarthOrientationReads()
    go, done = threading.Event(), threading.Event()

    def late_reader() -> None:
        _read_at(table, boundary - 20.5)
        go.wait(30.0)
        _read_at(table, boundary + 8.5)
        done.set()

    with recording_earth_orientation_reads(reads):
        worker = threading.Thread(target=late_reader)
        worker.start()
        while not reads.rows("ut1_utc"):
            threading.Event().wait(0.001)
    go.set()
    done.wait(30.0)
    worker.join()
    for quantity in QUANTITIES:
        assert reads.record()[quantity]["last_row_mjd"] == boundary - 20.0


def test_two_simulators_running_at_once_each_record_their_own_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ``Simulator`` objects run in two threads, one a month before the
    last measured row and one straddling it.  A barrier before and after each
    thread's first read keeps both runs open while both read; each result's
    record is the record of the same run made alone.

    The test holds the pin itself for the whole time: the pin's set and restore
    of astropy's process-global table are not safe for two runs at once
    (:func:`radiosim.core.iers.pinned_earth_orientation`), which is a separate
    matter from whose reads a record holds."""
    from radiosim.core.iers import pinned_earth_orientation

    boundary = _boundary()
    starts = {"measured": boundary - 30.0, "straddle": boundary - 1.5 * 600 * SECOND}
    samples = {"measured": 2, "straddle": 4}
    alone = {
        name: _rime(tmp_path / f"alone-{name}", start, samples=samples[name])
        for name, start in starts.items()
    }

    barrier = threading.Barrier(len(starts), timeout=60.0)
    first_read_done: set[int] = set()
    original = astropy_iers.IERS._interpolate

    def interpolate(self: Any, jd1: Any, jd2: Any, columns: Any, source: Any = None):
        ident = threading.get_ident()
        if ident in first_read_done or threading.current_thread().name not in starts:
            return original(self, jd1, jd2, columns, source)
        first_read_done.add(ident)
        barrier.wait()
        value = original(self, jd1, jd2, columns, source)
        barrier.wait()
        return value

    monkeypatch.setattr(astropy_iers.IERS, "_interpolate", interpolate)
    together: dict[str, Any] = {}
    failures: list[BaseException] = []

    def run(name: str) -> None:
        try:
            together[name] = _rime(
                tmp_path / f"together-{name}", starts[name], samples=samples[name]
            )
        except BaseException as exc:  # reported below
            failures.append(exc)
            barrier.abort()

    with pinned_earth_orientation():
        workers = [threading.Thread(target=run, args=(n,), name=n) for n in starts]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    assert not failures, failures
    assert len(first_read_done) == len(starts)
    assert alone["measured"].earth_orientation["ut1_utc"]["predicted"] is False
    assert alone["straddle"].earth_orientation["ut1_utc"]["predicted"] is True
    for name in starts:
        assert together[name].earth_orientation == alone[name].earth_orientation
        assert np.array_equal(together[name].visibilities, alone[name].visibilities)


def test_solver_workers_reads_enter_the_run_s_record(
    tmp_path: Path, observed: _Observed
) -> None:
    """``execution.solver.workers: 3`` splits four samples over three threads;
    the record is the one-worker record, and the reads the observer saw in
    the worker threads are in it."""
    boundary = _boundary()
    start = boundary - 1.5 * 600.0 * SECOND
    serial = _rime(tmp_path / "serial", start, samples=4)
    observed.clear()
    pooled = _rime(
        tmp_path / "pooled",
        start,
        samples=4,
        execution={"backend": "numpy", "offline": True, "solver": {"workers": 3}},
    )
    assert pooled.earth_orientation == serial.earth_orientation
    _check_against_observed(pooled.earth_orientation, observed)


# --- rime, through the public path ---------------------------------------------------


def _rime(tmp_path: Path, start_mjd: float, *, samples: int, **extra: Any) -> Any:
    mapping = _mapping(tmp_path)
    mapping["obs_time"] = {
        "start_time": _iso(start_mjd),
        "duration_seconds": samples * 600.0,
        "time_step_seconds": 600.0,
        "exposure_rule": "full_cadence",
    }
    mapping.update(extra)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return simulator.run(progress=False)


@pytest.mark.parametrize(
    ("case", "offset_s", "expected"),
    [
        ("on_the_last_measured_row", 0.0, False),
        ("one_second_after", 1.0, True),
        ("a_month_before", -30 * 86400.0, False),
        ("a_month_after", 30 * 86400.0, True),
    ],
)
def test_a_rime_result_states_the_reads_it_made(
    tmp_path: Path, observed: _Observed, case: str, offset_s: float, expected: bool
) -> None:
    result = _rime(tmp_path, _boundary() + offset_s * SECOND, samples=1)
    flags = _check_against_observed(result.earth_orientation, observed)
    assert flags == dict.fromkeys(QUANTITIES, expected)


@pytest.mark.parametrize(
    ("offset_s", "expected"),
    [(0.0, True), (-1.0, True), (-10.0, False)],
)
def test_time_smearing_reads_two_seconds_either_side(
    tmp_path: Path, observed: _Observed, offset_s: float, expected: bool
) -> None:
    """``Q.time_smearing`` reads the table at the centre and 1 s and 2 s either
    side, while ``setup()`` resolves the Jones terms, so a centre on the last
    measured row or one second before it reads a predicted row."""
    result = _rime(
        tmp_path,
        _boundary() + offset_s * SECOND,
        samples=1,
        jones={"Q": {"bandwidth_smearing": False, "time_smearing": True}},
    )
    flags = _check_against_observed(result.earth_orientation, observed)
    assert flags == dict.fromkeys(QUANTITIES, expected)


def test_a_straddling_rime_result_round_trips(
    tmp_path: Path, observed: _Observed
) -> None:
    # Four samples, two before the boundary and two after it.
    result = _rime(tmp_path, _boundary() - 1.5 * 600.0 * SECOND, samples=4)
    flags = _check_against_observed(result.earth_orientation, observed)
    assert flags == dict.fromkeys(QUANTITIES, True)
    record = result.earth_orientation
    for quantity in QUANTITIES:
        assert _plain(record[quantity]["row_kinds"]) == [
            "bulletin_a_measured",
            "bulletin_a_predicted",
        ]
    loaded = load_result_hdf5(write_result_hdf5(result, tmp_path / "result.h5"))
    assert loaded.earth_orientation == record
    assert loaded.provenance_sha256 == result.provenance_sha256
    summary = write_result_summary_json(result, tmp_path / "summary", overwrite=False)
    document = json.loads(summary.read_text(encoding="utf-8"))
    assert document["earth_orientation"] == _plain(record)


def test_the_record_moves_only_the_provenance_fingerprint(tmp_path: Path) -> None:
    """The record follows from the table and the run's instants, both in
    ``scientific_sha256`` already; an edited record breaks only provenance."""
    from radiosim.core.result import InvalidResultError, build_loaded_simulation_result
    from tests.unit.test_core.test_result import _loaded_result_arguments

    result = _rime(tmp_path, _boundary() - 30.0, samples=1)
    arguments = _loaded_result_arguments(result)
    forged = _plain(result.earth_orientation)
    forged["ut1_utc"]["predicted"] = True
    forged["ut1_utc"]["row_kinds"] = sorted(
        {*forged["ut1_utc"]["row_kinds"], "bulletin_a_predicted"}
    )
    forged["ut1_utc"]["last_row_mjd"] = _boundary() + 1.0
    arguments["earth_orientation"] = forged
    with pytest.raises(InvalidResultError, match="provenance fingerprint"):
        build_loaded_simulation_result(**arguments)


# --- m-mode --------------------------------------------------------------------------


def _mmode_simulator(root: Path, start_mjd: float, fraction: float) -> Simulator:
    mapping = frames.mmode_mapping(root, polarized=False, samples=SAMPLES)
    mapping["obs_time"]["start_time"] = _iso(start_mjd)
    mapping["obs_time"]["integration_fraction"] = fraction
    return Simulator.from_mapping(mapping, base_dir=root)


def _last_upper_edge_mjd(simulator: Simulator) -> float:
    simulator.setup()
    upper = simulator.build_solve_request().era_grid.upper_utc_two_part
    return float(Time(upper[0][-1], upper[1][-1], format="jd", scale="utc").mjd)


@pytest.mark.slow
def test_the_mmode_certificate_reads_past_the_last_exposure(
    tmp_path: Path, observed: _Observed
) -> None:
    """Exposures a quarter of each sample long, the last ending 300 s before the
    last measured row: the frame certificate reads the whole sidereal cycle,
    which runs on past the boundary, so the result used predicted values."""
    boundary = _boundary()
    trial = _mmode_simulator(tmp_path / "trial", boundary - 1.0, 0.25)
    shift = boundary - 300.0 * SECOND - _last_upper_edge_mjd(trial)
    # Only the measured run's reads count.
    observed.clear()
    simulator = _mmode_simulator(tmp_path / "run", boundary - 1.0 + shift, 0.25)
    edge = _last_upper_edge_mjd(simulator)
    assert abs((boundary - edge) * 86400.0 - 300.0) < 1.0
    result = simulator.run(progress=False)
    flags = _check_against_observed(result.earth_orientation, observed)
    assert flags == dict.fromkeys(QUANTITIES, True)
    loaded = load_result_hdf5(write_result_hdf5(result, tmp_path / "result.h5"))
    assert loaded.earth_orientation == result.earth_orientation
    assert loaded.scientific_sha256 == result.scientific_sha256
