"""The one pinned, offline Earth-orientation table every solver consumes.

Every Earth-orientation-dependent computation RadioSim performs -- the
``ICRS -> AltAz`` transforms and apparent sidereal times of both direct-sum
(``rime``) solvers and their hybrid sum, the source-centred tangent frames of
Gaussian morphology and polarization transport, the UTC grid construction, the
observability planner, and the standard-format export -- depends on UT1-UTC and
polar motion.  Astropy would otherwise read those from whatever IERS table it
finds or downloads (``IERS_Auto``), so the same configuration would give
different visibilities on different machines and would reach the network even
under ``execution.offline: true``.

This module is the neutral, solver-independent owner of that policy.  The
locked resource itself, its SHA-256 and its activation context are the ones the
m-mode solver already uses (:mod:`radiosim.core.mmode.time`): there is exactly
one table per installation, and the ``iers_table_sha256`` an m-mode run records
is the one a ``rime`` run records.  Those helpers are imported, not copied,
because the m-mode module hashes its own source bytes into its frame
certificate.

The policy is:

* **One table.**  :func:`pinned_earth_orientation` installs the packaged
  ``astropy_iers_data`` ``finals2000A.all`` as astropy's
  ``earth_orientation_table`` for the duration of a computation.
* **Never a download.**  Inside the context ``iers.conf.auto_download`` is
  ``False`` and ``iers.conf.iers_degraded_accuracy`` is ``"error"``; the first
  UTC conversion of the process (astropy's one-time leap-second check) is
  completed inside the context as well, so it cannot download either.
* **Restored afterwards.**  The caller's ``auto_download``,
  ``iers_degraded_accuracy`` and ``earth_orientation_table`` are restored on
  exit, including when the computation raises.
* **Fail closed.**  A time outside the table's span -- which includes the
  table's own predictive rows, exactly as the m-mode solver accepts them --
  raises :class:`IersCoverageError` before any solver computation, naming the
  last covered date, the installed ``astropy-iers-data`` version, and the
  remedy.
* **Recorded per run.**  :func:`recording_earth_orientation_reads` notes the
  rows the enclosed code reads -- its thread, and the threads, pool work and
  ``Future`` done callbacks it starts or registers -- and no other code's, so a
  result's ``earth_orientation`` record describes that run alone (concurrent
  runs need one :func:`pinned_earth_orientation` held around all of them).
"""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Final, TypeVar, cast

import numpy as np

from radiosim.core.mmode.time import (
    IERS_PACKAGE,
    IERS_RESOURCE,
    InstalledIers,
    installed_iers,
    installed_iers_context,
)

__all__ = [
    "IERS_DISTRIBUTION",
    "IERS_PACKAGE",
    "IERS_RANGE_CODE",
    "IERS_RESOURCE",
    "EARTH_ORIENTATION_USE_SCHEMA",
    "EarthOrientationReads",
    "IersCoverageError",
    "IersTableCoverage",
    "InstalledIers",
    "iers_coverage_message",
    "iers_table_coverage",
    "installed_iers",
    "pinned_earth_orientation",
    "pinned_earth_orientation_for_discarded_values",
    "recording_earth_orientation_reads",
    "require_iers_coverage",
    "runs_under_pinned_earth_orientation",
    "unrecorded_earth_orientation_reads",
    "utc_times_in_iers_range",
    "validate_earth_orientation_use",
]

_F = TypeVar("_F", bound=Callable[..., Any])

#: The distribution name of the packaged table, as a package manager spells it.
IERS_DISTRIBUTION: Final = "astropy-iers-data"

#: The issue code a configuration-time coverage rejection carries.
IERS_RANGE_CODE: Final = "iers_range"


@dataclass(frozen=True, slots=True)
class IersTableCoverage:
    """The span and identity of the installed Earth-orientation table.

    ``first_utc_iso`` is the first tabulated day.  ``end_utc_iso`` is the last
    tabulated day, which is the *exclusive* end of the accepted span: astropy
    interpolates between rows, so an instant at or after the last row has no
    upper neighbour and is outside the table.  ``last_covered_utc_iso`` is
    therefore the day before it, the last calendar day fully covered.
    ``last_measured_utc_iso`` is the last row holding a measured (rather than
    predicted) value, when the table records one; rows after it are IERS
    Bulletin A predictions, which are accepted.
    """

    first_utc_iso: str
    last_covered_utc_iso: str
    end_utc_iso: str
    last_measured_utc_iso: str | None
    package_version: str
    table_sha256: str
    resource: str


_coverage_cache: IersTableCoverage | None = None


def _mjd_to_date_iso(mjd: float) -> str:
    """Return the UTC calendar date of a whole-day MJD without IERS access."""
    erfa: Any = import_module("erfa")

    year, month, day, _ = erfa.jd2cal(2400000.5, float(mjd))
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def iers_table_coverage() -> IersTableCoverage:
    """Return the span, version and digest of the pinned table."""
    global _coverage_cache
    if _coverage_cache is not None:
        return _coverage_cache
    resolved = installed_iers()
    table = resolved.table
    mjd = np.asarray(table["MJD"].value, dtype=np.float64)
    last_measured: str | None = None
    predictive_index = table.meta.get("predictive_index")
    if isinstance(predictive_index, (int, np.integer)) and 0 < predictive_index:
        last_measured = _mjd_to_date_iso(float(mjd[int(predictive_index) - 1]))
    _coverage_cache = IersTableCoverage(
        first_utc_iso=_mjd_to_date_iso(float(mjd[0])),
        last_covered_utc_iso=_mjd_to_date_iso(float(mjd[-1]) - 1.0),
        end_utc_iso=_mjd_to_date_iso(float(mjd[-1])),
        last_measured_utc_iso=last_measured,
        package_version=resolved.package_version,
        table_sha256=resolved.table_sha256,
        resource=f"{IERS_PACKAGE}/{IERS_RESOURCE}",
    )
    return _coverage_cache


def iers_coverage_message(
    *,
    first_requested_utc: str | None = None,
    last_requested_utc: str | None = None,
) -> str:
    """Return the actionable out-of-range message.

    It names the requested span when known, the installed table's span (its
    last covered date), the installed ``astropy-iers-data`` version, and the
    remedy.  The wording is shared by the configuration-time rejection and the
    solver-entry guard so both say the same thing.
    """
    coverage = iers_table_coverage()
    if first_requested_utc is not None and last_requested_utc is not None:
        requested = (
            f"the observation spans {first_requested_utc} to {last_requested_utc} "
            "UTC, which is"
        )
    else:
        requested = "the observation time is"
    measured = (
        f", measured through {coverage.last_measured_utc_iso} and predicted after"
        if coverage.last_measured_utc_iso is not None
        else ""
    )
    return (
        f"{requested} outside the pinned offline IERS Earth-orientation table "
        f"({coverage.resource} from {IERS_DISTRIBUTION} "
        f"{coverage.package_version}, covering {coverage.first_utc_iso} through "
        f"{coverage.last_covered_utc_iso} UTC{measured}; its last covered date is "
        f"{coverage.last_covered_utc_iso}). RadioSim "
        "never downloads IERS data. Move obs_time inside that span, or install "
        f"a newer {IERS_DISTRIBUTION} (in this repository `pixi update "
        f"{IERS_DISTRIBUTION}`; otherwise `pip install -U {IERS_DISTRIBUTION}`) "
        "and run again."
    )


class IersCoverageError(ValueError):
    """A requested time lies outside the pinned Earth-orientation table.

    Raised before any solver computation.  ``code`` is the same issue code a
    configuration-time rejection carries, and ``coverage`` is the installed
    table's span and identity.
    """

    code: str = IERS_RANGE_CODE

    def __init__(
        self,
        *,
        first_requested_utc: str | None = None,
        last_requested_utc: str | None = None,
    ) -> None:
        self.coverage = iers_table_coverage()
        self.first_requested_utc = first_requested_utc
        self.last_requested_utc = last_requested_utc
        super().__init__(
            iers_coverage_message(
                first_requested_utc=first_requested_utc,
                last_requested_utc=last_requested_utc,
            )
        )


def utc_times_in_iers_range(times: Any) -> bool:
    """Return whether every UTC instant has both UT1-UTC and polar motion.

    ``times`` is an astropy ``Time``.  The status codes come from the pinned
    table itself, so the answer never depends on the ambient astropy state.
    """
    iers_module: Any = import_module("astropy.utils.iers")

    table = installed_iers().table
    outside = {
        int(iers_module.TIME_BEFORE_IERS_RANGE),
        int(iers_module.TIME_BEYOND_IERS_RANGE),
    }
    _, ut1_status = table.ut1_utc(times, return_status=True)
    _, _, pm_status = table.pm_xy(times, return_status=True)
    for status in (ut1_status, pm_status):
        codes = np.atleast_1d(np.asarray(status)).ravel().tolist()
        if any(int(code) in outside for code in codes):
            return False
    return True


def _utc_iso(times: Any, index: int) -> str:
    return str(times[index].utc.isot)


def require_iers_coverage(time_grid: Any) -> None:
    """Raise :class:`IersCoverageError` unless every sample centre is covered.

    ``time_grid`` is an :class:`~radiosim.core.time_grid.ObservationTimeGrid`.
    The solvers evaluate Earth orientation only at sample centres, so the
    centres are exactly what must be covered.  An empty grid is covered.

    This guard is what makes the pin fail closed.  Even under
    ``iers_degraded_accuracy="error"`` astropy's coordinate transforms
    (``ICRS -> AltAz`` and friends) only *warn* for a time past the table: they
    hold the last UT1-UTC row and fall back to mean polar motion.  Only
    ``Time.ut1`` and ``sidereal_time`` raise.  Every solver entry point that
    pins the table must therefore also call this guard before computing.
    """
    time_class: Any = import_module("astropy.time").Time

    first = np.asarray(time_grid.utc_jd1, dtype=np.float64)
    second = np.asarray(time_grid.utc_jd2, dtype=np.float64)
    if first.size == 0:
        return
    times = time_class(first, second, format="jd", scale="utc")
    if utc_times_in_iers_range(times):
        return
    raise IersCoverageError(
        first_requested_utc=_utc_iso(times, 0),
        last_requested_utc=_utc_iso(times, -1),
    )


#: The literal naming the shape of an Earth-orientation use record.
EARTH_ORIENTATION_USE_SCHEMA: Final = "radiosim.earth-orientation-use.v2"

#: The table's flag column of each quantity.  IERS Bulletin A flags UT1-UTC and
#: polar motion in separate columns, and they need not change on the same row.
_FLAG_COLUMNS: Final[dict[str, str]] = {
    "ut1_utc": "UT1Flag",
    "polar_motion": "PolPMFlag",
}

#: The quantity each interpolated column belongs to.  Astropy reads UT1-UTC as
#: ``UT1_UTC`` and polar motion as ``PM_x`` and ``PM_y``; the celestial-pole
#: offsets ``dX_2000A`` / ``dY_2000A`` are neither.  No solver reads them; the
#: UVFITS and Measurement Set exports do, through pyuvdata after the run (6 and
#: 2 interpolations of each on the ``radiosim init`` template, 2026-12-23), and
#: those export reads are outside the record.
_QUANTITY_OF_COLUMN: Final[dict[str, str]] = {
    "UT1_UTC": "ut1_utc",
    "PM_x": "polar_motion",
    "PM_y": "polar_motion",
}

#: A row's flag, in astropy's words (``FROM_IERS_B``, ``FROM_IERS_A``,
#: ``FROM_IERS_A_PREDICTION``): a final Bulletin B value, a measured Bulletin A
#: value, or a Bulletin A prediction.
_ROW_KINDS: Final[dict[str, str]] = {
    "B": "bulletin_b",
    "I": "bulletin_a_measured",
    "P": "bulletin_a_predicted",
}

#: The keys of one quantity's entry in a use record.
_ENTRY_KEYS: Final[tuple[str, ...]] = (
    "predicted",
    "row_kinds",
    "first_row_mjd",
    "last_row_mjd",
    "last_unpredicted_row_mjd",
)


class EarthOrientationReads:
    """The rows of the pinned table that observed reads gave a nonzero weight.

    Filled by :func:`recording_earth_orientation_reads` from every UT1-UTC and
    polar-motion interpolation the table performs, while the recording is open,
    in the code that opened it: its own thread, and the threads and pool work
    that code starts.  Safe to fill from several threads.
    """

    __slots__ = ("_lock", "_rows")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, set[int]] = {
            quantity: set() for quantity in _FLAG_COLUMNS
        }

    def add(self, quantity: str, rows: Iterable[int]) -> None:
        """Note that a read of ``quantity`` gave each of ``rows`` a weight."""
        with self._lock:
            self._rows[quantity].update(int(row) for row in rows)

    def rows(self, quantity: str) -> tuple[int, ...]:
        """Return the sorted row indices ``quantity``'s reads used."""
        with self._lock:
            return tuple(sorted(self._rows[quantity]))

    def record(self, table: Any = None) -> dict[str, object]:
        """Return the use record of the reads observed so far.

        Per quantity: whether any read gave a row flagged ``P`` (a Bulletin A
        prediction) a nonzero weight, the kinds of row read, the dates of the
        first and last row read, and the date of the table's last row before
        its first prediction.  ``table`` defaults to the pinned table, the one
        :func:`recording_earth_orientation_reads` watches by default.
        """
        resolved = installed_iers().table if table is None else table
        row_mjd = np.asarray(resolved["MJD"].value, dtype=np.float64)
        record: dict[str, object] = {"schema": EARTH_ORIENTATION_USE_SCHEMA}
        for quantity, column in _FLAG_COLUMNS.items():
            flags = np.asarray(resolved[column]).astype(str)
            predicted_rows = np.flatnonzero(flags == "P")
            used = np.asarray(self.rows(quantity), dtype=np.intp)
            unknown = sorted(set(flags[used].tolist()) - set(_ROW_KINDS))
            if unknown:
                raise ValueError(
                    f"{column} has flags RadioSim cannot classify: {unknown}"
                )
            kinds = sorted({_ROW_KINDS[str(flag)] for flag in flags[used]})
            record[quantity] = {
                "predicted": bool(np.any(flags[used] == "P")),
                "row_kinds": kinds,
                "first_row_mjd": float(row_mjd[used[0]]) if used.size else None,
                "last_row_mjd": float(row_mjd[used[-1]]) if used.size else None,
                "last_unpredicted_row_mjd": (
                    float(row_mjd[int(predicted_rows[0]) - 1])
                    if predicted_rows.size and int(predicted_rows[0]) > 0
                    else None
                ),
            }
        return record


class _OpenRecording:
    """One open :func:`recording_earth_orientation_reads`: its log and table.

    Closed when the recording exits, after which a thread still holding it (one
    started inside the recording that outlived it) adds nothing.
    """

    __slots__ = ("_lock", "_open", "reads", "table")

    def __init__(self, reads: EarthOrientationReads, table: Any) -> None:
        self._lock = threading.Lock()
        self._open = True
        self.reads = reads
        self.table = table

    def note(self, quantities: Iterable[str], rows: Sequence[int]) -> None:
        with self._lock:
            if self._open:
                for quantity in quantities:
                    self.reads.add(quantity, rows)

    def close(self) -> None:
        with self._lock:
            self._open = False


#: The recordings open in the current execution context, innermost last.  A
#: read is noted to these and to no other recording: a read belongs to the code
#: that made it.  :func:`unrecorded_earth_orientation_reads` empties it.
_OPEN_RECORDINGS: ContextVar[tuple[_OpenRecording, ...]] = ContextVar(
    "radiosim_open_iers_recordings", default=()
)

#: Tables watched now, by ``id(table)``: the table and how many recordings
#: watch it.  The hooks below are installed while any recording is open.
_WATCHED: dict[int, tuple[Any, int]] = {}
_open_count = 0
_HOOKS_LOCK = threading.Lock()
_SAVED_THREAD_HOOKS: dict[str, tuple[type, object, Callable[..., Any]]] = {}


def _rows_read(table: Any, jd1: Any, jd2: Any) -> np.ndarray:
    """Return the rows astropy's ``IERS._interpolate`` weighs for these instants.

    The same arithmetic as astropy's: the row at or below each instant's whole
    MJD day and the row above, weighted linearly by the instant's offset from
    the lower row; outside the table the end row's value is carried.  A row
    whose weight is exactly zero is not read.
    """
    day, fraction = table.mjd_utc(jd1, jd2)
    day = np.atleast_1d(np.asarray(day, dtype=np.float64)).ravel()
    fraction = np.atleast_1d(np.asarray(fraction, dtype=np.float64)).ravel()
    row_mjd = np.asarray(table["MJD"].value, dtype=np.float64)
    upper = np.searchsorted(row_mjd, day, side="right")
    above = np.clip(upper, 1, row_mjd.size - 1)
    below = above - 1
    weight = (day - row_mjd[below] + fraction) / (row_mjd[above] - row_mjd[below])
    inside = (upper > 0) & (upper < row_mjd.size)
    rows = np.concatenate(
        [
            below[inside & (weight != 1.0)],
            above[inside & (weight != 0.0)],
            np.zeros(int(np.count_nonzero(upper == 0)), dtype=np.intp),
            np.full(
                int(np.count_nonzero(upper == row_mjd.size)),
                row_mjd.size - 1,
                dtype=np.intp,
            ),
        ]
    )
    return np.unique(rows)


def _recording_interpolate(table: Any) -> Callable[..., Any]:
    """Return ``table``'s ``_interpolate``, noting each read before making it."""

    def interpolate(
        jd1: Any, jd2: Any, columns: Sequence[str], source: Any = None
    ) -> Any:
        quantities = {
            _QUANTITY_OF_COLUMN[column]
            for column in columns
            if column in _QUANTITY_OF_COLUMN
        }
        if quantities:
            recordings = [
                recording
                for recording in _OPEN_RECORDINGS.get()
                if recording.table is table
            ]
            if recordings:
                rows = _rows_read(table, jd1, jd2).tolist()
                for recording in recordings:
                    recording.note(quantities, rows)
        # Looked up on each call, so a hook on the class still sees the read.
        table_type = cast(Any, type(table))
        return table_type._interpolate(table, jd1, jd2, columns, source)

    return interpolate


def _call_with_recordings(
    recordings: tuple[_OpenRecording, ...],
    function: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run ``function`` with ``recordings`` open, as its submitter had them."""
    token = _OPEN_RECORDINGS.set(recordings)
    try:
        return function(*args, **kwargs)
    finally:
        _OPEN_RECORDINGS.reset(token)


def _install_thread_hooks() -> None:
    """Carry the open recordings into pool work, done callbacks and new threads.

    Python 3.11 copies no context into a new thread or a ``ThreadPoolExecutor``
    work item, so without these the reads of a run's own workers would be
    noted to no recording.

    * ``ThreadPoolExecutor.submit`` (which ``map`` calls) runs each work item
      with the submitter's recordings -- none when the submitter has none.  The
      pool's own worker threads, which ``submit`` starts, start with no
      recordings, so a worker serves every later submitter on equal terms
      (a pool ``initializer`` is part of no run).
    * ``Future.add_done_callback`` runs each callback with the recordings of
      the code that registered it, in whichever thread completes the future.
    * ``Thread.start`` gives any other new thread its starter's recordings.

    Only RadioSim's own context variable is touched.  Each hook passes straight
    through while no recording is open, so one left in place under another
    library's wrapper (see :func:`_remove_thread_hooks`) changes nothing.
    Called with ``_HOOKS_LOCK`` held.
    """
    import concurrent.futures

    executor = concurrent.futures.ThreadPoolExecutor
    future_type: type[concurrent.futures.Future[object]] = concurrent.futures.Future
    submit = executor.submit
    add_done_callback = future_type.add_done_callback
    start = threading.Thread.start

    def submit_with_recordings(
        self: Any, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        if not _open_count:
            return submit(self, fn, *args, **kwargs)
        recordings = _OPEN_RECORDINGS.get()
        token = _OPEN_RECORDINGS.set(())
        try:
            return submit(self, _call_with_recordings, recordings, fn, *args, **kwargs)
        finally:
            _OPEN_RECORDINGS.reset(token)

    def add_done_callback_with_recordings(
        self: Any, fn: Callable[[Any], object]
    ) -> None:
        if not _open_count:
            return add_done_callback(self, fn)
        return add_done_callback(
            self, functools.partial(_call_with_recordings, _OPEN_RECORDINGS.get(), fn)
        )

    def start_with_recordings(self: threading.Thread) -> None:
        recordings = _OPEN_RECORDINGS.get() if _open_count else ()
        if not recordings:
            start(self)
            return
        own = vars(self)
        had_run, previous_run = "run" in own, own.get("run")
        run = self.run

        def restore_run() -> None:
            if had_run:
                own["run"] = previous_run
            else:
                own.pop("run", None)

        def run_with_recordings() -> None:
            restore_run()
            _ = _OPEN_RECORDINGS.set(recordings)
            run()

        own["run"] = run_with_recordings
        try:
            start(self)
        except BaseException:
            restore_run()
            raise

    hooks: tuple[tuple[type, str, Callable[..., Any], Callable[..., Any]], ...] = (
        (executor, "submit", submit, submit_with_recordings),
        (
            future_type,
            "add_done_callback",
            add_done_callback,
            add_done_callback_with_recordings,
        ),
        (threading.Thread, "start", start, start_with_recordings),
    )
    for owner, name, original, hook in hooks:
        _ = functools.update_wrapper(hook, original)
        _SAVED_THREAD_HOOKS[name] = (owner, vars(owner)[name], hook)
        setattr(owner, name, hook)


def _remove_thread_hooks() -> None:
    """Restore ``submit``, ``add_done_callback`` and ``Thread.start``.

    A hook that other code has since wrapped is left where it is, passing
    straight through, rather than restored over that code's wrapper.
    """
    for name in tuple(_SAVED_THREAD_HOOKS):
        owner, original, hook = _SAVED_THREAD_HOOKS.pop(name)
        if vars(owner).get(name) is hook:
            setattr(owner, name, original)


@contextmanager
def recording_earth_orientation_reads(
    reads: EarthOrientationReads, table: Any = None
) -> Iterator[EarthOrientationReads]:
    """Note in ``reads`` every UT1-UTC and polar-motion read of ``table`` made
    by the enclosed code.

    ``table`` defaults to the pinned table every solver reads.  The enclosed
    code is this thread's block and every thread, ``ThreadPoolExecutor`` work
    item and ``Future`` done callback it starts or registers while the
    recording is open (a run's ``execution.solver.workers``, the m-mode
    dense-screen pool); a pool's own worker threads belong to no recording.
    Reads by other code in the process -- another thread, a second
    ``Simulator`` -- are not noted, even while they happen at the same time;
    nor are reads inside
    :func:`unrecorded_earth_orientation_reads`.  Recordings may nest: an inner
    one's reads are noted to the outer one too.  Concurrent recordings in
    different threads each note their own reads, and no lock is held while
    the enclosed code runs.
    """
    global _open_count
    watched = installed_iers().table if table is None else table
    recording = _OpenRecording(reads, watched)
    with _HOOKS_LOCK:
        _, count = _WATCHED.get(id(watched), (watched, 0))
        if count == 0:
            watched._interpolate = _recording_interpolate(watched)
        _WATCHED[id(watched)] = (watched, count + 1)
        if _open_count == 0:
            _install_thread_hooks()
        _open_count += 1
    token = _OPEN_RECORDINGS.set((*_OPEN_RECORDINGS.get(), recording))
    try:
        yield reads
    finally:
        recording.close()
        _OPEN_RECORDINGS.reset(token)
        with _HOOKS_LOCK:
            _open_count -= 1
            if _open_count == 0:
                _remove_thread_hooks()
            _, count = _WATCHED[id(watched)]
            if count == 1:
                del watched._interpolate
                del _WATCHED[id(watched)]
            else:
                _WATCHED[id(watched)] = (watched, count - 1)


@contextmanager
def unrecorded_earth_orientation_reads() -> Iterator[None]:
    """Leave the reads of the enclosed code out of every record.

    For a library call whose Earth-orientation values RadioSim discards (see
    :func:`pinned_earth_orientation_for_discarded_values`).  Threads and pool
    work the enclosed code starts are left out too.
    """
    token = _OPEN_RECORDINGS.set(())
    try:
        yield
    finally:
        _OPEN_RECORDINGS.reset(token)


def validate_earth_orientation_use(record: Any) -> None:
    """Raise ``ValueError`` unless ``record`` has the shape of a use record."""
    if not isinstance(record, Mapping):
        raise ValueError("an Earth-orientation use record must be a mapping")
    typed = cast(Mapping[str, Any], record)
    if set(typed) != {"schema", *_FLAG_COLUMNS}:
        raise ValueError("an Earth-orientation use record has unexpected keys")
    if typed["schema"] != EARTH_ORIENTATION_USE_SCHEMA:
        raise ValueError("an Earth-orientation use record has an unknown schema")
    for quantity in _FLAG_COLUMNS:
        raw: object = typed[quantity]
        if not isinstance(raw, Mapping):
            raise ValueError(f"{quantity} must be a mapping")
        entry = cast(Mapping[str, object], raw)
        if set(entry) != set(_ENTRY_KEYS):
            raise ValueError(f"{quantity} has unexpected keys")
        listed = entry["row_kinds"]
        if not isinstance(listed, (list, tuple)):
            raise ValueError(f"{quantity}.row_kinds must be a list")
        kinds = [str(kind) for kind in cast("Sequence[object]", listed)]
        if not all(kind in _ROW_KINDS.values() for kind in kinds) or kinds != sorted(
            set(kinds)
        ):
            raise ValueError(f"{quantity}.row_kinds is invalid")
        predicted = entry["predicted"]
        if type(predicted) is not bool or predicted != (
            "bulletin_a_predicted" in kinds
        ):
            raise ValueError(f"{quantity}.predicted disagrees with its row kinds")
        dates: dict[str, float | None] = {}
        for key in ("first_row_mjd", "last_row_mjd", "last_unpredicted_row_mjd"):
            value = entry[key]
            if value is not None and (
                type(value) is not float or not math.isfinite(value)
            ):
                raise ValueError(f"{quantity}.{key} is invalid")
            dates[key] = value
        first, last = dates["first_row_mjd"], dates["last_row_mjd"]
        if (first is None) != (not kinds) or (last is None) != (not kinds):
            raise ValueError(f"{quantity} row dates disagree with its row kinds")
        if first is not None and last is not None and first > last:
            raise ValueError(f"{quantity}.first_row_mjd is after its last_row_mjd")
        boundary = dates["last_unpredicted_row_mjd"]
        if predicted and boundary is not None and last is not None and last <= boundary:
            raise ValueError(
                f"{quantity} is predicted but read no row after the last measured one"
            )


def _complete_leap_second_check() -> None:
    """Run astropy's once-per-process leap-second check while downloads are off.

    Astropy checks its leap-second list on the first UTC scale conversion of a
    process and, when that list has expired and ``auto_download`` is on, fetches
    a new one.  A UTC -> TAI conversion inside the pinned context makes that
    first check happen with downloads disabled; afterwards astropy never checks
    again in this process.
    """
    time_class: Any = import_module("astropy.time").Time

    _ = time_class(51544.5, format="mjd", scale="utc").tai


@contextmanager
def pinned_earth_orientation() -> Iterator[InstalledIers]:
    """Run the enclosed block under the one pinned, offline IERS table.

    Yields the :class:`~radiosim.core.mmode.time.InstalledIers` record whose
    ``table_sha256`` and ``package_version`` the result provenance records.  The
    caller's ``auto_download``, ``iers_degraded_accuracy`` and
    ``earth_orientation_table`` are restored on exit, also when the block
    raises.  Nesting is safe: an inner context restores the outer one's state.

    Astropy's ``earth_orientation_table`` and ``iers.conf`` are process-global,
    so the pin is too.  Worker threads a pinned solve starts see the pinned
    table, but two independent pinned computations running at once in different
    threads of one process can interleave their set and restore, so one can
    find the other's caller's table restored while it still computes; run
    concurrent simulations in separate processes, or hold one pin around all
    of them.  (Whose reads a use record holds is per run either way: see
    :func:`recording_earth_orientation_reads`.)
    """
    with installed_iers_context() as resolved:
        _complete_leap_second_check()
        yield resolved


@contextmanager
def pinned_earth_orientation_for_discarded_values() -> Iterator[InstalledIers]:
    """Pin the table for a library call whose Earth-orientation values are unused.

    Some library reads compute UT1-dependent quantities RadioSim never consumes
    -- pyuvdata derives LSTs while reading a dataset's telescope metadata, for
    instance.  Such a call must still never download, so it runs under the
    pinned table with ``auto_download`` off, but a time outside that table is
    tolerated (``iers_degraded_accuracy="ignore"``) because the value it would
    affect is discarded.  Never use this around a value a solver or a result
    consumes; use :func:`pinned_earth_orientation` there.  Its reads are left
    out of every use record (:func:`unrecorded_earth_orientation_reads`).
    """
    iers_conf: Any = import_module("astropy.utils.iers").conf

    with (
        pinned_earth_orientation() as resolved,
        iers_conf.set_temp("iers_degraded_accuracy", "ignore"),
        unrecorded_earth_orientation_reads(),
    ):
        yield resolved


def runs_under_pinned_earth_orientation(function: _F) -> _F:
    """Decorate a solver entry point so its whole body runs pinned.

    The decorated callable keeps its name, documentation and signature
    (``functools.wraps`` sets ``__wrapped__``, which :func:`inspect.signature`
    follows).  Worker threads the body starts inherit the pinned state, because
    astropy's ``earth_orientation_table`` and ``iers.conf`` are process-global.
    """

    @functools.wraps(function)
    def pinned(*args: Any, **kwargs: Any) -> Any:
        with pinned_earth_orientation():
            return function(*args, **kwargs)

    return cast(_F, pinned)
