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
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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
    "IersCoverageError",
    "EARTH_ORIENTATION_USE_SCHEMA",
    "IersTableCoverage",
    "InstalledIers",
    "earth_orientation_use",
    "iers_coverage_message",
    "iers_table_coverage",
    "installed_iers",
    "pinned_earth_orientation",
    "pinned_earth_orientation_for_discarded_values",
    "require_iers_coverage",
    "runs_under_pinned_earth_orientation",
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


_COVERAGE: IersTableCoverage | None = None


def _mjd_to_date_iso(mjd: float) -> str:
    """Return the UTC calendar date of a whole-day MJD without IERS access."""
    import erfa

    year, month, day, _ = erfa.jd2cal(2400000.5, float(mjd))
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def iers_table_coverage() -> IersTableCoverage:
    """Return the span, version and digest of the pinned table."""
    global _COVERAGE
    if _COVERAGE is not None:
        return _COVERAGE
    resolved = installed_iers()
    table = resolved.table
    mjd = np.asarray(table["MJD"].value, dtype=np.float64)
    last_measured: str | None = None
    predictive_index = table.meta.get("predictive_index")
    if isinstance(predictive_index, (int, np.integer)) and 0 < predictive_index:
        last_measured = _mjd_to_date_iso(float(mjd[int(predictive_index) - 1]))
    _COVERAGE = IersTableCoverage(
        first_utc_iso=_mjd_to_date_iso(float(mjd[0])),
        last_covered_utc_iso=_mjd_to_date_iso(float(mjd[-1]) - 1.0),
        end_utc_iso=_mjd_to_date_iso(float(mjd[-1])),
        last_measured_utc_iso=last_measured,
        package_version=resolved.package_version,
        table_sha256=resolved.table_sha256,
        resource=f"{IERS_PACKAGE}/{IERS_RESOURCE}",
    )
    return _COVERAGE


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
    from astropy.utils import iers as iers_module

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
    from astropy.time import Time

    first = np.asarray(time_grid.utc_jd1, dtype=np.float64)
    second = np.asarray(time_grid.utc_jd2, dtype=np.float64)
    if first.size == 0:
        return
    times = Time(first, second, format="jd", scale="utc")
    if utc_times_in_iers_range(times):
        return
    raise IersCoverageError(
        first_requested_utc=_utc_iso(times, 0),
        last_requested_utc=_utc_iso(times, -1),
    )


#: The literal naming the shape of an Earth-orientation use record.
EARTH_ORIENTATION_USE_SCHEMA: Final = "radiosim.earth-orientation-use.v1"

#: The instants a solver reads the table at, as a record names them.
EARTH_ORIENTATION_INSTANTS: Final[tuple[str, ...]] = (
    "sample_centres",
    "exposure_intervals",
)

#: The table's flag column of each quantity.  IERS Bulletin A flags UT1-UTC and
#: polar motion in separate columns, and they need not change on the same row.
_FLAG_COLUMNS: Final[dict[str, str]] = {
    "ut1_utc": "UT1Flag",
    "polar_motion": "PolPMFlag",
}

#: A row's flag, in astropy's words (``FROM_IERS_B``, ``FROM_IERS_A``,
#: ``FROM_IERS_A_PREDICTION``): a final Bulletin B value, a measured Bulletin A
#: value, or a Bulletin A prediction.
_ROW_KINDS: Final[dict[str, str]] = {
    "B": "bulletin_b",
    "I": "bulletin_a_measured",
    "P": "bulletin_a_predicted",
}


def earth_orientation_use(
    lower_utc_jd: tuple[Any, Any],
    upper_utc_jd: tuple[Any, Any],
    *,
    instants: str,
    table: Any = None,
) -> dict[str, object]:
    """Return which kinds of table row a run's Earth-orientation reads used.

    ``lower_utc_jd`` and ``upper_utc_jd`` are two-part UTC Julian dates, one
    pair per time sample: the closed span of instants at which the solver reads
    UT1-UTC and polar motion for that sample.  ``rime`` reads at the sample
    centre only, so both ends are the centre (``instants="sample_centres"``);
    m-mode maps the exposure edges and the centre through UT1-UTC and its frame
    certificate reads both quantities inside the exposure
    (``instants="exposure_intervals"``).

    The table is interpolated linearly between the row at or below an instant
    and the row above it, so an instant uses the row above only when it lies
    strictly after the row below.  A sample uses a predicted value when a row
    flagged ``P`` takes a nonzero weight at some instant of its span.  This is
    astropy's own status (``FROM_IERS_A_PREDICTION``) except at the instant
    exactly on the last measured row, where astropy reports the upper row's flag
    although that row's weight is zero.

    The record describes the inputs: it is a function of the table, whose
    digest the solver record already carries, and of the sample instants, which
    the time grid carries.  It changes no visibility.
    """
    if instants not in EARTH_ORIENTATION_INSTANTS:
        raise ValueError(
            f"instants must be one of {', '.join(EARTH_ORIENTATION_INSTANTS)}"
        )
    resolved = installed_iers().table if table is None else table
    row_mjd = np.asarray(resolved["MJD"].value, dtype=np.float64)

    def mjd(pair: tuple[Any, Any]) -> np.ndarray:
        day, fraction = resolved.mjd_utc(
            np.asarray(pair[0], dtype=np.float64),
            np.asarray(pair[1], dtype=np.float64),
        )
        return np.atleast_1d(np.asarray(day, dtype=np.float64)) + np.atleast_1d(
            np.asarray(fraction, dtype=np.float64)
        )

    lower = mjd(lower_utc_jd)
    upper = mjd(upper_utc_jd)
    if lower.shape != upper.shape or lower.ndim != 1:
        raise ValueError("lower_utc_jd and upper_utc_jd must be one span per sample")
    if bool(np.any(upper < lower)):
        raise ValueError("a sample's span must not end before it starts")
    if bool(np.any(lower < row_mjd[0])) or bool(np.any(upper >= row_mjd[-1])):
        raise ValueError("a sample instant lies outside the Earth-orientation table")
    # The first and last row with a nonzero weight somewhere in each span.
    first = np.searchsorted(row_mjd, lower, side="right") - 1
    last = np.searchsorted(row_mjd, upper, side="left")

    record: dict[str, object] = {
        "schema": EARTH_ORIENTATION_USE_SCHEMA,
        "instants": instants,
        "sample_count": int(lower.size),
    }
    for quantity, column in _FLAG_COLUMNS.items():
        flags = np.asarray(resolved[column]).astype(str)
        predicted_rows = np.flatnonzero(flags == "P")
        kinds: set[str] = set()
        predicted = np.zeros(lower.size, dtype=bool)
        for index, (start, stop) in enumerate(
            zip(first.tolist(), last.tolist(), strict=True)
        ):
            used = flags[start : stop + 1]
            kinds.update(_ROW_KINDS[str(flag)] for flag in np.unique(used))
            predicted[index] = bool(np.any(used == "P"))
        hits = np.flatnonzero(predicted)
        record[quantity] = {
            "predicted": bool(hits.size),
            "predicted_sample_count": int(hits.size),
            "first_predicted_sample": int(hits[0]) if hits.size else None,
            "row_kinds": sorted(kinds),
            "last_unpredicted_row_mjd": (
                float(row_mjd[int(predicted_rows[0]) - 1])
                if predicted_rows.size and int(predicted_rows[0]) > 0
                else None
            ),
        }
    return record


def validate_earth_orientation_use(record: Any) -> None:
    """Raise ``ValueError`` unless ``record`` has the shape of a use record."""
    if not isinstance(record, Mapping):
        raise ValueError("an Earth-orientation use record must be a mapping")
    typed = cast(Mapping[str, Any], record)
    keys = ("schema", "instants", "sample_count", *_FLAG_COLUMNS)
    if set(typed) != set(keys):
        raise ValueError("an Earth-orientation use record has unexpected keys")
    if typed["schema"] != EARTH_ORIENTATION_USE_SCHEMA:
        raise ValueError("an Earth-orientation use record has an unknown schema")
    if typed["instants"] not in EARTH_ORIENTATION_INSTANTS:
        raise ValueError("an Earth-orientation use record names unknown instants")
    count: object = typed["sample_count"]
    if type(count) is not int or count < 0:
        raise ValueError("sample_count must be a nonnegative integer")
    entry_keys = (
        "predicted",
        "predicted_sample_count",
        "first_predicted_sample",
        "row_kinds",
        "last_unpredicted_row_mjd",
    )
    for quantity in _FLAG_COLUMNS:
        raw: object = typed[quantity]
        if not isinstance(raw, Mapping):
            raise ValueError(f"{quantity} must be a mapping")
        entry = cast(Mapping[str, object], raw)
        if set(entry) != set(entry_keys):
            raise ValueError(f"{quantity} has unexpected keys")
        hits = entry["predicted_sample_count"]
        if type(hits) is not int or not 0 <= hits <= count:
            raise ValueError(f"{quantity}.predicted_sample_count is invalid")
        if type(entry["predicted"]) is not bool or entry["predicted"] != (hits > 0):
            raise ValueError(f"{quantity}.predicted disagrees with its sample count")
        first = entry["first_predicted_sample"]
        if (first is None) != (hits == 0) or (
            first is not None and (type(first) is not int or not 0 <= first < count)
        ):
            raise ValueError(f"{quantity}.first_predicted_sample is invalid")
        listed = entry["row_kinds"]
        if not isinstance(listed, (list, tuple)):
            raise ValueError(f"{quantity}.row_kinds must be a list")
        kinds = [str(kind) for kind in cast("Sequence[object]", listed)]
        if (
            not all(kind in _ROW_KINDS.values() for kind in kinds)
            or kinds != sorted(set(kinds))
            or (count > 0 and not kinds)
        ):
            raise ValueError(f"{quantity}.row_kinds is invalid")
        if ("bulletin_a_predicted" in kinds) != (hits > 0):
            raise ValueError(f"{quantity}.row_kinds disagrees with predicted")
        boundary = entry["last_unpredicted_row_mjd"]
        if boundary is not None and (
            type(boundary) is not float or not math.isfinite(boundary)
        ):
            raise ValueError(f"{quantity}.last_unpredicted_row_mjd is invalid")


def _complete_leap_second_check() -> None:
    """Run astropy's once-per-process leap-second check while downloads are off.

    Astropy checks its leap-second list on the first UTC scale conversion of a
    process and, when that list has expired and ``auto_download`` is on, fetches
    a new one.  A UTC -> TAI conversion inside the pinned context makes that
    first check happen with downloads disabled; afterwards astropy never checks
    again in this process.
    """
    from astropy.time import Time

    _ = Time(51544.5, format="mjd", scale="utc").tai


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
    threads of one process can interleave their set and restore; run concurrent
    simulations in separate processes.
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
    consumes; use :func:`pinned_earth_orientation` there.
    """
    from astropy.utils.iers import conf as iers_conf

    with (
        pinned_earth_orientation() as resolved,
        iers_conf.set_temp("iers_degraded_accuracy", "ignore"),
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
