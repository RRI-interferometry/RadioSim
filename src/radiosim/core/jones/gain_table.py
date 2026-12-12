"""Complex gains read from a file for the ``G`` term.

A table is a factor ``T_pf(t, nu)`` that multiplies the rest of ``G``.  It is
read once, at resolution, from one of two formats (``jones.G.table.format``):

``csv``
    Header exactly ``antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag``.
    The conventions follow the thermal-noise receiver tables: ``*`` in
    ``antenna_number`` is the default for every antenna the file does not list,
    ``*`` in ``time_mjd`` or ``frequency_hz`` is one value for every time or
    channel, and ``#`` lines and blank lines are skipped.  ``*`` in ``feed``
    writes the row for both feeds.  The rows of one ``(antenna, feed)`` form a
    full grid of its time nodes by its frequency nodes, each cell exactly once,
    and an axis is either ``*`` or explicit nodes, never both.  One departure
    from the noise tables is a required choice, ``unused_antennas``: an
    antenna listed in the file but absent from the run is ignored (a whole-array
    calibration table driving a subset run) or refused (as the noise tables
    always do).
``uvcal``
    Anything ``pyuvdata.UVCal.read`` opens, with ``cal_type == "gain"`` and no
    flagged value for an antenna and feed the run uses.  Times are converted
    from JD to MJD (``JD - 2400000.5``).  A ``divide`` gain convention is
    inverted to ``multiply``.  The values are in pyuvdata's convention, so
    they are conjugated into RadioSim's internal one.  pyuvdata 3.2.1 holds a
    solution's time as either ``time_array`` (a time per solution) or
    ``time_range`` (an interval per solution), never both.  ``time_array``
    times are explicit nodes.  One solution given by ``time_range`` is constant
    in time (an axis of ``*``) and must cover every run time, ends included
    to the table time tolerance below; a run time outside it is refused as an
    extrapolation.  More than one
    ``time_range`` solution is refused: RadioSim has no rule for a gain that
    jumps between solution intervals.

A table whose every value the run uses is exactly ``1`` is refused, whatever
else the ``G`` block holds: like a zero-variance draw, it cannot change ``G``.

Interpolation, never extrapolation
----------------------------------
Each explicit axis needs a required interpolation choice: ``exact`` (a run
sample must equal a node: frequencies to a relative ``1e-12``, times to
``1e-9`` day, about 86 microseconds) or ``linear`` (between the two
neighbouring nodes; a sample outside the node range is refused).  The same
``1e-9`` day applies to every time comparison with a table: the ends of the
``linear`` node range and the ends of a UVCal ``time_range``.  ``linear``
needs a required complex rule: ``real_imaginary`` interpolates the two parts,
``amplitude_phase`` interpolates the modulus and moves the phase along the
shorter arc between the two nodes.  On a two-axis grid the frequency axis is
interpolated first, then the time axis.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt

__all__ = [
    "GainTableError",
    "ResolvedGainTable",
    "read_gain_table",
]

#: Relative tolerance of an ``exact`` frequency match (the noise rule).
EXACT_FREQUENCY_RTOL: Final = 1e-12
#: Absolute tolerance, in days, of every comparison of a run time with a table
#: time: an ``exact`` match, the first and last ``linear`` node, and the two ends
#: of a UVCal ``time_range``.  ``1e-9`` day is about 86 microseconds, above the
#: at most 2.3e-10 day a time loses in the MJD-to-JD-to-MJD round trip (measured
#: over 2e5 random MJDs in [60676, 60678]; half a float64 ulp at JD 2.46e6).
EXACT_TIME_ATOL_DAYS: Final = 1e-9
_JD_MINUS_MJD: Final = 2400000.5
_CSV_HEADER: Final = [
    "antenna_number",
    "feed",
    "time_mjd",
    "frequency_hz",
    "gain_real",
    "gain_imag",
]

Interpolation = Literal["exact", "linear"]
ComplexRule = Literal["real_imaginary", "amplitude_phase"]


class GainTableError(ValueError):
    """A gain table cannot be read or applied to this run.

    ``code`` names the rule.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"jones.G.table: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class _FeedGrid:
    """One ``(antenna, feed)``'s values: node axes (``None`` for ``*``) and grid."""

    times_mjd: tuple[float, ...] | None
    frequencies_hz: tuple[float, ...] | None
    values: npt.NDArray[np.complex128]  # (n_time_nodes or 1, n_freq_nodes or 1)


def _parse_float(text: str, *, line: int, column: str) -> float:
    try:
        number = float(text)
    except ValueError as exc:
        raise GainTableError(
            "gain_table_value", f"line {line}: {column} is not a number"
        ) from exc
    if not math.isfinite(number):
        raise GainTableError(
            "gain_table_value", f"line {line}: {column} must be finite"
        )
    return number


def _grid_from_cells(
    cells: dict[tuple[float | None, float | None], complex], *, label: str
) -> _FeedGrid:
    """Return one feed's grid from its ``(time, frequency) -> value`` cells."""
    times = {key[0] for key in cells}
    frequencies = {key[1] for key in cells}
    for axis, nodes in (("time_mjd", times), ("frequency_hz", frequencies)):
        if None in nodes and len(nodes) > 1:
            raise GainTableError(
                "gain_table_mixed",
                f"{label} mixes a * {axis} row with explicit {axis} rows",
            )
    time_nodes = None if None in times else sorted(cast(set[float], times))
    frequency_nodes = (
        None if None in frequencies else sorted(cast(set[float], frequencies))
    )
    n_time = 1 if time_nodes is None else len(time_nodes)
    n_frequency = 1 if frequency_nodes is None else len(frequency_nodes)
    if len(cells) != n_time * n_frequency:
        raise GainTableError(
            "gain_table_grid",
            f"{label} has {len(cells)} rows, not the full grid of {n_time} times by "
            f"{n_frequency} frequencies",
        )
    values = np.empty((n_time, n_frequency), dtype=np.complex128)
    for i, time in enumerate([None] if time_nodes is None else time_nodes):
        for j, frequency in enumerate(
            [None] if frequency_nodes is None else frequency_nodes
        ):
            values[i, j] = cells[(time, frequency)]
    values.setflags(write=False)
    return _FeedGrid(
        times_mjd=None if time_nodes is None else tuple(time_nodes),
        frequencies_hz=None if frequency_nodes is None else tuple(frequency_nodes),
        values=values,
    )


def _read_csv(
    text: str,
) -> dict[tuple[int | None, int], _FeedGrid]:
    rows: list[tuple[int, list[str]]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        rows.append((line_number, next(csv.reader([stripped]))))
    if not rows or [cell.strip() for cell in rows[0][1]] != _CSV_HEADER:
        raise GainTableError(
            "gain_table_header",
            "the first row must be exactly " + ",".join(_CSV_HEADER),
        )
    grouped: dict[
        tuple[int | None, int], dict[tuple[float | None, float | None], complex]
    ]
    grouped = {}
    for line_number, cells in rows[1:]:
        if len(cells) != 6:
            raise GainTableError(
                "gain_table_row", f"line {line_number}: expected 6 columns"
            )
        antenna_text, feed_text, time_text, frequency_text, real_text, imag_text = (
            cell.strip() for cell in cells
        )
        antenna: int | None
        if antenna_text == "*":
            antenna = None
        else:
            try:
                antenna = int(antenna_text)
            except ValueError as exc:
                raise GainTableError(
                    "gain_table_row",
                    f"line {line_number}: antenna_number must be an integer or *",
                ) from exc
            if antenna < 0:
                raise GainTableError(
                    "gain_table_row",
                    f"line {line_number}: antenna_number must be non-negative",
                )
        if feed_text == "*":
            feeds: tuple[int, ...] = (0, 1)
        elif feed_text in ("0", "1"):
            feeds = (int(feed_text),)
        else:
            raise GainTableError(
                "gain_table_row", f"line {line_number}: feed must be 0, 1 or *"
            )
        time = (
            None
            if time_text == "*"
            else _parse_float(time_text, line=line_number, column="time_mjd")
        )
        frequency = None
        if frequency_text != "*":
            frequency = _parse_float(
                frequency_text, line=line_number, column="frequency_hz"
            )
            if frequency <= 0.0:
                raise GainTableError(
                    "gain_table_value",
                    f"line {line_number}: frequency_hz must be positive",
                )
        value = complex(
            _parse_float(real_text, line=line_number, column="gain_real"),
            _parse_float(imag_text, line=line_number, column="gain_imag"),
        )
        for feed in feeds:
            entry = grouped.setdefault((antenna, feed), {})
            if (time, frequency) in entry:
                raise GainTableError(
                    "gain_table_duplicate",
                    f"line {line_number}: a repeated row for one antenna, feed, "
                    "time and frequency",
                )
            entry[(time, frequency)] = value
    if not grouped:
        raise GainTableError("gain_table_empty", "the table has no data rows")
    return {
        key: _grid_from_cells(
            cells,
            label=f"antenna {'*' if key[0] is None else key[0]} feed {key[1]}",
        )
        for key, cells in grouped.items()
    }


def _read_uvcal(
    path: Path,
    *,
    feed_jones: tuple[int, int],
    antenna_numbers: Sequence[int],
    run_times_mjd: npt.NDArray[np.float64],
    unused_antennas: Literal["ignore", "refuse"],
) -> dict[tuple[int | None, int], _FeedGrid]:
    import importlib

    # pyuvdata ships no type stubs; the object is handled as ``Any`` and every
    # value read from it is converted and checked below.
    pyuvdata: Any = importlib.import_module("pyuvdata")
    calibration: Any = pyuvdata.UVCal()
    try:
        calibration.read(str(path))
    except Exception as exc:  # pyuvdata raises many types for a bad file
        raise GainTableError(
            "gain_table_unreadable", f"pyuvdata cannot read {path}: {exc}"
        ) from exc
    if calibration.cal_type != "gain":
        raise GainTableError(
            "gain_table_uvcal_type",
            f"cal_type is {calibration.cal_type!r}; only gain solutions are read",
        )
    if calibration.wide_band:
        raise GainTableError(
            "gain_table_uvcal_type", "a wide-band UVCal has no per-channel gains"
        )
    gains = np.asarray(calibration.gain_array, dtype=np.complex128)
    flags = np.asarray(calibration.flag_array, dtype=bool)
    if calibration.gain_convention == "divide":
        gains = 1.0 / gains
    elif calibration.gain_convention != "multiply":
        raise GainTableError(
            "gain_table_uvcal_type",
            f"unknown gain_convention {calibration.gain_convention!r}",
        )
    # pyuvdata holds the conjugate of RadioSim's internal visibilities, so the
    # internal gain is the conjugate of the file's multiply-convention gain.
    gains = np.conj(gains)
    jones = [int(code) for code in np.asarray(calibration.jones_array).reshape(-1)]
    feed_columns: list[int] = []
    for code in feed_jones:
        if code not in jones:
            raise GainTableError(
                "gain_table_uvcal_jones",
                f"feed_jones names {code}, which the file's jones_array {jones} "
                "does not hold",
            )
        feed_columns.append(jones.index(code))
    time_nodes: tuple[float, ...] | None
    if calibration.time_array is not None:
        times_mjd = (
            np.asarray(calibration.time_array, dtype=np.float64).reshape(-1)
            - _JD_MINUS_MJD
        )
        time_nodes = tuple(float(t) for t in times_mjd)
    elif calibration.time_range is not None:
        ranges = np.asarray(calibration.time_range, dtype=np.float64).reshape(-1, 2)
        if ranges.shape[0] != 1:
            raise GainTableError(
                "gain_table_uvcal_time_range",
                f"the file gives {ranges.shape[0]} solutions as time_range "
                "intervals; only one time_range solution (constant in time) is "
                "read",
            )
        low = float(ranges[0, 0]) - _JD_MINUS_MJD
        high = float(ranges[0, 1]) - _JD_MINUS_MJD
        outside = (run_times_mjd < low - EXACT_TIME_ATOL_DAYS) | (
            run_times_mjd > high + EXACT_TIME_ATOL_DAYS
        )
        if bool(np.any(outside)):
            raise GainTableError(
                "gain_table_extrapolation",
                f"run time {float(run_times_mjd[outside][0])!r} MJD lies outside "
                f"the solution's time_range [{low!r}, {high!r}] MJD; a table is "
                "never extrapolated",
            )
        time_nodes = None
    else:
        raise GainTableError(
            "gain_table_uvcal_type", "the file has neither time_array nor time_range"
        )
    frequencies = tuple(
        float(f) for f in np.asarray(calibration.freq_array).reshape(-1)
    )
    file_antennas = [int(a) for a in np.asarray(calibration.ant_array).reshape(-1)]
    _reject_unused_antennas(file_antennas, antenna_numbers, unused_antennas)
    out: dict[tuple[int | None, int], _FeedGrid] = {}
    for number in antenna_numbers:
        if number not in file_antennas:
            continue
        row = file_antennas.index(number)
        for feed, column in enumerate(feed_columns):
            if bool(flags[row, :, :, column].any()):
                raise GainTableError(
                    "gain_table_uvcal_flagged",
                    f"antenna {number} feed {feed} has flagged gains; RadioSim "
                    "has no rule for a flagged gain",
                )
            grid = gains[row, :, :, column].T  # (n_time, n_freq)
            if time_nodes is None:
                grid = grid[:1, :]
            values = np.array(grid, dtype=np.complex128, copy=True)
            values.setflags(write=False)
            out[(number, feed)] = _FeedGrid(
                times_mjd=time_nodes, frequencies_hz=frequencies, values=values
            )
    return out


def _interpolate_axis(
    values: npt.NDArray[np.complex128],
    nodes: tuple[float, ...] | None,
    samples: npt.NDArray[np.float64],
    *,
    axis_name: str,
    interpolation: Interpolation | None,
    complex_rule: ComplexRule | None,
    label: str,
) -> npt.NDArray[np.complex128]:
    """Return ``values`` resampled along its first axis onto ``samples``."""
    if nodes is None:
        return np.repeat(values[:1], samples.size, axis=0)
    node_array = np.asarray(nodes, dtype=np.float64)
    if axis_name == "time_mjd":
        tolerance = np.full(samples.shape, EXACT_TIME_ATOL_DAYS)
    else:
        tolerance = EXACT_FREQUENCY_RTOL * np.abs(samples)
    if interpolation == "exact":
        out = np.empty((samples.size, *values.shape[1:]), dtype=np.complex128)
        for index, sample in enumerate(samples):
            match = np.flatnonzero(np.abs(node_array - sample) <= tolerance[index])
            if match.size != 1:
                raise GainTableError(
                    "gain_table_sample_missing",
                    f"{label}: no {axis_name} node equals {float(sample)!r} under "
                    "interpolation 'exact'",
                )
            out[index] = values[match[0]]
        return out
    if interpolation != "linear":
        raise GainTableError(
            "gain_table_interpolation",
            f"{label}: the {axis_name} axis needs interpolation 'exact' or 'linear'",
        )
    outside = (samples < node_array[0] - tolerance) | (
        samples > node_array[-1] + tolerance
    )
    if bool(np.any(outside)):
        raise GainTableError(
            "gain_table_extrapolation",
            f"{label}: {axis_name} {float(samples[outside][0])!r} lies outside the "
            f"table [{float(node_array[0])!r}, {float(node_array[-1])!r}]; a table is never "
            "extrapolated",
        )
    clipped = np.clip(samples, node_array[0], node_array[-1])
    if node_array.size == 1:
        return np.repeat(values[:1], samples.size, axis=0)
    upper = np.clip(
        np.searchsorted(node_array, clipped, side="right"), 1, node_array.size - 1
    )
    lower = upper - 1
    span = node_array[upper] - node_array[lower]
    weight = ((clipped - node_array[lower]) / span).reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )
    left = values[lower]
    right = values[upper]
    if complex_rule == "real_imaginary":
        return left + weight * (right - left)
    if complex_rule == "amplitude_phase":
        amplitude = np.abs(left) + weight * (np.abs(right) - np.abs(left))
        step = np.angle(right * np.conj(left))
        phase = np.angle(left) + weight * step
        return np.asarray(amplitude * np.exp(1j * phase), dtype=np.complex128)
    raise GainTableError(
        "gain_table_interpolation",
        f"{label}: linear interpolation needs complex_interpolation",
    )


@dataclass(frozen=True, slots=True)
class ResolvedGainTable:
    """A read gain table, ready to evaluate at any run time and frequency.

    Parameters
    ----------
    grids
        ``(antenna number, feed) -> grid`` for every run antenna and feed,
        already falling back to the file's ``*`` default.
    antenna_numbers
        The run's antenna numbers, in solver row order.
    time_interpolation, frequency_interpolation, complex_interpolation
        The configured rules.
    file_sha256
        SHA-256 of the file's bytes; recorded in provenance in place of the
        path so the fingerprint follows the content and not the location.
    """

    grids: dict[tuple[int, int], _FeedGrid]
    antenna_numbers: tuple[int, ...]
    time_interpolation: Interpolation | None
    frequency_interpolation: Interpolation | None
    complex_interpolation: ComplexRule | None
    file_sha256: str

    @property
    def has_time_axis(self) -> bool:
        return any(grid.times_mjd is not None for grid in self.grids.values())

    @property
    def has_frequency_axis(self) -> bool:
        return any(grid.frequencies_hz is not None for grid in self.grids.values())

    def evaluate(
        self, times_mjd: npt.ArrayLike, frequencies_hz: npt.ArrayLike
    ) -> npt.NDArray[np.complex128]:
        """Return ``T`` as an ``(n_antenna_rows, 2, n_time, n_freq)`` array."""
        times = np.asarray(times_mjd, dtype=np.float64).reshape(-1)
        frequencies = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)
        out = np.empty(
            (len(self.antenna_numbers), 2, times.size, frequencies.size),
            dtype=np.complex128,
        )
        for row, number in enumerate(self.antenna_numbers):
            for feed in (0, 1):
                grid = self.grids[(number, feed)]
                label = f"antenna {number} feed {feed}"
                along_frequency = _interpolate_axis(
                    grid.values.T,
                    grid.frequencies_hz,
                    frequencies,
                    axis_name="frequency_hz",
                    interpolation=self.frequency_interpolation,
                    complex_rule=self.complex_interpolation,
                    label=label,
                ).T  # (n_time_nodes, n_freq)
                out[row, feed] = _interpolate_axis(
                    along_frequency,
                    grid.times_mjd,
                    times,
                    axis_name="time_mjd",
                    interpolation=self.time_interpolation,
                    complex_rule=self.complex_interpolation,
                    label=label,
                )
        return out


def _reject_unused_antennas(
    file_antennas: Sequence[int],
    antenna_numbers: Sequence[int],
    unused_antennas: Literal["ignore", "refuse"],
) -> None:
    """Raise ``gain_table_unused_antenna`` under ``refuse`` for a file antenna the run lacks."""
    if unused_antennas == "ignore":
        return
    run = set(antenna_numbers)
    unused = sorted({int(number) for number in file_antennas} - run)
    if unused:
        raise GainTableError(
            "gain_table_unused_antenna",
            f"the table lists antenna(s) {unused} that the run does not use, and "
            "unused_antennas is 'refuse'; remove those rows or set "
            "unused_antennas: ignore",
        )


def read_gain_table(
    *,
    file_format: Literal["csv", "uvcal"],
    path: Path,
    value_convention: Literal["casa_disk", "pyuvdata"] | None,
    feed_jones: tuple[int, int] | None,
    time_interpolation: Interpolation | None,
    frequency_interpolation: Interpolation | None,
    complex_interpolation: ComplexRule | None,
    antenna_numbers: Sequence[int],
    run_times_mjd: npt.ArrayLike,
    unused_antennas: Literal["ignore", "refuse"],
) -> ResolvedGainTable:
    """Read one gain table and check it against the run's antennas and axes.

    Every run ``(antenna, feed)`` needs a grid, its own or the file's ``*``
    default.  An interpolation choice is required for an axis exactly when some
    grid has explicit nodes on it, and refused otherwise.
    """
    try:
        payload = Path(path).read_bytes()
    except OSError as exc:
        raise GainTableError(
            "gain_table_unreadable", f"cannot read {path}: {exc}"
        ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    numbers = tuple(int(number) for number in antenna_numbers)
    times = np.asarray(run_times_mjd, dtype=np.float64).reshape(-1)
    if file_format == "csv":
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GainTableError(
                "gain_table_unreadable", f"{path} is not UTF-8 text"
            ) from exc
        parsed = _read_csv(text)
        _reject_unused_antennas(
            [number for number, _ in parsed if number is not None],
            numbers,
            unused_antennas,
        )
        if value_convention == "pyuvdata":
            parsed = {
                key: _FeedGrid(
                    times_mjd=grid.times_mjd,
                    frequencies_hz=grid.frequencies_hz,
                    values=_frozen(np.conj(grid.values)),
                )
                for key, grid in parsed.items()
            }
    else:
        assert feed_jones is not None
        parsed = _read_uvcal(
            Path(path),
            feed_jones=feed_jones,
            antenna_numbers=numbers,
            run_times_mjd=times,
            unused_antennas=unused_antennas,
        )
    grids: dict[tuple[int, int], _FeedGrid] = {}
    for number in numbers:
        for feed in (0, 1):
            grid = parsed.get((number, feed), parsed.get((None, feed)))
            if grid is None:
                raise GainTableError(
                    "gain_table_antenna_missing",
                    f"antenna {number} feed {feed} has no row and the file has no "
                    "* default",
                )
            grids[(number, feed)] = grid
    if all(bool(np.all(grid.values == 1.0 + 0.0j)) for grid in grids.values()):
        raise GainTableError(
            "gain_table_identity",
            "every value of the table that the run uses is exactly 1; a table "
            "that cannot change G must be removed",
        )
    for axis, choice, attribute in (
        ("time", time_interpolation, "times_mjd"),
        ("frequency", frequency_interpolation, "frequencies_hz"),
    ):
        explicit = any(getattr(grid, attribute) is not None for grid in grids.values())
        if explicit and choice is None:
            raise GainTableError(
                "gain_table_interpolation_required",
                f"the table has explicit {axis} nodes; set {axis}_interpolation "
                "(exact or linear)",
            )
        if not explicit and choice is not None:
            raise GainTableError(
                "gain_table_interpolation_unused",
                f"the table has no explicit {axis} nodes for this run; remove "
                f"{axis}_interpolation",
            )
    return ResolvedGainTable(
        grids=grids,
        antenna_numbers=numbers,
        time_interpolation=time_interpolation,
        frequency_interpolation=frequency_interpolation,
        complex_interpolation=complex_interpolation,
        file_sha256=digest,
    )


def _frozen(values: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
    array = np.array(values, dtype=np.complex128, copy=True)
    array.setflags(write=False)
    return array
