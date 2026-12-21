"""Canonical UTC integration coordinates for visibility simulation."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from typing import Final, Literal, Protocol, cast, get_args

import numpy as np
from typing_extensions import override

from radiosim.core.result import InvalidTimeGridError, TimeGridLimitError

MAX_TIME_SAMPLES: Final = 10_000_000

ExposureRule = Literal["full_cadence", "clip_last"]
"""How a UTC-interval grid sizes its last sample.

``full_cadence``
    Every sample is ``cadence_seconds`` wide.  When ``duration_seconds`` is not
    a whole number of cadences, the last sample runs past the end of the
    observation interval.
``clip_last``
    The last sample ends at the end of the observation interval: its width is
    the remaining duration and its centre is the midpoint of that clipped
    exposure.  Every other sample is ``cadence_seconds`` wide.

When ``duration_seconds`` is a whole number of cadences the two readings give
the same grid.
"""

EXPOSURE_RULES: Final[tuple[str, ...]] = get_args(ExposureRule)

#: The exposure rule an m-mode full-sidereal grid records: its centres and
#: widths are mapped from exact-turn exposure edges, not from a cadence.
MMODE_EXPOSURE_RULE: Final = "full_sidereal_exact_turn_edges"

#: Seconds in a UTC day without a leap second.
_DAY_SECONDS: Final = 86400

_ISO_UTC = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"(?:[T ](?P<hour>\d{2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:\.(?P<fraction>\d+))?)?"
    r"(?P<offset>Z|[+-]\d{2}:\d{2})?)?$"
)

START_TIME_FORMAT_GUIDANCE: Final = (
    "start_time must be an ISO-8601 UTC calendar timestamp such as "
    "'2025-01-01T00:00:00.123456789' (a 'T' or a space between date and time; "
    "seconds and any number of fractional digits are optional, and a 'Z' or "
    "'+hh:mm' / '-hh:mm' offset is converted to UTC); it is read exactly, digit "
    "for digit"
)


class _TimeDeltaValue(Protocol):
    def to_value(self, unit: str) -> object: ...


class _TimeValue(Protocol):
    #: Fractional-second digits of the string formats such as ``isot``.
    precision: int

    @property
    def utc(self) -> _TimeValue: ...

    @property
    def jd1(self) -> object: ...

    @property
    def jd2(self) -> object: ...

    @property
    def jd(self) -> object: ...

    @property
    def mjd(self) -> float | np.ndarray: ...

    @property
    def isot(self) -> object: ...

    def __getitem__(self, key: object) -> _TimeValue: ...

    def __add__(self, other: object) -> _TimeValue: ...

    def __sub__(self, other: object) -> _TimeDeltaValue: ...


def _time_constructors() -> tuple[
    Callable[..., _TimeValue],
    Callable[..., object],
]:
    module = import_module("astropy.time")
    time_constructor = cast(
        Callable[..., _TimeValue],
        module.__dict__["Time"],
    )
    delta_constructor = cast(
        Callable[..., object],
        module.__dict__["TimeDelta"],
    )
    return time_constructor, delta_constructor


def _erfa_calendar() -> tuple[
    Callable[[int, int, int], tuple[object, object]],
    Callable[[float, float], tuple[object, object, object, object]],
    Callable[[int, int, int, float], object],
]:
    """Return ERFA's ``cal2jd``, ``jd2cal`` and ``dat`` with declared types."""
    module = import_module("erfa")
    return (
        cast(
            Callable[[int, int, int], tuple[object, object]], module.__dict__["cal2jd"]
        ),
        cast(
            Callable[[float, float], tuple[object, object, object, object]],
            module.__dict__["jd2cal"],
        ),
        cast(Callable[[int, int, int, float], object], module.__dict__["dat"]),
    )


def _as_float(value: object) -> float:
    return float(cast(float, value))


def _immutable_float64(value: object) -> np.ndarray:
    array = np.array(value, dtype=np.float64, order="C", copy=True, subok=False)
    return np.ndarray(array.shape, dtype=array.dtype, buffer=array.tobytes(order="C"))


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ObservationTimeGrid:
    """An exact, immutable, half-open UTC sample-center grid.

    ``start_time_iso`` is the centre of the first sample, spelled with every
    fractional digit of the input.  ``exposure_rule`` names how the last
    sample's width was chosen (see :data:`ExposureRule`), or
    :data:`MMODE_EXPOSURE_RULE` for an m-mode full-sidereal grid.
    """

    schema_version: str
    interval_semantics: str
    start_time_iso: str
    exposure_rule: str
    duration_seconds: float
    cadence_seconds: float
    utc_jd1: np.ndarray
    utc_jd2: np.ndarray
    integration_time_seconds: np.ndarray

    def __init__(self) -> None:
        raise TypeError(
            "ObservationTimeGrid must be built by build_observation_time_grid factory"
        )

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ObservationTimeGrid cannot be subclassed")

    def __len__(self) -> int:
        return int(self.utc_jd1.shape[0])

    @override
    def __eq__(self, other: object) -> bool:
        if type(other) is not ObservationTimeGrid:
            return False
        other_grid = other
        return bool(
            self.schema_version == other_grid.schema_version
            and self.interval_semantics == other_grid.interval_semantics
            and self.start_time_iso == other_grid.start_time_iso
            and self.exposure_rule == other_grid.exposure_rule
            and self.duration_seconds == other_grid.duration_seconds
            and self.cadence_seconds == other_grid.cadence_seconds
            and np.array_equal(self.utc_jd1, other_grid.utc_jd1)
            and np.array_equal(self.utc_jd2, other_grid.utc_jd2)
            and np.array_equal(
                self.integration_time_seconds,
                other_grid.integration_time_seconds,
            )
        )

    @override
    def __hash__(self) -> int:
        raise TypeError("ObservationTimeGrid is unhashable")

    def as_astropy(self) -> _TimeValue:
        """Return a newly owned Astropy UTC coordinate."""
        time_constructor, _ = _time_constructors()
        return time_constructor(
            np.array(self.utc_jd1, copy=True),
            np.array(self.utc_jd2, copy=True),
            format="jd",
            scale="utc",
        )

    def to_jd(self) -> np.ndarray:
        """Return newly owned one-part UTC Julian dates."""
        return np.array(self.as_astropy().jd, dtype=np.float64, copy=True)

    def to_mjd(self) -> np.ndarray:
        """Return newly owned UTC modified Julian dates."""
        return np.array(self.as_astropy().mjd, dtype=np.float64, copy=True)


def build_mmode_observation_time_grid(
    *,
    start_time_iso: str,
    utc_jd1: np.ndarray,
    utc_jd2: np.ndarray,
    integration_time_seconds: np.ndarray,
    duration_seconds: float,
    cadence_seconds: float,
) -> ObservationTimeGrid:
    """Publish an m-mode full-sidereal cycle as the canonical UTC sample grid.

    The exact turn coordinate is authoritative and UTC an *output and provenance* coordinate: the
    centres, exposure boundaries and horizon cuts are all mapped from exact
    turns, and the resulting values are then converted to two-part UTC for the
    existing results and writers.  This factory publishes exactly those already
    mapped values; it does not re-derive a cadence, and it never regenerates a
    turn from ``k``, a width or an adjacent edge.

    Parameters
    ----------
    start_time_iso : str
        The canonical UTC anchor spelling.
    utc_jd1, utc_jd2 : ndarray
        The two-part UTC sample centres mapped from the retained exact turns.
    integration_time_seconds : ndarray
        Each sample's SI-second width, derived from its exact exposure edges.
    duration_seconds, cadence_seconds : float
        The retained cycle span and mean sample separation, recorded for the
        existing provenance surface only.
    """
    if type(start_time_iso) is not str or not start_time_iso.strip():
        raise InvalidTimeGridError("start_time must be a nonblank string")
    first = np.asarray(utc_jd1, dtype=np.float64)
    second = np.asarray(utc_jd2, dtype=np.float64)
    widths = np.asarray(integration_time_seconds, dtype=np.float64)
    count = int(first.shape[0])
    if (
        first.ndim != 1
        or second.shape != first.shape
        or widths.shape != first.shape
        or count == 0
    ):
        raise InvalidTimeGridError("m-mode UTC coordinates are invalid")
    if count > MAX_TIME_SAMPLES:
        raise TimeGridLimitError(requested_count=count, limit=MAX_TIME_SAMPLES)
    if (
        not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
        or not np.all(np.isfinite(widths))
        or not np.all(widths > 0.0)
    ):
        raise InvalidTimeGridError("m-mode UTC coordinates are invalid")
    duration = _positive_finite(duration_seconds, field_name="duration_seconds")
    cadence = _positive_finite(cadence_seconds, field_name="cadence_seconds")

    result = object.__new__(ObservationTimeGrid)
    object.__setattr__(result, "schema_version", "radiosim.time-grid.v1")
    object.__setattr__(result, "interval_semantics", "half_open_sample_centers")
    object.__setattr__(result, "start_time_iso", start_time_iso.strip())
    object.__setattr__(result, "exposure_rule", MMODE_EXPOSURE_RULE)
    object.__setattr__(result, "duration_seconds", duration)
    object.__setattr__(result, "cadence_seconds", cadence)
    object.__setattr__(result, "utc_jd1", _immutable_float64(first))
    object.__setattr__(result, "utc_jd2", _immutable_float64(second))
    object.__setattr__(result, "integration_time_seconds", _immutable_float64(widths))
    return result


def _positive_finite(value: object, *, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise InvalidTimeGridError(f"{field_name} must be a positive finite number")
    try:
        normalized = float(cast(float | int | str, value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidTimeGridError(
            f"{field_name} must be a positive finite number"
        ) from exc
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise InvalidTimeGridError(f"{field_name} must be a positive finite number")
    return normalized


@dataclass(frozen=True, slots=True)
class UtcInstant:
    """One exact UTC instant: an MJD day number and exact seconds into that day.

    ``seconds_of_day`` is a :class:`~fractions.Fraction` and may reach 86400 on
    a day that ends with a positive leap second (``23:59:60``).
    """

    mjd_day: int
    seconds_of_day: Fraction
    iso: str


def parse_utc_start_time(value: str) -> UtcInstant:
    """Parse an ISO-8601 UTC calendar timestamp exactly.

    The seconds are read as an exact decimal, so no digit of the input is lost;
    an offset (``Z``, ``+hh:mm``, ``-hh:mm``) is removed exactly.  The returned
    ``iso`` is the canonical UTC spelling: ``YYYY-MM-DDThh:mm:ss`` followed by
    every fractional digit of the input with trailing zeros removed, padded to
    at least three digits.
    """
    if type(value) is not str or not value.strip():
        raise InvalidTimeGridError("start_time must be a nonblank string")
    text = value.strip()
    match = _ISO_UTC.match(text)
    if match is None:
        raise InvalidTimeGridError(START_TIME_FORMAT_GUIDANCE)
    year, month, day = (int(match[name]) for name in ("year", "month", "day"))
    hour = int(match["hour"] or 0)
    minute = int(match["minute"] or 0)
    second = int(match["second"] or 0)
    digits = (match["fraction"] or "").rstrip("0")
    offset_text = match["offset"]
    offset_seconds = 0
    if offset_text is not None and offset_text != "Z":
        offset_hours, offset_minutes = int(offset_text[1:3]), int(offset_text[4:6])
        if offset_hours > 23 or offset_minutes > 59:
            raise InvalidTimeGridError(f"start_time {text!r} has an invalid offset")
        offset_seconds = (1 if offset_text[0] == "+" else -1) * (
            3600 * offset_hours + 60 * offset_minutes
        )
    cal2jd, jd2cal, _ = _erfa_calendar()
    try:
        mjd_zero, mjd_day_float = cal2jd(year, month, day)
    except Exception as exc:
        raise InvalidTimeGridError(
            f"start_time {text!r} is not a valid calendar date"
        ) from exc
    mjd_day = round(_as_float(mjd_zero) + _as_float(mjd_day_float) - 2400000.5)
    if hour > 23 or minute > 59 or second > 60:
        raise InvalidTimeGridError(f"start_time {text!r} is not a valid time of day")
    fraction = Fraction(int(digits), 10 ** len(digits)) if digits else Fraction(0)
    # A leap second is labelled second 60 of the minute: read it as second 59
    # plus one, and accept it only when that 59 is 23:59:59 UTC of a day that
    # ends with a leap second.
    label = 59 if second == 60 else second
    whole_seconds = hour * 3600 + minute * 60 + label - offset_seconds
    mjd_day += whole_seconds // _DAY_SECONDS
    whole_seconds %= _DAY_SECONDS
    if second == 60:
        if (
            whole_seconds != _DAY_SECONDS - 1
            or _day_length_seconds(mjd_day) == _DAY_SECONDS
        ):
            raise InvalidTimeGridError(
                f"start_time {text!r} names a second that UTC does not have"
            )
        whole_seconds = _DAY_SECONDS
    seconds_of_day = Fraction(whole_seconds) + fraction
    whole = int(seconds_of_day)
    if whole >= _DAY_SECONDS:
        utc_hour, utc_minute, utc_second = 23, 59, 60 + whole - _DAY_SECONDS
    else:
        utc_hour, remainder = divmod(whole, 3600)
        utc_minute, utc_second = divmod(remainder, 60)
    utc_year, utc_month, utc_day, _ = jd2cal(2400000.5, float(mjd_day))
    iso = (
        f"{round(_as_float(utc_year)):04d}-{round(_as_float(utc_month)):02d}"
        f"-{round(_as_float(utc_day)):02d}"
        f"T{utc_hour:02d}:{utc_minute:02d}:{utc_second:02d}.{digits.ljust(3, '0')}"
    )
    return UtcInstant(mjd_day=mjd_day, seconds_of_day=seconds_of_day, iso=iso)


def canonical_start_time_iso(value: str) -> str:
    """Return the exact canonical spelling of an ISO-8601 UTC start time."""
    return parse_utc_start_time(value).iso


def _tai_minus_utc(mjd_day: int) -> int:
    """Return TAI-UTC in whole seconds at 0h UTC of ``mjd_day``.

    UTC has whole-second TAI-UTC offsets from 1972-01-01 on; an earlier day,
    whose offset drifts continuously, is refused.
    """
    from radiosim.core.iers import pinned_earth_orientation

    _, jd2cal, dat = _erfa_calendar()
    # ERFA's leap-second list is the one astropy installs on its first UTC
    # conversion; the pinned context makes that one-time check offline.
    with pinned_earth_orientation():
        year, month, day, _ = jd2cal(2400000.5, float(mjd_day))
        offset = _as_float(
            dat(
                round(_as_float(year)),
                round(_as_float(month)),
                round(_as_float(day)),
                0.0,
            )
        )
    whole = round(offset)
    if offset != whole:
        raise InvalidTimeGridError(
            "UTC before 1972-01-01 has no whole-second TAI-UTC offset; the "
            "exact time grid starts at 1972-01-01 (the pinned Earth-orientation "
            "table starts later still)"
        )
    return int(whole)


def _day_length_seconds(mjd_day: int) -> int:
    """Return the SI length of a UTC day, leap second included."""
    return _DAY_SECONDS + _tai_minus_utc(mjd_day + 1) - _tai_minus_utc(mjd_day)


class _ExactUtcTimeline:
    """Exact integer TAI ticks since MJD 0, and their conversion to UTC quasi-JD.

    One tick is ``1 / ticks_per_second`` SI second.  A UTC day ``d`` starts at
    tick ``(86400 d + (TAI-UTC)(d)) * ticks_per_second``; ERFA's quasi-JD
    spreads that day's SI length (86401 s on a leap-second day) over one unit
    of Julian date, which is the representation astropy uses for UTC.
    """

    def __init__(self, ticks_per_second: int) -> None:
        self.ticks_per_second = ticks_per_second
        self._offsets: dict[int, int] = {}

    def _offset(self, mjd_day: int) -> int:
        if mjd_day not in self._offsets:
            self._offsets[mjd_day] = _tai_minus_utc(mjd_day)
        return self._offsets[mjd_day]

    def day_start(self, mjd_day: int) -> int:
        return (_DAY_SECONDS * mjd_day + self._offset(mjd_day)) * self.ticks_per_second

    def ticks(self, instant: UtcInstant) -> int:
        exact = instant.seconds_of_day * self.ticks_per_second
        if exact.denominator != 1:
            raise ValueError("tick unit does not divide the instant")
        return self.day_start(instant.mjd_day) + int(exact)

    def two_part_jd(self, ticks: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return the correctly rounded two-part UTC JD of nondecreasing ticks."""
        count = len(ticks)
        jd1 = np.empty(count, dtype=np.float64)
        jd2 = np.empty(count, dtype=np.float64)
        if count == 0:
            return jd1, jd2
        unit = self.ticks_per_second
        day = (ticks[0] // unit) // _DAY_SECONDS - 1
        while self.day_start(day + 1) <= ticks[0]:
            day += 1
        start = self.day_start(day)
        end = self.day_start(day + 1)
        for index, tick in enumerate(ticks):
            while tick >= end:
                day += 1
                start, end = end, self.day_start(day + 1)
            span = end - start
            # JD = day + 2400000.5 + (tick - start) / span.  With jd1 the
            # integer day + 2400001, jd2 = (2 (tick - start) - span) / (2 span),
            # one exact rational that Python's integer true division rounds
            # correctly.
            first = float(day + 2400001)
            second = (2 * (tick - start) - span) / (2 * span)
            if second == -0.5:
                # Astropy's normal form keeps jd2 in (-0.5, 0.5].
                first -= 1.0
                second = 0.5
            jd1[index] = first
            jd2[index] = second
        return jd1, jd2


def build_observation_time_grid(
    *,
    start_time: str,
    duration_seconds: float,
    cadence_seconds: float,
    exposure_rule: str,
) -> ObservationTimeGrid:
    """Build the canonical half-open observation sample grid.

    ``start_time`` is the centre of the first sample and is read exactly.  The
    observation interval is ``[start - cadence/2, start - cadence/2 + duration)``
    and holds ``ceil(duration / cadence)`` samples (a quotient within 32 ulp of
    an integer counts as that integer).  Sample ``k`` is centred ``k * cadence``
    after ``start_time``; ``exposure_rule`` decides the last sample (see
    :data:`ExposureRule`).

    Every centre is the exact instant -- the decimal start plus exact multiples
    of the binary cadence, carried through any leap second on an exact TAI
    timeline -- rounded once to the nearest two-part double, ``jd1`` an integer
    and ``jd2`` in ``(-0.5, 0.5]``.
    """
    anchor = parse_utc_start_time(start_time)
    duration = _positive_finite(duration_seconds, field_name="duration_seconds")
    cadence = _positive_finite(cadence_seconds, field_name="cadence_seconds")
    if exposure_rule not in EXPOSURE_RULES:
        raise InvalidTimeGridError(
            f"exposure_rule must be one of {', '.join(EXPOSURE_RULES)}"
        )
    if cadence > duration:
        raise InvalidTimeGridError("cadence_seconds must not exceed duration_seconds")

    quotient = duration / cadence
    if not math.isfinite(quotient):
        raise InvalidTimeGridError("time sample count is not finite")
    nearest = round(quotient)
    tolerance = 32.0 * np.finfo(np.float64).eps * max(1.0, abs(quotient))
    whole = abs(quotient - nearest) <= tolerance
    normalized_quotient = float(nearest) if whole else quotient
    count = math.ceil(normalized_quotient)
    if count > MAX_TIME_SAMPLES:
        raise TimeGridLimitError(
            requested_count=count,
            limit=MAX_TIME_SAMPLES,
        )

    exact_cadence = Fraction(cadence)
    exact_duration = Fraction(duration)
    ticks_per_second = 2 * math.lcm(
        anchor.seconds_of_day.denominator,
        exact_cadence.denominator,
        exact_duration.denominator,
    )
    timeline = _ExactUtcTimeline(ticks_per_second)
    widths = np.full(count, cadence, dtype=np.float64)
    try:
        origin = timeline.ticks(anchor)
        step = int(exact_cadence * ticks_per_second)
        centers = [origin + index * step for index in range(count)]
        if exposure_rule == "clip_last" and not whole:
            # The last exposure runs from its full-cadence lower edge to the
            # end of the observation interval, start - cadence/2 + duration.
            remaining = exact_duration - (count - 1) * exact_cadence
            half_step = step // 2
            lower = origin + (count - 1) * step - half_step
            centers[-1] = lower + int(remaining * ticks_per_second) // 2
            widths[-1] = float(remaining)
        jd1, jd2 = timeline.two_part_jd(centers)
    except InvalidTimeGridError:
        raise
    except Exception as exc:
        raise InvalidTimeGridError("could not construct the UTC time grid") from exc
    if (
        not np.all(np.isfinite(jd1))
        or not np.all(np.isfinite(jd2))
        or not np.all(widths > 0.0)
    ):
        raise InvalidTimeGridError("could not construct the UTC time grid")

    result = object.__new__(ObservationTimeGrid)
    object.__setattr__(result, "schema_version", "radiosim.time-grid.v1")
    object.__setattr__(
        result,
        "interval_semantics",
        "half_open_sample_centers",
    )
    object.__setattr__(result, "start_time_iso", anchor.iso)
    object.__setattr__(result, "exposure_rule", exposure_rule)
    object.__setattr__(result, "duration_seconds", duration)
    object.__setattr__(result, "cadence_seconds", cadence)
    object.__setattr__(result, "utc_jd1", _immutable_float64(jd1))
    object.__setattr__(result, "utc_jd2", _immutable_float64(jd2))
    object.__setattr__(
        result,
        "integration_time_seconds",
        _immutable_float64(widths),
    )
    return result
