"""Contracts for the canonical observation time grid."""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.time import Time

from radiosim.core.result import InvalidTimeGridError, TimeGridLimitError
from radiosim.core.time_grid import (
    MAX_TIME_SAMPLES,
    ObservationTimeGrid,
    build_observation_time_grid,
)


def _grid(*, duration: float = 3.0, cadence: float = 1.0) -> ObservationTimeGrid:
    return build_observation_time_grid(
        start_time="2025-01-01T00:00:00",
        duration_seconds=duration,
        cadence_seconds=cadence,
        exposure_rule="full_cadence",
    )


@pytest.mark.parametrize(
    ("duration", "cadence", "expected"),
    [
        (1.0, 1.0, (0.0,)),
        (3.0, 1.0, (0.0, 1.0, 2.0)),
        (2.5, 1.0, (0.0, 1.0, 2.0)),
        (2.2, 1.0, (0.0, 1.0, 2.0)),
        (1.0, 0.4, (0.0, 0.4, 0.8)),
    ],
)
def test_time_grid_uses_half_open_integer_index_centers(
    duration,
    cadence,
    expected,
):
    grid = _grid(duration=duration, cadence=cadence)
    offsets = (grid.as_astropy() - grid.as_astropy()[0]).to_value("s")

    assert type(grid) is ObservationTimeGrid
    assert grid.schema_version == "radiosim.time-grid.v1"
    assert grid.interval_semantics == "half_open_sample_centers"
    assert tuple(offsets) == pytest.approx(expected, abs=2e-9)
    assert tuple(grid.integration_time_seconds) == (cadence,) * len(expected)


def test_time_grid_normalizes_only_values_inside_the_specified_tolerance():
    epsilon = np.finfo(np.float64).eps

    inside = _grid(duration=3.0 * (1.0 + 8.0 * epsilon))
    outside = _grid(duration=3.0 * (1.0 + 64.0 * epsilon))

    assert len(inside) == 3
    assert len(outside) == 4


def test_time_grid_owns_bytes_backed_immutable_coordinates_and_returns_copies():
    grid = _grid()
    for coordinate in (
        grid.utc_jd1,
        grid.utc_jd2,
        grid.integration_time_seconds,
    ):
        assert type(coordinate) is np.ndarray
        assert coordinate.dtype == np.dtype("float64")
        assert coordinate.flags.c_contiguous
        assert coordinate.flags.writeable is False
        with pytest.raises(ValueError):
            coordinate.setflags(write=True)

    jd = grid.to_jd()
    mjd = grid.to_mjd()
    astropy_time = grid.as_astropy()
    jd[0] = 0.0
    mjd[0] = 0.0
    astropy_time[0] = Time("2025-01-02")

    assert grid.to_jd()[0] != 0.0
    assert grid.to_mjd()[0] != 0.0
    assert grid.start_time_iso.startswith("2025-01-01T00:00:00")


def test_time_grid_preserves_two_part_utc_across_a_leap_second():
    grid = build_observation_time_grid(
        start_time="2016-12-31T23:59:59",
        duration_seconds=3.0,
        cadence_seconds=1.0,
        exposure_rule="full_cadence",
    )
    rendered = tuple(grid.as_astropy().isot)

    assert rendered == (
        "2016-12-31T23:59:59.000",
        "2016-12-31T23:59:60.000",
        "2017-01-01T00:00:00.000",
    )
    assert np.array_equal(
        grid.to_jd(),
        np.asarray(grid.as_astropy().jd, dtype=np.float64),
    )
    assert np.any(grid.utc_jd2 != 0.0)


def test_time_grid_rejects_subclasses_and_invalid_inputs():
    with pytest.raises(TypeError, match="factory"):
        ObservationTimeGrid()

    with pytest.raises(TypeError):

        class MutableTimeGrid(ObservationTimeGrid):
            pass

    for field, value in (
        ("duration_seconds", math.nan),
        ("duration_seconds", 0.0),
        ("cadence_seconds", math.inf),
        ("cadence_seconds", 0.0),
    ):
        arguments = {
            "start_time": "2025-01-01",
            "duration_seconds": 1.0,
            "cadence_seconds": 1.0,
            "exposure_rule": "full_cadence",
        }
        arguments[field] = value
        with pytest.raises(InvalidTimeGridError):
            build_observation_time_grid(**arguments)

    with pytest.raises(InvalidTimeGridError):
        build_observation_time_grid(
            start_time="not-a-time",
            duration_seconds=1.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        )


def test_time_grid_checks_the_limit_before_allocation():
    with pytest.raises(TimeGridLimitError) as caught:
        build_observation_time_grid(
            start_time="2025-01-01",
            duration_seconds=float(MAX_TIME_SAMPLES + 1),
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        )

    assert caught.value.requested_count == MAX_TIME_SAMPLES + 1
    assert caught.value.limit == MAX_TIME_SAMPLES


# --- exact start time, exact grid and the exposure rule (queue row 70) -----

from fractions import Fraction  # noqa: E402

from radiosim.core.time_grid import (  # noqa: E402
    canonical_start_time_iso,
    parse_utc_start_time,
)

#: 2025-01-01T00:00:00 UTC as an exact Julian date (no leap second near it).
_JD_2025 = Fraction(2460676) + Fraction(1, 2)


def _exact_jd(grid: ObservationTimeGrid, index: int) -> Fraction:
    return Fraction(float(grid.utc_jd1[index])) + Fraction(float(grid.utc_jd2[index]))


def _correctly_rounded(exact: Fraction) -> Fraction:
    """The nearest two-part double with an integer first part."""
    first = round(exact)
    return Fraction(first) + Fraction(float(exact - first))


@pytest.mark.parametrize(
    "start",
    [
        "2025-01-01T00:00:00.123456",
        "2025-01-01T00:00:00.0000004",
        "2025-01-01T00:00:00.000000000123",
    ],
)
def test_start_time_keeps_every_digit(start):
    grid = build_observation_time_grid(
        start_time=start,
        duration_seconds=1.0,
        cadence_seconds=1.0,
        exposure_rule="full_cadence",
    )
    exact = _JD_2025 + Fraction(start.rsplit(":", 1)[1]) / 86400

    assert grid.start_time_iso == start
    assert _exact_jd(grid, 0) == _correctly_rounded(exact)
    # The two-part double resolves the start to half an ulp of jd2.
    assert abs(_exact_jd(grid, 0) - exact) * 86400 <= Fraction(2.4e-12)


def test_grid_centres_are_correctly_rounded_exact_instants():
    grid = build_observation_time_grid(
        start_time="2025-01-01T00:00:00",
        duration_seconds=86400.0,
        cadence_seconds=10.0,
        exposure_rule="full_cadence",
    )

    assert len(grid) == 8640
    for index in range(len(grid)):
        exact = _JD_2025 + Fraction(10 * index, 86400)
        assert _exact_jd(grid, index) == _correctly_rounded(exact), index
    # Astropy's own normal form, so a round trip through Time keeps the pair.
    assert grid.utc_jd2[0] == 0.5
    assert np.array_equal(grid.as_astropy().jd1, grid.utc_jd1)
    assert np.array_equal(grid.as_astropy().jd2, grid.utc_jd2)


def test_grid_is_exact_across_a_leap_second():
    grid = build_observation_time_grid(
        start_time="2016-12-31T23:59:59.25",
        duration_seconds=2.0,
        cadence_seconds=0.5,
        exposure_rule="full_cadence",
    )
    # 2016-12-31 lasts 86401 SI seconds; ERFA's quasi-JD spreads them over one
    # day, and 2017-01-01 starts at JD 2457754.5.
    last_day = Fraction(2457753) + Fraction(1, 2)
    expected = [
        last_day + Fraction(86399.25) / 86401,
        last_day + Fraction(86399.75) / 86401,
        last_day + Fraction(86400.25) / 86401,
        last_day + Fraction(86400.75) / 86401,
    ]

    assert [_exact_jd(grid, k) for k in range(4)] == [
        _correctly_rounded(value) for value in expected
    ]


@pytest.mark.parametrize(
    ("rule", "widths", "last_offset"),
    [
        ("full_cadence", (1.0, 1.0, 1.0), Fraction(2)),
        ("clip_last", (1.0, 1.0, 0.5), Fraction(7, 4)),
    ],
)
def test_exposure_rule_sizes_and_centres_the_last_sample(rule, widths, last_offset):
    grid = build_observation_time_grid(
        start_time="2025-01-01T00:00:00",
        duration_seconds=2.5,
        cadence_seconds=1.0,
        exposure_rule=rule,
    )

    assert grid.exposure_rule == rule
    assert tuple(grid.integration_time_seconds) == widths
    # The observation is [start - 0.5 s, start + 2.0 s); clip_last ends the last
    # exposure there and centres the sample on what is left, [1.5 s, 2.0 s).
    assert _exact_jd(grid, 2) == _correctly_rounded(_JD_2025 + last_offset / 86400)


def test_exposure_rules_agree_on_a_whole_number_of_cadences():
    grids = [
        build_observation_time_grid(
            start_time="2025-01-01T00:00:00",
            duration_seconds=3.0,
            cadence_seconds=1.0,
            exposure_rule=rule,
        )
        for rule in ("full_cadence", "clip_last")
    ]

    assert np.array_equal(grids[0].utc_jd1, grids[1].utc_jd1)
    assert np.array_equal(grids[0].utc_jd2, grids[1].utc_jd2)
    assert np.array_equal(
        grids[0].integration_time_seconds, grids[1].integration_time_seconds
    )


def test_unknown_exposure_rule_is_rejected():
    with pytest.raises(InvalidTimeGridError, match="exposure_rule"):
        build_observation_time_grid(
            start_time="2025-01-01T00:00:00",
            duration_seconds=2.5,
            cadence_seconds=1.0,
            exposure_rule="minimum",
        )


@pytest.mark.parametrize(
    ("text", "canonical"),
    [
        ("2025-01-01", "2025-01-01T00:00:00.000"),
        ("2025-01-01 06:07", "2025-01-01T06:07:00.000"),
        ("2025-01-02T12:34:56.1234567+05:30", "2025-01-02T07:04:56.1234567"),
        ("2025-01-01T00:10:00-01:00", "2025-01-01T01:10:00.000"),
        ("2025-01-01T00:00:00.5Z", "2025-01-01T00:00:00.500"),
        ("2016-12-31T23:59:60.5", "2016-12-31T23:59:60.500"),
        ("2017-01-01T05:29:60.25+05:30", "2016-12-31T23:59:60.250"),
    ],
)
def test_start_time_spellings_have_one_exact_canonical_form(text, canonical):
    assert canonical_start_time_iso(text) == canonical
    assert parse_utc_start_time(canonical) == parse_utc_start_time(text)


@pytest.mark.parametrize(
    "text",
    ["J2000", "2025:001:00:00:00", "2025-01-01T23:59:60", "2025-01-01T24:00:00"],
)
def test_start_time_outside_the_iso_utc_calendar_is_refused(text):
    with pytest.raises(InvalidTimeGridError):
        parse_utc_start_time(text)
