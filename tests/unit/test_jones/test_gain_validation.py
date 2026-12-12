"""Queue row 59: a G amplitude factor never reaches zero; time models use two-part time.

Each refusal here was accepted before row 59 (reproduced on ``be386f8``): a
zero or negative ``1 + amplitude_error``, a time model that passes through
zero, a negative elevation gain, a scatter or fluctuation draw below ``-1``.
The time-model test fails on ``be386f8`` because ``dt`` came from a one-part
float MJD difference (``s(1 s) = 2.00000023`` for ``rate_per_hour = 3600``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.io.config_resolution import ConfigSchemaError
from tests.unit.test_core.test_jones_resolution import resolve_for

#: Two samples, one second apart: ``t0`` and ``t0 + 1 s``.
_TWO_SECONDS: dict[str, Any] = {
    "obs_time": {
        "start_time": "2025-01-01T00:00:00",
        "duration_seconds": 2.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
}


def _g(resolved):
    return next(term for term in resolved.chain_terms if term.name == "G")


@pytest.mark.parametrize("amplitude_error", [-1.0, -1.5])
def test_an_amplitude_error_at_or_below_minus_one_is_refused(
    tmp_path, amplitude_error
) -> None:
    with pytest.raises(ConfigSchemaError, match="greater than -1"):
        resolve_for(tmp_path, {"G": {"amplitude_error": amplitude_error}})


def test_a_per_feed_amplitude_error_of_minus_one_is_refused(tmp_path) -> None:
    with pytest.raises(ConfigSchemaError, match="greater than -1"):
        resolve_for(
            tmp_path,
            {
                "G": {
                    "per_antenna": [{"antenna": 0, "feed": 1, "amplitude_error": -1.0}]
                }
            },
        )


def test_an_amplitude_error_just_above_minus_one_is_accepted(tmp_path) -> None:
    resolved = resolve_for(tmp_path, {"G": {"amplitude_error": -0.999}})
    gains = _g(resolved).gains_at_time(60676.0)
    assert np.all(gains.real > 0.0)


def test_a_linear_drift_that_reaches_zero_inside_the_run_is_refused(
    tmp_path,
) -> None:
    """``1 - h / 0.1875`` is zero 675 s after ``t0``, the last sample.

    675 s is 2**-7 day, so both sample dates and their difference are exact in
    float64 and the factor is exactly zero.  One second, which is not exact,
    left ``1 - 3600 h`` at a few 1e-12 of either sign by the rounding of the date.
    """
    with pytest.raises(InvalidJonesConfigError, match=r"jones\.G\.time_model"):
        resolve_for(
            tmp_path,
            {
                "G": {
                    "time_model": {
                        "kind": "linear_drift",
                        "rate_per_hour": -1.0 / 0.1875,
                    }
                }
            },
            obs_time={
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 1350.0,
                "time_step_seconds": 675.0,
                "exposure_rule": "full_cadence",
            },
        )


def test_a_sinusoid_that_crosses_zero_between_samples_is_refused(tmp_path) -> None:
    """Both samples positive, the minimum ``1 - 1.5`` between them.

    Period 1.8 s and phase 3.6 rad: the phase runs from 3.6 to 3.6 + 2 pi/1.8
    = 7.09 rad over the one-second run, through 3 pi / 2.
    """
    model = {
        "kind": "sinusoidal",
        "depth": 1.5,
        "period_hours": 0.0005,
        "phase_rad": 3.6,
    }
    end = 3.6 + 2.0 * math.pi / 1.8
    assert 1.0 + 1.5 * math.sin(3.6) > 0.0
    assert 1.0 + 1.5 * math.sin(end) > 0.0
    assert 3.6 < 1.5 * math.pi < end
    with pytest.raises(
        InvalidJonesConfigError, match=r"the time_model of antenna 1 feed 0"
    ):
        resolve_for(
            tmp_path,
            {"G": {"per_antenna": [{"antenna": 1, "feed": 0, "time_model": model}]}},
            **_TWO_SECONDS,
        )


def test_a_sinusoid_that_stays_positive_over_the_run_is_accepted(tmp_path) -> None:
    """Depth 1.5 is allowed when the run never reaches the trough (phase 0..3.49)."""
    model = {"kind": "sinusoidal", "depth": 1.5, "period_hours": 0.0005}
    resolved = resolve_for(tmp_path, {"G": {"time_model": model}}, **_TWO_SECONDS)
    assert _g(resolved).is_time_dependent


def test_a_negative_elevation_gain_is_refused(tmp_path) -> None:
    with pytest.raises(InvalidJonesConfigError, match="elevation_curve evaluates"):
        resolve_for(tmp_path, {"G": {"elevation_curve": [-0.5]}})


def test_a_scatter_draw_below_minus_one_is_refused(tmp_path) -> None:
    """Seed 3 with ``amplitude_sigma: 2`` draws ``1 + a = -1.885`` for antenna 1 feed 1."""
    with pytest.raises(
        InvalidJonesConfigError, match=r"antenna 1 feed 1 .*jones\.G\.scatter draw"
    ):
        resolve_for(tmp_path, {"G": {"scatter": {"seed": 3, "amplitude_sigma": 2.0}}})


def test_a_fluctuation_sample_below_minus_one_is_refused(tmp_path) -> None:
    block = {
        "kind": "squared_exponential",
        "seed": 0,
        "correlation_time_hours": 1.0,
        "amplitude_sigma": 1.0,
    }
    with pytest.raises(InvalidJonesConfigError, match=r"jones\.G\.fluctuation gives"):
        resolve_for(tmp_path, {"G": {"fluctuation": block}}, **_TWO_SECONDS)
    accepted = resolve_for(
        tmp_path, {"G": {"fluctuation": {**block, "seed": 2}}}, **_TWO_SECONDS
    )
    grid = _g(accepted).fluctuation_amplitude_grid
    assert grid is not None
    assert np.all(grid > 0.0)


def test_a_time_model_reads_elapsed_time_from_the_two_part_julian_date(
    tmp_path,
) -> None:
    """``1 + 3600 * (1 s in hours)`` is 2; the one-part MJD form gave 2.00000023.

    Measured with the two-part form on this grid: ``2 + 1.8e-12``, the
    grid's own rounding of ``jd2`` (1.8 picoseconds); the bound is 1e-9.
    """
    resolved = resolve_for(
        tmp_path,
        {"G": {"time_model": {"kind": "linear_drift", "rate_per_hour": 3600.0}}},
        **_TWO_SECONDS,
    )
    gain = _g(resolved)
    from tests.unit.test_core.test_jones_resolution import simulator_for

    simulator = simulator_for(tmp_path, None, **_TWO_SECONDS)
    times = np.asarray(
        simulator._resolved.observation.time_grid.as_astropy().mjd, dtype=np.float64
    )
    gains = gain.gains_at_time(float(times[1]))
    assert np.all(np.abs(gains - 2.0) < 1e-9)
    np.testing.assert_array_equal(gain.gains_at_time(float(times[0])), 1.0 + 0.0j)
