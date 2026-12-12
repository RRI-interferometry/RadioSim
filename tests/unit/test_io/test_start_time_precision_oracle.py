"""``obs_time.start_time`` keeps the instant the document names.

The oracle is the string itself: the first rime sample must be the named UTC
instant.  It is read through astropy here and compared with the run's own
time grid.  Two-part Julian dates carry it to well under a nanosecond.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from radiosim import Simulator
from tests.fixtures.configs import valid_config_mapping

#: Two-part Julian-date arithmetic is good to about 1e-11 s here.
CLOCK_ATOL_S = 1e-9


class StartRoundedToMillisecond(Exception):
    """The start error is exactly the sub-millisecond part of the string."""


def _start_error_s(tmp_path, start: str) -> float:
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": start,
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    first = simulator._resolved.observation.time_grid.as_astropy()[0]
    return float((first - Time(start, scale="utc")).to_value(u.s))


def test_millisecond_start_is_exact(tmp_path):
    error = _start_error_s(tmp_path, "2025-01-01T00:00:00.123")
    np.testing.assert_allclose(error, 0.0, rtol=0, atol=CLOCK_ATOL_S)


@pytest.mark.xfail(
    strict=True,
    raises=StartRoundedToMillisecond,
    reason=(
        "start_time is silently rounded to the millisecond: "
        "_normalize_start_time (src/radiosim/io/config_resolution.py:1607) "
        "writes the parsed time back with astropy's default three decimals; "
        "measured error -4.56789e-4 s for 00:00:00.123456789, up to 0.5 ms "
        "in general"
    ),
)
def test_nanosecond_start_is_kept(tmp_path):
    error = _start_error_s(tmp_path, "2025-01-01T00:00:00.123456789")
    if abs(error) <= CLOCK_ATOL_S:
        return
    np.testing.assert_allclose(error, -4.56789e-4, rtol=0, atol=CLOCK_ATOL_S)
    raise StartRoundedToMillisecond(f"start error {error:.9e} s")
