"""``obs_time.start_time`` keeps the instant the document names.

The oracle is the string itself: the first rime sample must be the named UTC
instant.  It is read through astropy here and compared with the run's own
time grid.  Two-part Julian dates carry it to well under a nanosecond.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.time import Time

from radiosim import Simulator
from tests.fixtures.configs import valid_config_mapping

#: Two-part Julian-date arithmetic is good to about 1e-11 s here.
CLOCK_ATOL_S = 1e-9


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


def test_nanosecond_start_is_kept(tmp_path):
    """The document's nanoseconds survive; rounding to 1 ms left -4.56789e-4 s."""
    error = _start_error_s(tmp_path, "2025-01-01T00:00:00.123456789")
    np.testing.assert_allclose(error, 0.0, rtol=0, atol=CLOCK_ATOL_S)
