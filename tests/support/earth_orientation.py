"""An Earth-orientation use record for results built by hand.

Tests that build a result without running a simulator pass the record of a
recorded read of the pinned table at each sample centre, which is what a plain
``rime`` run reads.
"""

from __future__ import annotations

from typing import Any

from radiosim.core.iers import (
    EarthOrientationReads,
    installed_iers,
    recording_earth_orientation_reads,
)


def centre_record(time_grid: Any) -> dict[str, object]:
    """Return the use record of reads at each sample centre of ``time_grid``."""
    table = installed_iers().table
    reads = EarthOrientationReads()
    with recording_earth_orientation_reads(reads):
        table.ut1_utc(time_grid.utc_jd1, time_grid.utc_jd2)
        table.pm_xy(time_grid.utc_jd1, time_grid.utc_jd2)
    return reads.record()
