"""The Earth-orientation use record a ``rime`` run gives a time grid.

Tests that build a result by hand pass the record ``RIMESimulator`` would
report: the pinned table's rows read at each sample centre.
"""

from __future__ import annotations

from typing import Any

from radiosim.core.iers import earth_orientation_use


def centre_record(time_grid: Any) -> dict[str, object]:
    """Return the use record of reads at each sample centre of ``time_grid``."""
    centres = (time_grid.utc_jd1, time_grid.utc_jd2)
    return earth_orientation_use(centres, centres, instants="sample_centres")
