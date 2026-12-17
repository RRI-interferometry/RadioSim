"""Whether a result used predicted Earth-orientation values.

The pinned IERS table (``finals2000A.all``) holds measured Bulletin A rows and,
after them, Bulletin A predictions, flagged per quantity: ``UT1Flag`` for
UT1-UTC and ``PolPMFlag`` for polar motion.  A run inside the predicted part is
accepted, and its result says so (:func:`radiosim.core.iers.earth_orientation_use`).

The oracle is astropy's own status (``FROM_IERS_A_PREDICTION`` from
``IERS.ut1_utc`` and ``IERS.pm_xy``), which reads each flag column through its
own code.  It differs from the record at one instant only: exactly on the last
measured row, where the row above takes zero weight and astropy still reports
its flag.

Every date here is derived from the installed table's own boundary, so the tests
follow a table update.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.time import Time
from astropy.utils import iers as astropy_iers

from radiosim import Simulator
from radiosim.core.iers import earth_orientation_use, installed_iers
from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5
from radiosim.io.summary_json import write_result_summary_json
from radiosim.simulator.mmode import exposure_earth_orientation
from tests.unit.test_core import test_mmode_receptor_frames as frames
from tests.unit.test_core.test_result import _mapping

PREDICTION = int(astropy_iers.FROM_IERS_A_PREDICTION)
QUANTITIES = ("ut1_utc", "polar_motion")
#: The smallest m-mode grid the fixture's ``mmax`` admits.
SAMPLES = 49


def _plain(record: Any) -> Any:
    """The record as plain JSON values."""
    if hasattr(record, "items"):
        return {str(key): _plain(value) for key, value in record.items()}
    if isinstance(record, (list, tuple)):
        return [_plain(value) for value in record]
    return record


def _last_measured_mjd(table: Any, column: str) -> float:
    flags = np.asarray(table[column]).astype(str)
    first_predicted = int(np.flatnonzero(flags == "P")[0])
    return float(np.asarray(table["MJD"].value)[first_predicted - 1])


def _times(mjd: np.ndarray) -> Time:
    return Time(np.asarray(mjd, dtype=np.float64), format="mjd", scale="utc")


def _astropy_predicted(table: Any, times: Time) -> dict[str, np.ndarray]:
    _, ut1_status = table.ut1_utc(times.jd1, times.jd2, return_status=True)
    _, _, pm_status = table.pm_xy(times.jd1, times.jd2, return_status=True)
    return {
        "ut1_utc": np.atleast_1d(ut1_status) == PREDICTION,
        "polar_motion": np.atleast_1d(pm_status) == PREDICTION,
    }


def _record(table: Any, times: Time) -> dict[str, Any]:
    pair = (times.jd1, times.jd2)
    return earth_orientation_use(pair, pair, instants="sample_centres", table=table)


def _check_against_oracle(record: Any, expected: dict[str, np.ndarray]) -> None:
    for quantity in QUANTITIES:
        flags = expected[quantity]
        entry = record[quantity]
        assert entry["predicted"] is bool(flags.any())
        assert entry["predicted_sample_count"] == int(flags.sum())
        assert entry["first_predicted_sample"] == (
            int(np.flatnonzero(flags)[0]) if flags.any() else None
        )


# --- the classification --------------------------------------------------------------


def test_each_flag_column_is_read_on_its_own() -> None:
    """A table whose polar motion turns predicted 20 days before UT1-UTC.

    The pinned table switches both columns on the same row, so this copy moves
    the polar-motion boundary: a run between the two boundaries used predicted
    polar motion and measured UT1-UTC.
    """
    table = installed_iers().table.copy()
    ut1_boundary = _last_measured_mjd(table, "UT1Flag")
    rows = np.asarray(table["MJD"].value)
    moved = (rows > ut1_boundary - 20.0) & (rows <= ut1_boundary)
    table["PolPMFlag"][moved] = "P"
    assert _last_measured_mjd(table, "PolPMFlag") == ut1_boundary - 20.0

    cases = {
        "final": (ut1_boundary - 25.5, (False, False)),
        "polar_motion_only": (ut1_boundary - 10.5, (False, True)),
        "both": (ut1_boundary + 10.5, (True, True)),
    }
    for start, (ut1_expected, pm_expected) in cases.values():
        times = _times(start + np.arange(4) / 24.0)
        record = _record(table, times)
        expected = _astropy_predicted(table, times)
        assert bool(expected["ut1_utc"].any()) is ut1_expected
        assert bool(expected["polar_motion"].any()) is pm_expected
        _check_against_oracle(record, expected)
    straddle = _times(ut1_boundary - 20.0 + (np.arange(6) - 2.5) / 24.0)
    _check_against_oracle(_record(table, straddle), _astropy_predicted(table, straddle))
    assert _record(table, straddle)["polar_motion"]["first_predicted_sample"] == 3
    assert not _record(table, straddle)["ut1_utc"]["predicted"]


def test_the_last_measured_row_is_the_one_instant_astropy_calls_predicted() -> None:
    """Exactly on the last measured row the predicted row above weighs zero."""
    table = installed_iers().table
    boundary = _last_measured_mjd(table, "UT1Flag")
    on_row = _times(np.array([boundary]))
    after = _times(np.array([boundary + 1.0 / 86400.0]))
    for quantity in QUANTITIES:
        assert not _record(table, on_row)[quantity]["predicted"]
        assert _astropy_predicted(table, on_row)[quantity][0]
        assert _record(table, after)[quantity]["predicted"]
        assert _astropy_predicted(table, after)[quantity][0]
        assert _record(table, on_row)[quantity]["last_unpredicted_row_mjd"] == boundary


def test_an_exposure_is_predicted_when_its_span_reaches_a_predicted_row() -> None:
    table = installed_iers().table
    boundary = _last_measured_mjd(table, "UT1Flag")
    lower = _times(np.array([boundary - 2.0 / 24.0, boundary - 1.0 / 24.0]))
    upper = _times(np.array([boundary, boundary + 1.0 / 24.0]))
    record = earth_orientation_use(
        (lower.jd1, lower.jd2),
        (upper.jd1, upper.jd2),
        instants="exposure_intervals",
        table=table,
    )
    for quantity in QUANTITIES:
        assert record[quantity]["predicted_sample_count"] == 1
        assert record[quantity]["first_predicted_sample"] == 1
        assert record[quantity]["row_kinds"] == [
            "bulletin_a_measured",
            "bulletin_a_predicted",
        ]


# --- rime, through the public path ---------------------------------------------------


def _iso(mjd: float) -> str:
    return str(Time(mjd, format="mjd", scale="utc").isot)


def _rime_cases() -> dict[str, float]:
    boundary = _last_measured_mjd(installed_iers().table, "UT1Flag")
    return {
        "final": boundary - 30.0,
        "predicted": boundary + 30.0,
        # Four hourly samples: two before the boundary, two after it.
        "straddle": boundary - 1.5 / 24.0,
    }


@pytest.mark.parametrize("case", ["final", "predicted", "straddle"])
def test_a_rime_result_states_its_predicted_samples(tmp_path: Path, case: str) -> None:
    mapping = _mapping(tmp_path)
    mapping["obs_time"] = {
        "start_time": _iso(_rime_cases()[case]),
        "duration_seconds": 4 * 3600.0,
        "time_step_seconds": 3600.0,
        "exposure_rule": "full_cadence",
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    result = simulator.run(progress=False)
    grid = result.time_grid
    centres = Time(grid.utc_jd1, grid.utc_jd2, format="jd", scale="utc")
    expected = _astropy_predicted(installed_iers().table, centres)
    record = result.earth_orientation
    assert record["instants"] == "sample_centres"
    assert record["sample_count"] == len(grid) == 4
    _check_against_oracle(record, expected)
    counts = {"final": 0, "predicted": 4, "straddle": 2}[case]
    for quantity in QUANTITIES:
        assert record[quantity]["predicted_sample_count"] == counts

    loaded = load_result_hdf5(write_result_hdf5(result, tmp_path / "result.h5"))
    assert loaded.earth_orientation == record
    assert loaded.provenance_sha256 == result.provenance_sha256
    summary = write_result_summary_json(result, tmp_path / "summary", overwrite=False)
    document = json.loads(summary.read_text(encoding="utf-8"))
    assert document["earth_orientation"] == _plain(record)


def test_the_record_moves_only_the_provenance_fingerprint(tmp_path: Path) -> None:
    """The record is derived from the table and the sample instants, both in
    ``scientific_sha256`` already; an edited record breaks only provenance."""
    from radiosim.core.result import InvalidResultError, build_loaded_simulation_result
    from tests.unit.test_core.test_result import _loaded_result_arguments

    mapping = _mapping(tmp_path)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    result = simulator.run(progress=False)
    arguments = _loaded_result_arguments(result)
    forged = _plain(result.earth_orientation)
    forged["ut1_utc"]["predicted"] = True
    forged["ut1_utc"]["predicted_sample_count"] = 1
    forged["ut1_utc"]["first_predicted_sample"] = 0
    forged["ut1_utc"]["row_kinds"] = sorted(
        {*forged["ut1_utc"]["row_kinds"], "bulletin_a_predicted"}
    )
    arguments["earth_orientation"] = forged
    with pytest.raises(InvalidResultError, match="provenance fingerprint"):
        build_loaded_simulation_result(**arguments)


# --- m-mode --------------------------------------------------------------------------


def _mmode_request(root: Path, start_mjd: float) -> Any:
    mapping = frames.mmode_mapping(root, polarized=False, samples=SAMPLES)
    mapping["obs_time"]["start_time"] = _iso(start_mjd)
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    simulator.setup()
    return simulator, simulator.build_solve_request()


@pytest.mark.parametrize(
    ("case", "offset_days"),
    [("final", -30.0), ("predicted", 30.0), ("straddle", -0.5)],
)
def test_an_mmode_grid_states_its_predicted_exposures(
    tmp_path: Path, case: str, offset_days: float
) -> None:
    """m-mode reads each exposure from edge to edge."""
    boundary = _last_measured_mjd(installed_iers().table, "UT1Flag")
    _simulator, request = _mmode_request(tmp_path, boundary + offset_days)
    grid = request.era_grid
    record = exposure_earth_orientation(grid)
    assert record["instants"] == "exposure_intervals"
    upper = Time(*grid.upper_utc_two_part, format="jd", scale="utc")
    assert not np.any(upper.mjd == boundary)
    # The flags turn predicted once and stay so, so an exposure used a
    # predicted row exactly when its upper edge did.
    _check_against_oracle(record, _astropy_predicted(installed_iers().table, upper))
    hits = record["ut1_utc"]["predicted_sample_count"]
    assert {
        "final": hits == 0,
        "predicted": hits == SAMPLES,
        "straddle": 0 < hits < SAMPLES,
    }[case]


@pytest.mark.slow
def test_an_mmode_result_states_its_predicted_exposures(tmp_path: Path) -> None:
    """One public m-mode run over a sidereal day that crosses the boundary."""
    boundary = _last_measured_mjd(installed_iers().table, "UT1Flag")
    simulator, request = _mmode_request(tmp_path, boundary - 0.5)
    result = simulator.run(progress=False)
    record = result.earth_orientation
    assert _plain(record) == _plain(exposure_earth_orientation(request.era_grid))
    for quantity in QUANTITIES:
        assert 0 < record[quantity]["predicted_sample_count"] < SAMPLES
    loaded = load_result_hdf5(write_result_hdf5(result, tmp_path / "result.h5"))
    assert loaded.earth_orientation == record
    assert loaded.provenance_sha256 == result.provenance_sha256
    assert loaded.scientific_sha256 == result.scientific_sha256


def test_the_pinned_table_turns_both_columns_on_one_row() -> None:
    """Why the separate columns are tested on a copy: in the pinned table both
    turn predicted on the same row, so a public run cannot tell them apart."""
    table = installed_iers().table
    assert _last_measured_mjd(table, "UT1Flag") == _last_measured_mjd(
        table, "PolPMFlag"
    )
