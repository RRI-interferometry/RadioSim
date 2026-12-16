"""A real pyuvdata-written Measurement Set as an ``instrument`` source.

These tests write a small Measurement Set with the installed pyuvdata
(``UVData.write_ms``, python-casacore underneath), point an
``instrument.source`` of ``format: measurement_set`` at it, and set up a
simulation through the public entry points.  No fake ``UVData`` is involved: the
production reader is the one pyuvdata 3.2.1 ships, which calls ``.rstrip`` on
its filename and so used to fail on the ``pathlib.Path`` RadioSim passed it.

The oracle for the resolved antennas is the ENU layout the file was built from,
converted to ECEF by pyuvdata's own ``ECEF_from_ENU``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("casacore.tables")

from astropy import units as u  # noqa: E402
from astropy.coordinates import EarthLocation  # noqa: E402
from astropy.time import Time  # noqa: E402
from pyuvdata import Telescope, UVData  # noqa: E402
from pyuvdata.utils import ECEF_from_ENU  # noqa: E402

from radiosim.api import Simulator  # noqa: E402
from radiosim.io.instrument_config import (  # noqa: E402
    BaselineSelectionConfig,
    InstrumentConfig,
    LayoutFileSourceConfig,
)
from tests.fixtures.configs import valid_config_mapping  # noqa: E402

_LON_DEG = 21.4283
_LAT_DEG = -30.72152
_HEIGHT_M = 1051.69
_ENU_M = np.array(
    [
        [0.0, 0.0, 0.0],
        [14.0, 0.0, 0.0],
        [0.0, 21.0, 0.5],
        [-9.5, 6.25, -0.25],
    ]
)
_NUMBERS = np.array([3, 7, 11, 20])
_NAMES = ["MS3", "MS7", "MS11", "MS20"]
_DIAMETERS = np.array([14.0, 14.0, 12.0, 14.0])


def _write_measurement_set(path: Path, *, n_channels: int) -> None:
    location = EarthLocation.from_geodetic(
        _LON_DEG * u.deg, _LAT_DEG * u.deg, _HEIGHT_M * u.m
    )
    ecef = ECEF_from_ENU(_ENU_M, center_loc=location)
    relative = ecef - np.array(
        [location.x.to_value(u.m), location.y.to_value(u.m), location.z.to_value(u.m)]
    )
    telescope = Telescope.new(
        name="MS_ARRAY",
        location=location,
        antenna_positions=relative,
        antenna_names=_NAMES,
        antenna_numbers=_NUMBERS,
        antenna_diameters=_DIAMETERS,
        mount_type=["fixed"] * len(_NAMES),
        instrument="MS_ARRAY",
        feeds=["x", "y"],
        feed_angle=[np.pi / 2, 0.0],
    )
    uvdata = UVData.new(
        freq_array=100e6 + 1e6 * np.arange(n_channels, dtype=np.float64),
        polarization_array=np.array([-5, -6]),
        times=np.array([Time("2025-01-01T00:00:00", scale="utc").jd]),
        telescope=telescope,
        antpairs=[(3, 7), (3, 11), (7, 20), (11, 20)],
        integration_time=1.0,
        channel_width=1e6,
        empty=True,
    )
    uvdata.write_ms(str(path), force_phase=True)


@pytest.fixture(scope="module")
def measurement_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ms_source") / "array.ms"
    _write_measurement_set(path, n_channels=2)
    return path


def _assert_matches_file(simulator: Simulator) -> None:
    antennas = simulator.antennas
    assert [antenna.id.number for antenna in antennas] == list(_NUMBERS)
    assert [antenna.id.name for antenna in antennas] == _NAMES
    positions = np.array([antenna.position_enu_m for antenna in antennas])
    np.testing.assert_allclose(positions, _ENU_M, rtol=0.0, atol=1e-6)
    np.testing.assert_array_equal(
        [antenna.diameter_m for antenna in antennas], _DIAMETERS
    )
    location = simulator.instrument.location
    assert abs(location.height_m - _HEIGHT_M) <= 1e-6
    assert abs(location.latitude_deg - _LAT_DEG) <= 1e-9
    assert abs(location.longitude_deg - _LON_DEG) <= 1e-9


def _ms_mapping(tmp_path: Path, ms_path: str) -> dict:
    data = valid_config_mapping(tmp_path)
    data["instrument"] = {
        "source": {
            "kind": "layout_file",
            "path": ms_path,
            "format": "measurement_set",
        },
    }
    data["baseline_selection"] = {"correlations": "cross"}
    return data


def test_yaml_str_path_measurement_set_source_sets_up(
    tmp_path: Path, measurement_set: Path
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(_ms_mapping(tmp_path, str(measurement_set))),
        encoding="utf-8",
    )
    simulator = Simulator.from_yaml(config_path)

    simulator.setup()

    _assert_matches_file(simulator)
    assert len(simulator.baselines) == 6


def test_pathlib_path_measurement_set_source_sets_up(
    tmp_path: Path, measurement_set: Path
) -> None:
    data = valid_config_mapping(tmp_path)
    instrument = InstrumentConfig(
        source=LayoutFileSourceConfig(path=measurement_set, format="measurement_set")
    )
    assert isinstance(instrument.source.path, Path)
    frequency = {"channel_frequencies_hz": (100e6,), "channel_widths_hz": (1e6,)}
    simulator = Simulator.from_parameters(
        instrument=instrument,
        baseline_selection=BaselineSelectionConfig(correlations="cross"),
        channel_frequencies_hz=frequency["channel_frequencies_hz"],
        channel_widths_hz=frequency["channel_widths_hz"],
        start_time=data["obs_time"]["start_time"],
        duration_seconds=data["obs_time"]["duration_seconds"],
        time_step_seconds=data["obs_time"]["time_step_seconds"],
        exposure_rule="full_cadence",
        sky_model=data["sky_model"],
        beams=data["beams"],
        visibility=data["visibility"],
        execution=data["execution"],
        base_dir=tmp_path,
    )

    simulator.setup()

    _assert_matches_file(simulator)


def test_single_channel_measurement_set_source_sets_up(tmp_path: Path) -> None:
    # pyuvdata skips single-channel spectral windows by default, which leaves
    # such a file with "no valid data"; the metadata-only instrument read must
    # not depend on how many channels the file happens to carry.
    path = tmp_path / "single.ms"
    _write_measurement_set(path, n_channels=1)
    simulator = Simulator.from_mapping(
        _ms_mapping(tmp_path, str(path)), base_dir=tmp_path
    )

    simulator.setup()

    _assert_matches_file(simulator)
