"""The one WGS84 ellipsoidal site-height rule, on every public location path.

Zero and negative ellipsoidal heights are physically ordinary (a coastal site
where the geoid lies below the ellipsoid, the Dead Sea shore at about -430 m),
and astropy's geodetic -> geocentric -> geodetic round trip turns an exact
``0.0`` into about ``-3e-10 m`` at many sites.  These tests pin that such
configurations set up, that the resolved observation location keeps the
configured height, and that heights outside the documented physical range are
rejected with a typed error on the configuration, CLI and known-telescope
paths alike.
"""

from __future__ import annotations

import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from click.testing import CliRunner
from pyuvdata import Telescope

from radiosim.api import Simulator
from radiosim.cli.main import cli
from radiosim.core.instrument_resolution import (
    CoordinateFrameError,
    resolve_instrument,
)
from radiosim.core.observation import get_location_and_time
from radiosim.io.config_resolution import ConfigSchemaError
from radiosim.io.instrument_config import (
    InstrumentConfig,
    InstrumentLocationConfig,
    KnownTelescopeSourceConfig,
)
from radiosim.utils.geodesy import (
    MAXIMUM_SITE_HEIGHT_M,
    MINIMUM_SITE_HEIGHT_M,
    SiteHeightError,
    validate_site_height_m,
)
from tests.fixtures.configs import valid_config_mapping, write_minimal_antenna_file

#: Sites where astropy's own geodetic round trip returns a height *below* the
#: configured one.  The old non-negativity check rejected ``height_m: 0.0`` at
#: every one of them.  The sign is round-off and depends on the platform's libm:
#: ``(0, -60)``, ``(-120, 0)`` and ``(150, 0)`` come back below zero on arm64
#: but at exactly 0.0 on x86-64.  These sites are negative on osx-arm64, osx-64
#: (under Rosetta 2) and linux-64 alike, by 5.5e-10 to 2e-9 m, from a 5 degree
#: grid of ``EarthLocation.from_geodetic(...).height`` run on each.
_ROUND_TRIP_NEGATIVE_ZERO_SITES = (
    (116.67, 0.0),
    (-105.0, -15.0),
    (70.0, 30.0),
    (-85.0, -75.0),
)

#: Negative ellipsoidal heights: a typical coastal geoid-low site and the Dead
#: Sea shore (about -430 m orthometric, with a geoid undulation of a few tens of
#: metres) -- both physically valid.
_NEGATIVE_SITES = (
    (21.4283, -30.72152, -30.0),
    (35.5, 31.5, -430.0),
)


def _astropy_round_trip_height(lon: float, lat: float, height: float) -> float:
    location = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)
    return float(location.height.to_value(u.m))


def _mapping(tmp_path: Path, lon: float, lat: float, height: float) -> dict:
    return valid_config_mapping(
        tmp_path,
        instrument={
            "location": {
                "longitude_deg": lon,
                "latitude_deg": lat,
                "height_m": height,
            }
        },
    )


def test_pinned_sites_really_round_trip_zero_below_zero() -> None:
    # Guards the gating test below: astropy (an independent library) must turn
    # 0.0 into a negative height at each pinned site, or the test pins nothing.
    for lon, lat in _ROUND_TRIP_NEGATIVE_ZERO_SITES:
        assert _astropy_round_trip_height(lon, lat, 0.0) < 0.0


@pytest.mark.parametrize(
    ("lon", "lat", "height"),
    [(lon, lat, 0.0) for lon, lat in _ROUND_TRIP_NEGATIVE_ZERO_SITES]
    + list(_NEGATIVE_SITES)
    + [(10.0, 0.0, MINIMUM_SITE_HEIGHT_M), (10.0, 10.0, MAXIMUM_SITE_HEIGHT_M)],
)
def test_setup_accepts_zero_negative_and_boundary_heights(
    tmp_path: Path, lon: float, lat: float, height: float
) -> None:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, lon, lat, height), base_dir=tmp_path
    )

    simulator.setup()

    # Oracle: the configured value itself.
    assert abs(simulator.instrument.location.height_m - height) <= 1e-6
    observed = simulator._location  # the observation EarthLocation used by solvers
    assert abs(float(observed.height.to_value(u.m)) - height) <= 1e-6
    assert abs(float(observed.lat.to_value(u.deg)) - lat) <= 1e-9
    assert (
        abs(((float(observed.lon.to_value(u.deg)) - lon + 180.0) % 360.0) - 180.0)
        <= 1e-9
    )


def test_setup_at_a_searched_round_trip_negative_site(tmp_path: Path) -> None:
    # Search, rather than pin, one more site where 0.0 round-trips negative.
    found = next(
        (lon, lat)
        for lat in np.linspace(-80.0, 80.0, 17)
        for lon in np.linspace(-170.0, 170.0, 35)
        if _astropy_round_trip_height(float(lon), float(lat), 0.0) < 0.0
        and (float(lon), float(lat)) not in _ROUND_TRIP_NEGATIVE_ZERO_SITES
    )
    lon, lat = float(found[0]), float(found[1])
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, lon, lat, 0.0), base_dir=tmp_path
    )

    simulator.setup()

    assert abs(float(simulator._location.height.to_value(u.m))) <= 1e-6


@pytest.mark.parametrize(
    ("height", "message"),
    [
        (MINIMUM_SITE_HEIGHT_M - 0.5, "site-height range"),
        (MAXIMUM_SITE_HEIGHT_M + 0.5, "site-height range"),
        (-1e7, "site-height range"),
        (6.4e6, "site-height range"),
        (math.nan, "height_m"),
        (math.inf, "height_m"),
        (-math.inf, "height_m"),
    ],
)
def test_configured_heights_outside_the_physical_range_are_rejected(
    tmp_path: Path, height: float, message: str
) -> None:
    with pytest.raises(ConfigSchemaError, match=message):
        Simulator.from_mapping(
            _mapping(tmp_path, 21.4, -30.7, height), base_dir=tmp_path
        )


def test_location_model_applies_the_rule_to_the_configured_value() -> None:
    accepted = InstrumentLocationConfig(
        longitude_deg=0.0, latitude_deg=0.0, height_m=-430.0
    )
    assert accepted.height_m == -430.0
    with pytest.raises(ValueError, match=r"\[-12000, 100000\] m"):
        InstrumentLocationConfig(longitude_deg=0.0, latitude_deg=0.0, height_m=-12001.0)


@pytest.mark.parametrize(
    "value",
    [math.nan, math.inf, -math.inf, "0", None, True, MINIMUM_SITE_HEIGHT_M - 1.0],
)
def test_rule_rejects_non_real_non_finite_and_out_of_range(value: object) -> None:
    with pytest.raises(SiteHeightError):
        validate_site_height_m(value)


def test_round_trip_tolerance_only_widens_by_a_micrometre() -> None:
    # A boundary height that came back from a round trip a nanometre outside
    # the range is accepted with the tolerance and rejected without it.
    derived = MINIMUM_SITE_HEIGHT_M - 4e-10
    assert validate_site_height_m(derived, round_trip_tolerance_m=1e-6) == derived
    with pytest.raises(SiteHeightError):
        validate_site_height_m(derived)
    with pytest.raises(SiteHeightError):
        validate_site_height_m(
            MINIMUM_SITE_HEIGHT_M - 1e-3, round_trip_tolerance_m=1e-6
        )


def test_observation_helper_accepts_negative_and_rejects_out_of_range() -> None:
    location, _ = get_location_and_time(
        lat=0.0, lon=116.67, height=-3.4e-10, starttime="2025-01-01T00:00:00"
    )
    assert abs(float(location.height.to_value(u.m))) <= 1e-6
    location, _ = get_location_and_time(
        lat=31.5, lon=35.5, height=-430.0, starttime="2025-01-01T00:00:00"
    )
    assert abs(float(location.height.to_value(u.m)) + 430.0) <= 1e-6
    for bad in (math.nan, math.inf, -20_000.0, 2e5):
        with pytest.raises(SiteHeightError):
            get_location_and_time(
                lat=0.0, lon=0.0, height=bad, starttime="2025-01-01T00:00:00"
            )


def _cli_args(antenna_path: Path, height: str, lon: str, lat: str, output: Path):
    return [
        "simulate",
        "--antenna-layout",
        str(antenna_path),
        "--telescope-name",
        "CLI Array",
        "--default-diameter-m",
        "14",
        "--frequencies",
        "100",
        "--channel-widths-mhz",
        "1",
        "--latitude",
        lat,
        "--longitude",
        lon,
        "--height",
        height,
        "--start-time",
        "2025-01-01T00:00:00",
        "--exposure-rule",
        "full_cadence",
        "--sky-model",
        "test",
        "--backend",
        "numpy",
        "--format",
        "summary_json",
        "--output",
        str(output),
    ]


@pytest.mark.parametrize(
    ("lon", "lat", "height"),
    [("116.67", "0", "0"), ("35.5", "31.5", "-430")],
)
def test_cli_simulate_runs_at_zero_and_negative_heights(
    tmp_path: Path, lon: str, lat: str, height: str
) -> None:
    antenna_path = write_minimal_antenna_file(tmp_path)
    output = tmp_path / "result"

    result = CliRunner().invoke(cli, _cli_args(antenna_path, height, lon, lat, output))

    assert result.exit_code == 0, result.output
    assert any(tmp_path.glob("result*"))


def test_cli_simulate_rejects_an_out_of_range_height(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    antenna_path = write_minimal_antenna_file(tmp_path)
    output = tmp_path / "result"

    result = CliRunner().invoke(
        cli, _cli_args(antenna_path, "-20000", "0", "0", output)
    )

    assert result.exit_code == 1
    assert not any(tmp_path.glob("result*"))
    assert "site-height range" in result.output + caplog.text


def _registry_telescope(lon: float, lat: float, height: float) -> Telescope:
    location = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)
    return Telescope.new(
        name="SITE_HEIGHT_ARRAY",
        location=location,
        antenna_positions=np.array([[0.0, 0.0, 0.0], [14.0, 0.0, 0.0]]),
        antenna_names=["A0", "A1"],
        antenna_numbers=np.array([0, 1]),
        antenna_diameters=np.array([14.0, 14.0]),
        mount_type=["fixed", "fixed"],
        instrument="SITE_HEIGHT_ARRAY",
        feeds=["x", "y"],
        feed_angle=[np.pi / 2, 0.0],
    )


@pytest.mark.parametrize(
    ("lon", "lat", "height"),
    [(116.67, 0.0, 0.0), (35.5, 31.5, -430.0)],
)
def test_known_telescope_heights_follow_the_same_rule(
    lon: float, lat: float, height: float
) -> None:
    telescope = _registry_telescope(lon, lat, height)

    instrument = resolve_instrument(
        InstrumentConfig(source=KnownTelescopeSourceConfig(name="SITE_HEIGHT_ARRAY")),
        known_telescope_loader=lambda _name: telescope,
        pyuvdata_version="3.2.1",
    )

    assert abs(instrument.location.height_m - height) <= 1e-6
    observed, _ = get_location_and_time(
        lat=instrument.location.latitude_deg,
        lon=instrument.location.longitude_deg,
        height=instrument.location.height_m,
        starttime="2025-01-01T00:00:00",
    )
    assert abs(float(observed.height.to_value(u.m)) - height) <= 1e-6


def test_known_telescope_height_outside_the_range_is_a_typed_error() -> None:
    telescope = _registry_telescope(0.0, 0.0, -20_000.0)

    with pytest.raises(CoordinateFrameError, match="site-height range"):
        resolve_instrument(
            InstrumentConfig(
                source=KnownTelescopeSourceConfig(name="SITE_HEIGHT_ARRAY")
            ),
            known_telescope_loader=lambda _name: telescope,
            pyuvdata_version="3.2.1",
        )
