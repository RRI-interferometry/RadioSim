"""Sexagesimal YAML and out-of-range coordinates can no longer move the site.

PyYAML's YAML 1.1 ``SafeLoader`` reads an unquoted ``21:25`` as the base-60
integer ``21 * 60 + 25 = 1285`` and ``010`` as the octal ``8``.  A site
longitude written in degrees and minutes therefore arrived as 1285 degrees,
nothing range-checked it, and the resolved location wrapped it to -155
degrees: ``radiosim validate`` passed and the simulation ran on the other side
of the Earth.

Oracles.  The YAML-resolution regression compares against PyYAML's own
``SafeLoader`` (an independent implementation); the base-60 values are
computed here from their definition; the coordinate ranges are the geodetic
ones ([-90, 90] latitude, one turn of east longitude).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.coordinates import EarthLocation
from click.testing import CliRunner
from pyuvdata import Telescope

from radiosim.api import Simulator
from radiosim.cli.main import cli
from radiosim.core.instrument_resolution import CoordinateFrameError, resolve_instrument
from radiosim.core.observation import get_location_and_time
from radiosim.io.config import load_config
from radiosim.io.config_resolution import ConfigSchemaError
from radiosim.io.instrument_config import (
    InstrumentConfig,
    InstrumentLocationConfig,
    KnownTelescopeSourceConfig,
)
from tests.fixtures.configs import valid_config_mapping, write_minimal_antenna_file

_SITE_LINES = {
    "longitude_deg": "longitude_deg: 21.4283",
    "latitude_deg": "latitude_deg: -30.72152",
}


def _write_config(tmp_path: Path, replacements: dict[str, str]) -> Path:
    text = yaml.safe_dump(valid_config_mapping(tmp_path), sort_keys=False)
    for field, value in replacements.items():
        original = _SITE_LINES[field]
        assert original in text
        text = text.replace(original, f"{field}: {value}")
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# (e) an unquoted sexagesimal site coordinate is rejected at load / validate
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("field", "written", "base_sixty"),
    [
        ("longitude_deg", "21:25", 21 * 60 + 25),
        ("latitude_deg", "-30:43:17", -(30 * 3600 + 43 * 60 + 17)),
    ],
)
def test_sexagesimal_site_coordinate_is_rejected_at_load(
    tmp_path: Path, field: str, written: str, base_sixty: int
) -> None:
    path = _write_config(tmp_path, {field: written})
    # YAML 1.1 itself reads the value as a base-60 number: that is the trap.
    assert (
        yaml.safe_load(path.read_text(encoding="utf-8"))["instrument"]["location"][
            field
        ]
        == base_sixty
    )

    with pytest.raises(ConfigSchemaError) as caught:
        load_config(path)
    issues = caught.value.issues
    assert [issue.path for issue in issues] == [f"instrument.location.{field}"]
    assert written in issues[0].message
    assert "decimal degrees" in issues[0].message

    with pytest.raises(ConfigSchemaError, match="decimal degrees"):
        Simulator.from_yaml(path)


@pytest.mark.parametrize(
    ("field", "written"),
    [("longitude_deg", "21:25"), ("latitude_deg", "-30:43:17")],
)
def test_validate_cli_exits_nonzero_on_a_sexagesimal_site(
    tmp_path: Path, field: str, written: str
) -> None:
    path = _write_config(tmp_path, {field: written})

    outcome = CliRunner().invoke(cli, ["validate", str(path)])

    assert outcome.exit_code != 0
    assert f"instrument.location.{field}" in outcome.output
    assert "decimal degrees" in outcome.output


@pytest.mark.parametrize(
    ("field", "written", "base_sixty"),
    [("longitude_deg", "2:30", 2 * 60 + 30), ("latitude_deg", "1:30", 90)],
)
def test_in_range_sexagesimal_site_is_rejected_by_the_loader(
    tmp_path: Path, field: str, written: str, base_sixty: int
) -> None:
    # The base-60 reading lands inside the accepted range, so the range check
    # alone would pass it: only the loader keeps the site from silently moving.
    path = _write_config(tmp_path, {field: written})
    assert (
        yaml.safe_load(path.read_text(encoding="utf-8"))["instrument"]["location"][
            field
        ]
        == base_sixty
    )
    in_range = float(base_sixty)
    if field == "longitude_deg":
        _location(in_range, 0.0)
    else:
        _location(0.0, in_range)

    with pytest.raises(ConfigSchemaError) as caught:
        load_config(path)
    issues = caught.value.issues
    assert [issue.path for issue in issues] == [f"instrument.location.{field}"]
    assert f"the string {written!r}" in issues[0].message


def test_plain_range_error_omits_the_sexagesimal_hint() -> None:
    with pytest.raises(ValueError) as caught:
        _location(0.0, 91.0)
    assert "sexagesimal" not in str(caught.value)
    with pytest.raises(ValueError, match="sexagesimal"):
        _location(1285.0, 0.0)


def test_sexagesimal_in_another_numeric_field_gets_the_decimal_hint(
    tmp_path: Path,
) -> None:
    mapping = valid_config_mapping(tmp_path)
    mapping["sky_model"]["sources"][0]["dec_deg"] = 0.0
    text = yaml.safe_dump(mapping, sort_keys=False).replace(
        "dec_deg: 0.0", "dec_deg: -30:43:17.5"
    )
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigSchemaError) as caught:
        load_config(path)
    (issue,) = caught.value.issues
    assert issue.path.startswith("sky_model.sources[0]")
    assert issue.path.endswith(".dec_deg")
    assert issue.hint is not None
    assert "sexagesimal" in issue.hint
    assert "decimal degrees" in issue.hint


# --------------------------------------------------------------------------- #
# (f) every ordinary YAML value still resolves exactly as before
# --------------------------------------------------------------------------- #

_ORDINARY_SCALARS = (
    "0",
    "-7",
    "+5",
    "1073",
    "1_000",
    "0x1F",
    "0b101",
    "21.4283",
    "-30.72152",
    "1.0e+8",
    "6.0E-3",
    ".5",
    "3.",
    ".inf",
    "-.inf",
    "1e8",
    "true",
    "False",
    "yes",
    "No",
    "on",
    "OFF",
    "null",
    "~",
    "'21:25'",
    '"2025-01-01T00:00:00"',
    "rayleigh-jeans",
    "08",
)


@pytest.mark.parametrize("scalar", _ORDINARY_SCALARS)
def test_ordinary_scalars_resolve_as_pyyaml_safe_loader(scalar: str) -> None:
    from radiosim.io.yaml_loader import safe_load

    document = f"value: {scalar}\n"
    expected = yaml.safe_load(document)["value"]
    observed = safe_load(document)["value"]
    assert type(observed) is type(expected)
    if isinstance(expected, float) and math.isnan(expected):
        assert math.isnan(observed)
    else:
        assert observed == expected


@pytest.mark.parametrize(
    ("scalar", "pyyaml_1_1_value"),
    [
        ("21:25", 1285),
        ("-30:43:17", -110597),
        ("-30:43:17.5", -110597.5),
        ("190:20:30.25", 685230.25),
        ("010", 8),
        ("00", 0),
    ],
)
def test_only_base_sixty_and_octal_forms_now_stay_text(
    scalar: str, pyyaml_1_1_value: float
) -> None:
    from radiosim.io.yaml_loader import safe_load

    assert yaml.safe_load(f"value: {scalar}")["value"] == pyyaml_1_1_value
    assert safe_load(f"value: {scalar}")["value"] == scalar


def test_ordinary_config_document_loads_unchanged(tmp_path: Path) -> None:
    mapping = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6],
            "channel_widths_hz": [1e6],
        },
    )
    # A whole number of metres, so that it has an integer spelling.
    mapping["instrument"]["location"]["height_m"] = 1050.0
    text = yaml.safe_dump(mapping, sort_keys=False)
    # Hand-written spellings a user might choose for the same values.
    text = text.replace("height_m: 1050.0", "height_m: 1050")
    text = text.replace("- 100000000.0", "- 1.0e+8")
    text = text.replace("offline: true", "offline: yes")
    text = text.replace("save_results: false", "save_results: no")
    text = text.replace("num_sources: 2", "num_sources: 010")
    assert "num_sources: 010" in text and "- 1.0e+8" in text
    assert "height_m: 1050\n" in text
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")

    resolved = load_config(path)

    runtime = resolved.runtime
    location = runtime.instrument.location
    assert location is not None
    assert location.longitude_deg == 21.4283
    assert location.latitude_deg == -30.72152
    assert location.height_m == 1050.0
    assert runtime.frequency.channel_frequencies_hz == (100e6,)
    assert runtime.execution.offline is True
    assert resolved.workflow.save_results is False
    # ``010`` is ten, as written in decimal; YAML 1.1 octal made it eight.
    (source,) = runtime.sky_model.sources
    assert source.options["num_sources"] == 10


# --------------------------------------------------------------------------- #
# (g) site latitude and longitude ranges, on every entry path
# --------------------------------------------------------------------------- #


def _location(longitude: float, latitude: float) -> InstrumentLocationConfig:
    return InstrumentLocationConfig(
        longitude_deg=longitude, latitude_deg=latitude, height_m=0.0
    )


@pytest.mark.parametrize("latitude", [90.0001, -91.0, math.nan, math.inf, -math.inf])
def test_latitude_outside_minus_ninety_to_ninety_is_rejected(latitude: float) -> None:
    with pytest.raises(ValueError, match=r"\[-90, 90\]"):
        _location(0.0, latitude)


@pytest.mark.parametrize(
    "longitude", [360.0, 1285.0, -180.0001, -155.0 - 360.0, math.nan, math.inf]
)
def test_longitude_outside_the_documented_range_is_rejected(longitude: float) -> None:
    with pytest.raises(ValueError, match=r"\[-180, 360\)"):
        _location(longitude, 0.0)


@pytest.mark.parametrize(
    ("longitude", "latitude"),
    [(-180.0, -90.0), (180.0, 90.0), (359.999999, 0.0), (0.0, 0.0), (-0.0, -0.0)],
)
def test_boundary_coordinates_are_accepted(longitude: float, latitude: float) -> None:
    location = _location(longitude, latitude)
    assert location.longitude_deg == longitude
    assert location.latitude_deg == latitude


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"longitude_deg": 1285.0}, r"\[-180, 360\)"),
        ({"latitude_deg": -91.0}, r"\[-90, 90\]"),
    ],
)
def test_out_of_range_site_fails_validation_not_setup(
    tmp_path: Path, section: dict[str, Any], message: str
) -> None:
    mapping = valid_config_mapping(tmp_path, instrument={"location": section})
    with pytest.raises(ConfigSchemaError, match=message):
        Simulator.from_mapping(mapping, base_dir=tmp_path)


def test_east_longitude_beyond_180_resolves_to_the_same_meridian(
    tmp_path: Path,
) -> None:
    def simulator(name: str, longitude: float) -> Simulator:
        directory = tmp_path / name
        directory.mkdir()
        mapping = valid_config_mapping(
            directory, instrument={"location": {"longitude_deg": longitude}}
        )
        return Simulator.from_mapping(mapping, base_dir=directory)

    # 338.5717 east and 21.4283 west are one meridian (338.5717 - 360).
    east = simulator("east", 338.5717)
    west = simulator("west", -21.4283)
    east.setup()
    west.setup()
    assert east.instrument.location.longitude_deg == pytest.approx(-21.4283, abs=1e-9)
    assert west.instrument.location.longitude_deg == pytest.approx(-21.4283, abs=1e-9)


def _cli_args(antenna_path: Path, lon: str, lat: str, output: Path) -> list[str]:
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
        "1051.69",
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
    ("lon", "lat", "message"),
    [("21.4", "91", "[-90, 90]"), ("1285", "-30.7", "[-180, 360)")],
)
def test_cli_simulate_rejects_out_of_range_coordinates(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    lon: str,
    lat: str,
    message: str,
) -> None:
    antenna_path = write_minimal_antenna_file(tmp_path)
    output = tmp_path / "result"

    outcome = CliRunner().invoke(cli, _cli_args(antenna_path, lon, lat, output))

    assert outcome.exit_code == 1
    assert not any(tmp_path.glob("result*"))
    assert message in outcome.output + caplog.text


def _registry_telescope(lon: float, lat: float) -> Telescope:
    location = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0.0 * u.m)
    return Telescope.new(
        name="SITE_RANGE_ARRAY",
        location=location,
        antenna_positions=np.array([[0.0, 0.0, 0.0], [14.0, 0.0, 0.0]]),
        antenna_names=["A0", "A1"],
        antenna_numbers=np.array([0, 1]),
        antenna_diameters=np.array([14.0, 14.0]),
        mount_type=["fixed", "fixed"],
        instrument="SITE_RANGE_ARRAY",
        feeds=["x", "y"],
        feed_angle=[np.pi / 2, 0.0],
    )


def _resolve_known(telescope: Telescope):
    return resolve_instrument(
        InstrumentConfig(source=KnownTelescopeSourceConfig(name="SITE_RANGE_ARRAY")),
        known_telescope_loader=lambda _name: telescope,
        pyuvdata_version="3.2.1",
    )


@pytest.mark.parametrize("latitude", [-90.0, 90.0])
def test_known_telescope_at_a_pole_is_accepted(latitude: float) -> None:
    instrument = _resolve_known(_registry_telescope(0.0, latitude))
    assert instrument.location.latitude_deg == pytest.approx(latitude, abs=1e-9)


@pytest.mark.parametrize(
    ("longitude", "latitude", "message"),
    [(1285.0, 0.0, r"\[-180, 360\)"), (0.0, -110597.0, r"\[-90, 90\]")],
)
def test_embedded_site_outside_the_range_is_a_typed_error(
    monkeypatch: pytest.MonkeyPatch, longitude: float, latitude: float, message: str
) -> None:
    import radiosim.io.instrument_sources as sources_module

    original = sources_module.earth_location_facts

    def corrupted(*args: object, **kwargs: object):
        _, _, height, xyz = original(*args, **kwargs)
        return longitude, latitude, height, xyz

    monkeypatch.setattr(sources_module, "earth_location_facts", corrupted)

    with pytest.raises(CoordinateFrameError, match=message):
        _resolve_known(_registry_telescope(0.0, 0.0))


def test_observation_helper_applies_the_same_rule() -> None:
    for kwargs, message in (
        ({"lat": 91.0}, r"\[-90, 90\]"),
        ({"lat": math.nan}, r"\[-90, 90\]"),
        ({"lon": 360.0}, r"\[-180, 360\)"),
    ):
        with pytest.raises(ValueError, match=message):
            get_location_and_time(starttime="2025-01-01T00:00:00", **kwargs)
    location, _ = get_location_and_time(
        lat=-90.0, lon=359.5, height=0.0, starttime="2025-01-01T00:00:00"
    )
    assert float(location.lon.to_value(u.deg)) == pytest.approx(-0.5, abs=1e-9)
