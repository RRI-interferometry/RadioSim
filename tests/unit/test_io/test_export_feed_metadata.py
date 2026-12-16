"""Feed angles, mount labels and the linear label order in exports (owner D07).

A Measurement Set or UVFITS export writes, for every antenna, a pyuvdata
``mount_type`` and the feed angles of the output-basis feeds.  They are chosen
so that a reader applying pyuvdata's documented convention for that mount
recovers the receptor orientation the solver simulated under
``receptors.frame``.  The oracle here does not come from RadioSim:

* the simulated position angle of the X feed is read from an
  autocorrelation of a Stokes-Q-only point source off the zenith
  (``XX - YY = Q cos 2a`` and ``XY + YX = Q sin 2a`` for a feed at position
  angle ``a``, North through East);
* the position angle each pyuvdata convention implies is computed from Astropy
  geometry alone: apparent celestial north (``TETE``) for ``equatorial``,
  the vertical circle for ``alt-az`` (plus or minus the elevation for the two
  Nasmyth mounts), and Ludwig-3 about the zenith of the ground feed direction
  for ``fixed``.

The ``x_north`` label order is checked on the raw file values against the
in-memory result, and the readers are checked to undo it.
"""

from __future__ import annotations

import inspect
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import ICRS, TETE, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from click.testing import CliRunner

from radiosim import ResultFormat
from radiosim.api.simulator import Simulator
from radiosim.cli.main import cli
from radiosim.io.measurement_set import read_measurement_set
from radiosim.io.result_errors import FormatRepresentationError, UnsafeResultInputError
from radiosim.io.standard_visibility import (
    PROJECTION_HISTORY_PREFIX,
    project_simulation_result,
    projection_record_from_history,
)
from radiosim.io.uvfits import read_uvfits
from tests.fixtures.configs import frame_section
from tests.unit.test_core.test_jones_resolution import restamp_mount_types

pyuvdata = pytest.importorskip("pyuvdata")
casacore_tables = pytest.importorskip("casacore.tables")

LONGITUDE_DEG = 21.4283
LATITUDE_DEG = -30.72152
HEIGHT_M = 1051.69
START_ISO = "2025-01-01T00:00:00"
LOCATION = EarthLocation.from_geodetic(
    LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, HEIGHT_M * u.m
)
START = Time(START_ISO, scale="utc")
#: ``receptors.default.feed_rotation_deg``: every written angle must carry it.
ROTATION_DEG = 10.0
PARKED_DEG = 25.0
#: The source, 20 deg from the zenith, where the conventions differ by tens of
#: degrees.
SOURCE = SkyCoord(
    alt=70.0 * u.deg, az=60.0 * u.deg, frame=AltAz(obstime=START, location=LOCATION)
).transform_to(ICRS())
_UVFITS = {"uvfits_antenna_numbers": "add_one", "uvfits_precision": "float32"}


@pytest.fixture(autouse=True, scope="module")
def _offline_iers():
    previous = iers.conf.auto_download
    iers.conf.auto_download = False
    yield
    iers.conf.auto_download = previous


# ---------------------------------------------------------------------------
# The independent geometry
# ---------------------------------------------------------------------------


def _enu(coordinate: SkyCoord) -> np.ndarray:
    altaz = coordinate.transform_to(AltAz(obstime=START, location=LOCATION))
    altitude, azimuth = float(altaz.alt.rad), float(altaz.az.rad)
    return np.array(
        [
            math.cos(altitude) * math.sin(azimuth),
            math.cos(altitude) * math.cos(azimuth),
            math.sin(altitude),
        ]
    )


def _north_tangent(frame: Any) -> np.ndarray:
    """The unit tangent toward increasing latitude of ``frame`` at the source."""
    here = SOURCE.transform_to(frame)
    step = 1e-5

    def shifted(sign: float) -> np.ndarray:
        return _enu(
            SkyCoord(ra=here.ra, dec=here.dec + sign * step * u.rad, frame=frame)
        )

    direction = _enu(SOURCE)
    delta = shifted(1.0) - shifted(-1.0)
    delta -= direction * float(np.dot(delta, direction))
    return delta / np.linalg.norm(delta)


DIRECTION = _enu(SOURCE)
NORTH = _north_tangent(ICRS())
EAST = np.cross(NORTH, DIRECTION)
# North of the coordinates of date.  Astropy's ``HADec`` would be about the
# Earth-fixed axis instead, which polar motion separates from the pole of date.
APPARENT_NORTH = _north_tangent(TETE(obstime=START, location=LOCATION))


def _position_angle(vector: np.ndarray) -> float:
    """North through East from ICRS north at the source, radians."""
    return math.atan2(float(np.dot(vector, EAST)), float(np.dot(vector, NORTH)))


def _convention_angle(mount_type: str, feed_angle: float) -> float:
    """The position angle pyuvdata's convention gives a feed at the source."""
    if mount_type == "equatorial":
        return feed_angle + _position_angle(APPARENT_NORTH)
    zenith = np.array([0.0, 0.0, 1.0])
    if mount_type.startswith("alt-az"):
        vertical = zenith - DIRECTION * DIRECTION[2]
        elevation = math.asin(float(DIRECTION[2]))
        sign = {"alt-az": 0.0, "alt-az+nasmyth-r": 1.0, "alt-az+nasmyth-l": -1.0}[
            mount_type
        ]
        return feed_angle + _position_angle(vertical) + sign * elevation
    assert mount_type == "fixed"
    # Ludwig-3 about the zenith: the ground feed carried along the vertical
    # great circle from the zenith to the source (Rodrigues rotation).
    ground = np.array([math.sin(feed_angle), math.cos(feed_angle), 0.0])
    axis = np.cross(zenith, DIRECTION)
    angle = math.atan2(float(np.linalg.norm(axis)), float(np.dot(zenith, DIRECTION)))
    axis /= np.linalg.norm(axis)
    carried = (
        ground * math.cos(angle)
        + np.cross(axis, ground) * math.sin(angle)
        + axis * float(np.dot(axis, ground)) * (1.0 - math.cos(angle))
    )
    return _position_angle(carried)


def _axis_difference(first: float, second: float) -> float:
    """The difference of two feed axes, which are defined modulo pi."""
    return math.remainder(first - second, math.pi)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def _sexagesimal(degrees: float, *, hours: bool) -> str:
    sign = "-" if degrees < 0 and not hours else ("" if hours else "+")
    value = (degrees % 360.0) / 15.0 if hours else abs(degrees)
    whole = int(value)
    minutes = int((value - whole) * 60.0)
    seconds = ((value - whole) * 60.0 - minutes) * 60.0
    separator = ":" if hours else "."
    return f"{sign}{whole:02d}{separator}{minutes:02d}{separator}{seconds:012.9f}"


def _mapping(
    work: Path,
    *,
    frame: str | None,
    parked: bool = False,
    stokes: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
    receptors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    layout = work / "layout.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "A0 0 0 0.0 0.0 0.0 1.0\n"
        "A1 1 0 40.0 0.0 3.0 1.0\n"
        "A2 2 0 0.0 30.0 7.0 1.0\n",
        encoding="utf-8",
    )
    sky = work / "sky.skymodel"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='120e6', "
        "SpectralIndex='[]') = format\n"
        f"src, POINT, {_sexagesimal(float(SOURCE.ra.deg), hours=True)}, "
        f"{_sexagesimal(float(SOURCE.dec.deg), hours=False)}, "
        + ", ".join(str(value) for value in stokes)
        + ", 120e6, [0.0]\n",
        encoding="utf-8",
    )
    default: dict[str, Any] = {"basis": "linear", "feed_rotation_deg": ROTATION_DEG}
    if parked:
        default["parked_feed_angle_deg"] = PARKED_DEG
    section: dict[str, Any] = receptors or {"default": default}
    if frame is not None:
        section = {**section, **frame_section(frame)}
    return {
        "receptors": section,
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "FeedArray",
            },
            "location": {
                "longitude_deg": LONGITUDE_DEG,
                "latitude_deg": LATITUDE_DEG,
                "height_m": HEIGHT_M,
            },
        },
        "baseline_selection": {"correlations": "all"},
        "obs_time": {
            "start_time": START_ISO,
            "duration_seconds": 200.0,
            "time_step_seconds": 200.0,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [120.0e6],
            "channel_widths_hz": [0.1e6],
        },
        "sky_model": {"sources": [{"kind": "bbs", "filename": str(sky)}]},
        "execution": {"backend": "numpy", "simulator": "rime", "offline": True},
    }


def _simulator(
    work: Path,
    *,
    frame: str | None,
    mount: str | None,
    parked: bool = False,
    stokes: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
    receptors: dict[str, Any] | None = None,
) -> Simulator:
    simulator = Simulator.from_mapping(
        _mapping(work, frame=frame, parked=parked, stokes=stokes, receptors=receptors),
        base_dir=work,
    )
    if mount is not None:
        simulator._ensure_instrument_state()
        restamp_mount_types(simulator, mount)
    return simulator


def _simulated_x_angle(result: Any) -> float:
    """The X feed's position angle from antenna 0's autocorrelation."""
    labels = list(result.correlations)
    (index,) = [
        position
        for position, baseline in enumerate(result.selection.baselines)
        if baseline.ant1.number == 0 and baseline.ant2.number == 0
    ]
    cell = np.asarray(result.visibilities)[0, index, 0]
    xx, xy, yx, yy = (cell[labels.index(label)] for label in ("XX", "XY", "YX", "YY"))
    return 0.5 * math.atan2(float(np.real(xy + yx)), float(np.real(xx - yy)))


def _project(result: Any, format_name: str, **choices: Any) -> Any:
    """Project, passing only the choices this tree's projection takes.

    So the tests that pin the feed metadata fail on the metadata, not on the
    new keyword, when run against a tree without it.
    """
    accepted = inspect.signature(project_simulation_result).parameters
    if format_name == "uvfits":
        choices = {**_UVFITS, **choices}
    return project_simulation_result(
        result,
        format=format_name,
        export_pol_convention="sum",
        **{name: value for name, value in choices.items() if name in accepted},
    )


def _raw(path: Path) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path.suffix == ".ms":
            return pyuvdata.UVData.from_file(str(path), ignore_single_chan=False)
        return pyuvdata.UVData.from_file(str(path))


# ---------------------------------------------------------------------------
# 1. The written convention reproduces the simulated feed
# ---------------------------------------------------------------------------

#: frame, mount, parked, the label each must be written with, and the offset
#: of the written feed rotation from ``feed_rotation_deg`` (degrees).
CASES = [
    ("celestial", "fixed", False, "equatorial", 0.0),
    ("celestial", "alt-az", False, "equatorial", 0.0),
    ("celestial", "equatorial", False, "equatorial", 0.0),
    ("az_za", "equatorial", False, "equatorial", 0.0),
    ("az_za", "fixed", False, "alt-az", 0.0),
    ("az_za", "alt-az", False, "alt-az", 0.0),
    ("az_za", "alt-az+nasmyth-r", False, "alt-az+nasmyth-r", 0.0),
    ("az_za", "alt-az+nasmyth-l", False, "alt-az+nasmyth-l", 0.0),
    ("ludwig3", "fixed", False, "fixed", 0.0),
    ("ludwig3", "alt-az", True, "fixed", PARKED_DEG),
    ("ludwig3", "alt-az+nasmyth-r", True, "fixed", PARKED_DEG + 90.0),
    ("ludwig3", "alt-az+nasmyth-l", True, "fixed", PARKED_DEG - 90.0),
]


@pytest.mark.parametrize(("frame", "mount", "parked", "label", "offset"), CASES)
def test_the_written_mount_and_feed_angles_reproduce_the_simulated_feed(
    tmp_path: Path,
    frame: str,
    mount: str,
    parked: bool,
    label: str,
    offset: float,
) -> None:
    result = _simulator(tmp_path, frame=frame, mount=mount, parked=parked).run(
        progress=False
    )
    simulated = _simulated_x_angle(result)
    telescope = _project(
        result, "ms", export_feed_label_order="x_east"
    ).uvdata.telescope
    assert list(telescope.mount_type) == [label] * 3
    assert telescope.feed_array.tolist() == [["x", "y"]] * 3
    rotation = math.radians(ROTATION_DEG + offset)
    np.testing.assert_allclose(
        np.asarray(telescope.feed_angle),
        np.tile([math.pi / 2.0 + rotation, rotation], (3, 1)),
        rtol=0.0,
        atol=1e-15,
    )
    written_x = float(telescope.feed_angle[0][0])
    # The two finite differences of the oracle and the solver's own frame
    # transforms agree to 3e-9 rad (measured); an unrotated feed would be off
    # by the 10 deg rotation, a wrong convention by tens of degrees.
    assert abs(_axis_difference(simulated, _convention_angle(label, written_x))) < 1e-8
    # The oracle tells the conventions apart here: every other one misses the
    # simulated feed by more than 0.1 rad.
    for other in ("equatorial", "alt-az", "alt-az+nasmyth-r", "alt-az+nasmyth-l"):
        if other != label:
            assert (
                abs(_axis_difference(simulated, _convention_angle(other, written_x)))
                > 0.1
            )
    if label != "fixed":
        assert (
            abs(_axis_difference(simulated, _convention_angle("fixed", written_x)))
            > 0.1
        )


def test_an_unspecified_mount_is_written_as_unknown_optics_with_its_feed_angles(
    tmp_path: Path,
) -> None:
    result = _simulator(tmp_path, frame="ludwig3", mount=None).run(progress=False)
    telescope = _project(
        result, "ms", export_feed_label_order="x_east"
    ).uvdata.telescope
    assert list(telescope.mount_type) == ["other"] * 3
    rotation = math.radians(ROTATION_DEG)
    np.testing.assert_allclose(
        np.asarray(telescope.feed_angle),
        np.tile([math.pi / 2.0 + rotation, rotation], (3, 1)),
        rtol=0.0,
        atol=1e-15,
    )


def test_an_unpolarized_run_without_a_frame_writes_the_instrument_mount(
    tmp_path: Path,
) -> None:
    result = _simulator(
        tmp_path, frame=None, mount="alt-az", stokes=(1.0, 0.0, 0.0, 0.0)
    ).run(progress=False)
    assert result.receptors.frame is None
    telescope = _project(
        result, "ms", export_feed_label_order="x_east"
    ).uvdata.telescope
    assert list(telescope.mount_type) == ["alt-az"] * 3


def test_circular_feeds_carry_their_rotation_and_take_no_label_order(
    tmp_path: Path,
) -> None:
    receptors = {"default": {"basis": "circular", "feed_rotation_deg": ROTATION_DEG}}
    result = _simulator(
        tmp_path, frame="az_za", mount="alt-az", receptors=receptors
    ).run(progress=False)
    telescope = _project(result, "ms").uvdata.telescope
    assert telescope.feed_array.tolist() == [["r", "l"]] * 3
    rotation = math.radians(ROTATION_DEG)
    np.testing.assert_allclose(
        np.asarray(telescope.feed_angle),
        np.full((3, 2), rotation),
        rtol=0.0,
        atol=1e-15,
    )
    assert list(telescope.mount_type) == ["alt-az"] * 3
    with pytest.raises(FormatRepresentationError, match="linear feeds only"):
        _ = _project(result, "ms", export_feed_label_order="x_east")


# ---------------------------------------------------------------------------
# 2. What a format cannot hold is refused; what CASA misreads is warned about
# ---------------------------------------------------------------------------


_DIPOLE = {"mode": "analytic", "model": {"kind": "short_dipole"}}

#: Every kind of run whose antennas are written ``fixed``: frame, mount,
#: parked, Stokes, beams, and the offset of the written feed rotation from
#: ``feed_rotation_deg`` (degrees).  UVFITS refused each of them before queue
#: row 143; it now writes them with one warning.
FIXED_CASES = [
    pytest.param(
        "ludwig3", "fixed", False, (1.0, 1.0, 0.0, 0.0), None, 0.0, id="ludwig3-fixed"
    ),
    pytest.param(
        "ludwig3",
        "alt-az+nasmyth-r",
        True,
        (1.0, 1.0, 0.0, 0.0),
        None,
        PARKED_DEG + 90.0,
        id="ludwig3-parked-nasmyth",
    ),
    pytest.param(
        None,
        "fixed",
        False,
        (1.0, 0.0, 0.0, 0.0),
        None,
        0.0,
        id="no-frame-unpolarized",
    ),
    pytest.param(
        None, "fixed", False, (1.0, 1.0, 0.0, 0.0), _DIPOLE, 0.0, id="full-efield"
    ),
]


def _fixed_mount_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    from radiosim.io.standard_visibility import UvfitsFixedMountWarning

    return [
        str(entry.message)
        for entry in caught
        if issubclass(entry.category, UvfitsFixedMountWarning)
    ]


def _degrees_apart(first: np.ndarray, second: float) -> float:
    """The largest difference of two angles in degrees, modulo 360."""
    return float(np.max(np.abs(np.remainder(first - second + 180.0, 360.0) - 180.0)))


@pytest.mark.parametrize(
    ("frame", "mount", "parked", "stokes", "beams", "offset"), FIXED_CASES
)
def test_uvfits_writes_a_fixed_mount_with_one_warning_and_reads_it_back(
    tmp_path: Path,
    frame: str | None,
    mount: str,
    parked: bool,
    stokes: tuple[float, float, float, float],
    beams: dict[str, Any] | None,
    offset: float,
) -> None:
    """Owner answer R7-2: allow UVFITS ``fixed`` and warn that CASA misreads it."""
    from astropy.io import fits

    from radiosim.cli.workflow import check_workflow_document
    from radiosim.io.config import CliWorkflowConfig

    mapping = _mapping(tmp_path, frame=frame, parked=parked, stokes=stokes)
    if beams is not None:
        mapping["beams"] = beams
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    restamp_mount_types(simulator, mount)
    choices: dict[str, Any] = {
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
        **_UVFITS,
    }

    # Before the run: accepted, with the warning given once by each check.
    with warnings.catch_warnings(record=True) as checked:
        warnings.simplefilter("always")
        simulator.check_result_format(ResultFormat.UVFITS, **choices)
    (message,) = _fixed_mount_warnings(checked)
    assert "'A0', 'A1', 'A2'" in message
    assert "CASA 6.7.6 importuvfits reads MNTSTA 7 as ALT-AZ+BWG-L" in message
    workflow = CliWorkflowConfig.model_validate(
        {"save_results": True, "result_format": "uvfits", **choices}
    )
    with warnings.catch_warnings(record=True) as validated:
        warnings.simplefilter("always")
        rejections = check_workflow_document(
            workflow, runtime=simulator._resolved, instrument=simulator.instrument
        )
    assert rejections == []
    assert len(_fixed_mount_warnings(validated)) == 1

    # The save after a checked run writes the file and does not warn again.
    simulator.run(progress=False)
    with warnings.catch_warnings(record=True) as saved:
        warnings.simplefilter("always")
        written = simulator.save(
            tmp_path / "fixed.uvfits", format=ResultFormat.UVFITS, **choices
        )
    assert _fixed_mount_warnings(saved) == []

    # The file itself, read with Astropy: MNTSTA 7 and the angles in degrees.
    rotation = ROTATION_DEG + offset
    with fits.open(written) as hdul:
        table = hdul["AIPS AN"].data
        assert table["MNTSTA"].tolist() == [7, 7, 7]
        assert _degrees_apart(np.asarray(table["POLAA"]), 90.0 + rotation) < 1e-5
        assert _degrees_apart(np.asarray(table["POLAB"]), rotation) < 1e-5
    # pyuvdata reads its own code back as fixed, with the feed angles (it
    # holds them in float32 radians: 4.1e-8 rad measured for 215 degrees).
    telescope = _raw(written).telescope
    assert list(telescope.mount_type) == ["fixed"] * 3
    assert telescope.feed_array.tolist() == [["x", "y"]] * 3
    expected = np.tile(
        [math.pi / 2.0 + math.radians(rotation), math.radians(rotation)], (3, 1)
    )
    difference = (
        np.remainder(
            np.asarray(telescope.feed_angle, dtype=np.float64) - expected + math.pi,
            2.0 * math.pi,
        )
        - math.pi
    )
    assert float(np.max(np.abs(difference))) < 1e-7


def test_the_writer_warns_once_per_uvfits_export_and_never_for_a_measurement_set(
    tmp_path: Path,
) -> None:
    simulator = _simulator(tmp_path, frame="ludwig3", mount="fixed")
    simulator.run(progress=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = simulator.save(
            tmp_path / "fixed.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            **_UVFITS,
        )
        written = simulator.save(
            tmp_path / "fixed.ms",
            format=ResultFormat.MS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )
    # No check_result_format before: the writer gives the one warning.
    assert len(_fixed_mount_warnings(caught)) == 1
    with casacore_tables.table(str(written / "ANTENNA"), ack=False) as antenna:
        assert list(antenna.getcol("MOUNT")) == ["fixed"] * 3


def test_ludwig3_about_a_moved_boresight_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ludwig-3 about a tilted boresight is neither ``fixed`` nor ``alt-az``."""
    from dataclasses import replace

    from radiosim.core import receptor as receptor_module
    from radiosim.io.standard_visibility import exported_feeds

    result = _simulator(tmp_path, frame="ludwig3", mount="fixed").run(progress=False)

    class _Tilted:
        elevation_offset_rad = 0.01
        azimuth_offset_rad = 0.0

    real_plan = receptor_module.receptor_frame_plan

    def tilted(*args: Any, **kwargs: Any) -> Any:
        return tuple(
            replace(entry, pointing=_Tilted()) for entry in real_plan(*args, **kwargs)
        )

    monkeypatch.setattr(receptor_module, "receptor_frame_plan", tilted)
    with pytest.raises(FormatRepresentationError, match="pointing offset"):
        _ = exported_feeds(result)


_POINTING = {
    "mode": "analytic",
    "pointing": {"default": {"form": "azimuth_tilt", "elevation_offset_deg": 5.0}},
}


@pytest.mark.parametrize(
    ("frame", "stokes", "beams", "name", "message"),
    [
        ("ludwig3", (1.0, 1.0, 0.0, 0.0), _POINTING, "ms", "pointing offset"),
        ("ludwig3", (1.0, 1.0, 0.0, 0.0), _POINTING, "uvfits", "pointing offset"),
    ],
    ids=["pointing-ms", "pointing-uvfits"],
)
def test_the_feed_refusals_come_before_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: str | None,
    stokes: tuple[float, float, float, float],
    beams: dict[str, Any] | None,
    name: str,
    message: str,
) -> None:
    """``check_result_format`` and ``validate`` decide what ``save`` would refuse."""
    from radiosim.cli.workflow import check_workflow_document
    from radiosim.io.config import CliWorkflowConfig
    from radiosim.simulator.rime import RIMESimulator

    entries: list[str] = []
    solve = RIMESimulator.solve

    def watched(self: RIMESimulator, request: Any) -> Any:
        entries.append("solve")
        return solve(self, request)

    monkeypatch.setattr(RIMESimulator, "solve", watched)
    mapping = _mapping(tmp_path, frame=frame, stokes=stokes)
    if beams is not None:
        mapping["beams"] = beams
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    restamp_mount_types(simulator, "fixed")
    choices: dict[str, Any] = {
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
        **(_UVFITS if name == "uvfits" else {}),
    }
    result_format = ResultFormat(name)

    with pytest.raises(FormatRepresentationError, match=message):
        simulator.check_result_format(result_format, **choices)
    workflow = CliWorkflowConfig.model_validate(
        {"save_results": True, "result_format": name, **choices}
    )
    rejections = check_workflow_document(
        workflow, runtime=simulator._resolved, instrument=simulator.instrument
    )
    assert any(message in str(error) for error in rejections)
    assert entries == []

    # The writer refuses the same run with the same rule after it.
    simulator.run(progress=False)
    with pytest.raises(FormatRepresentationError, match=message):
        simulator.save(tmp_path / f"out.{name}", format=result_format, **choices)
    assert entries == ["solve"]


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_a_missing_parked_angle_is_refused_with_its_remedy_before_the_run(
    tmp_path: Path, name: str
) -> None:
    """The check reaching the feed rules first must not drop setup's remedy."""
    from radiosim.core.receptor import ParkedFeedAngleError

    simulator = _simulator(tmp_path, frame="ludwig3", mount="alt-az")
    with pytest.raises(
        ParkedFeedAngleError, match="Set receptors.default.parked_feed_angle_deg"
    ):
        simulator.check_result_format(
            ResultFormat(name),
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            **(_UVFITS if name == "uvfits" else {}),
        )


def test_a_run_the_feed_rules_accept_passes_the_check(tmp_path: Path) -> None:
    simulator = _simulator(tmp_path, frame="az_za", mount="alt-az")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulator.check_result_format(
            ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            **_UVFITS,
        )
    # Written alt-az, not fixed: no fixed-mount warning.
    assert _fixed_mount_warnings(caught) == []
    simulator.check_result_format(
        ResultFormat.MS, export_pol_convention="sum", export_feed_label_order="x_east"
    )


# ---------------------------------------------------------------------------
# 3. The linear label order
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ordered(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    work = tmp_path_factory.mktemp("label-order")
    simulator = _simulator(
        work, frame="az_za", mount="alt-az", stokes=(2.0, 0.6, 0.4, -0.2)
    )
    simulator.run(progress=False)
    written: dict[tuple[str, str], Path] = {}
    for name, result_format in (
        ("ms", ResultFormat.MS),
        ("uvfits", ResultFormat.UVFITS),
    ):
        for order in ("x_east", "x_north"):
            written[name, order] = simulator.save(
                work / f"{order}.{name}",
                format=result_format,
                export_pol_convention="sum",
                export_feed_label_order=order,
                **(_UVFITS if name == "uvfits" else {}),
            )
    return SimpleNamespace(simulator=simulator, written=written, work=work)


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_x_north_stores_yy_as_xx_and_yx_as_xy(
    ordered: SimpleNamespace, name: str
) -> None:
    east = _raw(ordered.written[name, "x_east"])
    north = _raw(ordered.written[name, "x_north"])
    east_codes = [int(code) for code in east.polarization_array]
    north_codes = [int(code) for code in north.polarization_array]
    swapped = {-5: -6, -6: -5, -7: -8, -8: -7}
    east_data = np.asarray(east.data_array)
    north_data = np.asarray(north.data_array)
    for slot, code in enumerate(north_codes):
        np.testing.assert_array_equal(
            north_data[:, :, slot], east_data[:, :, east_codes.index(swapped[code])]
        )
    np.testing.assert_array_equal(
        np.asarray(north.telescope.feed_angle),
        np.asarray(east.telescope.feed_angle)[:, ::-1],
    )
    # The file's x feed is RadioSim's Y: pi/2 west of the file's y.
    rotation = math.radians(ROTATION_DEG)
    np.testing.assert_allclose(
        np.asarray(north.telescope.feed_angle),
        np.tile([rotation, math.pi / 2.0 + rotation], (3, 1)),
        rtol=0.0,
        atol=2e-7,  # UVFITS stores single-precision degrees
    )


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_x_east_stores_the_result_as_computed(
    ordered: SimpleNamespace, name: str
) -> None:
    raw = _raw(ordered.written[name, "x_east"])
    expected = _project(
        ordered.simulator.result, name, export_feed_label_order="x_east"
    ).uvdata
    codes = [int(code) for code in raw.polarization_array]
    expected_codes = [int(code) for code in expected.polarization_array]
    for slot, code in enumerate(codes):
        np.testing.assert_array_equal(
            np.asarray(raw.data_array)[:, :, slot],
            np.asarray(expected.data_array)[:, :, expected_codes.index(code)],
        )


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_the_readers_undo_the_order_and_report_it(
    ordered: SimpleNamespace, name: str
) -> None:
    reader = read_measurement_set if name == "ms" else read_uvfits
    east = reader(ordered.written[name, "x_east"])
    north = reader(ordered.written[name, "x_north"])
    assert (east.export_feed_label_order, north.export_feed_label_order) == (
        "x_east",
        "x_north",
    )
    np.testing.assert_array_equal(east.visibilities, north.visibilities)
    assert (
        east.source_scientific_sha256
        == north.source_scientific_sha256
        == (ordered.simulator.result.scientific_sha256)
    )


@pytest.mark.parametrize("order", ["x_east", "x_north"])
def test_the_history_and_record_name_the_order_and_the_frame(
    ordered: SimpleNamespace, order: str
) -> None:
    history = str(_raw(ordered.written["ms", order]).history)
    record, lines = projection_record_from_history(history)
    assert record["export_feed_label_order"] == order
    assert any(line.startswith(f"export_feed_label_order={order};") for line in lines)
    assert "receptor_frame=az_za" in lines


def test_a_linear_record_without_the_order_is_refused(ordered: SimpleNamespace) -> None:
    history = str(_raw(ordered.written["uvfits", "x_east"]).history)
    record, _ = projection_record_from_history(history)
    del record["export_feed_label_order"]
    older = PROJECTION_HISTORY_PREFIX + json.dumps(record, separators=(",", ":"))
    with pytest.raises(FormatRepresentationError, match="no export_feed_label_order"):
        _ = projection_record_from_history(older)


def test_feed_angles_that_contradict_the_recorded_order_are_refused(
    ordered: SimpleNamespace, tmp_path: Path
) -> None:
    import shutil

    target = tmp_path / "swapped.ms"
    shutil.copytree(ordered.written["ms", "x_east"], target)
    with casacore_tables.table(str(target / "FEED"), readonly=False, ack=False) as feed:
        angles = feed.getcol("RECEPTOR_ANGLE")
        feed.putcol("RECEPTOR_ANGLE", angles[:, ::-1].copy())
    with pytest.raises(UnsafeResultInputError, match="contradicts the recorded"):
        _ = read_measurement_set(target)


# ---------------------------------------------------------------------------
# 4. The choice is required for linear MS and UVFITS exports, and only there
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_a_missing_order_is_refused_by_name_before_and_after_the_run(
    ordered: SimpleNamespace, tmp_path: Path, name: str
) -> None:
    result_format = ResultFormat(name)
    extra = _UVFITS if name == "uvfits" else {}
    with pytest.raises(
        FormatRepresentationError, match="export_feed_label_order is required"
    ):
        ordered.simulator.check_result_format(
            result_format, export_pol_convention="sum", **extra
        )
    with pytest.raises(
        FormatRepresentationError, match="export_feed_label_order is required"
    ):
        ordered.simulator.save(
            tmp_path / f"missing.{name}",
            format=result_format,
            export_pol_convention="sum",
            **extra,
        )
    assert not (tmp_path / f"missing.{name}").exists()


@pytest.mark.parametrize(
    "result_format", [ResultFormat.HDF5, ResultFormat.SUMMARY_JSON]
)
def test_the_order_is_refused_for_the_native_formats(
    ordered: SimpleNamespace, tmp_path: Path, result_format: ResultFormat
) -> None:
    with pytest.raises(ValueError, match="applies to the ms and uvfits"):
        ordered.simulator.save(
            tmp_path / "native", format=result_format, export_feed_label_order="x_east"
        )
    with pytest.raises(FormatRepresentationError, match="applies to the ms and uvfits"):
        ordered.simulator.check_result_format(
            result_format, export_feed_label_order="x_north"
        )


def test_simulate_refuses_the_missing_order_before_the_run(tmp_path: Path) -> None:
    layout = tmp_path / "layout.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\nA1 1 0 0 0 0 14\nA2 2 0 30 0 0 14\n",
        encoding="utf-8",
    )
    target = tmp_path / "result.ms"
    options = [
        "simulate",
        "--antenna-layout",
        str(layout),
        "--telescope-name",
        "Order Array",
        "--frequencies",
        "100",
        "--channel-widths-mhz",
        "1",
        "--latitude",
        "-30.7",
        "--longitude",
        "21.4",
        "--height",
        "1051.69",
        "--start-time",
        START_ISO,
        "--exposure-rule",
        "full_cadence",
        "--format",
        "ms",
        "--output",
        str(target),
        "--export-pol-convention",
        "sum",
    ]
    refused = CliRunner().invoke(cli, options)
    flat = " ".join(refused.output.split())
    assert refused.exit_code == 1
    assert "--export-feed-label-order" in flat
    assert not target.exists()
    stated = CliRunner().invoke(cli, [*options, "--export-feed-label-order", "x_north"])
    assert stated.exit_code == 0, stated.output
    assert read_measurement_set(target).export_feed_label_order == "x_north"


# ---------------------------------------------------------------------------
# 5. A RadioSim file read back as an instrument
# ---------------------------------------------------------------------------


def test_unknown_optics_reads_back_as_an_unspecified_mount(tmp_path: Path) -> None:
    """A file written with ``other`` loads as an instrument with no mount."""
    simulator = _simulator(tmp_path / "run", frame="az_za", mount=None)
    simulator.run(progress=False)
    written = simulator.save(
        tmp_path / "run" / "array.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
        **_UVFITS,
    )
    assert list(_raw(written).telescope.mount_type) == ["other"] * 3
    mapping = _mapping(tmp_path / "reload", frame="az_za")
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": str(written),
        "format": "uvfits",
        "telescope_name": "FeedArray",
    }
    reloaded = Simulator.from_mapping(mapping, base_dir=tmp_path / "reload")
    reloaded._ensure_instrument_state()
    assert [antenna.mount_type for antenna in reloaded.instrument.antennas] == [
        None
    ] * 3
