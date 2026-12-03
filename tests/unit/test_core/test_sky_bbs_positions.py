"""BBS position columns: bare-number units, degree columns, both pairs (D23).

Expected positions are written out from the readers' own rules, never taken
from RadioSim:

* DP3 ``parmdb/SkymodelToSourceDB.cc``: ``string2pos`` reads ``RaH`` (hours)
  or ``RaD`` (degrees), adds ``RaM`` minutes and ``RaS`` seconds away from
  zero by the sign of the first part, then multiplies hours by 15;
  ``checkRaDec`` refuses ``Ra`` with any part column and ``RaH`` with
  ``RaD``. Column names are compared in lower case.
* OSKAR ``oskar_sky_column_type_from_name`` and ``oskar_sky_load_named_columns``:
  ``RaD``/``DecD`` and ``ra_deg``/``dec_deg`` are degrees, a bare ``Ra``/``Dec``
  is radians, and a format with more than one RA or Dec column is refused.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.bbs import load_bbs
from radiosim.io.config import BbsSourceConfig


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.standard(), **kwargs)


def _degrees(sky) -> tuple[list[float], list[float]]:
    point = sky.point
    return (
        [math.degrees(float(v)) for v in point.ra_rad],
        [math.degrees(float(v)) for v in point.dec_rad],
    )


FORMAT = "Format = Name, Type, Ra, Dec, I\n"


# ---------------------------------------------------------------------------
# plain_angle_unit (D23 item 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "line", "field"),
    [
        (FORMAT + "a, POINT, 0.3, 20deg, 1\n", 2, r"Ra=0\.3"),
        (FORMAT + "a, POINT, 10deg, -0.2, 1\n", 2, r"Dec=-0\.2"),
        ("# (Name, Type, Ra, Dec, I) = format\na, POINT, 1, 20deg, 1\n", 2, "Ra=1"),
        ("a, POINT, 01:00:00, 0.25, 1\n", 1, r"Dec=0\.25"),
    ],
    ids=["format-ra", "format-dec", "dp3-format", "dp3-default-layout"],
)
def test_a_bare_number_position_needs_plain_angle_unit(tmp_path, text, line, field):
    with pytest.raises(ValueError) as excinfo:
        _load(tmp_path, text)
    message = str(excinfo.value)
    assert re.match(rf".*sky\.skymodel, line {line}: {field} is a bare number", message)
    assert "plain_angle_unit: 'rad' or 'deg'. There is no default." in message


@pytest.mark.parametrize(
    ("unit", "ra_rad", "dec_rad"),
    [
        ("rad", 0.3, -0.2),
        ("deg", math.radians(0.3), math.radians(-0.2)),
    ],
)
def test_plain_angle_unit_gives_the_unit_of_bare_numbers(
    tmp_path, unit, ra_rad, dec_rad
):
    sky = _load(tmp_path, FORMAT + "a, POINT, 0.3, -0.2, 1\n", plain_angle_unit=unit)
    np.testing.assert_allclose(sky.point.ra_rad, [ra_rad], rtol=4e-16, atol=0)
    np.testing.assert_allclose(sky.point.dec_rad, [dec_rad], rtol=4e-16, atol=0)
    assert sky.provenance.reader_conventions == (
        ("bbs:sky.skymodel", "plain_angle_unit", unit),
    )


def test_plain_angle_unit_reads_dp3_default_layout_too(tmp_path):
    sky = _load(tmp_path, "a, POINT, 15, -30, 1\n", plain_angle_unit="deg")
    ra, dec = _degrees(sky)
    np.testing.assert_allclose([ra[0], dec[0]], [15.0, -30.0], rtol=1e-15)


def test_bare_numbers_on_some_rows_only_still_need_the_unit(tmp_path):
    text = FORMAT + "a, POINT, 01:00:00, 20deg, 1\nb, POINT, 0.5, 20deg, 1\n"
    with pytest.raises(ValueError, match=r"line 3: Ra=0\.5 is a bare number"):
        _load(tmp_path, text)


@pytest.mark.parametrize(
    "text",
    [
        FORMAT + "a, POINT, 01:00:00, +20.00.00, 1\n",
        FORMAT + "a, POINT, 15deg, 0.3rad, 1\n",
        "10.0 20.0 1\n",
    ],
    ids=["sexagesimal", "suffixes", "numeric-layout"],
)
def test_plain_angle_unit_is_refused_when_no_position_is_bare(tmp_path, text):
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel: plain_angle_unit='deg' was given, but the file has "
        r"no Ra or Dec given as a bare number",
    ):
        _load(tmp_path, text, plain_angle_unit="deg")


def test_numeric_layout_stays_in_degrees_without_a_statement(tmp_path):
    """D23 item 4: the headerless 12-column layout is unchanged."""
    sky = _load(tmp_path, "10.5 -20.25 1\n")
    np.testing.assert_allclose(_degrees(sky), [[10.5], [-20.25]], rtol=1e-15)
    assert sky.provenance.reader_conventions == ()


def test_plain_angle_unit_value_is_checked(tmp_path):
    with pytest.raises(ValueError, match="plain_angle_unit must be one of"):
        _load(tmp_path, FORMAT + "a, POINT, 0.3, 0.2, 1\n", plain_angle_unit="arcmin")


def test_config_passes_plain_angle_unit_to_the_loader():
    config = BbsSourceConfig(filename="sky.skymodel", plain_angle_unit="rad")
    assert config.plain_angle_unit == "rad"
    with pytest.raises(ValueError):
        BbsSourceConfig(filename="sky.skymodel", plain_angle_unit="hours")


# ---------------------------------------------------------------------------
# Degree and part columns (D23 item 6)
# ---------------------------------------------------------------------------


def dp3_string2pos(first, minutes, seconds, *, hours):
    """DP3 string2pos for part columns, transcribed (degrees out)."""
    deg = first
    ms = minutes + seconds / 60
    deg = deg - ms / 60 if deg < 0 else deg + ms / 60
    return deg * 15 if hours else deg


@pytest.mark.parametrize(
    ("header", "row", "ra_deg", "dec_deg"),
    [
        ("Name, Type, RaD, DecD, I", "a, POINT, 10.5, -20.25, 1", 10.5, -20.25),
        ("Name, Type, RAD, DECD, I", "a, POINT, 10.5, -20.25, 1", 10.5, -20.25),
        ("Name, Type, ra_deg, dec_deg, I", "a, POINT, 10.5, -20.25, 1", 10.5, -20.25),
        (
            "Name, Type, RaH, RaM, RaS, DecD, DecM, DecS, I",
            "a, POINT, 1, 30, 36, -30, 15, 18, 1",
            dp3_string2pos(1, 30, 36, hours=True),
            dp3_string2pos(-30, 15, 18, hours=False),
        ),
        (
            "Name, Type, RaD, RaM, DecD, DecM, I",
            "a, POINT, 10, 30, -0, 30, 1",
            dp3_string2pos(10, 30, 0, hours=False),
            dp3_string2pos(-0.0, 30, 0, hours=False),
        ),
    ],
    ids=[
        "dp3-oskar-degrees",
        "upper-case",
        "oskar-ra-deg",
        "dp3-hms",
        "dp3-minus-zero",
    ],
)
def test_degree_and_part_columns(tmp_path, header, row, ra_deg, dec_deg):
    sky = _load(tmp_path, f"Format = {header}\n{row}\n")
    np.testing.assert_allclose(sky.point.ra_rad, [math.radians(ra_deg)], rtol=4e-16)
    np.testing.assert_allclose(sky.point.dec_rad, [math.radians(dec_deg)], rtol=4e-16)
    assert sky.provenance.reader_conventions == ()


def test_degree_columns_make_a_dp3_style_format_line(tmp_path):
    sky = _load(tmp_path, "# (Name, Type, RaD, DecD, I) = format\na, POINT, 1, 2, 3\n")
    np.testing.assert_allclose(_degrees(sky), [[1.0], [2.0]], rtol=1e-15)


@pytest.mark.parametrize("value", ["10deg", "01:00:00", "1h"])
def test_degree_columns_hold_plain_numbers_only(tmp_path, value):
    with pytest.raises(ValueError, match=rf"line 2: rad={value} is not a plain number"):
        _load(tmp_path, f"Format = Name, Type, RaD, DecD, I\na, POINT, {value}, 2, 1\n")


# ---------------------------------------------------------------------------
# A format with both pairs, or with none (D23 item 7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (
            "Ra, Dec, RaD, DecD",
            r"right ascension in more than one column \(ra, rad\)\. DP3 and OSKAR "
            r"both refuse",
        ),
        ("RaH, RaD, Dec", r"right ascension in more than one column \(rah, rad\)"),
        (
            "RaD, ra_deg, Dec",
            r"right ascension in more than one column \(ra_deg, rad\)\. OSKAR "
            r"refuses \(DP3 does not read ra_deg\)",
        ),
        ("Ra, Dec, DecD", r"declination in more than one column \(dec, decd\)"),
        ("Ra, RaM, Dec", r"gives ram with ra\. DP3 adds minute"),
        ("Dec", r"the format has no right ascension column"),
        ("Ra", r"the format has no declination column"),
    ],
)
def test_a_format_must_give_each_coordinate_once(tmp_path, columns, message):
    """OSKAR's one-RA-one-Dec rule refuses these; DP3 checkRaDec all but ra_deg."""
    with pytest.raises(ValueError, match=r"sky\.skymodel, line 1: .*" + message):
        _load(tmp_path, f"Format = Name, Type, {columns}, I\na, POINT, 1, 2, 3, 4, 5\n")
