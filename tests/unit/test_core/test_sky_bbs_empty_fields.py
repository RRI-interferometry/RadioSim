"""BBS empty Stokes I and Gaussian shape fields: ``empty_field_convention`` (row 133).

Expected values are the readers' own, from their source:

* DP3 ``parmdb/SkymodelToSourceDB.cc``: ``string2real(..., INr, 1.)`` gives an
  empty or absent Stokes I 1 Jy (line 797); a GAUSSIAN's empty or absent
  ``MajorAxis``, ``MinorAxis`` and ``Orientation`` are 1 (arcsec, arcsec,
  degrees; lines 887-889).
* OSKAR ``oskar_sky_load_named_columns``: an empty field is 0; a format
  without a Stokes I column ("need a Stokes I column") and a row whose field
  count differs from the format are refused, so under ``oskar`` a row with
  fewer fields than its format line is refused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.bbs import load_bbs
from radiosim.io.config import BbsSourceConfig


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.double(), **kwargs)


ORDINARY = "Format = Name, Type, Ra, Dec, I, LogarithmicSI='false'\n"
GAUSSIAN = "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation\n"


@pytest.mark.parametrize(("convention", "stokes_i"), [("dp3", 1.0), ("oskar", 0.0)])
def test_empty_stokes_i_is_read_as_the_stated_reader_does(
    tmp_path, convention, stokes_i
):
    # LogarithmicSI=false keeps a 0 Jy component (a logarithmic one is dropped).
    # Each row has a field for every column, as OSKAR needs.
    sky = _load(
        tmp_path,
        ORDINARY + "a, POINT, 10deg, 20deg, 2.5, \nb, POINT, 11deg, 21deg, , \n",
        empty_field_convention=convention,
    )
    np.testing.assert_array_equal(sky.point.flux, [2.5, stokes_i])
    assert sky.provenance.reader_conventions == (
        ("bbs:sky.skymodel", "empty_field_convention", convention),
    )


@pytest.mark.parametrize(
    "text",
    [
        "Format = Name, Type, Ra, Dec\na, POINT, 10deg, 20deg\n",
        "Format = Name, Type, Ra, Dec, I\na, POINT, 10deg, 20deg\n",
        "a, POINT, 10deg, 20deg\n",
    ],
    ids=["no-column", "short-row", "dp3-default-short-row"],
)
def test_a_missing_stokes_i_is_1_jy_under_dp3(tmp_path, text):
    sky = _load(tmp_path, text, empty_field_convention="dp3")
    np.testing.assert_array_equal(sky.point.flux, [1.0])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "Format = Name, Type, Ra, Dec\na, POINT, 10deg, 20deg\n",
            r"line 2: BBS source 'a': the format has no Stokes I column .*"
            r"Under empty_field_convention='oskar' this is refused",
        ),
        (
            "Format = Name, Type, Ra, Dec, I\na, POINT, 10deg, 20deg\n",
            r"line 2: the row has 4 fields and its format line has 5 columns\. "
            r"Under empty_field_convention='oskar' a row with fewer fields than "
            r"its format line is refused",
        ),
    ],
    ids=["no-column", "short-row"],
)
def test_a_missing_stokes_i_is_refused_under_oskar(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, text, empty_field_convention="oskar")


@pytest.mark.parametrize(
    ("axes", "dp3", "oskar"),
    [
        (", , ", (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
        ("30, , 10", (30.0, 1.0, 10.0), (30.0, 0.0, 10.0)),
        (", 20, 10", (1.0, 20.0, 10.0), (0.0, 20.0, 10.0)),
        ("30, 20, ", (30.0, 20.0, 1.0), (30.0, 20.0, 0.0)),
        # OSKAR refuses a row with fewer fields than its format.
        ("30, 20", (30.0, 20.0, 1.0), None),
    ],
    ids=["all-empty", "minor", "major", "orientation", "orientation-missing"],
)
@pytest.mark.parametrize("convention", ["dp3", "oskar"])
def test_empty_gaussian_shape_is_read_as_the_stated_reader_does(
    tmp_path, axes, dp3, oskar, convention
):
    text = (
        GAUSSIAN + "a, GAUSSIAN, 10deg, 20deg, 1, 40, 30, 5\n"
        f"b, GAUSSIAN, 11deg, 21deg, 1, {axes}\n"
    )
    expected = dp3 if convention == "dp3" else oskar
    if expected is None:
        with pytest.raises(ValueError, match=r"line 3: the row has 7 fields"):
            _load(
                tmp_path,
                text,
                empty_field_convention=convention,
                gaussian_shape_frame="source",
            )
        return
    sky = _load(
        tmp_path, text, empty_field_convention=convention, gaussian_shape_frame="source"
    )
    morphology = sky.point.morphology
    np.testing.assert_array_equal(morphology.major_arcsec, [40.0, expected[0]])
    np.testing.assert_array_equal(morphology.minor_arcsec, [30.0, expected[1]])
    np.testing.assert_array_equal(morphology.pa_deg, [5.0, expected[2]])


def test_missing_shape_columns_are_read_as_the_stated_reader_does(tmp_path):
    text = (
        "Format = Name, Type, Ra, Dec, I, MajorAxis\na, GAUSSIAN, 10deg, 20deg, 1, 30\n"
    )
    morphology = _load(
        tmp_path, text, empty_field_convention="dp3", gaussian_shape_frame="source"
    ).point.morphology
    np.testing.assert_array_equal(
        [morphology.major_arcsec[0], morphology.minor_arcsec[0], morphology.pa_deg[0]],
        [30.0, 1.0, 1.0],
    )


@pytest.mark.parametrize(
    "text",
    [
        ORDINARY + "a, POINT, 10deg, 20deg, 2.5, \n",
        GAUSSIAN + "a, GAUSSIAN, 10deg, 20deg, 1, 30, 20, 0\n",
        GAUSSIAN + "a, GAUSSIAN, 10deg, 20deg, 1, 30, 30, \n",
        GAUSSIAN + "a, POINT, 10deg, 20deg, 1, , , \n",
        "10.0 20.0 1\n",
    ],
    ids=["filled", "zeros", "circular", "point", "numeric-layout"],
)
def test_empty_field_convention_is_refused_when_no_field_needs_it(tmp_path, text):
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel: empty_field_convention='oskar' was given, but the "
        r"file has no empty or missing Stokes I",
    ):
        _load(
            tmp_path,
            text,
            empty_field_convention="oskar",
            gaussian_shape_frame="source",
        )


def test_config_carries_empty_field_convention():
    config = BbsSourceConfig(filename="sky.skymodel", empty_field_convention="dp3")
    assert config.empty_field_convention == "dp3"
    with pytest.raises(ValueError):
        BbsSourceConfig(filename="sky.skymodel", empty_field_convention="wsclean")
