"""BBS reader defects that both reference readers decide alike (row 114).

Each expectation is DP3's and OSKAR's reading, from their source:

* quotes: DP3 ``nextValue`` does not split inside quotes and ``unquote``
  removes one pair around a value; OSKAR's ``split_tokens`` and
  ``oskar_string_trim(..., 1)`` do the same;
* an empty column name takes a field (DP3 ``SKIPFIELD``, OSKAR an empty
  column), and a trailing separator adds no column;
* a blank after a column name is its separator (DP3 ``getFormat``); OSKAR
  splits format lines and rows on commas and blanks alike;
* OSKAR's numeric row of 11 numbers is its older layout without a rotation
  measure (``oskar_sky_set_source_str``);
* DP3 refuses a position that is not finite (its RA and DEC bounds check).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.bbs import load_bbs
from radiosim.core.sky.operations.region import SkyRegion


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.standard(), **kwargs)


FORMAT = "Format = Name, Type, Ra, Dec, I\n"
GAUSSIAN = "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation\n"


@pytest.mark.parametrize("quoted", ["'1.5'", '"1.5"'])
def test_quoted_values_are_read_without_their_quotes(tmp_path, quoted):
    sky = _load(tmp_path, FORMAT + f"a, POINT, 10deg, 20deg, {quoted}\n")
    np.testing.assert_array_equal(sky.point.flux, [1.5])


def test_a_quoted_type_is_the_type(tmp_path):
    sky = _load(
        tmp_path,
        GAUSSIAN + "a, 'GAUSSIAN', 10deg, 20deg, 1, 30, 20, \n",
        empty_field_convention="oskar",
    )
    np.testing.assert_array_equal(sky.point.morphology.pa_deg, [0.0])
    with pytest.raises(ValueError, match=r"GAUSSIAN with empty or missing Orientation"):
        _load(tmp_path, GAUSSIAN + "a, 'GAUSSIAN', 10deg, 20deg, 1, 30, 20, \n")


def test_a_separator_inside_quotes_does_not_split(tmp_path):
    sky = _load(tmp_path, FORMAT + '"a,b", POINT, 10deg, 20deg, 1\n')
    assert [str(n) for n in sky.point.metadata.source_name] == ["a,b"]
    np.testing.assert_array_equal(sky.point.flux, [1.0])


def test_an_unclosed_quote_is_refused_by_line(tmp_path):
    with pytest.raises(ValueError, match=r"line 2: the row has an unclosed ' quote"):
        _load(tmp_path, FORMAT + "a, POINT, 10deg, 20deg, '1\n")


def test_an_empty_column_name_takes_a_field(tmp_path):
    sky = _load(
        tmp_path,
        "Format = Name, Type, , Ra, Dec, I\na, POINT, skipped, 10deg, 20deg, 1.5\n",
    )
    np.testing.assert_allclose(sky.point.ra_rad, [math.radians(10.0)], rtol=1e-15)
    np.testing.assert_array_equal(sky.point.flux, [1.5])


def test_an_unquoted_default_fills_an_empty_field(tmp_path):
    """OSKAR reads Name=value as a default (parse_header_columns); DP3 refuses it."""
    sky = _load(
        tmp_path, "Format = Name, Type, Ra, Dec, I=1.5\na, POINT, 10deg, 20deg,\n"
    )
    np.testing.assert_array_equal(sky.point.flux, [1.5])


def test_a_blank_separated_format_line_and_its_rows(tmp_path):
    sky = _load(
        tmp_path,
        "Format = Name Type Ra Dec I SpectralIndex ReferenceFrequency\n"
        "'a b' POINT 10deg 20deg 2.0 [-0.7, 0.1] 150e6\n",
    )
    assert [str(n) for n in sky.point.metadata.source_name] == ["a b"]
    np.testing.assert_array_equal(sky.point.flux, [2.0])
    np.testing.assert_array_equal(sky.point.spectral_coeffs, [[-0.7, 0.1]])


def test_oskar_eleven_number_rows_have_no_rotation_measure(tmp_path):
    sky = _load(tmp_path, "10 20 1 0 0 0 150e6 -0.7 30 20 45\n")
    morphology = sky.point.morphology
    np.testing.assert_array_equal(
        [morphology.major_arcsec[0], morphology.minor_arcsec[0], morphology.pa_deg[0]],
        [30.0, 20.0, 45.0],
    )
    assert sky.point.polarization is None


@pytest.mark.parametrize("count", [10, 13])
def test_oskar_rows_of_other_lengths_are_refused(tmp_path, count):
    row = " ".join(["10", "20", "1"] + ["0"] * (count - 3))
    with pytest.raises(ValueError, match=rf"line 1: {count} fields in OSKAR's numeric"):
        _load(tmp_path, row + "\n")


@pytest.mark.parametrize(
    ("text", "coordinate", "value"),
    [
        (FORMAT + "a, POINT, nandeg, 20deg, 1\n", "Ra", "nan"),
        (FORMAT + "a, POINT, 10deg, infdeg, 1\n", "Dec", "inf"),
        (FORMAT + "a, POINT, -inf:00:00, 20deg, 1\n", "Ra", "-inf"),
        ("nan 20 1\n", "Ra", "nan"),
    ],
)
def test_a_position_that_is_not_finite_is_refused(tmp_path, text, coordinate, value):
    region = SkyRegion.cone(ra_deg=10.0, dec_deg=20.0, radius_deg=30.0)
    for kwargs in ({}, {"region": region}):
        with pytest.raises(
            ValueError, match=rf"line \d: .*{coordinate} is {value} deg, which is not"
        ):
            _load(tmp_path, text, **kwargs)


def test_a_path_object_is_a_file_name(tmp_path):
    path = tmp_path / "sky.skymodel"
    path.write_text(FORMAT + "a, POINT, 10deg, 20deg, 1\n", encoding="utf-8")
    sky = load_bbs(path, precision=PrecisionConfig.standard())
    assert sky.model_name == "bbs:sky.skymodel"
    np.testing.assert_array_equal(sky.point.flux, [1.0])


def test_the_line_of_a_refused_row_survives_the_flux_limit(tmp_path):
    """A row the flux limit removes still counts in the line numbers."""
    region = SkyRegion.cone(ra_deg=10.0, dec_deg=20.0, radius_deg=30.0)
    with pytest.raises(ValueError) as excinfo:
        _load(
            tmp_path,
            FORMAT
            + "faint, POINT, 10deg, 20deg, 0.1\n"
            + "ok, POINT, 11deg, 21deg, 2\n"
            + "far, POINT, 12deg, 95deg, 2\n",
            flux_limit=1.0,
            region=region,
        )
    assert re.match(r".*sky\.skymodel, line 4: BBS source 'far'", str(excinfo.value))
