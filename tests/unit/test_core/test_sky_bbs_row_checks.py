"""BBS row checks decided by the owner on 2026-12-03 (queue row 139, fix 53).

* ``empty_field_convention='oskar'`` refuses a row with fewer fields than its
  format, as OSKAR does: ``oskar_sky_load_named_columns`` refuses the whole file
  when a row's field count is not the format line's column count
  ("Number of fields for source %d does not match the expected number of
  columns"), and ``oskar_sky_load`` returns that error without trying its
  numeric layout (which it tries only for a file without a format line, so a
  short row of DP3's default layout is not refused). OSKAR does not know DP3's
  ``fixed``: ``Type=fixed'POINT'`` is to it a column whose default is the text
  ``fixed'point'``, so under ``oskar`` such a column takes a field of every row
  and its fixed value is not used.
* ``flux_limit`` removes rows before any convention is required: a row whose
  Stokes I the limit removes is still checked, but needs no
  ``plain_angle_unit``, ``empty_field_convention`` or ``polarization_spectrum``,
  and does not shape the loaded model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.bbs import load_bbs

GAUSSIAN = "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation\n"
# A row that needs empty_field_convention (an empty MajorAxis).
NEEDS_CONVENTION = "g, GAUSSIAN, 01:00:00, +20.00.00, 2, , 1, 0\n"


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.double(), **kwargs)


# --- (a) empty_field_convention='oskar' refuses a short row -----------------


def test_oskar_refuses_a_row_shorter_than_its_format_line(tmp_path):
    text = GAUSSIAN + NEEDS_CONVENTION + "p, POINT, 02:00:00, +30.00.00, 3\n"
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel, line 3: the row has 5 fields and its format line "
        r"has 8 columns\. Under empty_field_convention='oskar' a row with fewer "
        r"fields than its format line is refused, as OSKAR refuses it",
    ):
        _load(
            tmp_path,
            text,
            gaussian_shape_frame="source",
            empty_field_convention="oskar",
        )
    # DP3 reads the missing fields as empty, so the same file loads under dp3.
    sky = _load(
        tmp_path, text, gaussian_shape_frame="source", empty_field_convention="dp3"
    )
    np.testing.assert_array_equal(sky.point.flux, [2.0, 3.0])


def test_a_short_row_of_dp3_default_layout_loads_under_oskar(tmp_path):
    """OSKAR reads a file without a format line in its numeric layout
    (``oskar_sky_load.c``), so it does not refuse this row; it loads as before."""
    text = (
        "g, GAUSSIAN, 01:00:00, +20.00.00, 2, 0, 0, 0, , 1, 0\n"
        "p, POINT, 02:00:00, +30.00.00, 3\n"
    )
    sky = _load(
        tmp_path, text, gaussian_shape_frame="source", empty_field_convention="oskar"
    )
    np.testing.assert_array_equal(sky.point.flux, [2.0, 3.0])


def test_a_short_row_is_refused_even_when_the_flux_limit_removes_it(tmp_path):
    """OSKAR refuses the file whatever the row's flux."""
    text = GAUSSIAN + NEEDS_CONVENTION + "p, POINT, 02:00:00, +30.00.00, 0.5\n"
    with pytest.raises(ValueError, match=r"line 3: the row has 5 fields"):
        _load(
            tmp_path,
            text,
            gaussian_shape_frame="source",
            empty_field_convention="oskar",
            flux_limit=1.0,
        )


FIXED_TYPE = (
    "Format = Name, Type=fixed'GAUSSIAN', Ra, Dec, I, MajorAxis, MinorAxis, "
    "Orientation\n"
)


def test_under_oskar_a_fixed_column_takes_a_field(tmp_path):
    """Eight fields for eight columns load, the Type field read as in OSKAR."""
    text = FIXED_TYPE + "g, GAUSSIAN, 01:00:00, +20.00.00, 2, 30, , 0\n"
    morphology = _load(
        tmp_path, text, gaussian_shape_frame="source", empty_field_convention="oskar"
    ).point.morphology
    np.testing.assert_array_equal(morphology.major_arcsec, [30.0])
    np.testing.assert_array_equal(morphology.minor_arcsec, [0.0])


def test_under_oskar_a_row_without_the_fixed_columns_field_is_refused(tmp_path):
    text = FIXED_TYPE + "g, 01:00:00, +20.00.00, 2, 30, , 0\n"
    with pytest.raises(
        ValueError, match=r"line 2: the row has 7 fields and its format line has 8"
    ):
        _load(
            tmp_path,
            text,
            gaussian_shape_frame="source",
            empty_field_convention="oskar",
        )
    # DP3 gives the fixed column no field, so dp3 reads the 7 fields as before.
    morphology = _load(
        tmp_path, text, gaussian_shape_frame="source", empty_field_convention="dp3"
    ).point.morphology
    np.testing.assert_array_equal(morphology.minor_arcsec, [1.0])


def test_under_oskar_a_fixed_value_is_not_used(tmp_path):
    """OSKAR reads the row's field; the fixed value is only unread default text."""
    text = (
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, "
        "ReferenceFrequency=fixed'150e6', MajorAxis, MinorAxis, Orientation\n"
        "g, GAUSSIAN, 01:00:00, +20.00.00, 2, [-0.7], 100e6, 30, , 0\n"
    )
    sky = _load(
        tmp_path, text, gaussian_shape_frame="source", empty_field_convention="oskar"
    )
    np.testing.assert_array_equal(sky.point.ref_freq, [100e6])


# --- (b) flux_limit removes rows before conventions are required ------------


@pytest.mark.parametrize(
    "removed_row",
    [
        # plain_angle_unit: a bare-number Ra.
        "b, POINT, 15.0, +30.00.00, 0.5, 0, 0, 0, [], \n",
        # empty_field_convention: a Gaussian with an empty MajorAxis.
        "b, GAUSSIAN, 02:00:00, +30.00.00, 0.5, 0, 0, 0, [], , , 1, 0\n",
        # polarization_spectrum: Q on a spectral slope, no RotationMeasure.
        "b, POINT, 02:00:00, +30.00.00, 0.5, 0.1, 0, 0, [-0.7], \n",
        # empty_field_convention: an empty Stokes I is 1 Jy (DP3) or 0 Jy
        # (OSKAR), both below a limit of 2 Jy.
        "b, POINT, 02:00:00, +30.00.00, , 0, 0, 0, [], \n",
    ],
    ids=["plain_angle_unit", "gaussian-axis", "polarization_spectrum", "stokes-i"],
)
def test_a_row_the_flux_limit_removes_needs_no_convention(tmp_path, removed_row):
    text = (
        "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, "
        "ReferenceFrequency='150e6', MajorAxis, MinorAxis, Orientation\n"
        "a, POINT, 01:00:00, +20.00.00, 5, 0, 0, 0, [-0.7], \n" + removed_row
    )
    sky = _load(tmp_path, text, flux_limit=2.0)
    np.testing.assert_array_equal(sky.point.flux, [5.0])
    assert sky.provenance.reader_conventions == ()


def test_a_row_the_flux_limit_keeps_is_still_asked(tmp_path):
    """A row at exactly the limit is kept, so it needs the convention."""
    text = "Format = Name, Type, Ra, Dec, I\nb, POINT, 15.0, 20.0, 2\n"
    with pytest.raises(ValueError, match=r"line 2: Ra=15\.0 is a bare number.*state "):
        _load(tmp_path, text, flux_limit=2.0)


@pytest.mark.parametrize(
    ("text", "flux_limit"),
    [
        # DP3's 1 Jy reaches a limit of 1 Jy, so the reading decides.
        ("Format = Name, Type, Ra, Dec, I\nb, POINT, 01:00:00, +20.00.00, \n", 1.0),
        # A row without its Stokes I field: DP3 removes it, OSKAR refuses the file.
        ("Format = Name, Type, Ra, Dec, I\nb, POINT, 01:00:00, +20.00.00\n", 2.0),
    ],
    ids=["empty-at-1-jy", "short-row"],
)
def test_a_stokes_i_the_reading_decides_still_needs_the_convention(
    tmp_path, text, flux_limit
):
    with pytest.raises(ValueError, match=r"line 2: BBS source 'b': .*state "):
        _load(tmp_path, text, flux_limit=flux_limit)


def test_a_convention_only_removed_rows_need_is_refused(tmp_path):
    text = (
        "Format = Name, Type, Ra, Dec, I\n"
        "a, POINT, 01:00:00, +20.00.00, 5\n"
        "b, POINT, 15.0, 20.0, 0.5\n"
    )
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel: plain_angle_unit='deg' was given, but only rows "
        r"that flux_limit removes need it, so it has no meaning here\. Remove it\.",
    ):
        _load(tmp_path, text, flux_limit=1.0, plain_angle_unit="deg")


def test_a_row_the_flux_limit_removes_is_still_checked(tmp_path):
    text = (
        "Format = Name, Type, Ra, Dec, I\n"
        "a, POINT, 01:00:00, +20.00.00, 5\n"
        "b, POINT, nan, 20.0, 0.5\n"
    )
    with pytest.raises(ValueError, match=r"line 3: BBS source 'b': Ra is nan deg"):
        _load(tmp_path, text, flux_limit=1.0)


def test_a_row_the_flux_limit_removes_does_not_shape_the_model(tmp_path):
    """The model is the one loaded from the file without the removed row."""
    header = (
        "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation, "
        "SpectralIndex, LogarithmicSI, ReferenceFrequency\n"
    )
    kept = "a, POINT, 01:00:00, +20.00.00, 5, 0, 0, 0, [-0.7], true, 150e6\n"
    removed = (
        "g, GAUSSIAN, 02:00:00, +30.00.00, 0.5, 30, 20, 10, [-0.7, 0.1], false, 150e6\n"
    )
    with_removed = _load(tmp_path, header + kept + removed, flux_limit=1.0).point
    without = _load(tmp_path, header + kept, flux_limit=1.0).point
    assert with_removed.morphology is None
    assert with_removed.spectral_coeffs is None
    assert without.morphology is None
    assert without.spectral_coeffs is None
    np.testing.assert_array_equal(with_removed.flux, without.flux)


# --- A format line with a fixed column needs empty_field_convention ---------

# The reviewer's five files (verify 53, round 2), each with no empty field: OSKAR
# 0.3.0 loads every one, reading the row's field for the fixed column.
FIXED_FILES = {
    "type-gaussian": (
        "Format = Name, Type=fixed'GAUSSIAN', Ra, Dec, I, MajorAxis, MinorAxis, "
        "Orientation\ng, GAUSSIAN, 01:00:00, +20.00.00, 2, 30, 20, 10\n"
    ),
    "type-point": (
        "Format = Name, Type=fixed'POINT', Ra, Dec, I, Q\n"
        "a, POINT, 01:00:00, +20.00.00, 2, 0\n"
    ),
    "stokes-i": (
        "Format = Name, Type, Ra, Dec, I=fixed'7', Q\n"
        "a, POINT, 01:00:00, +20.00.00, 2, 0\n"
    ),
    "reference-frequency": (
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, "
        "ReferenceFrequency=fixed'150e6'\n"
        "a, POINT, 01:00:00, +20.00.00, 2, [-0.7], 100e6\n"
    ),
    "ra": (
        "Format = Name, Type, Ra=fixed'01:00:00', Dec, I\na, POINT, 02:00:00, +20.00.00, 2\n"
    ),
}
_RECORDED = {
    convention: (("bbs:sky.skymodel", "empty_field_convention", convention),)
    for convention in ("dp3", "oskar")
}


@pytest.mark.parametrize("name", list(FIXED_FILES))
def test_under_oskar_a_complete_fixed_column_row_loads_as_in_oskar(tmp_path, name):
    # Only the Gaussian's shape needs the frame it is measured in.
    shape = {"gaussian_shape_frame": "source"} if name == "type-gaussian" else {}
    sky = _load(tmp_path, FIXED_FILES[name], empty_field_convention="oskar", **shape)
    point = sky.point
    assert sky.provenance.reader_conventions == _RECORDED["oskar"] + tuple(
        ("bbs:sky.skymodel", key, value) for key, value in shape.items()
    )
    np.testing.assert_array_equal(point.flux, [2.0])
    np.testing.assert_array_equal(point.stokes_q, [0.0])
    if name == "type-gaussian":
        np.testing.assert_array_equal(point.morphology.major_arcsec, [30.0])
        np.testing.assert_array_equal(point.morphology.minor_arcsec, [20.0])
        np.testing.assert_array_equal(point.morphology.pa_deg, [10.0])
    if name == "reference-frequency":
        np.testing.assert_array_equal(point.ref_freq, [100e6])
    expected_ra = 30.0 if name == "ra" else 15.0
    np.testing.assert_allclose(np.rad2deg(point.ra_rad), [expected_ra], rtol=1e-14)


@pytest.mark.parametrize("name", list(FIXED_FILES))
def test_a_fixed_column_without_a_convention_is_refused(tmp_path, name):
    column = FIXED_FILES[name].split("=fixed")[0].rsplit(", ", 1)[-1]
    with pytest.raises(
        ValueError,
        match=rf"sky\.skymodel, line 1: the format line gives {column} a fixed "
        r"value\. DP3 gives such a column no field of the rows and every row the "
        r"fixed value; OSKAR does not know 'fixed', so the column takes a field "
        r"of every row and the fixed value is not used\. .*state "
        r"empty_field_convention: 'dp3' or 'oskar'",
    ):
        _load(tmp_path, FIXED_FILES[name])


@pytest.mark.parametrize(
    ("name", "flux", "stokes_q", "ref_freq"),
    [("stokes-i", 7.0, 2.0, 0.0), ("reference-frequency", 2.0, 0.0, 150e6)],
)
def test_under_dp3_a_fixed_column_is_read_as_dp3_reads_it(
    tmp_path, name, flux, stokes_q, ref_freq
):
    sky = _load(tmp_path, FIXED_FILES[name], empty_field_convention="dp3")
    assert sky.provenance.reader_conventions == _RECORDED["dp3"]
    np.testing.assert_array_equal(sky.point.flux, [flux])
    np.testing.assert_array_equal(sky.point.stokes_q, [stokes_q])
    np.testing.assert_array_equal(sky.point.ref_freq, [ref_freq])


@pytest.mark.parametrize("name", ["type-gaussian", "type-point", "ra"])
def test_under_dp3_a_field_for_a_fixed_column_shifts_the_row(tmp_path, name):
    """DP3 reads the field after Ra as Dec and the one after Dec as I, as before."""
    with pytest.raises(ValueError, match=r"line 2: could not convert string to float"):
        _load(tmp_path, FIXED_FILES[name], empty_field_convention="dp3")


def test_under_oskar_the_format_keeps_its_defaults(tmp_path):
    text = (
        "Format = Name, Type=fixed'POINT', Ra, Dec, I, ReferenceFrequency='150e6', "
        "SpectralIndex\na, POINT, 01:00:00, +20.00.00, 2, , [-0.7]\n"
    )
    sky = _load(tmp_path, text, empty_field_convention="oskar")
    np.testing.assert_array_equal(sky.point.ref_freq, [150e6])


def test_a_default_layout_row_without_stokes_i_names_oskars_numeric_layout(tmp_path):
    """Under oskar the parent's refusal stays; OSKAR is not said to refuse it."""
    with pytest.raises(
        ValueError,
        match=r"line 1: BBS source 'a': the row ends before its Stokes I field, and "
        r"there is no default\. "
        r"Under empty_field_convention='oskar' this is refused; OSKAR reads a "
        r"file without a format line in its numeric layout, so it has no reading "
        r"of this row\.",
    ):
        _load(tmp_path, "a, POINT, 10deg, 20deg\n", empty_field_convention="oskar")
