"""BBS row checks decided by the owner on 2026-12-03 (queue row 139, fix 53).

* ``empty_field_convention='oskar'`` refuses a row with fewer fields than its
  format, as OSKAR does: ``oskar_sky_load_named_columns`` refuses the whole file
  when a row's field count is not the format line's column count
  ("Number of fields for source %d does not match the expected number of
  columns"), and ``oskar_sky_load`` returns that error without trying its
  numeric layout.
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
    return load_bbs(str(path), precision=PrecisionConfig.standard(), **kwargs)


# --- (a) empty_field_convention='oskar' refuses a short row -----------------


def test_oskar_refuses_a_row_shorter_than_its_format_line(tmp_path):
    text = GAUSSIAN + NEEDS_CONVENTION + "p, POINT, 02:00:00, +30.00.00, 3\n"
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel, line 3: the row has 5 fields and its format line "
        r"has 8 columns\. Under empty_field_convention='oskar' a row with fewer "
        r"fields than its format is refused, as OSKAR refuses it",
    ):
        _load(tmp_path, text, empty_field_convention="oskar")
    # DP3 reads the missing fields as empty, so the same file loads under dp3.
    sky = _load(tmp_path, text, empty_field_convention="dp3")
    np.testing.assert_array_equal(sky.point.flux, [2.0, 3.0])


def test_oskar_refuses_a_short_row_of_dp3_default_layout(tmp_path):
    text = (
        "g, GAUSSIAN, 01:00:00, +20.00.00, 2, 0, 0, 0, , 1, 0\n"
        "p, POINT, 02:00:00, +30.00.00, 3\n"
    )
    with pytest.raises(
        ValueError,
        match=r"line 2: the row has 5 fields and DP3's default layout has 11 "
        r"columns\.",
    ):
        _load(tmp_path, text, empty_field_convention="oskar")


def test_a_short_row_is_refused_even_when_the_flux_limit_removes_it(tmp_path):
    """OSKAR refuses the file whatever the row's flux."""
    text = GAUSSIAN + NEEDS_CONVENTION + "p, POINT, 02:00:00, +30.00.00, 0.5\n"
    with pytest.raises(ValueError, match=r"line 3: the row has 5 fields"):
        _load(tmp_path, text, empty_field_convention="oskar", flux_limit=1.0)


def test_a_fixed_column_takes_no_field_in_the_count(tmp_path):
    text = (
        "Format = Name, Type=fixed'GAUSSIAN', Ra, Dec, I, MajorAxis, MinorAxis, "
        "Orientation\n"
        "g, 01:00:00, +20.00.00, 2, 30, , 0\n"
    )
    # Seven fields for the seven columns that are not fixed: read, MinorAxis 0.
    sky = _load(tmp_path, text, empty_field_convention="oskar")
    np.testing.assert_array_equal(sky.point.morphology.minor_arcsec, [0.0])
    with pytest.raises(ValueError, match=r"line 2: the row has 6 fields and its"):
        _load(tmp_path, text.replace(", , 0", ", "), empty_field_convention="oskar")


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
