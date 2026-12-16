"""Tests for BBS sky loader edge cases and the BBS writer.

Expected values are computed by hand from the text each test writes. The rules
come from DP3 (``parmdb/SkymodelToSourceDB.cc``), the owner of the format.
"""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.bbs import load_bbs, write_bbs
from radiosim.core.sky.operations.factories import create_from_arrays


def _load(
    tmp_path: Path,
    text: str,
    *,
    precision: PrecisionConfig | None = None,
    **conventions: str,
):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(
        str(path), precision=precision or PrecisionConfig.double(), **conventions
    )


def _point(tmp_path: Path, text: str, **conventions: str):
    point = _load(tmp_path, text, **conventions).point
    assert point is not None
    return point


def test_bbs_loader_parses_wsclean_format_with_metadata(tmp_path):
    model_file = tmp_path / "sources.skymodel"
    model_file.write_text(
        "\n".join(
            [
                "Format = Name, Type, Ra, Dec, I, Q, U, V, "
                "ReferenceFrequency='150000000', SpectralIndex, RotationMeasure, "
                "MajorAxis, MinorAxis, Orientation",
                "bright, GAUSSIAN, 180deg, -30deg, 2.5, 0.2, 0.1, 0.0, , "
                "[-0.7,-0.05], 1.5, 30.0, 20.0, 45.0",
                "dim, POINT, 181deg, -31deg, 0.5, 0, 0, 0, , [-0.8], 0, 0, 0, 0",
            ]
        )
    )

    sky = load_bbs(
        str(model_file),
        flux_limit=1.0,
        precision=PrecisionConfig.double(),
        gaussian_shape_frame="source",
    )

    assert sky.n_point_sources == 1
    assert sky.reference_frequency == 150_000_000.0
    assert sky.point is not None
    np.testing.assert_allclose(np.rad2deg(sky.point.ra_rad), [180.0])
    np.testing.assert_allclose(np.rad2deg(sky.point.dec_rad), [-30.0])
    np.testing.assert_allclose(sky.point.flux, [2.5])
    np.testing.assert_allclose(sky.point.stokes_q, [0.2])
    np.testing.assert_allclose(sky.point.stokes_u, [0.1])
    assert sky.point.polarization is not None
    np.testing.assert_allclose(sky.point.polarization.rotation_measure, [1.5])
    np.testing.assert_allclose(sky.point.ref_freq, [150_000_000.0])
    assert sky.point.morphology is not None
    np.testing.assert_allclose(sky.point.morphology.major_arcsec, [30.0])
    np.testing.assert_allclose(sky.point.morphology.minor_arcsec, [20.0])
    np.testing.assert_allclose(sky.point.morphology.pa_deg, [45.0])
    np.testing.assert_allclose(sky.point.spectral_coeffs, [[-0.7, -0.05]])
    assert sky.point.metadata is not None
    np.testing.assert_array_equal(sky.point.metadata.source_name, np.array(["bright"]))


def test_bbs_loader_missing_file_has_actionable_error(tmp_path):
    missing = tmp_path / "missing.skymodel"

    with pytest.raises(OSError, match="Could not open BBS sky model file"):
        load_bbs(str(missing), precision=PrecisionConfig.double())


# ---------------------------------------------------------------------------
# Right ascension: the sign of a negative zero hour field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "hours"),
    [
        ("-00:30:00", -0.5),
        ("-0:00:36", -0.01),
        ("-00h30m00s", -0.5),
        ("-00h00m36", -0.01),
        # The letter form used to add the minutes to a negative hour.
        ("-01h30m00s", -1.5),
        ("-01:30:00", -1.5),
        ("+00:30:00", 0.5),
        ("00h30m00s", 0.5),
    ],
)
def test_ra_sign_is_read_from_the_text(tmp_path, text, hours):
    point = _point(
        tmp_path,
        f"Format = Name, Type, Ra, Dec, I\na, POINT, {text}, +10.00.00, 2.0\n",
    )
    np.testing.assert_allclose(
        point.ra_rad, [hours * math.pi / 12.0], rtol=4 * np.finfo(float).eps
    )


# ---------------------------------------------------------------------------
# Format-line values: a default takes a field of each row, a fixed value none
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "item",
    [
        "Type=fixed'POINT'",
        'Type=fixed"POINT"',
        "Type=FIXED'POINT'",
        "Type = Fixed'POINT'",
    ],
)
def test_fixed_format_value_takes_no_field(tmp_path, item):
    """DP3 SkymodelToSourceDB.cc:760-761: a fixed column is not in the rows.

    DP3 and OSKAR read a fixed column differently, so the file needs
    empty_field_convention; dp3 is DP3's reading.
    """
    point = _load(
        tmp_path,
        f"# (Name, {item}, Ra, Dec, I, ReferenceFrequency='150e6', SpectralIndex) "
        "= format\n"
        "a, 10deg, 20deg, 2.0, , [-0.8]\n"
        "b, 11deg, 21deg, 3.0, 140e6, [-0.5]\n",
        empty_field_convention="dp3",
    ).point
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0, 11.0]))
    np.testing.assert_array_equal(point.dec_rad, np.deg2rad([20.0, 21.0]))
    np.testing.assert_array_equal(point.flux, [2.0, 3.0])
    np.testing.assert_array_equal(point.ref_freq, [150e6, 140e6])
    np.testing.assert_array_equal(point.spectral_index, [-0.8, -0.5])


def test_fixed_values_apply_to_every_row_and_set_the_header_frequency(tmp_path):
    sky = _load(
        tmp_path,
        "Format = Type=fixed'GAUSSIAN', Name, SpectralIndex=fixed'[-0.7,0.1]', Ra, "
        "ReferenceFrequency=fixed'74e6', Dec, I, MajorAxis, MinorAxis, "
        'Orientation=fixed"12.5"\n'
        "a, 10deg, 20deg, 2.0, 30, 15\n"
        "b, 11deg, 21deg, 3.0, 40, 25\n",
        empty_field_convention="dp3",
        gaussian_shape_frame="source",
    )
    point = sky.point
    assert sky.reference_frequency == 74e6
    np.testing.assert_array_equal(point.ref_freq, [74e6, 74e6])
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0, 11.0]))
    np.testing.assert_array_equal(point.flux, [2.0, 3.0])
    np.testing.assert_array_equal(point.spectral_coeffs, [[-0.7, 0.1]] * 2)
    np.testing.assert_array_equal(point.morphology.major_arcsec, [30.0, 40.0])
    np.testing.assert_array_equal(point.morphology.minor_arcsec, [15.0, 25.0])
    np.testing.assert_array_equal(point.morphology.pa_deg, [12.5, 12.5])


def test_short_row_with_a_fixed_value_takes_the_defaults(tmp_path):
    point = _load(
        tmp_path,
        "# (Name, Type=fixed'POINT', Ra, Dec, I, ReferenceFrequency='150e6') = format\n"
        "a, 10deg, 20deg, 2.0\n",
        empty_field_convention="dp3",
    ).point
    np.testing.assert_array_equal(point.flux, [2.0])
    np.testing.assert_array_equal(point.ref_freq, [150e6])


def test_default_format_value_still_takes_a_field(tmp_path):
    """The other half of the rule: a default column is present in every row."""
    point = _point(
        tmp_path,
        "Format = Name, Type='POINT', Ra, Dec, I='1.5', SpectralIndex='[-0.7,0.1]', "
        "ReferenceFrequency='150e6'\n"
        "a, , 10deg, 20deg, , , \n"
        "b, POINT, 11deg, 21deg, 3.0, [-0.5], 1.4e8\n",
    )
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0, 11.0]))
    np.testing.assert_array_equal(point.flux, [1.5, 3.0])
    np.testing.assert_array_equal(point.spectral_coeffs, [[-0.7, 0.1], [-0.5, 0.0]])
    np.testing.assert_array_equal(point.ref_freq, [150e6, 1.4e8])


def test_double_quoted_default_is_read(tmp_path):
    sky = _load(
        tmp_path,
        'Format = Name, Type, Ra, Dec, I, ReferenceFrequency="150e6", '
        'SpectralIndex="[-0.7,0.1]", Q\n'
        "a, POINT, 10deg, 20deg, 2.0, , , 0.25\n",
        polarization_spectrum="follows_stokes_i",
    )
    assert sky.reference_frequency == 150e6
    np.testing.assert_array_equal(sky.point.ref_freq, [150e6])
    np.testing.assert_array_equal(sky.point.spectral_coeffs, [[-0.7, 0.1]])
    np.testing.assert_array_equal(sky.point.stokes_q, [0.25])


def test_row_without_a_name_is_a_patch_when_type_is_fixed(tmp_path):
    """DP3 SkymodelToSourceDB.cc:895-898: no Name and a Patch defines a patch."""
    header = "# (Name, Type=fixed'POINT', Patch, Ra, Dec, I) = format\n"
    point = _load(
        tmp_path,
        header + ", centre, 10deg, 20deg,\na, centre, 11deg, 21deg, 2.0\n",
        empty_field_convention="dp3",
    ).point
    np.testing.assert_array_equal(point.flux, [2.0])
    with pytest.raises(ValueError, match=r"line 2: .*neither a Name nor a Patch"):
        _load(
            tmp_path, header + ", , 10deg, 20deg, 2.0\n", empty_field_convention="dp3"
        )


# ---------------------------------------------------------------------------
# Empty Stokes I and empty Gaussian axes: DP3, OSKAR and WSClean differ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spectral", ["[-0.7], true", "[0.5], false"])
def test_empty_stokes_i_needs_empty_field_convention(tmp_path, spectral):
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel, line 3: BBS source 'b': Stokes I is empty\. .*"
        r"state empty_field_convention: 'dp3' or 'oskar'\. There is no default\.",
    ):
        _load(
            tmp_path,
            "Format = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, "
            "ReferenceFrequency='150e6'\n"
            "a, POINT, 10deg, 20deg, 2.0, [-0.7], true, \n"
            f"b, POINT, 11deg, 21deg, , {spectral}, \n",
        )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "Format = Name, Type, Ra, Dec\na, POINT, 10deg, 20deg\n",
            r"line 2: BBS source 'a': the format has no Stokes I column and no "
            r"default for it\. DP3 reads it as 1 Jy; OSKAR and WSClean .* OSKAR "
            r"refuses a file without the column .*empty_field_convention",
        ),
        (
            "Format = Name, Type, Ra, Dec, I\na, POINT, 10deg, 20deg\n",
            r"line 2: BBS source 'a': the row ends before its Stokes I field, and "
            r"there is no default\. .*empty_field_convention",
        ),
        (
            "10.0 20.0\n",
            r"line 1: the row has no Stokes I value, the third column of "
            r"OSKAR's numeric layout\.$",
        ),
        (
            "a, POINT, 10:00:00, 20.00.00, , 0, 0, 0\n",
            r"line 1: BBS source 'a': Stokes I is empty\. DP3 reads it as 1 Jy; "
            r"OSKAR reads a file without a format line in its numeric layout, and "
            r"WSClean needs a format line\. .*empty_field_convention",
        ),
        (
            "a, POINT, 10:00:00, 20.00.00\n",
            r"line 1: BBS source 'a': the row ends before its Stokes I field, and "
            r"there is no default\. DP3 reads it as 1 Jy; OSKAR reads a file "
            r"without a format line in its numeric layout",
        ),
    ],
    ids=[
        "no-column",
        "short-row",
        "fixed-columns",
        "dp3-default-empty",
        "dp3-default-short-row",
    ],
)
def test_missing_stokes_i_needs_empty_field_convention(tmp_path, text, message):
    """Without a statement every reading of a missing Stokes I is refused."""
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, text)


@pytest.mark.parametrize(
    ("ra", "dec", "message"),
    [
        ("h", "20deg", r"line 2: Ra 'h' has no number\."),
        ("hms", "20deg", r"line 2: Ra 'hms' has no number\."),
        ("10deg", "d", r"line 2: Dec 'd' has no number\."),
        ("10deg", "dms", r"line 2: Dec 'dms' has no number\."),
    ],
)
def test_position_without_a_number_names_the_line(tmp_path, ra, dec, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, f"Format = Name, Type, Ra, Dec, I\na, POINT, {ra}, {dec}, 1\n")


ORDINARY_HEADER = (
    "Format = Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency, SpectralIndex, "
    "LogarithmicSI\n"
)


@pytest.mark.parametrize(
    ("rows", "precision", "message"),
    [
        (
            "a, POINT, 10deg, 20deg, 0, 0.5, 0.3, 0, 150e6, [-0.7, 0.1], false\n",
            PrecisionConfig.double(),
            r"line 2: BBS source 'a': an ordinary-polynomial row "
            r"\(LogarithmicSI=false\) with Stokes I = 0 cannot carry Q, U or V "
            r"\(Q = 0\.5, U = 0\.3, V = 0\)",
        ),
        (
            "b, POINT, 10deg, 20deg, 1, 0, 0, 0, 150e6, [-0.7, 0.1], false\n"
            "z, POINT, 11deg, 21deg, 0, 0, 0, -0.25, 150e6, [-0.7, 0.1], false\n",
            PrecisionConfig.double(),
            r"line 3: BBS source 'z': an ordinary-polynomial row "
            r"\(LogarithmicSI=false\) with Stokes I = 0 cannot carry",
        ),
        (
            "a, POINT, 10deg, 20deg, 1e-50, 0.5, 0.3, 0, 150e6, [-0.7, 0.1], false\n",
            PrecisionConfig.mixed(),
            r"line 2: BBS source 'a': an ordinary-polynomial row "
            r"\(LogarithmicSI=false\) with Stokes I = 1e-50, which is 0 in the "
            r"float32 flux precision, cannot carry",
        ),
    ],
    ids=["first-row", "second-row", "zero-only-when-stored"],
)
def test_zero_reference_ordinary_row_with_polarization_names_the_line(
    tmp_path, rows, precision, message
):
    """The model refuses this row; the loader names it, as for any other row."""
    with pytest.raises(ValueError) as excinfo:
        _load(
            tmp_path,
            ORDINARY_HEADER + rows,
            precision=precision,
            polarization_spectrum="follows_stokes_i",
        )
    assert type(excinfo.value) is ValueError
    assert re.match(r".*sky\.skymodel, " + message, str(excinfo.value))


def test_zero_reference_ordinary_row_removed_by_the_flux_limit_loads(tmp_path):
    path = tmp_path / "sky.skymodel"
    path.write_text(
        ORDINARY_HEADER
        + "b, POINT, 10deg, 20deg, 1, 0, 0, 0, 150e6, [-0.7, 0.1], false\n"
        + "z, POINT, 11deg, 21deg, 0, 0.5, 0.3, 0, 150e6, [-0.7, 0.1], false\n",
        encoding="utf-8",
    )
    # Only the removed row has Q and U on a spectral slope, so it is not asked
    # for polarization_spectrum.
    sky = load_bbs(str(path), flux_limit=0.5, precision=PrecisionConfig.double())
    assert sky.point is not None
    np.testing.assert_array_equal(sky.point.flux, [1.0])


@pytest.mark.parametrize("dec", ["95deg", "-95deg"])
def test_region_filter_refusing_a_position_names_the_line(tmp_path, dec):
    """A declination beyond a pole loads, but a region filter refuses it."""
    from radiosim.core.sky.operations.region import SkyRegion

    path = tmp_path / "sky.skymodel"
    path.write_text(
        "Format = Name, Type, Ra, Dec, I\n"
        "a, POINT, 10deg, 20deg, 1\n"
        f"far, POINT, 11deg, {dec}, 1\n",
        encoding="utf-8",
    )
    region = SkyRegion.sky_circle(ra_deg=10.0, dec_deg=20.0, radius_deg=30.0)
    with pytest.raises(ValueError) as excinfo:
        load_bbs(str(path), region=region, precision=PrecisionConfig.double())
    assert re.match(
        r".*sky\.skymodel, line 3: BBS source 'far': the region filter refuses "
        r"the position Ra = 11 deg, Dec = ",
        str(excinfo.value),
    )


def test_patch_rows_and_format_defaults_need_no_stokes_i(tmp_path):
    point = _point(
        tmp_path,
        "Format = Name, Type, Patch, Ra, Dec, I='1.25'\n"
        ", , centre, 10deg, 20deg,\n"
        "a, POINT, centre, 11deg, 21deg,\n",
    )
    np.testing.assert_array_equal(point.flux, [1.25])


GAUSSIAN_HEADER = (
    "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation\n"
    "a, GAUSSIAN, 10deg, 20deg, 2.0, 30, 20, 10\n"
)


@pytest.mark.parametrize(
    ("axes", "missing"),
    [
        (", ,", "MajorAxis, MinorAxis, Orientation"),
        ("30, ,", "MinorAxis, Orientation"),
        ("30, , 10", "MinorAxis"),
        (", 20, 10", "MajorAxis"),
        ("30, 20,", "Orientation"),
        ("30, 20", "Orientation"),
    ],
)
def test_gaussian_with_an_empty_shape_field_needs_empty_field_convention(
    tmp_path, axes, missing
):
    with pytest.raises(
        ValueError,
        match=rf"line 3: BBS source 'b': GAUSSIAN with empty or missing {missing}\. "
        r".*state empty_field_convention",
    ):
        _load(
            tmp_path,
            GAUSSIAN_HEADER + f"b, gaussian, 11deg, 21deg, 2.0, {axes}\n",
            gaussian_shape_frame="source",
        )


def test_gaussian_shapes_that_no_reader_disputes_are_kept(tmp_path):
    """Explicit zeros, and an empty orientation of a circular Gaussian."""
    point = _point(
        tmp_path,
        GAUSSIAN_HEADER
        + "b, GAUSSIAN, 11deg, 21deg, 2.0, 25, 25,\n"
        + "c, GAUSSIAN, 12deg, 22deg, 2.0, 0, 0, 0\n"
        + "d, POINT, 13deg, 23deg, 2.0, , ,\n",
        gaussian_shape_frame="source",
    )
    np.testing.assert_array_equal(point.morphology.major_arcsec, [30, 25, 0, 0])
    np.testing.assert_array_equal(point.morphology.minor_arcsec, [20, 25, 0, 0])
    np.testing.assert_array_equal(point.morphology.pa_deg, [10, 0, 0, 0])


# ---------------------------------------------------------------------------
# Files without a format line
# ---------------------------------------------------------------------------


def test_file_without_format_line_is_dp3_default_layout(tmp_path):
    """Name,Type,Ra,Dec,I,Q,U,V,MajorAxis,MinorAxis,Orientation (DP3 :1097)."""
    point = _point(
        tmp_path,
        "# a comment\n"
        "a,POINT,08:13:36.06,+48.13.02.25,1.5,0.1,0.2,0.3\n"
        "b,GAUSSIAN,123.5deg,-30.5deg,2,,,,30,20,45\n"
        "7,,1.25rad,-0.25rad,3\n",
        gaussian_shape_frame="source",
    )
    np.testing.assert_allclose(
        np.rad2deg(point.ra_rad),
        [(8 + 13 / 60 + 36.06 / 3600) * 15, 123.5, 1.25 * 180 / math.pi],
        rtol=4 * np.finfo(float).eps,
    )
    np.testing.assert_allclose(
        np.rad2deg(point.dec_rad),
        [48 + 13 / 60 + 2.25 / 3600, -30.5, -0.25 * 180 / math.pi],
        rtol=4 * np.finfo(float).eps,
    )
    np.testing.assert_array_equal(point.flux, [1.5, 2.0, 3.0])
    np.testing.assert_array_equal(point.stokes_q, [0.1, 0.0, 0.0])
    np.testing.assert_array_equal(point.stokes_u, [0.2, 0.0, 0.0])
    np.testing.assert_array_equal(point.stokes_v, [0.3, 0.0, 0.0])
    np.testing.assert_array_equal(point.morphology.major_arcsec, [0, 30, 0])
    np.testing.assert_array_equal(point.morphology.minor_arcsec, [0, 20, 0])
    np.testing.assert_array_equal(point.morphology.pa_deg, [0, 45, 0])
    assert [str(name) for name in point.metadata.source_name] == ["a", "b", "7"]


@pytest.mark.parametrize("name", ["hms", "1e3", "12", "ra:1"])
def test_names_that_resemble_positions_do_not_hide_the_dp3_layout(tmp_path, name):
    point = _point(tmp_path, f"{name},POINT,10deg,20deg,1.5\n")
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0]))
    np.testing.assert_array_equal(point.flux, [1.5])


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("a,POINT,10deg,20deg,1,,,,,,,150e6", r"12 fields, but .* 11 columns"),
        ("a,POINT,1.25,20deg,1", r"Ra=1\.25 is a bare number.* plain_angle_unit"),
        ("a,POINT,10deg,-0.5,1", r"Dec=-0\.5 is a bare number.* plain_angle_unit"),
        ("a,POINT,,20deg,1", r"'a': Ra is empty"),
        ("a,POINT,10deg,,1", r"'a': Dec is empty"),
        ("a,DISK,10deg,20deg,1", r"'a': source type 'DISK' is not supported"),
        (",POINT,10deg,20deg,1", r"the source has no Name"),
    ],
)
def test_dp3_default_layout_rejects_what_it_cannot_carry(tmp_path, row, message):
    with pytest.raises(ValueError, match=r"sky\.skymodel, line 2: .*" + message):
        _load(tmp_path, f"ok,POINT,10deg,20deg,1.0\n{row}\n")


def test_unrecognised_first_row_without_format_line_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="line 1: the file has no format line"):
        _load(tmp_path, "a, b, c\n")


def test_numeric_file_without_format_line_stays_in_degrees(tmp_path):
    point = _point(
        tmp_path, "# Ra Dec I\n10.0 -20.0 5.0\n11.0, -21.0, 6.0, 0.5, -0.25, 0.125\n"
    )
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0, 11.0]))
    np.testing.assert_array_equal(point.dec_rad, np.deg2rad([-20.0, -21.0]))
    np.testing.assert_array_equal(point.flux, [5.0, 6.0])
    np.testing.assert_array_equal(point.stokes_q, [0.0, 0.5])
    np.testing.assert_array_equal(point.stokes_u, [0.0, -0.25])
    np.testing.assert_array_equal(point.stokes_v, [0.0, 0.125])


def test_format_line_without_a_space_is_not_taken_for_a_comment(tmp_path):
    """DP3 :1066-1068. Read as a comment, the rows would take other columns."""
    point = _point(
        tmp_path,
        "# (Name, Type, Dec, Ra, I, V)=format\na, POINT, 20deg, 10deg, 1.5, 0.25\n",
    )
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0]))
    np.testing.assert_array_equal(point.stokes_v, [0.25])


def test_space_separated_format_line_is_a_format_line(tmp_path):
    """DP3 (a blank after a name is its separator) and OSKAR both read it."""
    text = "# (Ra Dec I)=format\n10.0 20.0 5.0\n"
    with pytest.raises(ValueError, match=r"line 2: Ra=10\.0 is a bare number"):
        _load(tmp_path, text)
    point = _load(tmp_path, text, plain_angle_unit="deg").point
    np.testing.assert_array_equal(point.ra_rad, np.deg2rad([10.0]))
    np.testing.assert_array_equal(point.flux, [5.0])


def test_unread_format_comment_is_rejected_in_a_dp3_file(tmp_path):
    """OSKAR reads '# Format = ...' as the format line, DP3 as a comment."""
    with pytest.raises(ValueError, match="looks like a format line"):
        _load(
            tmp_path,
            "# Format = Name, Type, Dec, Ra, I\na, POINT, 20deg, 10deg, 1.5\n",
        )


@pytest.mark.parametrize(
    "text",
    [
        "Format = Name, Type, Ra, Dec, I\n\n# c\na, POINT, 1x, 20deg, 1\n",
        "Format = Name, Type, Ra, Dec, I\n\n\na, POINT, 10deg, 20deg, one\n",
        "Format = Name, Type, Ra, Dec, I, Q\n\n\na, POINT, 10deg, 20deg, 1, q\n",
    ],
)
def test_unreadable_values_name_the_file_and_the_line(tmp_path, text):
    with pytest.raises(ValueError, match=r"sky\.skymodel, line 4: could not convert"):
        _load(tmp_path, text)


# ---------------------------------------------------------------------------
# write_bbs: reload gives the same model
# ---------------------------------------------------------------------------

PRECISIONS = [
    pytest.param(PrecisionConfig.double, id="double"),
    pytest.param(PrecisionConfig.mixed, id="mixed"),
]


def _sky(n=3, *, precision=None, **fields):
    values = {
        "ra_rad": np.deg2rad(np.linspace(-7.5, 350.0, n)),
        "dec_rad": np.deg2rad(np.linspace(-89.3, 72.1, n)),
        "flux": np.linspace(0.1, 3.3, n),
        "spectral_index": np.linspace(-1.1, 0.3, n),
        "reference_frequency": 125584411.621094,
        "precision": precision or PrecisionConfig.double(),
    }
    values.update(fields)
    return create_from_arrays(**values)


def _round_trip(tmp_path, sky, *, load_kwargs=None, **kwargs):
    path = tmp_path / "written.skymodel"
    write_bbs(sky, str(path), **kwargs)
    return load_bbs(str(path), precision=sky.precision, **(load_kwargs or {}))


def _bits(array):
    return None if array is None else np.asarray(array, dtype=np.float64).tobytes()


def _assert_same_sources(sky, reloaded):
    """Every array of the two point payloads is bit-identical, metadata aside."""
    point, again = sky.point, reloaded.point
    for name in (
        "ra_rad",
        "dec_rad",
        "flux",
        "spectral_index",
        "stokes_q",
        "stokes_u",
        "stokes_v",
        "ref_freq",
        "spectral_coeffs",
    ):
        assert _bits(getattr(again, name)) == _bits(getattr(point, name)), name
    np.testing.assert_array_equal(
        again.ordinary_polynomial_mask, point.ordinary_polynomial_mask
    )
    assert (again.morphology is None) == (point.morphology is None)
    if point.morphology is not None:
        for name in ("major_arcsec", "minor_arcsec", "pa_deg"):
            assert _bits(getattr(again.morphology, name)) == _bits(
                getattr(point.morphology, name)
            ), name
    assert (again.polarization is None) == (point.polarization is None)
    if point.polarization is not None:
        assert _bits(again.polarization.rotation_measure) == _bits(
            point.polarization.rotation_measure
        )
    assert reloaded.reference_frequency == sky.reference_frequency


@pytest.mark.parametrize("make_precision", PRECISIONS)
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="stokes-i"),
        pytest.param({"stokes_v": np.array([0.5, 0.0, -0.25])}, id="v-only"),
        pytest.param({"stokes_u": np.array([0.0, -0.1, 0.0])}, id="u-only"),
        pytest.param(
            {
                "stokes_q": np.array([0.1, -0.0, 0.3]),
                "stokes_u": np.array([-0.2, 0.0, 0.1]),
                "stokes_v": np.array([0.0, 0.7, -0.0]),
            },
            id="q-u-v",
        ),
        pytest.param({"stokes_q": np.array([-0.0, 0.0, 0.0])}, id="negative-zero-only"),
        pytest.param(
            {"rotation_measure": np.array([3.1, 0.0, -2.2])}, id="rm-without-q-u"
        ),
        pytest.param(
            {
                "rotation_measure": np.array([3.1, 0.0, -2.2]),
                "stokes_v": np.array([0.0, 0.0, 0.3]),
            },
            id="rm-with-v",
        ),
        pytest.param(
            {
                "rotation_measure": np.array([3.1, 0.0, -2.2]),
                "stokes_q": np.array([0.1, 0.2, 0.0]),
                "stokes_u": np.array([-0.3, 0.0, 0.0]),
            },
            id="rm-with-q-u",
        ),
        pytest.param(
            {
                "major_arcsec": np.array([30.3, 0.0, 12.0]),
                "minor_arcsec": np.array([20.1, 0.0, 0.0]),
                "pa_deg": np.array([-33.3, 17.0, 171.7]),
            },
            id="gaussian",
        ),
        pytest.param(
            {
                "spectral_index": np.array([-0.7, 0.1, 0.0]),
                "spectral_coeffs": np.array(
                    [[-0.7, 0.0, 0.0], [0.1, 0.2, 0.0], [0.0, 0.0, 0.0]]
                ),
            },
            id="log-polynomial",
        ),
        pytest.param(
            {
                "spectral_index": np.array([-0.7, 0.1, 0.0]),
                "spectral_coeffs": np.array([[-0.7, 0.0], [0.1, 0.0], [0.0, 0.0]]),
            },
            id="trailing-zero-terms",
        ),
        pytest.param(
            {
                "flux": np.array([-0.5, 0.0, 2.0]),
                "spectral_index": np.array([0.25 / -0.5, 0.0, -0.8]),
                "spectral_coeffs": np.array([[0.25, 0.0], [1.5, -2.0], [-0.8, 0.0]]),
                "ordinary_polynomial_mask": np.array([True, True, False]),
            },
            id="ordinary-polynomial",
        ),
        pytest.param(
            {"reference_frequency": None, "ref_freq": np.array([1.5e8, 7.4e7, 3e8])},
            id="no-header-frequency",
        ),
        pytest.param(
            {"ref_freq": np.array([1.5e8, 125584411.621094, 3e8])},
            id="own-frequencies",
        ),
    ],
)
def test_write_bbs_reloads_bit_identically(tmp_path, make_precision, fields):
    sky = _sky(precision=make_precision(), **fields)
    # Every _sky source has a spectral slope; with Q, U or V and no rotation
    # measure the reader must be told how the polarization follows frequency.
    polarized = any(
        np.any(np.asarray(fields.get(name, 0.0)) != 0)
        for name in ("stokes_q", "stokes_u", "stokes_v")
    )
    load_kwargs = (
        {"polarization_spectrum": "follows_stokes_i"}
        if polarized and "rotation_measure" not in fields
        else None
    )
    _assert_same_sources(sky, _round_trip(tmp_path, sky, load_kwargs=load_kwargs))


def test_write_bbs_keeps_names_and_names_the_unnamed(tmp_path):
    names = np.array(["J0000-01", "two words", "x"])
    named = _sky(source_name=names, source_id=names)
    reloaded = _round_trip(tmp_path, named)
    assert reloaded.point == named.point
    only_id = _round_trip(tmp_path, _sky(source_id=names))
    np.testing.assert_array_equal(only_id.point.metadata.source_name, names)
    unnamed = _round_trip(tmp_path, _sky(model_name="m"))
    assert list(unnamed.point.metadata.source_name) == ["m_0", "m_1", "m_2"]
    comma = _round_trip(tmp_path, _sky(model_name="a,b"))
    assert list(comma.point.metadata.source_name) == ["src_0", "src_1", "src_2"]


def test_write_bbs_positions_are_within_one_ulp_for_any_radians(tmp_path):
    rng = np.random.default_rng(20261201)
    n = 4000
    ra_rad = rng.uniform(0.0, 2.0 * np.pi, n)
    dec_rad = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, n)
    sky = _sky(
        n,
        ra_rad=ra_rad,
        dec_rad=dec_rad,
        flux=np.ones(n),
        spectral_index=np.zeros(n),
    )
    point = _round_trip(tmp_path, sky).point
    for loaded, written in ((point.ra_rad, ra_rad), (point.dec_rad, dec_rad)):
        assert np.max(np.abs(loaded - written) / np.spacing(np.abs(written))) <= 1.0
        # About nine in ten radian values are some degree value's conversion.
        assert np.mean(loaded == written) > 0.85


def test_write_bbs_gaussian_columns_follow_dp3_and_oskar(tmp_path):
    """DP3 needs OrientationIsAbsolute=true, RadioSim's convention (position angle
    from the north at the source). OSKAR reads every column whose name starts with
    'Ori' as the position angle and keeps the last, so Orientation is after it."""
    sky = _sky(
        major_arcsec=np.array([30.0, 0.0, 12.0]),
        minor_arcsec=np.array([20.0, 0.0, 10.0]),
        pa_deg=np.array([40.0, 0.0, -15.0]),
    )
    path = tmp_path / "gaussian.skymodel"
    write_bbs(sky, str(path))
    header, *rows = path.read_text(encoding="utf-8").splitlines()
    columns = header[len("# (") : -len(") = format")].split(", ")
    shape = ["MajorAxis", "MinorAxis", "OrientationIsAbsolute='true'", "Orientation"]
    start = columns.index("MajorAxis")
    assert columns[start : start + 4] == shape
    fields = [row.split(", ") for row in rows]
    assert [row[1] for row in fields] == ["GAUSSIAN", "POINT", "GAUSSIAN"]
    assert [row[start : start + 4] for row in fields] == [
        ["30.0", "20.0", "", "40.0"],
        ["0.0", "0.0", "", "0.0"],
        ["12.0", "10.0", "", "-15.0"],
    ]
    plain = tmp_path / "plain.skymodel"
    write_bbs(_sky(), str(plain))
    assert "OrientationIsAbsolute" not in plain.read_text(encoding="utf-8")


def test_write_bbs_rotation_measure_comes_with_q_and_u(tmp_path):
    """DP3 :820-851 rejects a RotationMeasure without Q/U or fraction and angle."""
    path = tmp_path / "rm.skymodel"
    write_bbs(_sky(rotation_measure=np.array([3.0, 0.0, 0.0])), str(path))
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert "I, Q, U, V, " in header and header.endswith("RotationMeasure) = format")


def test_write_bbs_reference_frequency(tmp_path):
    # The override is the format line's value and serves sources without one.
    # A source without a reference frequency is flat (decision D09 item 1).
    sky = _sky(spectral_index=np.zeros(3), reference_frequency=None)
    reloaded = _round_trip(tmp_path, sky, reference_frequency_hz=2e8)
    assert reloaded.reference_frequency == 2e8
    np.testing.assert_array_equal(reloaded.point.ref_freq, [2e8] * 3)
    # It never replaces a source's own frequency.
    own = _sky(
        spectral_index=np.array([-1.1, 0.0, 0.3]),
        ref_freq=np.array([1e8, 0.0, 2e8]),
        reference_frequency=None,
    )
    reloaded = _round_trip(tmp_path, own, reference_frequency_hz=2e8)
    np.testing.assert_array_equal(reloaded.point.ref_freq, [1e8, 2e8, 2e8])
    # It also takes precedence over the model's frequency for sources without
    # one: those take the format line's value.
    model = _sky(spectral_index=np.zeros(3), reference_frequency=None).replace(
        reference_frequency=1.5e8
    )
    reloaded = _round_trip(tmp_path, model, reference_frequency_hz=2e8)
    np.testing.assert_array_equal(reloaded.point.ref_freq, [2e8] * 3)
    # Without the override the model's frequency is the format line's value.
    reloaded = _round_trip(tmp_path, model)
    np.testing.assert_array_equal(reloaded.point.ref_freq, [1.5e8] * 3)


def _with_spectrum(sky):
    from radiosim.core.sky.containers.point import PointSpectrum

    spectrum = PointSpectrum(flux=np.ones((2, 3)), frequencies=np.array([1e8, 2e8]))
    return sky.replace(point=dataclasses.replace(sky.point, spectrum=spectrum))


def _hybrid(sky):
    from radiosim.core.sky.operations.operations import materialize_healpix_model

    maps = materialize_healpix_model(sky, nside=2, frequencies=np.array([1e8]))
    return sky.replace(healpix=maps.healpix)


@pytest.mark.parametrize(
    ("make_sky", "message"),
    [
        pytest.param(
            lambda: _hybrid(_sky(flux=np.ones(3))), "HEALPix payload", id="hybrid"
        ),
        pytest.param(
            lambda: _with_spectrum(_sky()), "per-channel spectrum", id="spectrum"
        ),
        pytest.param(
            lambda: _sky(extra_columns={"snr": np.ones(3)}),
            r"extra columns \['snr'\]",
            id="extra-columns",
        ),
        pytest.param(
            lambda: _sky(
                source_name=np.array(["a", "b", "c"]),
                source_id=np.array(["a", "x", "c"]),
            ),
            "source 1 has the name 'b' and the different id 'x'",
            id="name-and-id",
        ),
        pytest.param(
            lambda: _sky(spectral_index=np.zeros(3), reference_frequency=None),
            r"'custom_0' has the reference frequency 0\.0 Hz",
            id="no-reference-frequency",
        ),
        pytest.param(
            lambda: _sky(
                spectral_index=np.array([-1.1, 0.0, 0.3]),
                ref_freq=np.array([1e8, 0.0, 1e8]),
                reference_frequency=None,
            ),
            r"'custom_1' has the reference frequency 0\.0 Hz",
            id="one-without-reference-frequency",
        ),
        pytest.param(
            lambda: _sky(flux=np.array([1.0, 0.0, 1.0])),
            r"'custom_1' has Stokes I = 0\.0 Jy on a logarithmic",
            id="zero-flux",
        ),
        pytest.param(
            lambda: _sky(flux=np.array([1.0, 1.0, -2.0])),
            r"'custom_2' has Stokes I = -2\.0 Jy on a logarithmic",
            id="negative-flux",
        ),
        pytest.param(
            lambda: _sky(flux=np.array([1.0, np.nan, 1.0])),
            "Stokes I is nan",
            id="nan-flux",
        ),
        pytest.param(
            lambda: _sky(stokes_v=np.array([1.0, np.inf, 1.0])),
            "Stokes V is inf",
            id="inf-v",
        ),
        pytest.param(
            lambda: _sky(dec_rad=np.array([1.0, np.nan, 1.0])),
            "dec_rad is nan",
            id="nan-position",
        ),
        pytest.param(
            lambda: _sky(
                spectral_index=np.array([-0.7, -0.7, -0.7]),
                spectral_coeffs=np.array([[-0.7], [-0.8], [-0.7]]),
            ),
            r"'custom_1' has spectral_index -0\.7 but first",
            id="index-and-coefficient",
        ),
        pytest.param(
            lambda: _sky(
                major_arcsec=np.array([30.0, 0.0, 1.0]),
                minor_arcsec=np.array([20.0, 5.0, 1.0]),
                pa_deg=np.zeros(3),
            ),
            r"'custom_1' has Gaussian axes 0\.0 x 5\.0",
            id="no-major-axis",
        ),
        pytest.param(
            lambda: _sky(
                major_arcsec=np.array([30.0, -4.0, 1.0]),
                minor_arcsec=np.array([20.0, 0.0, 1.0]),
                pa_deg=np.zeros(3),
            ),
            r"'custom_1' has Gaussian axes -4\.0 x 0\.0",
            id="negative-axis",
        ),
    ],
)
def test_write_bbs_refuses_what_the_format_cannot_hold(tmp_path, make_sky, message):
    path = tmp_path / "refused.skymodel"
    path.write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        write_bbs(make_sky(), str(path))
    # Refused before the file is opened.
    assert path.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize(
    "name",
    ["a,b", "a[1]", "a'b", 'a"b', " a", "a ", "#a", "a\nb", "format = x", "Format=x"],
)
def test_write_bbs_refuses_names_a_row_cannot_hold(tmp_path, name):
    names = np.array(["ok", name, "fine"])
    with pytest.raises(ValueError, match="source 1 has the name"):
        write_bbs(_sky(source_name=names), str(tmp_path / "names.skymodel"))


@pytest.mark.parametrize("frequency", [0.0, -1e8, float("nan")])
def test_write_bbs_refuses_a_non_positive_override(tmp_path, frequency):
    with pytest.raises(ValueError, match="reference frequency must be positive"):
        write_bbs(
            _sky(), str(tmp_path / "f.skymodel"), reference_frequency_hz=frequency
        )


def test_write_bbs_accepts_the_model_once_its_metadata_is_removed(tmp_path):
    """The metadata errors name point.metadata; dropping it makes them go away."""
    sky = _sky(extra_columns={"snr": np.ones(3)})
    assert sky.point is not None
    bare = sky.replace(point=dataclasses.replace(sky.point, metadata=None))
    _assert_same_sources(bare, _round_trip(tmp_path, bare))
