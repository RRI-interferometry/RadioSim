"""Catalogue sizes load as intrinsic sizes or not at all (row 77, owner D16).

The parent loaded TGSS's fitted axes (which include the 25 arcsec restoring
beam) and NVSS's axes (most of them upper limits, flagged in columns it never
asked for) as intrinsic Gaussian sizes, and a blank position angle as 0 deg.
Now ``source_sizes: intrinsic | none`` is required on every catalogue with
size columns; NVSS states how an upper-limit axis loads
(``size_upper_limits``); TGSS states how a row is judged resolved
(``resolved_test``) and loads the beam-deconvolved axes of resolved rows; and
a Gaussian row with unequal axes and a blank position angle is refused.

The oracles are written out here from the catalogues' and the survey paper's
definitions (Intema et al. 2017, Sect. 3.3.3 and Eq. 3), not read from the
registry.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from radiosim.io.config import parse_sky_source_config

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.double()
SIZE_CATALOGS = ("tgss", "sumss", "nvss", "vlass")
# The GMRT latitude, 19 deg 05' 47.5", north of which the TGSS beam is a
# 25 arcsec circle (Intema et al. 2017, Sect. 3.3.3).
GMRT_LAT = 19 + 5 / 60 + 47.5 / 3600


@pytest.fixture
def served(monkeypatch):
    """Answer a load's fetch with ``table`` and record the size columns it
    asked for."""
    asked: list[tuple[str, ...]] = []

    def install(table: Table) -> list[tuple[str, ...]]:
        def fetch(**kwargs: Any) -> Table:
            asked.append(tuple(kwargs.get("size_columns", ())))
            return table

        monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", fetch)
        return asked

    return install


@pytest.fixture
def no_request(monkeypatch):
    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", refuse)


def _load(key: str, **options: Any):
    options.setdefault("flux_quantity", "integrated")
    if not options.get("spectral_index"):
        options.setdefault("spectral_index", "fixed")
        options.setdefault("fixed_spectral_index", -0.7)
    if key == "vlass":
        options.setdefault("row_selection", "all")
    return vizier_core._load_from_vizier_catalog(
        key,
        0.0,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        allow_full_catalog=True,
        **options,
    )


def _morphology(sky) -> np.ndarray:
    m = sky.point.morphology
    assert m is not None
    return np.stack([m.major_arcsec, m.minor_arcsec, m.pa_deg], axis=1).astype(float)


# ---------------------------------------------------------------------------
# Required, refused where it does not apply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", SIZE_CATALOGS)
def test_a_load_without_source_sizes_is_refused_before_any_request(key, no_request):
    with pytest.raises(ValueError, match="source_sizes is required, with no default"):
        _load(key)


@pytest.mark.parametrize("key", ["wenss", "vlssr", "3c", "gleam_egc", "lotss_dr2"])
def test_source_sizes_is_refused_on_a_catalogue_without_size_columns(key, no_request):
    with pytest.raises(ValueError, match="has no size columns, so source_sizes"):
        _load(
            key,
            source_sizes="none",
            flux_quantity="peak" if key in ("vlssr", "gleam_egc") else "integrated",
            row_selection="sources" if key == "wenss" else None,
        )


@pytest.mark.parametrize(
    ("key", "options", "message"),
    [
        ("nvss", {"source_sizes": "intrinsic"}, "size_upper_limits is required"),
        (
            "nvss",
            {"source_sizes": "none", "size_upper_limits": "zero"},
            "size_upper_limits applies only to source_sizes 'intrinsic'",
        ),
        (
            "sumss",
            {"source_sizes": "intrinsic", "size_upper_limits": "zero"},
            "flags no upper-limit axes",
        ),
        *(
            (
                "nvss",
                {"source_sizes": "intrinsic", "size_upper_limits": rule},
                "limit_sizes_with_angle is required, with no default",
            )
            for rule in ("half", "limit")
        ),
        (
            "nvss",
            {
                "source_sizes": "intrinsic",
                "size_upper_limits": "zero",
                "limit_sizes_with_angle": "point",
            },
            "limit_sizes_with_angle applies only to size_upper_limits",
        ),
        (
            "nvss",
            {
                "source_sizes": "intrinsic",
                "size_upper_limits": "half",
                "limit_sizes_with_angle": "circle",
            },
            "limit_sizes_with_angle must be one of",
        ),
        (
            "sumss",
            {"source_sizes": "intrinsic", "limit_sizes_with_angle": "point"},
            "flags no upper-limit axes, so limit_sizes_with_angle is refused",
        ),
        ("tgss", {"source_sizes": "intrinsic"}, "resolved_test is required"),
        (
            "tgss",
            {"source_sizes": "intrinsic", "resolved_test": "size_errors"},
            "resolved_error_multiple is required",
        ),
        (
            "tgss",
            {
                "source_sizes": "intrinsic",
                "resolved_test": "flux_ratio",
                "resolved_error_multiple": 3.0,
            },
            "resolved_error_multiple applies only to resolved_test 'size_errors'",
        ),
        (
            "tgss",
            {"source_sizes": "none", "resolved_test": "flux_ratio"},
            "resolved_test applies only to source_sizes 'intrinsic'",
        ),
        (
            "vlass",
            {"source_sizes": "intrinsic", "resolved_test": "flux_ratio"},
            "already deconvolved, so resolved_test is refused",
        ),
        (
            "tgss",
            {
                "source_sizes": "intrinsic",
                "resolved_test": "size_errors",
                "resolved_error_multiple": -1.0,
            },
            "resolved_error_multiple must be a finite positive number",
        ),
    ],
)
def test_each_size_choice_is_required_where_it_applies_and_refused_elsewhere(
    key, options, message, no_request
):
    with pytest.raises(ValueError, match=message):
        _load(key, **options)


def test_each_loader_offers_exactly_the_size_options_of_its_catalogue():
    import inspect

    expected = {
        "tgss": {"source_sizes", "resolved_test", "resolved_error_multiple"},
        "sumss": {"source_sizes"},
        "nvss": {"source_sizes", "size_upper_limits", "limit_sizes_with_angle"},
        "vlass": {"source_sizes"},
        "wenss": set(),
        "vlssr": set(),
        "3c": set(),
    }
    sizes = {"source_sizes", "size_upper_limits", "resolved_test"}
    sizes.add("limit_sizes_with_angle")
    sizes.add("resolved_error_multiple")
    for name, options in expected.items():
        params = set(inspect.signature(loader_registry.loader(name)).parameters)
        assert params & sizes == options, name
        fields = set(loader_registry.definition(name).config_fields)
        assert fields & sizes == options, name


# ---------------------------------------------------------------------------
# none: every row a point, no size column asked
# ---------------------------------------------------------------------------


def test_none_loads_points_and_asks_for_no_size_column(served):
    asked = served(
        Table({"RAJ2000": [10.0], "DEJ2000": [-40.0], "St": [100.0]}),
    )
    sky = _load("sumss", source_sizes="none")
    assert sky.point.morphology is None
    assert asked == [()]
    assert "source_sizes=none" in sky.provenance.notes


# ---------------------------------------------------------------------------
# NVSS: upper-limit axes
# ---------------------------------------------------------------------------


def _nvss(rows: list[tuple[float, str, float, str, float, float | None]]) -> Table:
    """NVSS rows (MajAxis flag, MajAxis, MinAxis flag, MinAxis, PA or None)."""
    n = len(rows)
    return Table(
        {
            "RAJ2000": [150.0 + 0.01 * i for i in range(n)],
            "DEJ2000": [2.0] * n,
            "S1.4": [10.0] * n,
            "l_MajAxis": [r[1] for r in rows],
            "MajAxis": [r[2] for r in rows],
            "l_MinAxis": [r[3] for r in rows],
            "MinAxis": [r[4] for r in rows],
            "PA": MaskedColumn(
                [0.0 if r[5] is None else r[5] for r in rows],
                mask=[r[5] is None for r in rows],
            ),
        }
    )


def _load_nvss(rule: str, with_angle: str = "ellipse"):
    """An intrinsic NVSS load; ``zero`` refuses the two-limits-and-angle choice."""
    choice = {} if rule == "zero" else {"limit_sizes_with_angle": with_angle}
    return _load("nvss", source_sizes="intrinsic", size_upper_limits=rule, **choice)


# (label, l_MajAxis, MajAxis, l_MinAxis, MinAxis, PA)
NVSS_ROWS = [
    ("measured", "", 30.0, "", 20.0, 45.0),
    ("minor limit", "", 40.0, "<", 35.0, 10.0),
    ("minor limit above major", "", 20.0, "<", 30.0, 15.0),
]
NVSS_BOTH_LIMITS = ("both limits", "<", 50.0, "<", 44.0, None)


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        # A flagged axis loads as 0 ...
        ("zero", [(30, 20, 45), (40, 0, 10), (20, 0, 15)]),
        # ... half the limit ...
        ("half", [(30, 20, 45), (40, 17.5, 10), (20, 15, 15)]),
        # ... or the limit; a minor axis above the major one is the same
        # ellipse with the axes swapped and the angle turned by 90 deg.
        ("limit", [(30, 20, 45), (40, 35, 10), (30, 20, 105)]),
    ],
)
def test_nvss_upper_limit_axes_load_as_the_stated_rule_says(served, rule, expected):
    asked = served(_nvss(NVSS_ROWS))
    sky = _load_nvss(rule)
    np.testing.assert_allclose(_morphology(sky), np.array(expected, float), rtol=1e-6)
    assert asked == [("MajAxis", "MinAxis", "PA", "l_MajAxis", "l_MinAxis")]
    notes = sky.provenance.notes
    assert f"source_sizes=intrinsic, size_upper_limits={rule}" in notes
    assert (
        f"upper-limit axes loaded as {rule}: both axes on 0 rows, the major "
        "only on 0, the minor only on 2"
    ) in notes


def test_a_row_with_both_axes_limits_is_a_point_under_zero(served):
    """Its position angle is blank (CfA, 2026-12-03: blank on exactly the 572
    rows of 668 with both axes flagged in a 2 deg cone at (150, +2)), which a
    point does not need."""
    served(_nvss([*NVSS_ROWS, NVSS_BOTH_LIMITS]))
    sky = _load("nvss", source_sizes="intrinsic", size_upper_limits="zero")
    np.testing.assert_allclose(_morphology(sky)[3], [0.0, 0.0, 0.0])
    assert "source sizes: 3 of 4 rows Gaussian, 1 points" in sky.provenance.notes


@pytest.mark.parametrize(("rule", "share"), [("half", 0.5), ("limit", 1.0)])
def test_a_row_with_both_axes_limits_and_no_angle_is_a_circle_at_the_minor_limit(
    served, rule, share
):
    """The owner's answer to R4-1 (2026-12-03): under ``half`` or ``limit`` a
    row with both axes upper limits and a blank position angle is a circle
    whose diameter is that share of its minor-axis limit (the parent refused
    the load). The other rows keep their handling."""
    served(_nvss([*NVSS_ROWS, NVSS_BOTH_LIMITS]))
    sky = _load_nvss(rule)
    _label, _lM, _major_limit, _lm, minor_limit, _pa = NVSS_BOTH_LIMITS
    diameter = share * minor_limit
    np.testing.assert_allclose(_morphology(sky)[3], [diameter, diameter, 0.0])
    one_axis = {
        "half": [(40, 17.5, 10), (20, 15, 15)],
        "limit": [(40, 35, 10), (30, 20, 105)],
    }
    np.testing.assert_allclose(_morphology(sky)[1:3], one_axis[rule], rtol=1e-6)
    notes = sky.provenance.notes
    words = "half the" if rule == "half" else "the"
    assert (
        "1 rows with both axes upper limits and no position angle loaded as "
        f"circles of {words} minor-axis limit"
    ) in notes
    assert "source sizes: 4 of 4 rows Gaussian, 0 points" in notes


@pytest.mark.parametrize(
    ("rule", "with_angle", "expected", "counted"),
    [
        ("half", "point", (0, 0, 0), "4 of 5 rows Gaussian, 1 points"),
        ("limit", "point", (0, 0, 0), "4 of 5 rows Gaussian, 1 points"),
        ("half", "ellipse", (25, 22, 70), "5 of 5 rows Gaussian, 0 points"),
        ("limit", "ellipse", (50, 44, 70), "5 of 5 rows Gaussian, 0 points"),
    ],
)
def test_a_row_with_both_axes_limits_and_an_angle_loads_as_stated(
    served, rule, with_angle, expected, counted
):
    """Two limits measure no size (``point``) but with an angle they bound an
    ellipse (``ellipse``): the load states which. A blank-angle row in the same
    load keeps its circle."""
    served(
        _nvss(
            [
                *NVSS_ROWS,
                ("limits, angle", "<", 50.0, "<", 44.0, 70.0),
                NVSS_BOTH_LIMITS,
            ]
        )
    )
    sky = _load_nvss(rule, with_angle)
    np.testing.assert_allclose(_morphology(sky)[3], expected)
    share = 0.5 if rule == "half" else 1.0
    np.testing.assert_allclose(_morphology(sky)[4], [share * 44, share * 44, 0])
    notes = sky.provenance.notes
    assert f"limit_sizes_with_angle={with_angle}" in notes
    assert (
        "1 rows with both axes upper limits and a position angle loaded under "
        f"limit_sizes_with_angle={with_angle}"
    ) in notes
    assert f"source sizes: {counted}" in notes


@pytest.mark.parametrize("rule", ["half", "limit"])
def test_a_both_limits_row_with_a_zero_minor_limit_is_counted_as_a_point(served, rule):
    """Any share of a 0 arcsec minor-axis limit is a 0 x 0 circle, which is a
    point: the report counts it among the points and not among the circles."""
    served(_nvss([*NVSS_ROWS, ("zero minor limit", "<", 10.0, "<", 0.0, None)]))
    sky = _load_nvss(rule)
    np.testing.assert_allclose(_morphology(sky)[3], [0.0, 0.0, 0.0])
    notes = sky.provenance.notes
    assert "source sizes: 3 of 4 rows Gaussian, 1 points" in notes
    assert "0 rows with both axes upper limits and no position angle" in notes


@pytest.mark.parametrize("rule", ["zero", "half", "limit"])
def test_a_blank_angle_on_a_measured_or_one_limit_row_is_still_refused(served, rule):
    """D16 item 4: only a row whose axes are both limits becomes a circle; a
    blank angle on any other row with unequal axes refuses the load."""
    served(
        _nvss(
            [
                ("measured, no angle", "", 30.0, "", 20.0, None),
                ("major only a limit, no angle", "<", 50.0, "", 20.0, None),
            ]
        )
    )
    with pytest.raises(
        ValueError, match=r"2 Gaussian row\(s\) with unequal axes have a blank PA"
    ):
        _load_nvss(rule)


# ---------------------------------------------------------------------------
# Deconvolved catalogues: a blank angle on a resolved row
# ---------------------------------------------------------------------------


def _sumss(rows: list[tuple[float, float, float | None]]) -> Table:
    n = len(rows)
    return Table(
        {
            "RAJ2000": [60.0 + 0.01 * i for i in range(n)],
            "DEJ2000": [-45.0] * n,
            "St": [50.0] * n,
            "dMajAxis": [r[0] for r in rows],
            "dMinAxis": [r[1] for r in rows],
            "dPA": MaskedColumn(
                [0.0 if r[2] is None else r[2] for r in rows],
                mask=[r[2] is None for r in rows],
            ),
        }
    )


def test_sumss_loads_its_deconvolved_axes(served):
    """The catalogue's own deconvolved axes, 0 where unresolved: a resolved
    row with a 0 minor axis (all 18 resolved rows of a 2 deg cone at (60,
    -45), CfA 2026-12-03) keeps it."""
    served(_sumss([(30.0, 0.0, 120.0), (0.0, 0.0, None), (12.0, 12.0, None)]))
    sky = _load("sumss", source_sizes="intrinsic")
    np.testing.assert_allclose(
        _morphology(sky), [[30, 0, 120], [0, 0, 0], [12, 12, 0]], rtol=1e-6
    )
    assert "source sizes: 2 of 3 rows Gaussian, 1 points" in sky.provenance.notes


def test_a_resolved_row_with_a_blank_angle_is_refused(served):
    """The parent loaded it with a 0 deg position angle."""
    served(_sumss([(30.0, 0.0, 120.0), (25.0, 10.0, None)]))
    with pytest.raises(ValueError, match=r"1 Gaussian row\(s\) with unequal axes"):
        _load("sumss", source_sizes="intrinsic")


def test_a_minor_axis_above_the_major_one_swaps_and_turns_the_angle(served):
    served(
        Table(
            {
                "RAJ2000": [150.0],
                "DEJ2000": [2.0],
                "Ftot": [5.0],
                "DupFlag": [0],
                "DCMaj": [2.0],
                "DCMin": [3.0],
                "DCPA": [10.0],
            }
        )
    )
    sky = _load("vlass", source_sizes="intrinsic")
    np.testing.assert_allclose(_morphology(sky), [[3.0, 2.0, 100.0]], rtol=1e-6)
    assert "1 rows' axes swapped (minor above major)" in sky.provenance.notes


# ---------------------------------------------------------------------------
# TGSS: beam-including sizes, deconvolved where resolved
# ---------------------------------------------------------------------------


def _tgss(rows: list[dict[str, float]]) -> Table:
    n = len(rows)
    columns: dict[str, list[float]] = {
        "RAJ2000": [150.0 + 0.01 * i for i in range(n)],
        "DEJ2000": [r.get("dec", 40.0) for r in rows],
    }
    for name in ("Stotal", "Speak", "Maj", "e_Maj", "Min", "PA", "Noise"):
        columns[name] = [r[name] for r in rows]
    return Table(columns)


def _row(**values: float) -> dict[str, float]:
    row = {
        "Stotal": 100.0,
        "Speak": 100.0,
        "Maj": 25.0,
        "e_Maj": 1.0,
        "Min": 25.0,
        "PA": 0.0,
        "Noise": 1.0,
    }
    row.update(values)
    return row


def _flux_ratio_resolved(total: float, peak: float, noise: float) -> bool:
    """Intema et al. 2017, Sect. 4.3: resolved when Stotal/Speak exceeds
    1.071 + 2 sigma, sigma**2 = 0.027**2 + (0.784 SNR**-0.925)**2."""
    snr = peak / noise
    sigma = math.sqrt(0.027**2 + (0.784 * snr**-0.925) ** 2)
    return total / peak > 1.071 + 2 * sigma


def test_tgss_flux_ratio_deconvolves_the_resolved_rows(served):
    rows = [
        # Resolved (ratio 1.2 at SNR 100); axes 30 and 27 arcsec.
        _row(Stotal=120.0, Maj=30.0, Min=27.0, PA=40.0),
        # Unresolved (ratio 1.1 at SNR 100): a point.
        _row(Stotal=110.0, Maj=31.0, Min=28.0, PA=50.0),
        # Resolved, but its fitted major axis is not above the beam.
        _row(Stotal=150.0, Maj=24.5, Min=24.0, PA=60.0),
        # Resolved, minor axis not above the beam: a deconvolved minor of 0.
        _row(Stotal=130.0, Maj=40.0, Min=24.0, PA=-20.0),
    ]
    assert [
        _flux_ratio_resolved(r["Stotal"], r["Speak"], r["Noise"]) for r in rows
    ] == [True, False, True, True]
    asked = served(_tgss(rows))
    sky = _load("tgss", source_sizes="intrinsic", resolved_test="flux_ratio")
    expected = [
        (math.sqrt(30**2 - 25**2), math.sqrt(27**2 - 25**2), 40.0),
        (0.0, 0.0, 50.0),
        (0.0, 0.0, 60.0),
        (math.sqrt(40**2 - 25**2), 0.0, -20.0),
    ]
    np.testing.assert_allclose(_morphology(sky), expected, rtol=1e-6)
    assert asked == [("Maj", "Min", "PA", "Stotal", "Speak", "Noise")]
    notes = sky.provenance.notes
    assert "source_sizes=intrinsic, resolved_test=flux_ratio" in notes
    assert (
        "source sizes: 2 of 4 rows Gaussian, 2 points, 3 judged resolved by "
        "flux_ratio, of which 1 load as points (fitted major axis not above "
        "the beam)"
    ) in notes


def test_the_flux_ratio_envelope_is_the_paper_s_two_sigma_about_1_071(served):
    """At SNR 100, sigma = 0.029183 and the threshold 1.071 + 2 sigma =
    1.12937. A ratio of 1.125 lies above a 1 sigma envelope (1.10018) and
    above a 2 sigma one about 1.063 (1.12137), yet is unresolved; 1.135 is
    resolved."""
    rows = [
        _row(Stotal=112.5, Maj=40.0, Min=30.0, PA=10.0),
        _row(Stotal=113.5, Maj=40.0, Min=30.0, PA=10.0),
    ]
    assert [
        _flux_ratio_resolved(r["Stotal"], r["Speak"], r["Noise"]) for r in rows
    ] == [
        False,
        True,
    ]
    served(_tgss(rows))
    sky = _load("tgss", source_sizes="intrinsic", resolved_test="flux_ratio")
    order = np.argsort(np.asarray(sky.point.ra_rad))
    np.testing.assert_allclose(
        _morphology(sky)[order][:, 0], [0.0, math.sqrt(40**2 - 25**2)], rtol=1e-6
    )


def test_tgss_size_errors_compares_the_excess_over_the_beam_with_the_error(served):
    rows = [
        _row(Maj=30.0, e_Maj=1.0, Min=26.0, PA=5.0),  # 5 > 3 x 1: resolved
        _row(Maj=27.0, e_Maj=1.0, Min=26.0, PA=5.0),  # 2 < 3 x 1: a point
        _row(Maj=31.0, e_Maj=2.5, Min=30.0, PA=5.0),  # 6 < 3 x 2.5: a point
    ]
    asked = served(_tgss(rows))
    sky = _load(
        "tgss",
        source_sizes="intrinsic",
        resolved_test="size_errors",
        resolved_error_multiple=3.0,
    )
    expected = [
        (math.sqrt(30**2 - 25**2), math.sqrt(26**2 - 25**2), 5.0),
        (0.0, 0.0, 5.0),
        (0.0, 0.0, 5.0),
    ]
    np.testing.assert_allclose(_morphology(sky), expected, rtol=1e-6)
    assert asked == [("Maj", "Min", "PA", "e_Maj")]
    assert "resolved_test=size_errors, resolved_error_multiple=3" in (
        sky.provenance.notes
    )


@pytest.mark.parametrize("dec", [GMRT_LAT - 1e-4, 2.0, -50.0])
def test_tgss_deconvolution_south_of_the_gmrt_latitude_is_refused(served, dec):
    """South of it the mosaic beam is 25 x 25/cos(DEC - 19.1 deg) arcsec with
    DEC the mosaic centre's declination, which the table does not give: a
    row that would be deconvolved there is refused."""
    served(_tgss([_row(dec=dec, Stotal=150.0, Maj=40.0)]))
    with pytest.raises(
        ValueError, match=r"1 loaded row\(s\) south of .* would be deconvolved"
    ):
        _load("tgss", source_sizes="intrinsic", resolved_test="flux_ratio")
    served(_tgss([_row(dec=dec, Stotal=150.0, Maj=40.0)]))
    assert _load("tgss", source_sizes="none").point.morphology is None


@pytest.mark.parametrize(
    ("test", "row"),
    [
        # Unresolved by Eq. 3 (ratio 1.1 at SNR 100).
        ("flux_ratio", _row(dec=-50.0, Stotal=110.0, Maj=40.0)),
        # Resolved by Eq. 3 but its fitted major axis is not above 25 arcsec.
        ("flux_ratio", _row(dec=-50.0, Stotal=150.0, Maj=24.0, Min=24.0)),
        # 27 - 25 = 2 is not above 3 x 1: unresolved against the circle.
        ("size_errors", _row(dec=-50.0, Maj=27.0, e_Maj=1.0)),
    ],
)
def test_a_southern_row_that_would_not_be_deconvolved_loads_as_a_point(
    served, test, row
):
    """The southern beam is never smaller than the 25 arcsec circle, so a row
    the circle leaves unresolved is unresolved under it too (the parent
    refused every southern row)."""
    served(_tgss([row, _row(dec=40.0, Stotal=150.0, Maj=30.0, Min=27.0)]))
    options: dict[str, Any] = {"resolved_test": test}
    if test == "size_errors":
        options["resolved_error_multiple"] = 3.0
    sky = _load("tgss", source_sizes="intrinsic", **options)
    order = np.argsort(np.asarray(sky.point.dec_rad))
    np.testing.assert_allclose(_morphology(sky)[order][0, :2], [0.0, 0.0])


def test_tgss_north_of_the_gmrt_latitude_deconvolves(served):
    served(_tgss([_row(dec=GMRT_LAT + 1e-4, Stotal=150.0, Maj=40.0, Min=30.0)]))
    sky = _load("tgss", source_sizes="intrinsic", resolved_test="flux_ratio")
    np.testing.assert_allclose(
        _morphology(sky)[0, :2],
        [math.sqrt(40**2 - 25**2), math.sqrt(30**2 - 25**2)],
        rtol=1e-6,
    )


def test_the_registry_states_the_tgss_beam_and_its_meaning():
    tgss = VIZIER_POINT_CATALOGS["tgss"]
    assert tgss.sizes is not None
    beam = tgss.sizes.beam_convolved
    assert beam is not None
    assert beam.beam_arcsec == 25.0
    assert math.isclose(beam.min_dec_deg, GMRT_LAT, rel_tol=0, abs_tol=1e-12)
    assert "elongated north-south below it" in tgss.description
    for key in ("sumss", "nvss", "vlass"):
        entry = VIZIER_POINT_CATALOGS[key]
        assert entry.sizes is not None and entry.sizes.beam_convolved is None
    nvss = VIZIER_POINT_CATALOGS["nvss"].sizes
    assert (nvss.major_limit_col, nvss.minor_limit_col) == ("l_MajAxis", "l_MinAxis")


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------


def _yaml(kind: str, **options: Any):
    return parse_sky_source_config(
        {
            "kind": kind,
            "options": {
                "vizier_host": VIZIER_HOST,
                "flux_quantity": "integrated",
                "flux_limit": 0.01,
                "spectral_index": "fixed",
                "fixed_spectral_index": -0.7,
                **options,
            },
        }
    )


def test_yaml_sources_state_their_size_choices():
    with pytest.raises(ValueError, match="source_sizes is required"):
        _yaml("nvss")
    with pytest.raises(ValueError, match="size_upper_limits is required"):
        _yaml("nvss", source_sizes="intrinsic")
    with pytest.raises(ValueError, match="resolved_test"):
        _yaml("tgss", source_sizes="intrinsic", resolved_test="by_eye")
    with pytest.raises(ValueError, match="source_sizes"):
        _yaml("wenss", source_sizes="none", row_selection="sources")
    _name, kwargs = _yaml(
        "tgss",
        source_sizes="intrinsic",
        resolved_test="size_errors",
        resolved_error_multiple=3.0,
    ).to_loader_request()
    assert (
        kwargs["source_sizes"],
        kwargs["resolved_test"],
        kwargs["resolved_error_multiple"],
    ) == ("intrinsic", "size_errors", 3.0)
