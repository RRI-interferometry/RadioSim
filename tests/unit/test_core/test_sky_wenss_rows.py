"""WENSS rows load exactly; numeric table columns convert exactly whatever their type.

VizieR serves the WENSS integrated flux ``Sint`` (``VIII/62/wenss``) as an
``int32`` column, which astroquery parses to a masked column even though no
entry is masked. The unfixed column extractor filled masked columns with NaN
before converting them, and NumPy cannot put NaN in an integer array, so every
``wenss`` load that returned a row raised ``TypeError: Cannot convert
fill_value nan to dtype int32``. The same happened to a masked column of any
integer type; a masked boolean entry read as 1.0, and a boolean, complex or
object column read silently as numbers.

The loads here answer the loader's own requests with VizieR's captured answers
(``tests/fixtures/wenss``), parsed by astroquery's own parser; the fake server
first checks that each request is the one the answer was captured for. Every
expected value is computed in this file from the answer's text and the
catalogue's definitions (positions as exact sexagesimal fractions, ``Sint`` in
mJy), never from RadioSim.

Module-level imports name only symbols that predate the fix, so this file can
also run against the parent commit as the control.
"""

from __future__ import annotations

import inspect
import io
import logging
import warnings
from fractions import Fraction

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import votable
from astropy.io.votable.exceptions import VOWarning
from astropy.table import Column, MaskedColumn, Table
from astroquery.vizier.core import VizierClass

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.loaders.vizier.catalog_results import (
    parse_tap_point_catalog_results,
)
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.registry import loader_registry
from tests.fixtures.wenss_answers import WENSS_TABLE, answers

PRECISION = PrecisionConfig.standard()
ARCSEC = 1.0 / 3600.0
# pi to 50 decimals, so radians are exact to far below one float64 ulp.
PI = Fraction("3.14159265358979323846264338327950288419716939937510")
# VizieR ReadMe of VIII/62: "The frequency is 325MHz in the main part".
MAIN_PART_HZ = 325.0e6

# case: (region, flux limit in Jy or None for the loader default, max_rows)
ROW_CASES = {
    "cone_10as": (SkyRegion.cone(178.5378333, 50.1988889, 10 * ARCSEC), 0.0, None),
    "cone_1deg": (SkyRegion.cone(180.0, 50.0, 1.0), 0.0, None),
    "cone_1deg_100mjy": (SkyRegion.cone(180.0, 50.0, 1.0), None, None),
    "cone_3deg": (SkyRegion.cone(180.0, 50.0, 3.0), 0.1, None),
    "box_2deg": (SkyRegion.box(180.0, 50.0, 2.0, 2.0), 0.0, None),
    "union": (
        SkyRegion.union(
            [SkyRegion.cone(180.0, 50.0, 0.5), SkyRegion.cone(180.6, 50.3, 0.5)]
        ),
        0.0,
        None,
    ),
    "max_rows": (None, 0.1, 25),
}
HIGH_JY = 1e6
EMPTY_CASES = {
    "empty_blank_10as": (SkyRegion.cone(180.0, 50.0, 10 * ARCSEC), 0.0, None),
    "empty_cone_10as": (
        SkyRegion.cone(178.5378333, 50.1988889, 10 * ARCSEC),
        HIGH_JY,
        None,
    ),
    "empty_cone_1deg": (SkyRegion.cone(180.0, 50.0, 1.0), HIGH_JY, None),
    "empty_cone_3deg": (SkyRegion.cone(180.0, 50.0, 3.0), HIGH_JY, None),
    "empty_box_2deg": (SkyRegion.box(180.0, 50.0, 2.0, 2.0), HIGH_JY, None),
    "empty_max_rows": (None, HIGH_JY, 25),
    "empty_union": (
        SkyRegion.union(
            [SkyRegion.cone(180.0, 50.0, 0.5), SkyRegion.cone(180.6, 50.3, 0.5)]
        ),
        HIGH_JY,
        None,
    ),
}


# ---------------------------------------------------------------------------
# Independent reading of a captured answer
# ---------------------------------------------------------------------------


def _parse(content: bytes) -> Table | None:
    """The answer's table read directly with astropy, or None without rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VOWarning)
        tree = votable.parse(io.BytesIO(content), verify="warn")
        tables = [t for t in tree.iter_tables() if len(t.array) > 0]
        if not tables:
            return None
        assert len(tables) == 1
        return tables[0].to_table(use_names_over_ids=True)


def _exact_deg(ra_text: str, dec_text: str) -> tuple[Fraction, Fraction]:
    """``"hh mm ss.ss"`` and ``"+dd mm ss.s"`` as exact degrees."""
    hours, minutes, seconds = (Fraction(part) for part in ra_text.split())
    ra = 15 * (hours + minutes / 60 + seconds / 3600)
    sign = -1 if dec_text.strip().startswith("-") else 1
    degrees, arcmin, arcsec = (
        Fraction(part) for part in dec_text.strip().lstrip("+-").split()
    )
    return ra, sign * (degrees + arcmin / 60 + arcsec / 3600)


def _rows(content: bytes) -> list[tuple[str, str, int]]:
    table = _parse(content)
    if table is None:
        return []
    return [
        (str(row["RAJ2000"]), str(row["DEJ2000"]), int(row["Sint"])) for row in table
    ]


def _inside(region: SkyRegion | None, ra_deg: float, dec_deg: float) -> bool:
    """Region membership written here: a cone by great-circle separation, a box
    as the RA and Dec ranges around its centre (in coordinates, not on the
    sky), a union as any of its parts."""
    if region is None:
        return True
    parts = region._iter_atomic()
    if len(parts) > 1:
        return any(_inside(part, ra_deg, dec_deg) for part in parts)
    centre = region.center
    radius = getattr(region, "radius", None)
    if radius is not None:
        point = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")
        return bool(point.separation(centre) <= radius)
    half_w = region.width.deg / 2
    half_h = region.height.deg / 2
    return (
        abs(ra_deg - centre.ra.deg) <= half_w
        and abs(dec_deg - centre.dec.deg) <= half_h
    )


def _expected(case: str, region, limit_mjy: float) -> list[tuple[Fraction, ...]]:
    """Exact (RA deg, Dec deg, flux Jy) of every row the case should load: rows
    of every answer at or above the limit, inside the region, once each."""
    seen: dict[tuple[str, str, int], None] = {}
    for _request, content in answers(case):
        for row in _rows(content):
            seen.setdefault(row, None)
    out = []
    for ra_text, dec_text, sint in seen:
        ra, dec = _exact_deg(ra_text, dec_text)
        if sint >= limit_mjy and _inside(region, float(ra), float(dec)):
            out.append((ra, dec, Fraction(sint, 1000)))
    return sorted(out)


def _ulps(value: float, exact: Fraction) -> float:
    return float(abs(Fraction(value) - exact) / Fraction(np.spacing(float(exact))))


# ---------------------------------------------------------------------------
# A fake VizieR answering with the captured bytes
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self, content: bytes):
        self.status_code = 200
        self.content = content


def _request(method, center, columns, filters, row_limit, **kwargs) -> dict:
    """A request in the form ``capture_log.json`` records it."""
    out: dict = {"method": method}
    if center is not None:
        out["center"] = [
            repr(float(center.ra.deg)),
            repr(float(center.dec.deg)),
            center.frame.name,
        ]
    for key, value in sorted(kwargs.items()):
        if value is None:
            continue
        out[key] = (
            [repr(float(value.value)), str(value.unit)]
            if hasattr(value, "unit")
            else value
        )
    return dict(out, columns=list(columns), filters=dict(filters), row_limit=row_limit)


class _CapturedVizier:
    """Stands in for ``astroquery.vizier.Vizier``: each request must be the
    next captured one, and is answered with its captured bytes, parsed by
    astroquery's own VOTable parser for the parsing calls."""

    queue: list[tuple[dict, bytes]] = []

    def __init__(self, columns, row_limit):
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(self, method, center, **kwargs) -> _Response:
        assert self.queue, "the loader asked more than was captured"
        expected, content = self.queue.pop(0)
        actual = _request(
            method, center, self.columns, self.column_filters, self.row_limit, **kwargs
        )
        assert actual == expected
        return _Response(content)

    def query_region_async(
        self, center, *, catalog, radius=None, width=None, height=None
    ):
        return self._answer(
            "query_region",
            center,
            catalog=catalog,
            radius=radius,
            width=width,
            height=height,
        )

    def query_region(self, center, **kwargs):
        return VizierClass()._parse_result(self.query_region_async(center, **kwargs))

    def get_catalogs_async(self, catalog):
        return self._answer("get_catalogs", None, catalog=catalog)

    def get_catalogs(self, catalog):
        return VizierClass()._parse_result(self.get_catalogs_async(catalog))


@pytest.fixture
def captured(monkeypatch):
    def install(case: str, *, content_override: dict[int, bytes] | None = None):
        queue = answers(case)
        for index, content in (content_override or {}).items():
            queue[index] = (queue[index][0], content)
        _CapturedVizier.queue = queue
        monkeypatch.setattr(vizier_core, "Vizier", _CapturedVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _CapturedVizier

    return install


def _load(case: str, cases: dict, captured, **override):
    region, flux_limit, max_rows = cases[case]
    fake = captured(case, **override)
    kwargs = {} if flux_limit is None else {"flux_limit": flux_limit}
    if max_rows is not None:
        kwargs["max_rows"] = max_rows
    sky = loader_registry.loader("wenss")(region=region, precision=PRECISION, **kwargs)
    assert fake.queue == [], "a captured answer was not asked for"
    return sky


def _extract(table, name: str) -> np.ndarray:
    """``_extract_masked_column`` with the catalog named where it takes one."""
    parameters = inspect.signature(vizier_core._extract_masked_column).parameters
    if "catalog_key" in parameters:
        return vizier_core._extract_masked_column(table, name, catalog_key="wenss")
    return vizier_core._extract_masked_column(table, name)


# ---------------------------------------------------------------------------
# 1. The captured answers (guards the facts the tests rely on)
# ---------------------------------------------------------------------------


def test_vizier_serves_sint_as_an_unmasked_masked_int32_column():
    ((_request_, content),) = answers("cone_1deg")
    table = VizierClass()._parse_result(_Response(content))[0]
    assert table.meta["name"] == WENSS_TABLE
    assert table.colnames == ["RAJ2000", "DEJ2000", "Sint"]
    assert len(table) == 73
    sint = table["Sint"]
    assert isinstance(sint, MaskedColumn)
    assert sint.dtype == np.int32
    assert str(sint.unit) == "mJy"
    assert not np.any(sint.mask)
    assert table["RAJ2000"].dtype.kind == "U"
    assert table["DEJ2000"].dtype.kind == "U"


def test_the_default_limit_selects_the_rows_of_100_mjy_and_above():
    every_row = _rows(answers("cone_1deg")[0][1])
    at_limit = _rows(answers("cone_1deg_100mjy")[0][1])
    assert sorted(row for row in every_row if row[2] >= 100) == sorted(at_limit)
    assert len(at_limit) == 31


# ---------------------------------------------------------------------------
# 2. Loads with rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(ROW_CASES))
def test_wenss_loads_every_row_at_the_catalogue_values(captured, case):
    region, flux_limit, _max_rows = ROW_CASES[case]
    limit_jy = 0.1 if flux_limit is None else flux_limit  # registry default 0.1 Jy
    expected = _expected(case, region, limit_jy * 1000)
    assert expected, "every row case loads rows"

    sky = _load(case, ROW_CASES, captured)

    point = sky.point
    assert point is not None
    loaded = sorted(
        zip(
            np.rad2deg(np.asarray(point.ra_rad)).tolist(),
            np.rad2deg(np.asarray(point.dec_rad)).tolist(),
            np.asarray(point.flux).tolist(),
            np.asarray(point.ra_rad).tolist(),
            np.asarray(point.dec_rad).tolist(),
            strict=True,
        )
    )
    assert len(loaded) == len(expected)
    for (_ra_deg, _dec_deg, flux, ra_rad, dec_rad), (ra, dec, jy) in zip(
        loaded, expected, strict=True
    ):
        # The sexagesimal text converted to radians: within a few float64
        # ulps of the exact value (2.3 at most on these answers).
        assert _ulps(ra_rad, ra * PI / 180) <= 4.0
        assert _ulps(dec_rad, dec * PI / 180) <= 4.0
        # Sint (an integer number of mJy) in Jy: the nearest double or the
        # next one (the loader multiplies by 0.001).
        assert _ulps(flux, jy) <= 1.0
    np.testing.assert_array_equal(point.ref_freq, MAIN_PART_HZ)
    assert sky.reference_frequency == MAIN_PART_HZ


def test_a_1_deg_cone_loads_the_audit_reference_rows(captured):
    sky = _load("cone_1deg", ROW_CASES, captured)
    assert sky.n_point_sources == 73
    # Sum of Sint over the 73 rows of the answer: 12,675 mJy.
    assert sum(sint for *_pos, sint in _rows(answers("cone_1deg")[0][1])) == 12675
    assert np.isclose(np.sum(sky.point.flux), 12.675, rtol=0.0, atol=1e-12)


def test_a_null_sint_is_not_loaded(captured):
    """WENSS has no null entry; VizieR serves a null integer as an empty
    ``TD``. The 383 mJy row of the 1 deg cone is made null here."""
    ((_request_, content),) = answers("cone_1deg")
    marker = b"<TD>383</TD>"
    assert content.count(marker) == 1
    nulled = content.replace(marker, b"<TD></TD>")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VOWarning)
        sky = _load("cone_1deg", ROW_CASES, captured, content_override={0: nulled})
    assert sky.n_point_sources == 72
    flux_mjy = np.round(np.asarray(sky.point.flux) * 1000).astype(int)
    assert 383 not in flux_mjy.tolist()
    assert 0 not in flux_mjy.tolist()


# ---------------------------------------------------------------------------
# 3. Empty selections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(EMPTY_CASES))
def test_an_empty_selection_gives_an_empty_model_and_one_warning(
    captured, caplog, case
):
    with caplog.at_level(logging.WARNING, logger="radiosim"):
        sky = _load(case, EMPTY_CASES, captured)
    assert sky.n_point_sources == 0
    assert sky.reference_frequency == MAIN_PART_HZ
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1
    assert "wenss" in warned[0].getMessage().lower()


# ---------------------------------------------------------------------------
# 4. The column conversion, by type and masked-ness
# ---------------------------------------------------------------------------

_INT_TYPES = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)


def _int_values(dtype) -> list[int]:
    """Values at the ends of the type; for 64-bit types the end of the range
    float64 holds every integer of (2**53); none of them fits float32 when the
    type is wider than 16 bits."""
    info = np.iinfo(dtype)
    if info.bits == 64:
        low = 0 if info.min == 0 else -(2**53)
        return [low, 2**53, 16_777_217]
    return [int(info.min), int(info.max), 7]


def _column(kind: str, values, dtype) -> Column:
    data = np.array(values, dtype=dtype)
    if kind == "plain":
        return Column(data, name="Sint")
    if kind == "unmasked":
        return MaskedColumn(data, name="Sint", mask=[False] * len(values))
    return MaskedColumn(data, name="Sint", mask=[False, True, False])


@pytest.mark.parametrize("kind", ["plain", "unmasked", "masked"])
@pytest.mark.parametrize("dtype", _INT_TYPES, ids=lambda d: np.dtype(d).name)
def test_integer_columns_convert_exactly(dtype, kind):
    values = _int_values(dtype)
    result = _extract(Table([_column(kind, values, dtype)]), "Sint")
    expected = [float(value) for value in values]  # exact: |value| <= 2**53
    if kind == "masked":
        expected[1] = np.nan
    assert type(result) is np.ndarray
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("kind", ["plain", "unmasked", "masked"])
def test_float64_columns_keep_every_bit(kind):
    values = [0.1, 1381.01, 16_777_217.0]  # none of them is a float32
    result = _extract(Table([_column(kind, values, np.float64)]), "Sint")
    expected = list(values)
    if kind == "masked":
        expected[1] = np.nan
    np.testing.assert_array_equal(result, expected)


def test_float32_columns_widen_exactly():
    values = np.array([0.1, 1381.01], dtype=np.float32)
    result = _extract(Table([MaskedColumn(values, name="Sint")]), "Sint")
    np.testing.assert_array_equal(result, [float(v) for v in values])


def test_non_finite_floats_become_nan():
    column = MaskedColumn([np.inf, -np.inf, 2.0], name="Sint")
    np.testing.assert_array_equal(
        _extract(Table([column]), "Sint"), [np.nan] * 2 + [2.0]
    )


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.int64, 2**53 + 1), (np.int64, 2**63 - 1), (np.uint64, 2**64 - 1)],
    ids=["int64-2^53+1", "int64-max", "uint64-max"],
)
def test_integers_float64_cannot_hold_raise(dtype, value):
    column = MaskedColumn(np.array([7, value], dtype=dtype), name="Sint")
    with pytest.raises(TypeError, match=r"Catalog 'wenss': column 'Sint' .*exactly"):
        _extract(Table([column]), "Sint")


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.int64, -(2**63)), (np.uint64, 2**63), (np.int64, 2**60)],
    ids=["int64-min", "uint64-2^63", "int64-2^60"],
)
def test_large_integers_float64_holds_convert(dtype, value):
    column = MaskedColumn(np.array([value], dtype=dtype), name="Sint")
    assert _extract(Table([column]), "Sint").tolist() == [float(value)]


def test_a_masked_entry_is_never_read():
    column = MaskedColumn(
        np.array([7, 2**53 + 1], dtype=np.int64), name="Sint", mask=[False, True]
    )
    np.testing.assert_array_equal(_extract(Table([column]), "Sint"), [7.0, np.nan])


@pytest.mark.parametrize(
    "column",
    [
        Column([True, False], name="Sint"),
        MaskedColumn([True, False], name="Sint", mask=[False, True]),
        Column(np.array([1.0, None], dtype=object), name="Sint"),
        Column(np.array([1 + 0j, 2 + 1j]), name="Sint"),
    ],
    ids=["bool", "masked-bool", "object", "complex"],
)
def test_a_column_that_is_not_numeric_raises_naming_it(column):
    with pytest.raises(
        TypeError, match=r"Catalog 'wenss': column 'Sint' is .*not a number"
    ):
        _extract(Table([column]), "Sint")


def test_decimal_text_is_read_as_numbers():
    column = MaskedColumn(
        ["150.25", "-3.5e1", "junk"], name="Sint", mask=[False, False, True]
    )
    np.testing.assert_array_equal(
        _extract(Table([column]), "Sint"), [150.25, -35.0, np.nan]
    )


@pytest.mark.parametrize("text", [["150.25", "11 54 09.08"], [b"1.5", b"x"]])
def test_text_that_is_not_a_number_raises_naming_it(text):
    with pytest.raises(TypeError, match=r"Catalog 'wenss': column 'Sint' holds text"):
        _extract(Table([Column(text, name="Sint")]), "Sint")


# ---------------------------------------------------------------------------
# 5. The other readers of numeric columns
# ---------------------------------------------------------------------------


def _frequency_table(values, dtype, *, mask=None, precision=None) -> Table:
    column = MaskedColumn(
        np.array(values, dtype=dtype), name="Freq", unit="MHz", mask=mask
    )
    if precision is not None:
        column.meta["precision"] = precision
    return Table([column])


def test_an_integer_frequency_column_is_exact_without_a_precision():
    table = _frequency_table([1006, 1381], np.int32, mask=[False, True])
    result = vizier_core._catalog_frequencies_hz(table, "Freq", catalog_key="wenss")
    np.testing.assert_array_equal(result, [1006e6, np.nan])


def test_a_boolean_frequency_column_raises():
    table = _frequency_table([True, False], np.bool_)
    with pytest.raises(TypeError, match=r"column 'Freq' is bool, not a number"):
        vizier_core._catalog_frequencies_hz(table, "Freq", catalog_key="wenss")


def test_a_single_precision_frequency_without_a_precision_still_raises():
    table = _frequency_table([1381.01], np.float32)
    with pytest.raises(RuntimeError, match="cannot be recovered exactly"):
        vizier_core._catalog_frequencies_hz(table, "Freq", catalog_key="wenss")


class _TapEntry:
    ra_col = "ra"
    dec_col = "dec"
    flux_col = "flux"
    flux_unit_conversion_factor = 1e-3


def test_tap_results_with_a_masked_integer_flux_parse():
    result = Table(
        [
            MaskedColumn([150.0, 151.0, 152.0], name="ra"),
            MaskedColumn([2.0, 3.0, 4.0], name="dec"),
            MaskedColumn(
                np.array([383, 7, 900], dtype=np.int32), name="flux", mask=[0, 1, 0]
            ),
        ]
    )
    ra, dec, flux, _names, _ids = parse_tap_point_catalog_results(
        result, _TapEntry(), 0.0, catalog_label="RACS-low"
    )
    np.testing.assert_array_equal(ra, [150.0, 152.0])
    np.testing.assert_array_equal(dec, [2.0, 4.0])
    np.testing.assert_array_equal(flux, [383 * 1e-3, 900 * 1e-3])


def test_tap_results_with_a_boolean_flux_raise_instead_of_falling_back():
    result = Table(
        [
            Column([150.0, 151.0], name="ra"),
            Column([2.0, 3.0], name="dec"),
            MaskedColumn([True, False], name="flux", mask=[False, True]),
        ]
    )
    with pytest.raises(TypeError, match=r"Catalog 'RACS-low': column 'flux' is bool"):
        parse_tap_point_catalog_results(
            result, _TapEntry(), 0.0, catalog_label="RACS-low"
        )
