"""WENSS loads each source once, from one survey part, at its part's frequency.

``VIII/62/wenss`` joins the WENSS main catalogue (``Frame`` ``WNH...``, 325
MHz) and polar catalogue (``WNP...``, 352 MHz; VizieR ReadMe: "The frequency
is 325MHz in the main part, and 352MHz in the polar part"), and lists each
multicomponent source once as a whole (``flg1`` = ``M``) and once per
component (``C``; Rengelink et al. 1997, Sect. 3.2). The unfixed loader took
every row and labelled it 325 MHz, so an M source loaded twice, the polar
part loaded at the wrong frequency, and the sky both parts cover (+74.5 to
+75.8 deg) loaded from both.

The loads here answer the loader's own requests with VizieR's captured answers
(``tests/fixtures/wenss``), parsed by astroquery's own parser; the fake server
first checks that each request is the one the answer was captured for (a cone
captured before the loader's one-arcminute server margin answers the same cone
with the margin, see :func:`_cone_answered_with_margin`). Every
expected value is computed in this file from the answer's text and the
catalogue's definitions (positions as exact sexagesimal fractions, ``Sint`` in
mJy, the part from the ``Frame`` prefix), never from RadioSim. The rules
written here: ``sources`` keeps every row but ``C``, ``components`` every row
but ``M``, ``all`` every row; outside ``all`` a main-part source (an S or E
row, or an M row with its C rows) does not load when any of its rows has a
polar row within 60 arcsec. Which main rows those are is worked out here from
reference answers that hold every documented column of a margin around each
case in the band both parts cover (``ref.<case>``), and the registry's
packaged list is checked against them.

Module-level imports name only symbols that predate the fix, so this file can
also run against the parent commit as the control.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import logging
import os
import warnings
from fractions import Fraction

import astropy.units as u
import numpy as np
import pytest
import requests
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
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from tests.fixtures.flux_cut_answers import UNRECOGNISABLE_TOKEN_ANSWER
from tests.fixtures.wenss_answers import (
    CASES,
    EMPTY_CASES,
    REFERENCES,
    SELECTIONS,
    answers,
)
from tests.support.catalogue_conventions import (
    expected_notes,
    former_flux_limit,
    former_selection,
    stated,
    without_index_report,
)

# The VizieR host every load of this file states (no request leaves the
# test process: the client is replaced).
VIZIER_HOST = "vizier.example.invalid"

PRECISION = PrecisionConfig.double()
# pi to 50 decimals, so radians are exact to far below one float64 ulp.
PI = Fraction("3.14159265358979323846264338327950288419716939937510")
# VizieR ReadMe of VIII/62, note on Speak, Sint.
PART_HZ = {"WNH": 325.0e6, "WNP": 352.0e6}
MAIN_HZ = PART_HZ["WNH"]
# A main-part source (an S or E row, or an M row with its C rows) that has a
# polar-part row within this distance is one the polar part lists too.
MATCH_ARCSEC = 60.0
# The rows each selection drops (``flg1``), and None for ``all``.
DROPPED_TYPE = {"sources": "C", "components": "M", "all": None}
DEFAULT_LIMIT_JY = 0.1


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


# One answer row: RA text, Dec text, Sint (mJy), Frame, flg1 (None when the
# request did not ask for it).
Row = tuple[str, str, int, str, str | None]


def _rows(content: bytes) -> list[Row]:
    table = _parse(content)
    if table is None:
        return []
    has_type = "flg1" in table.colnames
    return [
        (
            str(row["RAJ2000"]),
            str(row["DEJ2000"]),
            int(row["Sint"]),
            str(row["Frame"]),
            str(row["flg1"]) if has_type else None,
        )
        for row in table
    ]


def _answer_rows(load: str) -> list[Row]:
    """Rows of every answer of one load, once each (a union's cones overlap)."""
    seen: dict[Row, None] = {}
    for _request, content in answers(load):
        for row in _rows(content):
            seen.setdefault(row, None)
    return list(seen)


def _inside(region: SkyRegion | None, ra_deg: float, dec_deg: float) -> bool:
    """Region membership written here: a sky circle by great-circle
    separation, a coordinate range by its RA bounds (wrapping through 0 when
    the minimum exceeds the maximum) and Dec bounds, a union as any of its
    parts."""
    if region is None:
        return True
    parts = region._iter_atomic()
    if len(parts) > 1:
        return any(_inside(part, ra_deg, dec_deg) for part in parts)
    radius = getattr(region, "radius", None)
    if radius is not None:
        point = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")
        return bool(point.separation(region.center) <= radius)
    lo, hi = region.ra_min_deg, region.ra_max_deg
    ra = ra_deg % 360.0
    in_ra = (lo <= ra <= hi) if lo < hi else (ra >= lo or ra <= hi)
    return in_ra and region.dec_min_deg <= dec_deg <= region.dec_max_deg


def _part(frame: str) -> str:
    prefix = frame[:3]
    assert prefix in PART_HZ, frame
    return prefix


# A reference row: RA text, Dec text, Sint, Frame, flg1, Name, f_Name.
RefRow = tuple[str, str, int, str, str, str, str]


def _reference_rows(case: str) -> list[RefRow]:
    ((_request, content),) = answers(f"ref.{case}")
    table = _parse(content)
    assert table is not None
    return [
        (
            str(row["RAJ2000"]),
            str(row["DEJ2000"]),
            int(row["Sint"]),
            str(row["Frame"]),
            str(row["flg1"]),
            str(row["Name"]).strip(),
            str(row["f_Name"]).strip(),
        )
        for row in table
    ]


def _unit(ra_dec: tuple[Fraction, Fraction]) -> np.ndarray:
    ra, dec = (np.deg2rad(float(v)) for v in ra_dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _sep_arcsec(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.rad2deg(np.arccos(np.clip(a @ b, -1.0, 1.0))) * 3600.0)


Key = tuple[str, str, int]


def _listed_by_polar(case: str) -> tuple[set[Key], set[Key]]:
    """From the reference answer of ``case``: the main-part rows whose source
    the polar part lists too, and the main-part rows this answer can decide
    about, each as (RA text, Dec text, Sint).

    A C row belongs to the M row of its Frame whose name is its own without
    the final letter, else to the nearest M row of its Frame. A source is
    listed when any of its rows has a polar row within ``MATCH_ARCSEC``. A
    source is decidable when all its rows lie at least 72 arcsec (beyond the
    match radius) inside the reference cone and its first row at least 0.1
    deg inside (so its C rows are in the answer).
    """
    rows = _reference_rows(case)
    region = REFERENCES[case]
    centre = _unit((Fraction(region.center.ra.deg), Fraction(region.center.dec.deg)))
    radius_as = float(region.radius.to_value(u.arcsec))
    xyz = [_unit(_exact_deg(r[0], r[1])) for r in rows]
    inside = [radius_as - _sep_arcsec(v, centre) for v in xyz]
    polar = [k for k, r in enumerate(rows) if r[3].startswith("WNP")]
    group = list(range(len(rows)))
    m_rows = [k for k, r in enumerate(rows) if r[4] == "M" and r[3].startswith("WNH")]
    for k, r in enumerate(rows):
        if r[4] != "C" or not r[3].startswith("WNH"):
            continue
        stem = r[5][:12]
        named = [j for j in m_rows if rows[j][5] == stem and rows[j][3] == r[3]]
        frame = named or [j for j in m_rows if rows[j][3] == r[3]]
        assert frame, f"C row {r[5]} has no M row in the reference answer"
        group[k] = min(frame, key=lambda j: _sep_arcsec(xyz[j], xyz[k]))
    members: dict[int, list[int]] = {}
    for k, r in enumerate(rows):
        if r[3].startswith("WNH"):
            members.setdefault(group[k], []).append(k)
    listed: set[Key] = set()
    decidable: set[Key] = set()
    for head, ks in members.items():
        if min(inside[k] for k in ks) < 72.0 or inside[head] < 360.0:
            continue
        keys = {rows[k][:3] for k in ks}
        decidable |= keys
        if any(_sep_arcsec(xyz[k], xyz[j]) <= MATCH_ARCSEC for k in ks for j in polar):
            listed |= keys
    return listed, decidable


def _expected(case: str, selection: str) -> list[tuple[Fraction, Fraction, int, str]]:
    """Exact (RA deg, Dec deg, Sint mJy, part) of every row the load should
    give: rows of its answers at or above the limit, of a type the selection
    keeps, inside the region, and (not for ``all``) not a main-part row whose
    source the polar part lists too (``LISTED``), once each. A main row above
    dec +74.2 deg must be one a reference answer decides about."""
    region, flux_limit, _max_rows = {**CASES, **EMPTY_CASES}[case]
    limit_mjy = 1000 * (DEFAULT_LIMIT_JY if flux_limit is None else flux_limit)
    dropped = DROPPED_TYPE[selection]
    out = []
    for ra_text, dec_text, sint, frame, kind in _answer_rows(f"{case}.{selection}"):
        ra, dec = _exact_deg(ra_text, dec_text)
        if sint < limit_mjy or (dropped is not None and kind == dropped):
            continue
        if not _inside(region, float(ra), float(dec)):
            continue
        if _part(frame) == "WNH" and dec > Fraction("74.2"):
            key = (ra_text, dec_text, sint)
            assert key in DECIDABLE, f"{case}: no reference decides {key}"
            if selection != "all" and key in LISTED:
                continue
        out.append((ra, dec, sint, _part(frame)))
    return sorted(out)


def _selection_report(case: str, selection: str) -> str:
    """The selection report of a load, worked out from the captured answers:
    the rows ``all`` keeps in the region at or above the limit (its answers),
    less those the selection keeps (its own answers, of the types it keeps),
    before the survey-part rule, with their Sint in exact arithmetic."""
    if selection == "all":
        return "row_selection=all removed no row"
    region, flux_limit, max_rows = {**CASES, **EMPTY_CASES}[case]
    limit_mjy = 1000 * (DEFAULT_LIMIT_JY if flux_limit is None else flux_limit)

    def kept(load: str, dropped: str | None) -> list[int]:
        out = []
        for ra_text, dec_text, sint, _frame, kind in _answer_rows(load):
            ra, dec = _exact_deg(ra_text, dec_text)
            if sint < limit_mjy or (dropped is not None and kind == dropped):
                continue
            if _inside(region, float(ra), float(dec)):
                out.append(sint)
        return out

    every = kept(f"{case}.all", None)
    chosen = kept(f"{case}.{selection}", DROPPED_TYPE[selection])
    total = Fraction(sum(every), 1000)
    removed = total - Fraction(sum(chosen), 1000)
    report = (
        f"row_selection={selection} removed {len(every) - len(chosen):,} of "
        f"{len(every):,} rows ({float(removed):.6g} of {float(total):.6g} Jy) that "
        "row_selection=all keeps at this flux limit and region, before the "
        "repeat and survey-part rules"
    )
    if max_rows is not None and len(_answer_rows(f"{case}.all")) >= max_rows:
        report += (
            f" (the comparison query stopped at max_rows={max_rows}, so the "
            "difference is not a count of what the selection removed)"
        )
    return report


def _ulps(value: float, exact: Fraction) -> float:
    return float(abs(Fraction(value) - exact) / Fraction(np.spacing(float(exact))))


def _separations_arcsec(first, second) -> np.ndarray:
    """Separation of each ``first`` position from its nearest ``second`` one."""
    if not len(first) or not len(second):
        return np.full(len(first), np.inf)
    a = SkyCoord([p[0] for p in first] * u.deg, [p[1] for p in first] * u.deg)
    b = SkyCoord([p[0] for p in second] * u.deg, [p[1] for p in second] * u.deg)
    _idx, sep, _ = a.match_to_catalog_sky(b)
    return np.asarray(sep.arcsec)


# ---------------------------------------------------------------------------
# A fake VizieR answering with the captured bytes
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self, content: bytes, status_code: int = 200):
        self.status_code = status_code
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


def _sint_value(constraint: str) -> Fraction:
    """The number of a ``>=x`` constraint on ``Sint``."""
    assert constraint.startswith(">="), constraint
    return Fraction(constraint[2:])


# The margin the loader adds around a region in its server query (fix 50,
# ``radiosim.core.sky.support.server_region.SERVER_QUERY_PAD_DEG``).
SERVER_MARGIN_DEG = 1.0 / 60.0


def _cone_answered_with_margin(actual: dict, expected: dict) -> bool:
    """Whether ``actual`` asks for the captured cone ``expected`` widened by the
    loader's one-arcminute margin.

    The cone answers were captured (2026-11-25) before the loader added the
    margin. The captured answer then holds every row of the region but none of
    the annulus between its radius and the widened one, and the loader drops
    the annulus rows anyway: WENSS's rules (the ``flg1`` constraint, the
    packaged list of main rows the polar part supplies) do not depend on rows
    outside the region. Everything else must still match as text.
    """
    if "radius" not in actual or "radius" not in expected:
        return False
    (asked, unit), (captured, captured_unit) = actual["radius"], expected["radius"]
    return (
        unit == captured_unit == "deg"
        and actual["center"] == expected["center"]
        and abs(float(asked) - min(float(captured) + SERVER_MARGIN_DEG, 180.0)) <= 1e-12
    )


def _cone_of_the_same_radius(actual: dict, expected: dict) -> bool:
    """Whether both ask for one cone, up to rounding of its radius.

    A coordinate range's enclosing radius is the arccosine of a number near 1,
    which turns one rounding of the cosine into ``eps / sin(radius)``: 3e-13 deg
    for the 1.2 deg cone here.  The captured radius has the osx-arm64 value,
    ``...5126143`` deg; osx-64 asks for ``...5123085`` (exact: ``...5123126``).
    """
    if "radius" not in actual or "radius" not in expected:
        return False
    (asked, unit), (captured, captured_unit) = actual["radius"], expected["radius"]
    return (
        unit == captured_unit == "deg"
        and actual["center"] == expected["center"]
        and abs(float(asked) - float(captured)) <= 1e-12
    )


def _same_request(actual: dict, expected: dict) -> bool:
    """Whether VizieR answers ``actual`` as it answered ``expected``.

    VizieR serves ``Sint`` as ``int32`` and answers a constraint on it by its
    value, ``Sint>=43`` and ``Sint>=43.0`` with the same rows (checked on the
    IDIA and CfA mirrors, 2026-11-26), so the ``Sint`` constraints are
    compared by value and everything else as text, except the radius of a
    cone: one captured before the loader's margin
    (:func:`_cone_answered_with_margin`), or the same radius in another
    platform's last digits (:func:`_cone_of_the_same_radius`)."""
    actual, expected = dict(actual), dict(expected)
    if _cone_answered_with_margin(actual, expected) or _cone_of_the_same_radius(
        actual, expected
    ):
        actual["radius"] = expected["radius"]
    actual_filters = dict(actual.pop("filters"))
    expected_filters = dict(expected.pop("filters"))
    if ("Sint" in actual_filters) != ("Sint" in expected_filters):
        return False
    if "Sint" in actual_filters and _sint_value(
        actual_filters.pop("Sint")
    ) != _sint_value(expected_filters.pop("Sint")):
        return False
    return actual == expected and actual_filters == expected_filters


class _CapturedVizier:
    """Stands in for ``astroquery.vizier.Vizier``: each request must be the
    next captured one, and is answered with its captured bytes, parsed by
    astroquery's own VOTable parser for the parsing calls.

    As the real server does, it rejects a ``Sint`` constraint with a fraction
    (``Sint`` is an integer column): such a request is answered with VizieR's
    captured ``Unrecognisable token`` answer, and takes no captured answer."""

    queue: list[tuple[dict, bytes, int]] = []

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(self, method, center, **kwargs) -> _Response:
        sint = self.column_filters.get("Sint")
        if sint is not None and _sint_value(sint).denominator != 1:
            return _Response(UNRECOGNISABLE_TOKEN_ANSWER)
        assert self.queue, "the loader asked more than was captured"
        expected, content, status = self.queue.pop(0)
        actual = _request(
            method, center, self.columns, self.column_filters, self.row_limit, **kwargs
        )
        assert _same_request(actual, expected), (actual, expected)
        return _Response(content, status)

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
    def install(
        load: str | list[str],
        *,
        override: dict[int, bytes | tuple[bytes, int]] | None = None,
    ):
        loads = [load] if isinstance(load, str) else load
        queue = [
            (request, content, 200)
            for name in loads
            for request, content in answers(name)
        ]
        for index, replacement in (override or {}).items():
            content, status = (
                replacement if isinstance(replacement, tuple) else (replacement, 200)
            )
            queue[index] = (queue[index][0], content, status)
        _CapturedVizier.queue = queue
        monkeypatch.setattr(vizier_core, "Vizier", _CapturedVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _CapturedVizier

    return install


def _load(case: str, selection: str | None, captured, *, answered_by=None, **override):
    """Load ``case`` with ``selection`` (None: the former default, ``sources``),
    answered by the captured answers of ``answered_by`` (default
    ``<case>.<selection>``), then, for a selection other than ``all``, by those
    of ``<case>.all``: the load's second query, for its selection report, is
    the request an ``all`` load makes."""
    region, flux_limit, max_rows = {**CASES, **EMPTY_CASES}[case]
    selected = selection or former_selection("wenss")
    loads = [answered_by or f"{case}.{selected}"]
    if selected != "all":
        loads.append(f"{case}.all")
    fake = captured(loads, **override)
    # A case without a limit was captured with the loader's former default.
    kwargs: dict = {
        "flux_limit": former_flux_limit("wenss") if flux_limit is None else flux_limit
    }
    if max_rows is not None:
        kwargs["max_rows"] = max_rows
    kwargs["row_selection"] = selected
    sky = loader_registry.loader("wenss")(
        region=region,
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("wenss"),
    )
    assert fake.queue == [], "a captured answer was not asked for"
    return sky


def _loaded(sky) -> list[tuple[float, float, float, float]]:
    """(RA rad, Dec rad, flux Jy, ref_freq Hz) of every loaded row, sorted."""
    point = sky.point
    if point is None or sky.n_point_sources == 0:
        return []
    return sorted(
        zip(
            np.asarray(point.ra_rad).tolist(),
            np.asarray(point.dec_rad).tolist(),
            np.asarray(point.flux).tolist(),
            np.asarray(point.ref_freq).tolist(),
            strict=True,
        )
    )


def _extract(table, name: str) -> np.ndarray:
    """``_extract_masked_column`` with the catalog named where it takes one."""
    parameters = inspect.signature(vizier_core._extract_masked_column).parameters
    if "catalog_key" in parameters:
        return vizier_core._extract_masked_column(table, name, catalog_key="wenss")
    return vizier_core._extract_masked_column(table, name)


LOADS = [(case, selection) for case in CASES for selection in SELECTIONS]
_DECIDED = [_listed_by_polar(case) for case in REFERENCES]
LISTED: set[Key] = set().union(*(listed for listed, _ in _DECIDED))
DECIDABLE: set[Key] = set().union(*(decidable for _, decidable in _DECIDED))


# ---------------------------------------------------------------------------
# 1. The captured answers (guards the facts the tests rely on)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_server_applied_each_selection_s_type_constraint(case):
    """The ``sources`` answer is the ``all`` answer without its C rows and the
    ``components`` answer is it without its M rows (the ``all`` request does
    not ask for ``flg1``, so rows are compared by position, flux and frame)."""
    every = {row[:4] for row in _answer_rows(f"{case}.all")}
    sources = _answer_rows(f"{case}.sources")
    components = _answer_rows(f"{case}.components")
    assert all(row[4] != "C" for row in sources)
    assert all(row[4] != "M" for row in components)
    c_rows = {row[:4] for row in components if row[4] == "C"}
    m_rows = {row[:4] for row in sources if row[4] == "M"}
    if case == "max_rows":  # 25 rows of each answer, not the same 25 rows
        assert len(every) == len(sources) == len(components) == 25
        return
    assert {row[:4] for row in sources} == every - c_rows
    assert {row[:4] for row in components} == every - m_rows


def test_every_answer_row_names_one_of_the_two_parts():
    frames = {row[3] for load, _ in LOADS for row in _answer_rows(f"{load}.all")}
    assert frames and {frame[:3] for frame in frames} <= set(PART_HZ)
    assert {frame[:3] for frame in frames} == set(PART_HZ)


def test_the_audit_cone_holds_11_component_rows_of_1769_mjy():
    """The 1 deg cone at (180, +50): 73 rows of 12,675 mJy in all, 11 of them C
    rows of 1,769 mJy (the audit's numbers); 5 M rows."""
    every = _answer_rows("main_1deg.all")
    assert len(every) == 73 and sum(row[2] for row in every) == 12675
    c_rows = [row for row in _answer_rows("main_1deg.components") if row[4] == "C"]
    m_rows = [row for row in _answer_rows("main_1deg.sources") if row[4] == "M"]
    assert len(c_rows) == 11 and sum(row[2] for row in c_rows) == 1769
    assert len(m_rows) == 5


def test_the_overlap_cone_lists_21_polar_rows_twice():
    """The 1 deg cone at (0, +75.2): 41 polar rows, 21 of them with a main row
    within 30 arcsec, at a median separation of 6.0 arcsec (the audit's
    numbers)."""
    rows = _answer_rows("overlap_1deg.all")
    polar = [_exact_deg(r[0], r[1]) for r in rows if r[3].startswith("WNP")]
    main = [_exact_deg(r[0], r[1]) for r in rows if r[3].startswith("WNH")]
    polar = [(float(ra), float(dec)) for ra, dec in polar]
    main = [(float(ra), float(dec)) for ra, dec in main]
    sep = _separations_arcsec(polar, main)
    assert len(polar) == 41
    assert np.count_nonzero(sep <= 30.0) == 21
    assert np.median(sep[sep <= 30.0]) == pytest.approx(6.0, abs=0.05)


# ---------------------------------------------------------------------------
# 2. Loads with rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("case", "selection"), LOADS)
def test_each_load_gives_its_rows_at_their_part_s_frequency(captured, case, selection):
    expected = _expected(case, selection)
    sky = _load(case, selection, captured)
    loaded = _loaded(sky)
    assert len(loaded) == len(expected)
    for (ra_rad, dec_rad, flux, ref_freq), (ra, dec, sint, part) in zip(
        loaded, expected, strict=True
    ):
        # The sexagesimal text converted to radians: within a few float64
        # ulps of the exact value.
        assert _ulps(ra_rad, ra * PI / 180) <= 4.0
        assert _ulps(dec_rad, dec * PI / 180) <= 4.0
        # Sint (an integer number of mJy) in Jy: the nearest double.
        assert flux == float(Fraction(sint, 1000))
        assert ref_freq == PART_HZ[part]
    assert sky.reference_frequency == MAIN_HZ
    if loaded:
        parts = {part for *_rest, part in expected}
        if case == "max_rows":
            # Stopped at the row limit: no completeness band is declared.
            assert sky.provenance.flux_completeness_jy is None
            assert sky.provenance.flux_completeness_freq_hz is None
        else:
            assert sky.provenance.flux_completeness_freq_hz == max(
                PART_HZ[part] for part in parts
            )
        stopped = (
            "; VizieR stopped the query at max_rows=25; the rows are not a complete "
            "sample and an identical request may return others"
        )
        assert without_index_report(sky.provenance.notes) == expected_notes(
            "wenss",
            VIZIER_HOST,
            selection,
            reports=(_selection_report(case, selection),),
        ) + (stopped if case == "max_rows" else "")


def test_every_case_with_rows_loads_rows_in_every_selection_but_the_10as_ones():
    empty = sorted((case, sel) for case, sel in LOADS if not _expected(case, sel))
    assert empty == [
        ("main_m_10as", "components"),
        ("split_main_side", "components"),
        ("split_main_side", "sources"),
    ]


def test_a_load_without_a_row_selection_is_refused(captured):
    """Row 75: the former default (``sources``) is gone; a load names its
    selection, and the refusal names each one, before any request."""
    fake = captured([])
    region, flux_limit, _max_rows = CASES["main_1deg"]
    with pytest.raises(
        ValueError, match=r"row_selection is required.*'sources'.*'components'.*'all'"
    ):
        loader_registry.loader("wenss")(
            region=region,
            flux_limit=flux_limit,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("wenss"),
        )
    assert fake.queue == []
    sky = _load("main_1deg", "sources", captured)
    assert len(_loaded(sky)) == len(_expected("main_1deg", "sources")) == 62


@pytest.mark.parametrize("selection", ["sources", "components"])
def test_no_m_source_loads_with_its_components(captured, selection):
    """In the audit cone the 5 M rows carry within 2% of the flux of the 11 C
    rows; a selection loads the S rows and either the M rows or the C rows."""
    sky = _load("main_1deg", selection, captured)
    fluxes_mjy = sorted(round(f * 1000) for *_pos, f, _hz in _loaded(sky))
    c_rows = sorted(r[2] for r in _answer_rows("main_1deg.components") if r[4] == "C")
    m_rows = sorted(r[2] for r in _answer_rows("main_1deg.sources") if r[4] == "M")
    s_rows = sum(r[2] for r in _answer_rows("main_1deg.sources") if r[4] == "S")
    kept = m_rows if selection == "sources" else c_rows
    assert sum(fluxes_mjy) == s_rows + sum(kept)
    assert sum(m_rows) == pytest.approx(sum(c_rows), rel=0.02)


def test_the_10as_cone_on_an_m_source_loads_it_whole_or_not_at_all(captured):
    whole = _loaded(_load("main_m_10as", "sources", captured))
    assert [round(f * 1000) for *_pos, f, _hz in whole] == [245]


@pytest.mark.parametrize(
    "case", ["overlap_1deg", "overlap_3deg", "overlap_box", "overlap_union"]
)
@pytest.mark.parametrize("selection", ["sources", "components"])
def test_no_loaded_polar_row_has_a_loaded_main_row_nearby(captured, case, selection):
    """After the split no polar row has a main row within 60 arcsec, while
    ``all`` keeps both parts' copies (checked on the cones' own answers)."""
    loaded = _loaded(_load(case, selection, captured))
    polar = [(np.rad2deg(r), np.rad2deg(d)) for r, d, _f, hz in loaded if hz == 352e6]
    main = [(np.rad2deg(r), np.rad2deg(d)) for r, d, _f, hz in loaded if hz == 325e6]
    assert polar and main
    assert np.all(_separations_arcsec(polar, main) > 60.0)


@pytest.mark.parametrize(
    "case", ["overlap_1deg", "overlap_3deg", "overlap_box", "overlap_union"]
)
def test_all_keeps_both_parts_in_the_overlap(captured, case):
    loaded = _loaded(_load(case, "all", captured))
    polar = [(np.rad2deg(r), np.rad2deg(d)) for r, d, _f, hz in loaded if hz == 352e6]
    main = [(np.rad2deg(r), np.rad2deg(d)) for r, d, _f, hz in loaded if hz == 325e6]
    assert np.any(_separations_arcsec(polar, main) <= 30.0)


def _flux_and_hz(case: str, selection: str, captured) -> list[tuple[int, float]]:
    loaded = _loaded(_load(case, selection, captured))
    return sorted((round(f * 1000), hz) for *_p, f, hz in loaded)


def test_a_source_both_parts_list_loads_once_from_the_polar_part(captured):
    """B1414.1+7520: 172 mJy in the main part, 178 mJy in the polar part, 2
    arcsec apart; the polar part's row loads, at 352 MHz."""
    for selection in ("sources", "components"):
        assert _flux_and_hz("overlap_pair_10as", selection, captured) == [(178, 352e6)]
    assert _flux_and_hz("overlap_pair_10as", "all", captured) == [
        (172, 325e6),
        (178, 352e6),
    ]


def test_a_source_only_the_main_part_lists_loads_from_it(captured):
    """The 0.25 deg cone around B0000.3+7459 (642 mJy, +75.265 deg), which
    the polar part does not list: it loads, with the two polar rows there and
    the two other main rows (5 rows, 824 mJy, from the whole table)."""
    loaded = _flux_and_hz("main_only_0p25deg", "sources", captured)
    assert (642, 325e6) in loaded
    assert len(loaded) == 5 and sum(f for f, _hz in loaded) == 824
    assert {hz for _f, hz in loaded} == {325e6, 352e6}


def test_a_source_only_the_polar_part_lists_loads_from_it(captured):
    """B1159.7+7519, a polar row at +75.049 deg with no main row within 10
    arcsec (none within 790 arcsec in the whole table), loads in every
    selection."""
    for selection in SELECTIONS:
        assert _flux_and_hz("overlap_polar_10as", selection, captured) == [(82, 352e6)]


def test_a_pair_split_by_the_region_edge_loads_only_the_polar_row(captured, caplog):
    """B2345.3+7505, 96 mJy in the main part and 98 mJy in the polar part,
    10.1 arcsec apart: a 4.5 arcsec cone on the main row holds only that row
    and loads nothing, as the whole-table selection would; one on the polar
    row loads it."""
    for selection in ("sources", "components"):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="radiosim"):
            sky = _load("split_main_side", selection, captured)
        assert sky.n_point_sources == 0
        (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert "another part lists and supplies" in record.getMessage()
        assert _flux_and_hz("split_polar_side", selection, captured) == [(98, 352e6)]
    assert _flux_and_hz("split_main_side", "all", captured) == [(96, 325e6)]


def test_a_main_m_source_the_polar_part_lists_as_one_row_loads_from_it(captured):
    """B2118.4+7458, an M source of 4765 mJy with C rows of 4717 and 46 mJy in
    the main part, is one S row of 4286 mJy in the polar part: neither its M
    row nor any of its C rows loads."""
    every = _flux_and_hz("main_m_polar_s", "all", captured)
    assert every == [(46, 325e6), (4286, 352e6), (4717, 325e6), (4765, 325e6)]
    for selection in ("sources", "components"):
        assert _flux_and_hz("main_m_polar_s", selection, captured) == [(4286, 352e6)]


def test_a_main_s_source_the_polar_part_lists_as_m_loads_from_it(captured):
    """B0030.6+7521, one S row of 121 mJy in the main part, is an M source of
    148 mJy with C rows of 125 and 22 mJy in the polar part."""
    assert _flux_and_hz("main_s_polar_m", "sources", captured) == [(148, 352e6)]
    assert _flux_and_hz("main_s_polar_m", "components", captured) == [
        (22, 352e6),
        (125, 352e6),
    ]
    assert (121, 325e6) in _flux_and_hz("main_s_polar_m", "all", captured)


@pytest.mark.parametrize(
    ("selection", "n_rows", "mjy"),
    [("sources", 59, 8811), ("components", 60, 8810), ("all", 81, 12683)],
)
def test_the_overlap_cone_loads_each_source_once(captured, selection, n_rows, mjy):
    """The 1 deg cone at (0, +75.2): every source either part lists there,
    once (59 rows, 8811 mJy, counted on the whole table)."""
    loaded = _flux_and_hz("overlap_1deg", selection, captured)
    assert len(loaded) == n_rows and sum(f for f, _hz in loaded) == mjy


def test_every_main_row_left_out_has_a_polar_row_of_its_source_nearby():
    """No sky is lost: each main row the reference answers find listed by the
    polar part belongs to a source with a polar row within 60 arcsec, and the
    references find no main source with its nearest polar row between 30 and
    100 arcsec, where the match radius sits."""
    assert LISTED
    for case in REFERENCES:
        rows = _reference_rows(case)
        xyz = [_unit(_exact_deg(r[0], r[1])) for r in rows]
        polar = [k for k, r in enumerate(rows) if r[3].startswith("WNP")]
        for k, r in enumerate(rows):
            if not r[3].startswith("WNH") or not polar:
                continue
            nearest = min(_sep_arcsec(xyz[k], xyz[j]) for j in polar)
            assert not 30.0 < nearest < 100.0, (case, r)


def test_the_packaged_list_agrees_with_every_reference_answer():
    """Each main row a reference answer decides about is in the registry's
    packaged list exactly when the reference finds its source listed by the
    polar part."""
    from radiosim.core.sky.registry.wenss_overlap import (
        WENSS_MAIN_ROWS_LISTED_BY_POLAR,
    )

    def key(row: Key) -> tuple[int, int, int]:
        ra, dec = _exact_deg(row[0], row[1])
        return (round(ra / 15 * 360_000), round(dec * 36_000), row[2])

    packaged = set(WENSS_MAIN_ROWS_LISTED_BY_POLAR)
    assert DECIDABLE > LISTED
    for row in DECIDABLE:
        assert (key(row) in packaged) == (row in LISTED), row


# SHA-256 of the packaged list, one "RA Dec Sint" line per entry in its order.
# 531 of the 638 entries lie outside every captured answer, so only this digest
# notices a changed entry there.
WENSS_OVERLAP_SHA256 = (
    "eb2fcb45eaa91d29fd13fc1b26a831a3ba23665fc3d6e18b4e7b3160b9852ecf"
)


def _overlap_digest(entries: tuple[tuple[int, int, int], ...]) -> str:
    lines = [f"{ra} {dec} {sint}" for ra, dec, sint in entries]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_the_packaged_overlap_list_is_pinned_by_its_digest() -> None:
    from radiosim.core.sky.registry.wenss_overlap import (
        WENSS_MAIN_ROWS_LISTED_BY_POLAR,
    )

    assert len(WENSS_MAIN_ROWS_LISTED_BY_POLAR) == 638
    assert _overlap_digest(WENSS_MAIN_ROWS_LISTED_BY_POLAR) == WENSS_OVERLAP_SHA256


def _derive_overlap_list(tsv: str) -> list[tuple[int, int, int]]:
    """The packaged list's rule, read from a VizieR TSV answer of the whole
    table: a main-part source (an ``S`` or ``E`` row, or an ``M`` row with its
    ``C`` rows; a ``C`` row belongs to the ``M`` row of its frame named as it
    is without its last letter, else to the nearest ``M`` row of its frame) is
    listed by the polar part when any of its rows has a polar row within
    60 arcsec; every row of such a source is an entry."""
    rows = [
        [field.strip() for field in line.split("\t")]
        for line in tsv.splitlines()
        if line[:1] != "#" and line.split("\t")[0].strip().isdigit()
    ]
    name = [r[1] for r in rows]
    flg1 = [r[2] for r in rows]
    frame = [r[6] for r in rows]

    def ra_key(text: str) -> int:
        h, m, s = text.split()
        return int(h) * 360_000 + int(m) * 6_000 + round(float(s) * 100)

    def dec_key(text: str) -> int:
        d, m, s = text.lstrip("+-").split()
        sign = -1 if text.startswith("-") else 1
        return sign * (int(d) * 36_000 + int(m) * 600 + round(float(s) * 10))

    ra = np.array([ra_key(r[3]) for r in rows])
    dec = np.array([dec_key(r[4]) for r in rows])
    sint = [int(r[5]) for r in rows]
    lon, lat = np.deg2rad(ra / 360_000 * 15), np.deg2rad(dec / 36_000)
    xyz = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1
    )
    main = np.array([f.startswith("WNH") for f in frame])
    m_rows = {
        (frame[i], name[i]): i for i in range(len(rows)) if main[i] and flg1[i] == "M"
    }
    source = list(range(len(rows)))
    main_rows: list[int] = np.flatnonzero(main).tolist()
    for i in main_rows:
        if flg1[i] == "C":
            owner = m_rows.get((frame[i], name[i][:-1]))
            if owner is None:
                same_frame = [k for (f, _), k in m_rows.items() if f == frame[i]]
                owner = min(
                    same_frame, key=lambda k: float(np.sum((xyz[k] - xyz[i]) ** 2))
                )
            source[i] = owner
    polar_xyz = xyz[~main]
    chord = 2.0 * np.sin(np.deg2rad(60.0 / 3600.0) / 2.0)
    listed: set[int] = {
        source[i]
        for i in main_rows
        if np.min(np.linalg.norm(polar_xyz - xyz[i], axis=1)) <= chord
    }
    return [
        (int(ra[i]), int(dec[i]), sint[i]) for i in main_rows if source[i] in listed
    ]


LIVE_VIZIER_HOST = os.environ.get("RADIOSIM_LIVE_VIZIER", "")


@pytest.mark.slow
@pytest.mark.skipif(
    not LIVE_VIZIER_HOST,
    reason="set RADIOSIM_LIVE_VIZIER to a VizieR host to re-derive the list",
)
def test_the_served_table_still_gives_the_packaged_overlap_list() -> None:
    """Re-derives the list from the whole table the server serves now (about
    18 MB), so a changed table cannot silently double count or drop a source.
    Run with, for example, ``RADIOSIM_LIVE_VIZIER=vizier.cfa.harvard.edu``."""
    from radiosim.core.sky.registry.wenss_overlap import (
        WENSS_MAIN_ROWS_LISTED_BY_POLAR,
    )

    answer = requests.post(
        f"https://{LIVE_VIZIER_HOST}/viz-bin/asu-tsv",
        data=(
            "-source=VIII/62/wenss\n-out=recno,Name,flg1,RAJ2000,DEJ2000,Sint,Frame\n"
            "-out.max=unlimited\n"
        ),
        timeout=900,
    )
    assert answer.status_code == 200
    derived = _derive_overlap_list(answer.text)
    assert len(derived) == 638
    assert sorted(derived) == sorted(WENSS_MAIN_ROWS_LISTED_BY_POLAR)


def test_a_masked_source_type_raises() -> None:
    """A masked ``flg1`` cannot show what the row is, whatever value lies
    under the mask; it raises like a blank one. Ignoring the mask would drop
    the row without a word (the masked branch had no test, row 55)."""
    rules = VIZIER_POINT_CATALOGS["wenss"].resolve_row_rules("sources")
    table = Table({"flg1": MaskedColumn(["S", "S"], mask=[False, True])})
    row_rule_mask = vars(vizier_core)["_row_rule_mask"]
    with pytest.raises(RuntimeError, match="blank, masked or not one of"):
        row_rule_mask(
            catalog_key="wenss",
            catalog=table,
            row_rules=rules,
            rows=np.ones(2, dtype=np.bool_),
        )


def test_the_pole_and_the_polar_part_load_at_352_mhz(captured):
    for case in ("pole_1deg", "polar_1deg"):
        for selection in SELECTIONS:
            loaded = _loaded(_load(case, selection, captured))
            assert loaded and {hz for *_rest, hz in loaded} == {352e6}


def test_max_rows_loads_the_rows_vizier_returns(captured):
    """``max_rows`` limits the rows VizieR returns; none of the first 25 rows
    of the sources answer is a row the polar part supplies, so all load (the
    +75.2 deg cut dropped B0000.3+7459 among them)."""
    assert len(_answer_rows("max_rows.sources")) == 25
    assert len(_loaded(_load("max_rows", "sources", captured))) == 25


# ---------------------------------------------------------------------------
# 3. Empty selections and failed answers
# ---------------------------------------------------------------------------


EMPTY_LOADS = [(case, sel) for case in EMPTY_CASES for sel in SELECTIONS] + [
    ("main_m_10as", "components"),
    ("split_main_side", "sources"),
    ("split_main_side", "components"),
]


@pytest.mark.parametrize(("case", "selection"), EMPTY_LOADS)
def test_an_empty_selection_gives_an_empty_model_and_one_warning(
    captured, caplog, case, selection
):
    assert _expected(case, selection) == []
    with caplog.at_level(logging.WARNING, logger="radiosim"):
        sky = _load(case, selection, captured)
    assert sky.n_point_sources == 0
    assert sky.reference_frequency == MAIN_HZ
    # No row loaded: the band is stated at the higher part frequency.
    assert sky.provenance.flux_completeness_freq_hz == 352e6
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1
    assert "wenss" in warned[0].getMessage().lower()


_OUTAGE = b"<html><body><h1>503 Service Unavailable</h1></body></html>"


@pytest.mark.parametrize(
    "replacement",
    [_OUTAGE, (_OUTAGE, 503), b"<?xml version='1.0'?><VOTABLE><RESOURCE>"],
    ids=["html", "http-503", "truncated-votable"],
)
@pytest.mark.parametrize(
    ("case", "selection"),
    [("main_m_10as", "components"), ("empty_1deg", "sources")],
)
def test_a_failed_repeat_of_an_empty_answer_raises(
    captured, case, selection, replacement
):
    with pytest.raises(RuntimeError, match="Failed to fetch catalog 'wenss'"):
        _load(case, selection, captured, override={1: replacement})


def test_an_answer_whose_rows_all_fail_the_rule_raises(captured):
    """The one-row sources answer (an M row) served for a components request,
    as from a server that ignored ``flg1!=M``."""
    ((_request_, m_row),) = answers("main_m_10as.sources")
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        _load("main_m_10as", "components", captured, override={0: m_row})


def test_rows_that_fail_the_rule_are_dropped_with_a_warning(captured, caplog):
    """The components answer served for a sources request: its 11 C rows are
    dropped locally and its S rows load."""
    ((_request_, content),) = answers("main_1deg.components")
    with caplog.at_level(logging.WARNING, logger="radiosim"):
        sky = _load("main_1deg", "sources", captured, override={0: content})
    s_rows = [r for r in _answer_rows("main_1deg.components") if r[4] == "S"]
    assert sky.n_point_sources == len(s_rows) == 57
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "fail the catalog's row rules" in warned[0].getMessage()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"<TD>WNH50_180</TD>", b"<TD>WNX50_180</TD>"),
        (b"<TD>WNH50_180</TD>", b"<TD></TD>"),
    ],
    ids=["unknown-prefix", "empty-frame"],
)
def test_a_row_of_no_known_part_raises(captured, old, new):
    ((_request_, content),) = answers("main_1deg.sources")
    assert content.count(old) > 0
    with pytest.raises(RuntimeError, match="starts with no survey part's prefix"):
        _load(
            "main_1deg", "sources", captured, override={0: content.replace(old, new, 1)}
        )


@pytest.mark.parametrize(
    "new", [b"<TD></TD>", b"<TD>X</TD>", b"<TD>s</TD>"], ids=["blank", "X", "lower"]
)
def test_a_source_type_outside_the_catalogue_s_set_raises(captured, new):
    """An exclusion rule keeps every value but one, so a blank or unknown
    ``flg1`` would pass unseen; the loader raises instead (here one S row's
    type is replaced in the captured sources answer)."""
    ((_request_, content),) = answers("main_1deg.sources")
    old = b"<TD>S</TD>"
    assert content.count(old) > 0
    with pytest.raises(RuntimeError, match="blank, masked or not one of"):
        _load(
            "main_1deg", "sources", captured, override={0: content.replace(old, new, 1)}
        )


# ---------------------------------------------------------------------------
# 3a. Controls: the same answers served without checking the request, so the
# unfixed loader (which asks for neither Frame nor flg1) reads them too and
# fails on what it loads, not on what it asked for.
# ---------------------------------------------------------------------------


def _load_unchecked(load: str, case: str, monkeypatch) -> list[tuple[int, float]]:
    """A ``sources`` load of ``case`` answered with the bytes of ``load``, then
    of ``<case>.all`` for its selection report."""
    contents = [
        content for name in (load, f"{case}.all") for _request, content in answers(name)
    ]

    class _Lenient(_CapturedVizier):
        def _answer(self, method, center, **kwargs):
            return _Response(contents.pop(0))

    monkeypatch.setattr(vizier_core, "Vizier", _Lenient)
    monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
    region, flux_limit, _max_rows = CASES[case]
    sky = loader_registry.loader("wenss")(
        region=region,
        flux_limit=flux_limit,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("wenss"),
        row_selection=former_selection("wenss"),
    )
    loaded = _loaded(sky)
    return sorted((round(f * 1000), hz) for *_p, f, hz in loaded)


def test_control_polar_rows_load_at_352_mhz(monkeypatch):
    loaded = _load_unchecked("polar_1deg.sources", "polar_1deg", monkeypatch)
    assert loaded and {hz for _f, hz in loaded} == {352e6}


def test_control_a_source_both_parts_list_loads_once(monkeypatch):
    """The sources answer for B1414.1+7520 holds its main and polar rows."""
    loaded = _load_unchecked(
        "overlap_pair_10as.sources", "overlap_pair_10as", monkeypatch
    )
    assert loaded == [(178, 352e6)]


def test_control_a_pair_split_by_the_region_edge_loads_nothing(monkeypatch):
    """The sources answer of the 4.5 arcsec cone holds only the main row."""
    loaded = _load_unchecked("split_main_side.sources", "split_main_side", monkeypatch)
    assert loaded == []


def test_control_a_main_m_source_the_polar_part_lists_loads_once(monkeypatch):
    """The sources answer of B2118.4+7458 holds its main M row and the polar
    S row: only the polar row loads (on the unfixed loader both)."""
    ((_request_, content),) = answers("main_m_polar_s.sources")
    assert content.count(b"<TR>") == 2
    loaded = _load_unchecked("main_m_polar_s.sources", "main_m_polar_s", monkeypatch)
    assert loaded == [(4286, 352e6)]


# ---------------------------------------------------------------------------
# 3b. Registry and configuration
# ---------------------------------------------------------------------------


def test_the_registry_offers_three_selections_and_sends_their_rules():
    info = VIZIER_POINT_CATALOGS["wenss"]
    assert list(info.row_selections) == ["sources", "components", "all"]
    assert [r.vizier_constraint for r in info.resolve_row_rules("sources")] == ["!=C"]
    assert [r.vizier_constraint for r in info.resolve_row_rules("components")] == [
        "!=M"
    ]
    assert info.resolve_row_rules("all") == ()
    assert info.resolve_splits_part_overlap("sources")
    assert info.resolve_splits_part_overlap("components")
    assert not info.resolve_splits_part_overlap("all")
    parts = info.survey_parts
    assert parts is not None and parts.column == "Frame"
    assert [(p.prefix, p.freq_mhz) for p in parts.parts] == [
        ("WNH", 325.0),
        ("WNP", 352.0),
    ]
    main, polar = parts.parts
    assert len(main.superseded_rows) == 638 and polar.superseded_rows == ()
    for rule in (
        *info.resolve_row_rules("sources"),
        *info.resolve_row_rules("components"),
    ):
        assert rule.allowed_values == ("S", "M", "C", "E")


def test_an_unknown_selection_is_rejected_before_any_download(captured):
    with pytest.raises(ValueError, match="Unknown row_selection 'spw2'"):
        loader_registry.loader("wenss")(
            region=SkyRegion.sky_circle(180.0, 50.0, 1.0),
            precision=PRECISION,
            row_selection="spw2",
            vizier_host=VIZIER_HOST,
            **stated("wenss"),
        )


@pytest.mark.parametrize("selection", SELECTIONS)
def test_yaml_row_selection_reaches_the_wenss_loader(selection):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {
            "kind": "wenss",
            "options": {
                "row_selection": selection,
                "vizier_host": VIZIER_HOST,
                **stated("wenss"),
                "flux_limit": former_flux_limit("wenss"),
            },
        }
    )
    name, kwargs = loader_registry.resolve_request(
        *config._build_loader_request(SkyLoaderRequestContext())
    )
    assert name == "wenss" and kwargs["row_selection"] == selection


@pytest.mark.parametrize("selection", ["spw2", "main_sample", "bogus"])
def test_yaml_rejects_a_selection_wenss_does_not_have(selection):
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises((ValidationError, ValueError)) as info:
        parse_sky_source_config(
            {
                "kind": "wenss",
                "options": {
                    "row_selection": selection,
                    "vizier_host": VIZIER_HOST,
                    **stated("wenss"),
                    "flux_limit": former_flux_limit("wenss"),
                },
            }
        )
    assert "['all', 'components', 'sources']" in str(info.value)


def test_registry_models_reject_ambiguous_rules_and_parts():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import (
        VizierRowRule,
        VizierSurveyPart,
        VizierSurveyParts,
    )

    types = ("S", "M", "C", "E")
    with pytest.raises(ValidationError, match="not both"):
        VizierRowRule(
            column="flg1", exclude_value="C", keep_values=("S",), description="x"
        )
    with pytest.raises(ValidationError, match="not both"):
        VizierRowRule(column="flg1", exclude_value="C", max_value=1.0, description="x")
    for allowed in ((), ("S", "M"), ("S", "C", "C"), ("", "C")):
        with pytest.raises(ValidationError, match="needs allowed_values"):
            VizierRowRule(
                column="flg1",
                exclude_value="C",
                allowed_values=allowed,
                description="x",
            )
    with pytest.raises(ValidationError, match="goes with exclude_value only"):
        VizierRowRule(
            column="F", keep_values=(1,), allowed_values=types, description="x"
        )
    assert (
        VizierRowRule(
            column="flg1", exclude_value="C", allowed_values=types, description="x"
        ).vizier_constraint
        == "!=C"
    )
    main = VizierSurveyPart(name="main", prefix="WNH", freq_mhz=325.0)
    with pytest.raises(ValidationError, match="starts another"):
        VizierSurveyParts(
            column="Frame",
            key_flux_column="Sint",
            parts=(main, VizierSurveyPart(name="x", prefix="WN", freq_mhz=352.0)),
            description="x",
        )
    with pytest.raises(ValidationError, match="starts another"):
        VizierSurveyParts(
            column="Frame",
            key_flux_column="Sint",
            parts=(main, VizierSurveyPart(name="y", prefix="WNH", freq_mhz=352.0)),
            description="x",
        )
    with pytest.raises(ValidationError, match="superseded_rows repeat a row"):
        VizierSurveyPart(
            name="p",
            prefix="WNP",
            freq_mhz=352.0,
            superseded_rows=((1, 2, 3), (1, 2, 3)),
        )
    info = VIZIER_POINT_CATALOGS["wenss"]
    with pytest.raises(ValidationError, match="freq_col or survey_parts"):
        type(info)(**{**info.model_dump(), "freq_col": "Freq"})
    with pytest.raises(ValidationError, match="needs coords_sexagesimal"):
        type(info)(**{**info.model_dump(), "coords_sexagesimal": False})
    vlass = VIZIER_POINT_CATALOGS["vlass"]
    selections = {
        name: s.model_copy(update={"keep_part_overlap": True})
        for name, s in vlass.row_selections.items()
    }
    with pytest.raises(ValidationError, match="keep_part_overlap needs survey_parts"):
        type(vlass)(**{**vlass.model_dump(), "row_selections": selections})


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


def test_float32_columns_without_a_declared_precision_widen_exactly():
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


# None of these numbers is a float32, and the first two times 0.001 in float64
# are not the double nearest their thousandth.
DECIMAL_TEXT = ["4.1", "-4.1492e-01", "2.644966944599999592e-01", "junk"]


def test_decimal_text_is_read_as_numbers():
    """Every bit: 4.1 read through float32 would be 4.099999904632568."""
    column = MaskedColumn(DECIMAL_TEXT, name="Sint", mask=[False, False, False, True])
    result = _extract(Table([column]), "Sint")
    expected = [4.1, -0.41492, 0.26449669445999996]
    assert [v.hex() for v in result[:3].tolist()] == [v.hex() for v in expected]
    assert np.isnan(result[3])
    assert all(float(np.float32(v)) != v for v in expected)


def _wenss_fluxes(column: Column) -> np.ndarray:
    """``Sint`` as the loader loads it, without row rules, at a limit every row
    passes (a masked row has no flux and is dropped)."""
    info = VIZIER_POINT_CATALOGS["wenss"]
    n = len(column)
    table = Table(
        [["11 54 09.08"] * n, ["+50 11 56.0"] * n, column, ["WNH50_197"] * n],
        names=["RAJ2000", "DEJ2000", "Sint", "Frame"],
    )
    integer = np.asarray(column).dtype.kind == "i"
    flux = info.resolve_flux("integrated").model_copy(update={"integer": integer})
    return vizier_core._extract_vizier_sources(
        position_frame="icrs",
        catalog_key="wenss",
        info=info,
        catalog=table,
        flux=flux,
        flux_limit=-1e300,
        freq_mhz=325.0,
        row_rules=(),
        repeats=None,
    ).flux_jy


@pytest.mark.parametrize("as_bytes", [False, True], ids=["str", "bytes"])
def test_decimal_text_is_scaled_exactly(as_bytes):
    texts = [t.encode() for t in DECIMAL_TEXT] if as_bytes else DECIMAL_TEXT
    column = MaskedColumn(texts, name="Sint", mask=[False, False, False, True])
    expected = [float(Fraction(text) / 1000) for text in DECIMAL_TEXT[:3]]
    assert [v.hex() for v in _wenss_fluxes(column).tolist()] == [
        v.hex() for v in expected
    ]


@pytest.mark.parametrize("kind", ["plain", "unmasked", "masked"])
def test_integer_columns_are_scaled_exactly(kind):
    """Integer mJy in Jy: the double nearest n / 1000. Multiplying by 0.001
    gives another double for 2,674 of the first 20,000 integers."""
    data = np.arange(1, 20_001, dtype=np.int32)
    expected = np.array([float(Fraction(n, 1000)) for n in data.tolist()])
    assert np.count_nonzero(data * 0.001 != expected) == 2674
    mask = np.zeros(len(data), dtype=bool)
    if kind == "masked":
        mask[1] = True
    column = (
        Column(data, name="Sint")
        if kind == "plain"
        else MaskedColumn(data, name="Sint", mask=mask)
    )
    np.testing.assert_array_equal(_wenss_fluxes(column), expected[~mask])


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


class _TapFlux:
    column = "flux"
    conversion_factor = 1e-3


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
        result, _TapEntry(), 0.0, flux=_TapFlux(), catalog_label="RACS-low"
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
            result, _TapEntry(), 0.0, flux=_TapFlux(), catalog_label="RACS-low"
        )
