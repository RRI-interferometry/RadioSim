"""VLASS component selection: duplicate and quality flags (audit major 27).

The VLASS Quick Look epoch 1 component table (Gordon et al. 2021, VizieR
``J/ApJS/255/30/comp``) lists a component detected in two overlapping images
twice: ``DupFlag`` 1 marks the preferred entry and 2 the other copy. The
authors use only ``DupFlag < 2``; loading a 2 sums the same emission twice.
``QualFlag`` and ``MainSample`` carry the authors' reliability selections.

Every expected value here is computed from the frozen cone with plain numpy
masks written from the catalogue's own definitions (VizieR notes 9-11), never
from RadioSim. The fake VizieR either returns the rows unfiltered (a server
that ignores column constraints, to exercise the loader's own row check) or
applies the constraints it is sent with an independent parser written here.

Module-level imports name only symbols that predate the fix, so this file can
also run against the parent commit as the control: there the duplicate tests
fail on row counts rather than on an import error.
"""

from __future__ import annotations

import io
import logging
import warnings
from collections.abc import Callable
from xml.sax.saxutils import quoteattr

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io.votable import from_table
from astropy.io.votable.exceptions import VOWarning
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.operations.region import SkyCircleRegion, SkyRegion
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from tests.fixtures.vizier_responses import (
    CATALOG_NOT_FOUND_STATUS,
    CATALOG_NOT_FOUND_VOTABLE,
    EMPTY_SELECTION_STATUS,
    EMPTY_SELECTION_VOTABLE,
    NVSS_EMPTY_STATUS,
    NVSS_EMPTY_VOTABLE,
    NVSS_OUTAGE_STATUS,
    NVSS_OUTAGE_VOTABLE,
    RENAMED_COLUMNS_STATUS,
    RENAMED_COLUMNS_VOTABLE,
    THREE_C_3DEG_ANSWERS,
    UNKNOWN_CONSTRAINT_STATUS,
    UNKNOWN_CONSTRAINT_VOTABLE,
    VLASS_1DEG_ANSWERS,
    VLSSR_MAX_ROWS_ANSWERS,
)
from tests.fixtures.vlass_cone import (
    VLASS_CONE_CENTER_DEG,
    VLASS_CONE_RADIUS_DEG,
    vlass_cone_table,
)
from tests.support.catalogue_conventions import (
    expected_notes,
    former_flux,
    former_flux_limit,
    former_selection,
    stated,
    without_index_report,
)

# The VizieR host every load of this file states (no request leaves the
# test process: the client is replaced).
VIZIER_HOST = "vizier.example.invalid"

PRECISION = PrecisionConfig.double()

# ---------------------------------------------------------------------------
# Independent masks from the catalogue's definitions (VizieR notes 9-11)
# ---------------------------------------------------------------------------


def _not_redundant_copy(table: Table) -> np.ndarray:
    """Note 9: DupFlag 2 = 'duplicated and this is not the preferred entry'."""
    return np.asarray(table["DupFlag"]) != 2


def _main_sample_definition(table: Table) -> np.ndarray:
    """Note 11: 'Duplicate_flag < 2, Quality_flag (0|4), S_Code != E'."""
    return (
        (np.asarray(table["DupFlag"]) < 2)
        & np.isin(np.asarray(table["QualFlag"]), [0, 4])
        & (np.asarray(table["SCode"]).astype(str) != "E")
    )


def _most_reliable_definition(table: Table) -> np.ndarray:
    """Sect. 2.3 / note 10: QualFlag == 0 (with the duplicate rule)."""
    return (np.asarray(table["DupFlag"]) < 2) & (np.asarray(table["QualFlag"]) == 0)


# ---------------------------------------------------------------------------
# A fake VizieR
# ---------------------------------------------------------------------------


def _passes_constraint(values: np.ndarray, constraint: str) -> np.ndarray:
    """VizieR column-constraint semantics for the two forms the loader sends."""
    if constraint.startswith(">="):
        return values >= float(constraint[2:])
    if constraint.startswith("!="):
        return values.astype(str) != constraint[2:]
    if constraint.startswith("="):
        allowed = [float(item) for item in constraint[1:].split(",")]
        return np.isin(values.astype(np.float64), allowed)
    raise AssertionError(f"unexpected constraint {constraint!r}")


class _FakeResponse:
    """The two attributes of ``requests.Response`` the loader reads."""

    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content


def _votable_bytes(table: Table) -> bytes:
    """A VOTable holding *table*'s rows (astropy's writer, TABLEDATA rows)."""
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        # astropy's writer warns about the fixture's string columns; the
        # warning class cannot cross pytest-xdist's worker boundary.
        warnings.simplefilter("ignore", VOWarning)
        from_table(table).to_xml(buffer)
    return buffer.getvalue()


class _ServerAnswer:
    """One answer of the VizieR server, as raw bytes and as astroquery parses it.

    ``table`` is what astroquery's parser makes of a valid answer with rows;
    ``None`` for anything it parses to an empty list (HTTP error, outage page,
    error VOTable, an answer without rows).
    """

    def __init__(self, status_code: int, content: bytes, table: Table | None = None):
        self.status_code = status_code
        self.content = content
        self.table = table


def _rows_answer(table: Table) -> _ServerAnswer:
    return _ServerAnswer(200, _votable_bytes(table), table)


class _FakeVizier:
    """Stands in for ``astroquery.vizier.Vizier`` and records each request.

    It always returns only the requested columns, as VizieR does. With
    ``honour_constraints`` it also applies ``column_filters`` and then
    ``row_limit``, like the server; without it, it returns every row. Like
    astroquery, it drops a table with no rows, so a query that selects nothing
    returns an empty list. A ``*_async`` call returns the raw answer to the
    same query: a VOTable of those rows if it has any, else ``raw_answer``
    (by default the captured empty-selection VOTable).

    With ``server_answers`` set, every request instead takes the next answer
    in that list, so the parsed first request and its raw repeat can get
    different answers, as from a real server.
    """

    instances: list[_FakeVizier] = []
    table: Table = Table()
    honour_constraints: bool = False
    raw_answer: _FakeResponse = _FakeResponse(
        EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE
    )
    server_answers: list[_ServerAnswer] = []

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}
        self.queries: list[dict] = []
        self.raw_queries: list[dict] = []
        _FakeVizier.instances.append(self)

    def _answer(self) -> list[Table]:
        table = self.table
        if self.honour_constraints:
            keep = np.ones(len(table), dtype=bool)
            for column, constraint in self.column_filters.items():
                keep &= _passes_constraint(np.asarray(table[column]), constraint)
            table = table[keep]
            if self.row_limit is not None and self.row_limit >= 0:
                table = table[: self.row_limit]
        missing = [name for name in self.columns if name not in table.colnames]
        assert not missing, f"fake VizieR has no columns {missing}"
        answer = table[self.columns]
        answer.meta["name"] = self.table.meta.get("name", "")
        return [answer] if len(answer) else []

    def _parsed(self) -> list[Table]:
        if not self.server_answers:
            return self._answer()
        answer = self.server_answers.pop(0)
        if answer.status_code != 200 or answer.table is None or not len(answer.table):
            return []
        parsed = answer.table[self.columns]
        parsed.meta["name"] = answer.table.meta.get("name", "")
        return [parsed]

    def _raw(self):
        if self.server_answers:
            answer = self.server_answers.pop(0)
            return _FakeResponse(answer.status_code, answer.content)
        tables = self._answer()
        if tables:
            return _FakeResponse(200, _votable_bytes(tables[0]))
        return self.raw_answer

    def query_region(self, center, **kwargs):
        self.queries.append({"center": center, **kwargs})
        return self._parsed()

    def get_catalogs(self, vizier_id):
        self.queries.append({"vizier_id": vizier_id})
        return self._parsed()

    def query_region_async(self, center, **kwargs):
        self.raw_queries.append({"center": center, **kwargs})
        return self._raw()

    def get_catalogs_async(self, vizier_id):
        self.raw_queries.append({"vizier_id": vizier_id})
        return self._raw()


@pytest.fixture
def fake_vizier(monkeypatch):
    def install(
        table: Table,
        *,
        honour_constraints: bool = False,
        raw_answer: _FakeResponse | None = None,
        server_answers: list[_ServerAnswer] | None = None,
    ):
        _FakeVizier.instances = []
        _FakeVizier.server_answers = list(server_answers or [])
        _FakeVizier.table = table
        _FakeVizier.honour_constraints = honour_constraints
        _FakeVizier.raw_answer = raw_answer or _FakeResponse(
            EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE
        )
        monkeypatch.setattr(vizier_core, "Vizier", _FakeVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _FakeVizier

    return install


def _selection_report(table: Table, selection: str, region, limit_jy: float) -> str:
    """The selection report of a load of ``table``, worked out here: the rows
    ``all`` keeps (no non-preferred duplicate, at or above the limit, inside
    the region by great-circle separation) less those the selection's own
    definition keeps, with their Ftot summed exactly."""
    from fractions import Fraction

    if selection == "all":
        return "row_selection=all removed no row"
    definition = {
        "main_sample": _main_sample_definition,
        "most_reliable": _most_reliable_definition,
    }[selection]
    ftot = [Fraction(repr(float(v))) for v in table["Ftot"]]
    centre = SkyCoord(region.center.ra, region.center.dec)
    inside = (
        SkyCoord(
            np.asarray(table["RAJ2000"], float) * u.deg,
            np.asarray(table["DEJ2000"], float) * u.deg,
        ).separation(centre)
        <= region.radius
    )
    every = (
        (np.asarray(table["DupFlag"]) < 2)
        & np.array([f / 1000 >= Fraction(limit_jy) for f in ftot])
        & np.asarray(inside)
    )
    chosen = every & definition(table)
    total = sum((f for f, e in zip(ftot, every, strict=True) if e), Fraction(0)) / 1000
    kept = sum((f for f, c in zip(ftot, chosen, strict=True) if c), Fraction(0)) / 1000
    return (
        f"row_selection={selection} removed {int(every.sum() - chosen.sum()):,} of "
        f"{int(every.sum()):,} rows ({float(total - kept):.6g} of {float(total):.6g} "
        "Jy) that row_selection=all keeps at this flux limit and region, before "
        "the repeat and survey-part rules"
    )


def _cone_region(radius_deg: float = VLASS_CONE_RADIUS_DEG + 0.01) -> SkyCircleRegion:
    ra, dec = VLASS_CONE_CENTER_DEG
    return SkyRegion.sky_circle(ra, dec, radius_deg)


def _loaded_keys(sky) -> set[tuple[float, float, float]]:
    """(RA deg, Dec deg, flux mJy) of each loaded source, rounded to the
    precision VizieR prints (1e-8 deg, 1e-3 mJy)."""
    point = sky.point
    if point is None:
        return set()
    ra = np.round(np.rad2deg(np.asarray(point.ra_rad)), 8)
    dec = np.round(np.rad2deg(np.asarray(point.dec_rad)), 8)
    flux = np.round(np.asarray(point.flux) * 1e3, 3)
    return set(zip(ra.tolist(), dec.tolist(), flux.tolist(), strict=True))


def _table_keys(table: Table) -> set[tuple[float, float, float]]:
    return set(
        zip(
            np.round(np.asarray(table["RAJ2000"], float), 8).tolist(),
            np.round(np.asarray(table["DEJ2000"], float), 8).tolist(),
            np.round(np.asarray(table["Ftot"], float), 3).tolist(),
            strict=True,
        )
    )


# ---------------------------------------------------------------------------
# 1. The frozen cone itself (guards the fixture the tests rely on)
# ---------------------------------------------------------------------------


def test_frozen_cone_holds_true_duplicates_and_flagged_rows():
    table = vlass_cone_table()
    assert len(table) == 57
    dup = np.asarray(table["DupFlag"])
    assert int(np.sum(dup == 2)) == 7
    # Every non-preferred copy has a preferred (DupFlag 1) entry within the
    # catalogue's 2 arcsec duplicate radius (Gordon et al. 2021, Sect. 2.2).
    coords = SkyCoord(
        np.asarray(table["RAJ2000"], float) * u.deg,
        np.asarray(table["DEJ2000"], float) * u.deg,
    )
    _, sep, _ = coords[dup == 2].match_to_catalog_sky(coords[dup == 1])
    assert np.all(sep.arcsec <= 2.0)
    # The catalogue's MainSample column equals its own definition here.
    np.testing.assert_array_equal(
        np.asarray(table["MainSample"]) == 1, _main_sample_definition(table)
    )
    assert int(np.sum(_main_sample_definition(table))) == 41
    assert int(np.sum(_most_reliable_definition(table))) == 32


# ---------------------------------------------------------------------------
# 2. Duplicates are never loaded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("honour_constraints", [False, True])
def test_default_load_never_contains_a_redundant_copy(fake_vizier, honour_constraints):
    """Fails on the unfixed loader, which loads all 57 rows."""
    table = vlass_cone_table()
    fake_vizier(table, honour_constraints=honour_constraints)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    copies = _table_keys(table[np.asarray(table["DupFlag"]) == 2])
    assert len(copies) == 7
    assert not (_loaded_keys(sky) & copies)
    assert sky.n_point_sources == 41


@pytest.mark.parametrize("row_selection", ["main_sample", "most_reliable", "all"])
def test_no_selection_loads_a_redundant_copy(fake_vizier, row_selection):
    table = vlass_cone_table()
    fake_vizier(table)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        row_selection=row_selection,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    copies = _table_keys(table[np.asarray(table["DupFlag"]) == 2])
    assert not (_loaded_keys(sky) & copies)


def test_all_selection_removes_exactly_the_redundant_copies(fake_vizier):
    table = vlass_cone_table()
    fake_vizier(table)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        row_selection="all",
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    expected = table[_not_redundant_copy(table)]
    assert sky.n_point_sources == len(expected) == 50
    assert _loaded_keys(sky) == _table_keys(expected)
    # Flux bookkeeping: 191.864 mJy in the cone, 17.622 mJy in the copies.
    assert sky.point is not None
    np.testing.assert_allclose(
        np.sum(sky.point.flux),
        np.sum(np.asarray(expected["Ftot"])) * 1e-3,
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        np.sum(np.asarray(expected["Ftot"])), 174.242, rtol=1e-12
    )


# ---------------------------------------------------------------------------
# 3. Each quality selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row_selection", "definition", "n_expected"),
    [
        (None, _main_sample_definition, 41),
        ("main_sample", _main_sample_definition, 41),
        ("most_reliable", _most_reliable_definition, 32),
        ("all", _not_redundant_copy, 50),
    ],
    ids=["default", "main_sample", "most_reliable", "all"],
)
def test_selection_loads_exactly_its_defined_rows(
    fake_vizier, row_selection, definition, n_expected
):
    table = vlass_cone_table()
    # VizieR declares Ftot with three decimals (tests/fixtures/vizier_answers).
    table["Ftot"].meta["precision"] = "3"
    fake_vizier(table)
    kwargs = {"row_selection": row_selection or former_selection("vlass")}
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    expected = table[definition(table)]
    assert len(expected) == n_expected
    assert sky.n_point_sources == n_expected
    assert _loaded_keys(sky) == _table_keys(expected)
    assert sky.point is not None
    np.testing.assert_allclose(
        np.sort(np.asarray(sky.point.flux)),
        np.sort([float(f"{mjy:.3f}e-3") for mjy in expected["Ftot"]]),
        rtol=0,
        atol=0,
    )


def test_selections_are_distinct_on_the_frozen_cone(fake_vizier):
    table = vlass_cone_table()
    fake_vizier(table)
    loaded = {
        name: _loaded_keys(
            loader_registry.loader("vlass")(
                flux_limit=0.0,
                region=_cone_region(),
                precision=PRECISION,
                row_selection=name,
                vizier_host=VIZIER_HOST,
                **stated("vlass"),
            )
        )
        for name in ("main_sample", "most_reliable", "all")
    }
    assert loaded["most_reliable"] < loaded["main_sample"] < loaded["all"]


def test_unknown_row_selection_is_rejected_before_any_download(fake_vizier):
    fake = fake_vizier(vlass_cone_table())
    with pytest.raises(ValueError, match="Unknown row_selection 'bogus'"):
        loader_registry.loader("vlass")(
            region=_cone_region(),
            precision=PRECISION,
            row_selection="bogus",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )
    assert fake.instances == []


# ---------------------------------------------------------------------------
# 4. What the loader asks VizieR for, and max_rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row_selection", "expected_rule_filters"),
    [
        (None, {"DupFlag": "=0,1", "MainSample": "=1"}),
        ("main_sample", {"DupFlag": "=0,1", "MainSample": "=1"}),
        ("most_reliable", {"DupFlag": "=0,1", "QualFlag": "=0"}),
        (
            "main_with_sidelobes",
            {"DupFlag": "=0,1", "QualFlag": "=0,1,4,5", "SCode": "!=E"},
        ),
        ("all", {"DupFlag": "=0,1"}),
    ],
    ids=["default", "main_sample", "most_reliable", "main_with_sidelobes", "all"],
)
def test_rules_are_sent_to_vizier_with_the_flux_cut(
    fake_vizier, row_selection, expected_rule_filters
):
    fake = fake_vizier(vlass_cone_table(), honour_constraints=True)
    kwargs = {"row_selection": row_selection or former_selection("vlass")}
    loader_registry.loader("vlass")(
        former_flux_limit("vlass"),
        region=_cone_region(),
        max_rows=7,
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    # The load's query, then (but for ``all``) its selection report's query.
    request = fake.instances[0]
    assert len(fake.instances) == (1 if row_selection == "all" else 2)
    filters = dict(request.column_filters)
    # The default 2.5 mJy, lowered by a part in 2**21 and rounded down to 9
    # decimals: 2.5 - 2.5 / 2097152 = 2.4999988079...
    assert filters.pop("Ftot") == ">=2.499998807"
    assert filters == expected_rule_filters
    assert request.row_limit == 7
    for column in expected_rule_filters:
        assert column in request.columns


def test_quality_flag_is_a_bit_sum_and_the_fourth_selection_drops_bit_2():
    """Gordon et al. 2021, Sect. II.3: +4 peak > total, +2 peak < 5 x local
    rms, +1 possible sidelobe, "combined into a single integer flag value"
    from 0 to 7. Served on CfA (3 deg cone at (150, +2), 2,423 rows,
    2026-12-03): values 0, 1, 2, 3, 4, 5, 6; bit 4 equals Fpeak > Ftot on
    every row and bit 2 equals Fpeak < 5 Islrms on 2,421."""
    from radiosim.core.sky.registry import VLASS_QUALITY_BITS, VLASS_QUALITY_MAX

    assert sorted(VLASS_QUALITY_BITS) == [1, 2, 4] and VLASS_QUALITY_MAX == 7
    rule = VIZIER_POINT_CATALOGS["vlass"].row_selections["main_with_sidelobes"].rules
    quality = next(r for r in rule if r.column == "QualFlag")
    assert quality.keep_values == tuple(v for v in range(8) if not v & 2)
    assert quality.vizier_constraint == "=0,1,4,5"


def test_main_with_sidelobes_keeps_every_row_without_bit_2_or_an_empty_island(
    fake_vizier,
):
    table = vlass_cone_table()
    fake_vizier(table, honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection="main_with_sidelobes",
    )
    quality = np.asarray(table["QualFlag"]).astype(int)
    keep = (
        ((quality & 2) == 0)
        & (np.asarray(table["SCode"]).astype(str) != "E")
        & (np.asarray(table["DupFlag"]) < 2)
    )
    expected = table[keep]
    assert len(expected) > 0 and np.any(quality[keep] & 1)
    assert _loaded_keys(sky) == _table_keys(expected)
    assert "row_selection=main_with_sidelobes removed" in sky.provenance.notes


def test_max_rows_counts_rows_that_pass_the_selection(fake_vizier):
    """VizieR applies the rules before ``row_limit``: ``max_rows=30`` gives the
    first 30 selected rows, never fewer because flagged rows used up the limit."""
    table = vlass_cone_table()
    fake_vizier(table, honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        max_rows=30,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    expected = table[_main_sample_definition(table)][:30]
    assert sky.n_point_sources == 30
    assert _loaded_keys(sky) == _table_keys(expected)
    # Truncating to 30 rows first and selecting afterwards would keep 19.
    assert int(np.sum(_main_sample_definition(table[:30]))) == 19


def test_flux_limit_applies_to_the_preferred_entry():
    """A duplicated source is kept or cut on its preferred entry's flux."""
    table = Table(
        {
            "RAJ2000": [150.0, 150.0 + 0.3 / 3600.0, 150.1],
            "DEJ2000": [2.0, 2.0, 2.0],
            "Ftot": [1.0, 4.0, 3.0],
            "DCMaj": [0.0, 0.0, 0.0],
            "DCMin": [0.0, 0.0, 0.0],
            "DCPA": [0.0, 0.0, 0.0],
            "DupFlag": [1, 2, 0],
            "QualFlag": [0, 0, 0],
            "MainSample": [1, 0, 1],
        }
    )
    table.meta["name"] = "J/ApJS/255/30/comp"
    sources = vizier_core._extract_vizier_sources(
        position_frame="icrs",
        catalog_key="vlass",
        info=VIZIER_POINT_CATALOGS["vlass"],
        flux=former_flux("vlass"),
        catalog=table,
        flux_limit=2.5e-3,
        freq_mhz=VIZIER_POINT_CATALOGS["vlass"].freq_mhz,
        row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
        repeats=None,
    )
    np.testing.assert_array_equal(sources.flux_jy, [3.0e-3])


# ---------------------------------------------------------------------------
# 5. The loader's own row check
# ---------------------------------------------------------------------------


def test_rows_a_server_lets_through_are_dropped_with_a_warning(fake_vizier, caplog):
    fake_vizier(vlass_cone_table(), honour_constraints=False)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_region(),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )
    assert "16 row(s) that fail the catalog's row rules" in caplog.text


def test_no_warning_when_the_server_applied_the_rules(fake_vizier, caplog):
    fake_vizier(vlass_cone_table(), honour_constraints=True)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_region(),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )
    assert sky.n_point_sources == 41
    assert "fail the catalog's row rules" not in caplog.text


def test_missing_flag_column_raises():
    table = vlass_cone_table()
    table.remove_column("DupFlag")
    with pytest.raises(RuntimeError, match="no 'DupFlag' column"):
        vizier_core._extract_vizier_sources(
            position_frame="icrs",
            catalog_key="vlass",
            info=VIZIER_POINT_CATALOGS["vlass"],
            flux=former_flux("vlass"),
            catalog=table,
            flux_limit=0.0,
            freq_mhz=VIZIER_POINT_CATALOGS["vlass"].freq_mhz,
            row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
            repeats=None,
        )


@pytest.mark.parametrize("kind", ["U", "S"])
def test_a_flag_column_served_as_text_raises(
    fake_vizier: Callable[..., object], kind: str
) -> None:
    """``DupFlag`` as text ("0", "1", "2") matches none of the integer values
    the rule keeps. Row 36 reported that every row was then dropped with only
    a warning, which loads an empty sky; it must raise."""
    table = vlass_cone_table()
    table["DupFlag"] = np.asarray(table["DupFlag"]).astype(str).astype(kind)
    _ = fake_vizier(table, honour_constraints=False)
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        _ = loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_region(),
            precision=PRECISION,
            row_selection="all",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )


def test_masked_flag_fails_its_rule():
    table = Table(
        {
            "RAJ2000": [150.0, 150.1],
            "DEJ2000": [2.0, 2.0],
            "Ftot": [3.0, 4.0],
            "DupFlag": np.ma.array([0, 0], mask=[False, True]),
        }
    )
    sources = vizier_core._extract_vizier_sources(
        position_frame="icrs",
        catalog_key="vlass",
        info=VIZIER_POINT_CATALOGS["vlass"],
        flux=former_flux("vlass"),
        catalog=table,
        flux_limit=0.0,
        freq_mhz=VIZIER_POINT_CATALOGS["vlass"].freq_mhz,
        row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
        repeats=None,
    )
    np.testing.assert_array_equal(sources.flux_jy, [3.0e-3])


# ---------------------------------------------------------------------------
# 6. Multi-cone union and provenance
# ---------------------------------------------------------------------------


def test_union_of_overlapping_cones_loads_each_selected_row_once(fake_vizier):
    """The union de-duplication still removes repeats of the same row (each
    sub-cone returns the whole frozen cone here) after the selection."""
    table = vlass_cone_table()
    fake = fake_vizier(table, honour_constraints=True)
    ra, dec = VLASS_CONE_CENTER_DEG
    region = SkyRegion.union(
        [
            SkyRegion.sky_circle(ra - 0.1, dec, 0.7),
            SkyRegion.sky_circle(ra + 0.1, dec, 0.7),
        ]
    )
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=region,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    request = fake.instances[0]
    assert len(request.queries) == 2
    assert _loaded_keys(sky) == _table_keys(table[_main_sample_definition(table)])
    assert sky.n_point_sources == 41


@pytest.mark.parametrize("row_selection", ["main_sample", "most_reliable", "all"])
def test_provenance_records_the_selection(fake_vizier, row_selection):
    """The selection and what it removed against ``all`` (row 75; the parent
    recorded the selection only)."""
    fake_vizier(vlass_cone_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        row_selection=row_selection,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    report = _selection_report(vlass_cone_table(), row_selection, _cone_region(), 0.0)
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "vlass", VIZIER_HOST, row_selection, reports=(report,)
    )


# ---------------------------------------------------------------------------
# 7. Empty answers: no selected row versus a failed fetch
#
# Real VizieR answers a query that selects no row with HTTP 200 and a VOTable
# without a TABLE, which astroquery parses into an empty TableList; a failed
# query (here an unknown catalogue) parses to the same empty list, and only the
# raw VOTable's ``Error`` INFO tells them apart. Both raw answers are captured
# from the CfA mirror in ``tests.fixtures.vizier_responses``.
# ---------------------------------------------------------------------------


def _quality_flagged_row() -> Table:
    """One frozen-cone component that only the ``all`` selection keeps."""
    table = vlass_cone_table()
    flagged = table[
        (np.asarray(table["QualFlag"]) == 1) & (np.asarray(table["DupFlag"]) == 0)
    ][:1]
    assert len(flagged) == 1 and int(flagged["MainSample"][0]) == 0
    flagged.meta["name"] = "J/ApJS/255/30/comp"
    return flagged


def _cone_around(row: Table) -> SkyCircleRegion:
    return SkyRegion.sky_circle(
        float(row["RAJ2000"][0]), float(row["DEJ2000"][0]), 10.0 / 3600.0
    )


def test_region_with_no_selected_row_loads_an_empty_model(fake_vizier):
    row = _quality_flagged_row()
    fake = fake_vizier(row, honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_around(row),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    assert sky.n_point_sources == 0
    report = _selection_report(row, "main_sample", _cone_around(row), 0.0)
    assert report.startswith("row_selection=main_sample removed 1 of 1 rows")
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "vlass", VIZIER_HOST, "main_sample", reports=(report,)
    )
    request = fake.instances[0]
    assert request.queries and len(request.raw_queries) == 1
    # The same cone with every quality flag allowed loads the component.
    every = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_around(row),
        precision=PRECISION,
        row_selection="all",
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    assert every.n_point_sources == 1
    assert fake.instances[-1].raw_queries == []


def test_failed_fetch_with_an_empty_answer_still_raises(fake_vizier):
    row = _quality_flagged_row()
    fake_vizier(
        row,
        honour_constraints=True,
        raw_answer=_FakeResponse(CATALOG_NOT_FOUND_STATUS, CATALOG_NOT_FOUND_VOTABLE),
    )
    with pytest.raises(RuntimeError, match="Table or Catalog not found"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )


@pytest.mark.parametrize(
    ("status", "content", "message"),
    [
        (500, EMPTY_SELECTION_VOTABLE, "HTTP status 500"),
        (200, b"<html><body>Service unavailable</body></html>", "not a VOTable"),
        (200, b"not xml at all", "not a VOTable"),
    ],
    ids=["http-error", "html-page", "not-xml"],
)
def test_empty_answer_that_is_not_a_valid_votable_raises(
    fake_vizier, status, content, message
):
    row = _quality_flagged_row()
    fake_vizier(row, honour_constraints=True, raw_answer=_FakeResponse(status, content))
    with pytest.raises(RuntimeError, match=message):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )


def test_flux_limit_above_every_source_loads_an_empty_model(fake_vizier):
    fake = fake_vizier(vlass_cone_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=1.0e3,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    assert sky.n_point_sources == 0
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "vlass",
        VIZIER_HOST,
        "main_sample",
        reports=(
            _selection_report(vlass_cone_table(), "main_sample", _cone_region(), 1.0e3),
        ),
    )
    assert len(fake.instances[0].raw_queries) == 1


def test_whole_catalog_query_with_no_selected_row_loads_an_empty_model(fake_vizier):
    """The ``max_rows`` path uses ``get_catalogs`` and its raw twin."""
    fake = fake_vizier(_quality_flagged_row(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        max_rows=5,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    assert sky.n_point_sources == 0
    assert fake.instances[0].raw_queries == [{"vizier_id": "J/ApJS/255/30/comp"}]


def test_union_of_empty_cones_checks_every_cone(fake_vizier):
    row = _quality_flagged_row()
    fake = fake_vizier(row, honour_constraints=True)
    ra, dec = float(row["RAJ2000"][0]), float(row["DEJ2000"][0])
    region = SkyRegion.union(
        [
            SkyRegion.sky_circle(ra, dec, 10.0 / 3600.0),
            SkyRegion.sky_circle(ra + 1.0, dec, 0.01),
        ]
    )
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=region,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    assert sky.n_point_sources == 0
    assert len(fake.instances[0].raw_queries) == 2


def test_other_catalog_with_no_selected_row_loads_an_empty_model(fake_vizier):
    """NVSS takes the same path: an empty answer without error is empty."""
    table = Table(
        {
            "RAJ2000": [150.0],
            "DEJ2000": [2.0],
            "S1.4": [3000.0],
            "MajAxis": [10.0],
            "MinAxis": [5.0],
            "PA": [15.0],
        }
    )
    table.meta["name"] = "VIII/65/nvss"
    fake_vizier(
        table,
        honour_constraints=True,
        raw_answer=_FakeResponse(NVSS_EMPTY_STATUS, NVSS_EMPTY_VOTABLE),
    )
    sky = loader_registry.loader("nvss")(
        flux_limit=1.0e3,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )
    assert sky.n_point_sources == 0
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "nvss", VIZIER_HOST
    )


# --- Answer sequences: the parsed first answer and its raw repeat can differ.
# A request takes the next server answer; astroquery parses an HTTP error, an
# outage page or an error VOTable to the same empty list as "no row matches".

_HTTP_ERROR_FIRST = [
    _ServerAnswer(503, b"<html><body>Service Unavailable</body></html>"),
    _ServerAnswer(503, CATALOG_NOT_FOUND_VOTABLE),
    _ServerAnswer(502, b""),
]


@pytest.mark.parametrize(
    "first", _HTTP_ERROR_FIRST, ids=["503-html", "503-error-votable", "502-empty"]
)
def test_http_error_then_an_answer_with_rows_raises(fake_vizier, first):
    """82341fd returned an empty model here: the repeat had no error."""
    row = _quality_flagged_row()
    fake_vizier(row, server_answers=[first, _rows_answer(row)])
    with pytest.raises(RuntimeError, match="first answer held no rows"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            row_selection="all",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )


@pytest.mark.parametrize(
    "first", _HTTP_ERROR_FIRST, ids=["503-html", "503-error-votable", "502-empty"]
)
def test_http_error_then_a_valid_empty_answer_loads_an_empty_model(fake_vizier, first):
    row = _quality_flagged_row()
    empty = _ServerAnswer(EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE)
    fake_vizier(row, server_answers=[first, empty])
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_around(row),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
        row_selection=former_selection("vlass"),
    )
    assert sky.n_point_sources == 0
    report = _selection_report(row, "main_sample", _cone_around(row), 0.0)
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "vlass", VIZIER_HOST, "main_sample", reports=(report,)
    )


def test_http_error_twice_raises_with_the_status(fake_vizier):
    row = _quality_flagged_row()
    fake_vizier(row, server_answers=[_ServerAnswer(503, b""), _ServerAnswer(503, b"")])
    with pytest.raises(RuntimeError, match="HTTP status 503"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )


def test_outage_body_then_rows_raises(fake_vizier):
    """With astroquery's cache off the repeat is a new request; 82341fd took
    its lack of error as a genuine empty answer."""
    row = _quality_flagged_row()
    fake_vizier(
        row,
        server_answers=[
            _ServerAnswer(NVSS_OUTAGE_STATUS, NVSS_OUTAGE_VOTABLE),
            _rows_answer(row),
        ],
    )
    with pytest.raises(RuntimeError, match="first answer held no rows"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            row_selection="all",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )


def test_outage_body_twice_raises_with_the_server_message(fake_vizier):
    row = _quality_flagged_row()
    outage = _ServerAnswer(NVSS_OUTAGE_STATUS, NVSS_OUTAGE_VOTABLE)
    fake_vizier(row, server_answers=[outage, outage])
    with pytest.raises(RuntimeError, match="Postgres connect error"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )


def _renamed_vlass_entry(suffix: str = "x"):
    """The VLASS entry with every column renamed, as after a schema change."""
    info = VIZIER_POINT_CATALOGS["vlass"]
    return info.model_copy(
        update={name: getattr(info, name) + suffix for name in ("ra_col", "dec_col")}
        | {
            "sizes": info.sizes.model_copy(
                update={
                    name: getattr(info.sizes, name) + suffix
                    for name in ("major_col", "minor_col", "pa_col")
                }
            )
        }
        | {
            "fluxes": {
                quantity: flux.model_copy(update={"column": flux.column + suffix})
                for quantity, flux in info.fluxes.items()
            }
        }
    )


def test_all_requested_columns_unknown_raises_naming_them(fake_vizier):
    """The captured answer to a full column rename over an empty patch:
    82341fd returned an empty model."""
    from radiosim.core.sky.registry import VizierRowRule

    fake_vizier(
        Table(),
        server_answers=[
            _ServerAnswer(RENAMED_COLUMNS_STATUS, RENAMED_COLUMNS_VOTABLE),
            _ServerAnswer(RENAMED_COLUMNS_STATUS, RENAMED_COLUMNS_VOTABLE),
        ],
    )
    rules = (
        VizierRowRule(column="DupFlagx", keep_values=(0, 1), description="d"),
        VizierRowRule(column="MainSamplex", keep_values=(1,), description="m"),
    )
    with pytest.raises(RuntimeError, match="does not know column.*'RAJ2000x'.*'Ftotx'"):
        vizier_core._fetch_vizier_catalog(
            catalog_key="vlass",
            info=_renamed_vlass_entry(),
            flux=_renamed_vlass_entry().resolve_flux("integrated"),
            flux_limit=0.0025,
            region=SkyRegion.sky_circle(150.3, 2.3, 1.0 / 3600.0),
            max_rows=None,
            allow_full_catalog=False,
            row_rules=rules,
            repeats=None,
            vizier_host=VIZIER_HOST,
            size_columns=("DCMajx", "DCMinx", "DCPAx"),
        )


def test_unknown_constraint_column_with_an_empty_selection_raises(fake_vizier):
    """VizieR ignores a constraint on a column it does not know and answers
    'Bad col/cst ... table: J/ApJS/255/30/comp' (captured)."""
    from radiosim.core.sky.registry import VizierRowRule

    fake_vizier(
        Table(),
        server_answers=[
            _ServerAnswer(UNKNOWN_CONSTRAINT_STATUS, UNKNOWN_CONSTRAINT_VOTABLE),
            _ServerAnswer(UNKNOWN_CONSTRAINT_STATUS, UNKNOWN_CONSTRAINT_VOTABLE),
        ],
    )
    rules = (
        VizierRowRule(column="DupFlag", keep_values=(0, 1), description="d"),
        VizierRowRule(column="MainSamplx", keep_values=(1,), description="m"),
    )
    with pytest.raises(RuntimeError, match="does not know column.*'MainSamplx'"):
        vizier_core._fetch_vizier_catalog(
            catalog_key="vlass",
            info=VIZIER_POINT_CATALOGS["vlass"],
            flux=former_flux("vlass"),
            flux_limit=0.0025,
            region=SkyRegion.sky_circle(150.3, 2.3, 1.0 / 3600.0),
            max_rows=None,
            allow_full_catalog=False,
            row_rules=rules,
            repeats=None,
            vizier_host=VIZIER_HOST,
        )


def _two_cone_union(row: Table) -> SkyRegion:
    ra, dec = float(row["RAJ2000"][0]), float(row["DEJ2000"][0])
    return SkyRegion.union(
        [
            SkyRegion.sky_circle(ra, dec, 10.0 / 3600.0),
            SkyRegion.sky_circle(ra + 1.0, dec, 0.01),
        ]
    )


@pytest.mark.parametrize(
    "errored",
    [_ServerAnswer(503, b""), _ServerAnswer(NVSS_OUTAGE_STATUS, NVSS_OUTAGE_VOTABLE)],
    ids=["http-503", "outage-votable"],
)
def test_errored_sub_cone_beside_a_non_empty_one_raises(fake_vizier, errored):
    """82341fd loaded the first cone's rows and skipped the failed cone."""
    row = _quality_flagged_row()
    fake_vizier(row, server_answers=[_rows_answer(row), errored, errored])
    with pytest.raises(RuntimeError, match="Failed to fetch catalog 'vlass'"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_two_cone_union(row),
            precision=PRECISION,
            row_selection="all",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )


def test_empty_sub_cone_beside_a_non_empty_one_is_skipped(fake_vizier):
    row = _quality_flagged_row()
    empty = _ServerAnswer(EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE)
    fake = fake_vizier(row, server_answers=[_rows_answer(row), empty, empty])
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_two_cone_union(row),
        precision=PRECISION,
        row_selection="all",
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    assert sky.n_point_sources == 1
    (request,) = fake.instances
    assert len(request.queries) == 2 and len(request.raw_queries) == 1


def test_first_answer_with_rows_makes_no_raw_request(fake_vizier):
    row = _quality_flagged_row()
    fake = fake_vizier(row, server_answers=[_rows_answer(row)])
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_around(row),
        precision=PRECISION,
        row_selection="all",
        vizier_host=VIZIER_HOST,
        **stated("vlass"),
    )
    assert sky.n_point_sources == 1
    assert fake.instances[0].raw_queries == []


def test_empty_result_logs_a_warning(fake_vizier, caplog):
    """82341fd logged an empty load at INFO only."""
    row = _quality_flagged_row()
    fake_vizier(row, honour_constraints=True)
    region = _cone_around(row)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=region,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0]
    assert "Catalog 'vlass' loaded 0 sources" in message
    assert repr(region) in message
    assert "flux_limit=0.0 Jy" in message
    assert "row_selection=main_sample" in message
    assert "zero visibilities" in message


def test_rows_fetched_but_none_kept_raises(fake_vizier):
    """Rows came back and every one fails the rules the server was sent: the
    answer cannot show an empty selection (audit major 28 follow-up), so the
    load raises instead of returning an empty sky."""
    table = vlass_cone_table()
    copies = table[np.asarray(table["DupFlag"]) == 2]
    copies.meta["name"] = "J/ApJS/255/30/comp"
    fake_vizier(copies, honour_constraints=False)
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_region(),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
            row_selection=former_selection("vlass"),
        )


def test_read_vizier_answer_on_the_captured_answers():
    columns = ("RAJ2000", "DEJ2000", "Ftot", "DupFlag", "MainSample")
    empty = vizier_core._read_vizier_answer(
        EMPTY_SELECTION_STATUS,
        EMPTY_SELECTION_VOTABLE,
        vizier_table="J/ApJS/255/30/comp",
        columns=columns,
    )
    # The 'subtile' table's warnings name these columns but it is not read.
    assert empty.errors == () and empty.unknown_columns == () and not empty.has_rows
    missing = vizier_core._read_vizier_answer(
        CATALOG_NOT_FOUND_STATUS,
        CATALOG_NOT_FOUND_VOTABLE,
        vizier_table="J/ApJS/255/30/comp",
        columns=columns,
    )
    assert missing.errors[0] == "Table or Catalog not found: J/ApJS/255/999"
    assert "(no message)" in missing.errors
    renamed = vizier_core._read_vizier_answer(
        RENAMED_COLUMNS_STATUS,
        RENAMED_COLUMNS_VOTABLE,
        vizier_table="J/ApJS/255/30/comp",
        columns=("RAJ2000x", "Ftotx", "RAJ2000"),
    )
    assert renamed.unknown_columns == ("RAJ2000x", "Ftotx")
    constraint = vizier_core._read_vizier_answer(
        UNKNOWN_CONSTRAINT_STATUS,
        UNKNOWN_CONSTRAINT_VOTABLE,
        vizier_table="J/ApJS/255/30/comp",
        columns=("Ftot", "MainSamplx"),
    )
    assert constraint.unknown_columns == ("MainSamplx",)
    rows = vizier_core._read_vizier_answer(
        200,
        _votable_bytes(_quality_flagged_row()),
        vizier_table="J/ApJS/255/30/comp",
        columns=columns,
    )
    assert rows.has_rows and rows.errors == ()


def _warning_votable(*warnings: str) -> bytes:
    infos = "".join(f'<INFO name="Warning" value={quoteattr(w)}/>' for w in warnings)
    return (
        '<?xml version="1.0"?><VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        f"{infos}<RESOURCE></RESOURCE></VOTABLE>"
    ).encode()


def test_read_vizier_answer_reads_only_the_loaders_table():
    """Warnings about another table are not about the loader's columns, and a
    table that warns about nothing knows them."""
    content = _warning_votable(
        "Column 'A' unknown in 'X/1/sibling'",
        "Column 'B' unknown in 'X/1/sibling'",
        "Column 'B' unknown in 'X/1/t'",
        'Bad col/cst "C==1", table: X/1/t',
    )
    answer = vizier_core._read_vizier_answer(
        200, content, vizier_table="X/1/t", columns=("A", "B", "C")
    )
    assert answer.unknown_columns == ("B", "C")
    quiet = vizier_core._read_vizier_answer(
        200,
        _warning_votable("Column 'A' unknown in 'X/1/sibling'"),
        vizier_table="X/1/t",
        columns=("A", "B"),
    )
    assert quiet.unknown_columns == ()
    status = (
        b'<?xml version="1.0"?><VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        b'<RESOURCE><INFO name="QUERY_STATUS" value="ERROR"/></RESOURCE></VOTABLE>'
    )
    assert vizier_core._read_vizier_answer(
        200, status, vizier_table="X/1/t", columns=()
    ).errors == ("ERROR",)


def _table_votable(name: str | None, data: str) -> bytes:
    name_attr = "" if name is None else f' name="{name}"'
    return (
        '<?xml version="1.0"?><VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        f'<RESOURCE><TABLE{name_attr}><FIELD name="RAJ2000" datatype="double"/>'
        f"<DATA>{data}</DATA></TABLE></RESOURCE></VOTABLE>"
    ).encode()


_TR_ROW = "<TABLEDATA><TR><TD>1</TD></TR></TABLEDATA>"
_BINARY_ROW = '<BINARY><STREAM encoding="base64">QF4AAAAAAAA=</STREAM></BINARY>'


def test_binary_stream_rows_count_as_rows():
    """A VOTable can carry rows as a base64 BINARY STREAM instead of TR."""
    table = "J/ApJS/255/30/comp"
    answer = vizier_core._read_vizier_answer(
        200, _table_votable(table, _BINARY_ROW), vizier_table=table, columns=()
    )
    assert answer.has_rows and answer.other_tables_with_rows == ()
    with pytest.raises(ValueError, match="first answer held no rows"):
        vizier_core._check_empty_answer(
            _FakeResponse(200, _table_votable(table, _BINARY_ROW)),
            vizier_table=table,
            columns=(),
        )
    empty = vizier_core._read_vizier_answer(
        200,
        _table_votable(table, "<TABLEDATA></TABLEDATA>"),
        vizier_table=table,
        columns=(),
    )
    assert not empty.has_rows


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("J/ApJS/255/30/subtile", _TR_ROW),
        ("J/ApJS/255/30/subtile", _BINARY_ROW),
        (None, _TR_ROW),
    ],
    ids=["sibling-tr", "sibling-stream", "nameless-tr"],
)
def test_rows_of_another_table_in_an_empty_answer_raise(name, data):
    """Only the loader's table is requested, so rows of any other table mean
    the answer is not what was asked for."""
    with pytest.raises(ValueError, match="rows from table"):
        vizier_core._check_empty_answer(
            _FakeResponse(200, _table_votable(name, data)),
            vizier_table="J/ApJS/255/30/comp",
            columns=(),
        )


def test_parsed_answer_with_only_a_sibling_table_raises(fake_vizier):
    """A sibling table is never read in place of the loader's table."""
    row = _quality_flagged_row()
    sibling = row.copy()
    sibling.meta["name"] = "J/ApJS/255/30/subtile"
    fake_vizier(row, server_answers=[_ServerAnswer(200, b"", sibling)])
    with pytest.raises(RuntimeError, match="not the requested table"):
        loader_registry.loader("vlass")(
            flux_limit=0.0,
            region=_cone_around(row),
            precision=PRECISION,
            row_selection="all",
            vizier_host=VIZIER_HOST,
            **stated("vlass"),
        )


# --- Real answers keyed by the requested identifier: the request before this
# fix (catalogue level) gets the sibling-carrying answer the server gave it,
# the request now (table level) gets the server's answer to that one.


class _ReplayVizier:
    """``Vizier`` stand-in that answers each request with the captured answer
    for the identifier requested, parsed by astroquery's own parser."""

    answers: dict[str, tuple[int, bytes]] = {}
    requested: list[str] = []

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _response(self, catalog):
        ident = catalog[0] if isinstance(catalog, list) else catalog
        _ReplayVizier.requested.append(ident)
        status, body = _ReplayVizier.answers[ident]
        return _FakeResponse(status, body)

    def _parse(self, response):
        from astroquery.vizier import Vizier

        if response.status_code != 200:
            return []
        return Vizier._parse_result(response) or []

    def query_region(self, center, *, catalog, **kwargs):
        return self._parse(self._response(catalog))

    def query_region_async(self, center, *, catalog, **kwargs):
        return self._response(catalog)

    def get_catalogs(self, catalog):
        return self._parse(self._response(catalog))

    def get_catalogs_async(self, catalog):
        return self._response(catalog)


@pytest.fixture
def replay_vizier(monkeypatch):
    def install(answers):
        _ReplayVizier.answers = dict(answers)
        _ReplayVizier.requested = []
        monkeypatch.setattr(vizier_core, "Vizier", _ReplayVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _ReplayVizier

    return install


@pytest.mark.parametrize(
    ("key", "answers", "kwargs"),
    [
        (
            "vlass",
            VLASS_1DEG_ANSWERS,
            {"flux_limit": 1.0e3, "region": SkyRegion.sky_circle(150.0, 2.0, 1.0)},
        ),
        ("vlssr", VLSSR_MAX_ROWS_ANSWERS, {"flux_limit": 1.0e6, "max_rows": 5}),
        (
            "3c",
            THREE_C_3DEG_ANSWERS,
            {
                "flux_limit": 1.0e6,
                "region": SkyRegion.sky_circle(187.2779154, 2.0523883, 3.0),
            },
        ),
    ],
    ids=["vlass-1deg-subtile-rows", "vlssr-max-rows-sibling", "3c-3deg-only-sibling"],
)
def test_empty_selection_beside_sibling_tables_loads_an_empty_model(
    replay_vizier, caplog, key, answers, kwargs
):
    """On 3e8f50c these raised: 'retry' (vlass), an unknown-column error
    (vlssr), and a raw KeyError from reading the 3c sibling table."""
    replay = replay_vizier(answers)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        kwargs = {"row_selection": former_selection(key), **kwargs}
        if kwargs["row_selection"] is None:
            del kwargs["row_selection"]
        sky = loader_registry.loader(key)(
            precision=PRECISION, vizier_host=VIZIER_HOST, **kwargs, **stated(key)
        )
    assert sky.n_point_sources == 0
    info = VIZIER_POINT_CATALOGS[key]
    table = info.vizier_table
    # The load's two requests, then its selection report's two (a catalogue
    # with an ``all`` selection, loaded with another).
    reported = "all" in info.row_selections and kwargs.get("row_selection") != "all"
    assert replay.requested == [table, table] * (2 if reported else 1)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"Catalog '{key}' loaded 0 sources" in warnings[0].getMessage()


def test_catalogue_level_answer_with_sibling_rows_is_not_taken_as_empty():
    """Read for the loader's table, the old request's answer is rejected
    rather than accepted as an empty selection."""
    status, body = VLASS_1DEG_ANSWERS["J/ApJS/255/30"]
    with pytest.raises(ValueError, match="rows from table.*subtile"):
        vizier_core._check_empty_answer(
            _FakeResponse(status, body),
            vizier_table="J/ApJS/255/30/comp",
            columns=("RAJ2000",),
        )


def test_check_empty_answer_needs_an_http_response():
    with pytest.raises(ValueError, match="no HTTP response"):
        vizier_core._check_empty_answer(
            None, vizier_table="J/ApJS/255/30/comp", columns=()
        )
    vizier_core._check_empty_answer(
        _FakeResponse(EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE),
        vizier_table="J/ApJS/255/30/comp",
        columns=("RAJ2000",),
    )


def test_query_vizier_region_rejects_a_non_atomic_region():
    with pytest.raises(
        TypeError, match="sky_circle, coordinate_range or sky_rectangle regions"
    ):
        vizier_core._query_vizier_region(
            _FakeVizier(columns=[], row_limit=-1),
            SkyRegion.union(
                [SkyRegion.sky_circle(1, 2, 3), SkyRegion.sky_circle(4, 5, 6)]
            ),
            "X/1",
            raw=False,
        )


# ---------------------------------------------------------------------------
# 8. Registry metadata and other catalogues
# ---------------------------------------------------------------------------


def test_vlass_registry_entry_states_the_rules():
    from radiosim.core.sky.registry import VizierRowRule

    info = VIZIER_POINT_CATALOGS["vlass"]
    assert info.required_row_rules == (
        VizierRowRule(
            column="DupFlag",
            keep_values=(0, 1),
            description=info.required_row_rules[0].description,
        ),
    )
    assert list(info.row_selections) == [
        "main_sample",
        "most_reliable",
        "main_with_sidelobes",
        "all",
    ]
    assert "default_row_selection" not in type(info).model_fields
    assert [r.column for r in info.row_selections["main_sample"].rules] == [
        "MainSample"
    ]
    assert [r.keep_values for r in info.row_selections["main_sample"].rules] == [(1,)]
    assert [r.column for r in info.row_selections["most_reliable"].rules] == [
        "QualFlag"
    ]
    assert [r.keep_values for r in info.row_selections["most_reliable"].rules] == [(0,)]
    assert info.row_selections["all"].rules == ()
    assert loader_registry.definition("vlass").config_fields["row_selection"] == (
        "row_selection"
    )


def test_resolve_row_rules_branches():
    vlass = VIZIER_POINT_CATALOGS["vlass"]
    columns = {
        name: [rule.column for rule in vlass.resolve_row_rules(name)]
        for name in ("main_sample", "most_reliable", "all")
    }
    assert columns == {
        "main_sample": ["DupFlag", "MainSample"],
        "most_reliable": ["DupFlag", "QualFlag"],
        "all": ["DupFlag"],
    }
    with pytest.raises(ValueError, match="Unknown row_selection"):
        vlass.resolve_row_rules("bogus")
    # Row 75: no default; the refusal names each selection.
    with pytest.raises(
        ValueError,
        match=r"row_selection is required, with no default.*'main_sample'.*'most_reliable'.*'all'",
    ):
        vlass.resolve_row_rules(None)
    nvss = VIZIER_POINT_CATALOGS["nvss"]
    assert nvss.resolve_row_rules(None) == ()
    with pytest.raises(ValueError, match="has no row selections"):
        nvss.resolve_row_rules("all")


def test_no_other_vizier_catalog_has_row_rules():
    import inspect

    for key, info in VIZIER_POINT_CATALOGS.items():
        # MALS DR1 selects one spectral window (audit major 28); MALS DR2
        # selects its real rows (tests/unit/test_core/test_sky_mals_dr2_rows.py);
        # WENSS selects whole sources or components
        # (tests/unit/test_core/test_sky_wenss_rows.py).
        if key in ("vlass", "mals_dr1", "mals_dr2", "wenss"):
            continue
        assert info.required_row_rules == (), key
        assert info.row_selections == {}, key
        assert "row_selection" not in info.config_fields, key
    for name in ("vlssr", "tgss", "sumss", "nvss", "3c", "gleam"):
        params = inspect.signature(loader_registry.loader(name)).parameters
        assert "row_selection" not in params, name


def test_other_catalog_requests_are_unchanged(fake_vizier):
    """NVSS asks VizieR for the same constraint as before the fix, and, loading
    points (``source_sizes`` 'none'), no size column."""
    table = Table(
        {
            "RAJ2000": [150.0, 150.2],
            "DEJ2000": [2.0, 2.1],
            "S1.4": [3000.0, 100.0],
            "MajAxis": [10.0, 11.0],
            "MinAxis": [5.0, 6.0],
            "PA": [15.0, 16.0],
        }
    )
    table.meta["name"] = "VIII/65/nvss"
    fake = fake_vizier(table)
    sky = loader_registry.loader("nvss")(
        flux_limit=1.0,
        region=_cone_region(),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )
    (request,) = fake.instances
    assert request.columns == ["RAJ2000", "DEJ2000", "S1.4"]
    # 1 Jy is 1000 mJy (the double quotient 999.99999999999997918...), less a
    # part in 2**21 (0.000476837...), rounded down to 9 decimals.
    assert request.column_filters == {"S1.4": ">=999.999523162"}
    # From its one table now, rather than the catalogue VIII/65.
    assert [q["catalog"] for q in request.queries] == [["VIII/65/nvss"]]
    assert sky.n_point_sources == 1
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "nvss", VIZIER_HOST
    )


def test_row_rule_and_selection_validation():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRowRule

    rule = VizierRowRule(column="F", keep_values=(0, 4), description="d")
    assert rule.vizier_constraint == "=0,4"
    assert (
        VizierRowRule(column="F", keep_values=(1,), description="d").vizier_constraint
        == "=1"
    )
    with pytest.raises(ValidationError, match="keep_values is empty"):
        VizierRowRule(column="F", keep_values=(), description="d")
    with pytest.raises(ValidationError, match="sorted and distinct"):
        VizierRowRule(column="F", keep_values=(4, 0), description="d")
    with pytest.raises(ValidationError, match="sorted and distinct"):
        VizierRowRule(column="F", keep_values=(0, 0), description="d")


def _entry(**overrides):
    from radiosim.core.sky.registry import CatalogFluxColumn, VizierCatalogEntry

    fields = {
        "vizier_id": "X/1",
        "vizier_table": "X/1/t",
        "description": "test",
        "loader_name": "x",
        "ra_col": "RA",
        "dec_col": "DE",
        "fluxes": {
            "integrated": CatalogFluxColumn(column="S", unit="Jy", description="t")
        },
        "freq_mhz": 1000.0,
    }
    fields.update(overrides)
    return VizierCatalogEntry(**fields)


def test_catalog_entry_rejects_inconsistent_row_metadata():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRowRule, VizierRowSelection

    flag = VizierRowRule(column="Flag", keep_values=(0,), description="d")
    selections = {"a": VizierRowSelection(description="a", rules=(flag,))}
    two = {**selections, "b": VizierRowSelection(description="b")}
    fields = {
        "flux_limit": "flux_limit",
        "max_rows": "max_rows",
        "allow_full_catalog": "allow_full_catalog",
        "row_selection": "row_selection",
    }
    # One selection is used when none is named; of two, one must be named.
    good = _entry(row_selections=selections, config_fields=fields)
    assert good.resolve_row_rules(None) == (flag,)
    with pytest.raises(ValueError, match="row_selection is required"):
        _entry(row_selections=two, config_fields=fields).resolve_row_rules(None)
    with pytest.raises(ValidationError, match="must expose config field"):
        _entry(row_selections=selections)
    with pytest.raises(ValidationError, match="needs row_selections"):
        _entry(config_fields=fields)
    with pytest.raises(ValidationError, match="repeat a column or a flux column"):
        _entry(
            required_row_rules=(
                VizierRowRule(column="S", keep_values=(0,), description="d"),
            )
        )
    with pytest.raises(ValidationError, match="repeat a column or a flux column"):
        _entry(
            required_row_rules=(flag,),
            row_selections=selections,
            config_fields=fields,
        )
    assert _entry(required_row_rules=(flag,)).resolve_row_rules(None) == (flag,)


# ---------------------------------------------------------------------------
# 9. YAML configuration
# ---------------------------------------------------------------------------


def test_yaml_options_row_selection_is_validated():
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    config = parse_sky_source_config(
        {
            "kind": "vlass",
            "options": {
                "row_selection": "most_reliable",
                "max_rows": 5,
                "vizier_host": VIZIER_HOST,
                **stated("vlass"),
                "flux_limit": former_flux_limit("vlass"),
            },
        }
    )
    assert config.options["row_selection"] == "most_reliable"
    with pytest.raises((ValidationError, ValueError), match="main_sample"):
        parse_sky_source_config(
            {
                "kind": "vlass",
                "options": {
                    "row_selection": "bogus",
                    "vizier_host": VIZIER_HOST,
                    **stated("vlass"),
                    "flux_limit": former_flux_limit("vlass"),
                },
            }
        )
    with pytest.raises(ValidationError, match="row_selection"):
        parse_sky_source_config(
            {
                "kind": "nvss",
                "options": {
                    "row_selection": "all",
                    "vizier_host": VIZIER_HOST,
                    **stated("nvss"),
                    "flux_limit": former_flux_limit("nvss"),
                },
            }
        )


@pytest.mark.parametrize("row_selection", ["main_sample", "most_reliable", "all"])
def test_yaml_row_selection_reaches_the_loader(row_selection):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {
            "kind": "vlass",
            "options": {
                "row_selection": row_selection,
                "vizier_host": VIZIER_HOST,
                **stated("vlass"),
                "flux_limit": former_flux_limit("vlass"),
            },
        }
    )
    kind, kwargs = config._build_loader_request(SkyLoaderRequestContext())
    assert kind == "vlass"
    assert kwargs["row_selection"] == row_selection
    # Omitted, the source is refused: there is no default (row 75).
    with pytest.raises(ValueError, match="row_selection is required"):
        parse_sky_source_config(
            {
                "kind": "vlass",
                "options": {
                    "vizier_host": VIZIER_HOST,
                    **stated("vlass"),
                    "flux_limit": former_flux_limit("vlass"),
                },
            }
        )


# ---------------------------------------------------------------------------
# 10. End to end: YAML (kind: vlass) -> Simulator -> rime visibilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row_selection", [None, "all"], ids=["default", "all"])
def test_simulator_visibilities_count_a_duplicated_component_once(
    tmp_path, monkeypatch, fake_vizier, row_selection
):
    """A component listed twice (DupFlag 1 and its DupFlag 2 copy 0.3 arcsec
    away) and a single component B: the visibilities equal those of an explicit
    sky holding A and B once each; loading the copy adds its own visibility.

    The copy has ``MainSample = 0`` as in the catalogue, so under the default
    selection two rules drop it; under ``all`` only the duplicate rule does,
    so this case fails on its own if that rule is removed."""
    from astropy.coordinates import ICRS, AltAz, EarthLocation
    from astropy.time import Time
    from astropy.utils import iers

    from radiosim import Simulator
    from radiosim.core.sky.operations import parallel
    from radiosim.core.sky.operations.factories import create_from_arrays
    from tests.fixtures.configs import valid_config_mapping

    monkeypatch.setattr(iers.conf, "auto_download", False)
    start = "2025-01-01T00:00:00"
    location = EarthLocation.from_geodetic(
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
    )
    zenith = SkyCoord(
        alt=90.0 * u.deg,
        az=0.0 * u.deg,
        frame=AltAz(obstime=Time(start, scale="utc"), location=location),
    ).transform_to(ICRS())
    ra_deg = float(zenith.ra.deg) + np.array([0.5, 0.5 + 0.3 / 3600.0, -1.5])
    dec_deg = float(zenith.dec.deg) + np.array([1.0, 1.0, -2.0])
    flux_mjy = np.array([2000.0, 1960.0, 1500.0])
    table = Table(
        {
            "RAJ2000": ra_deg,
            "DEJ2000": dec_deg,
            "Ftot": flux_mjy,
            "DCMaj": np.zeros(3),
            "DCMin": np.zeros(3),
            "DCPA": np.zeros(3),
            "DupFlag": [1, 2, 0],
            "QualFlag": [0, 0, 0],
            "MainSample": [1, 0, 1],
        }
    )
    table.meta["name"] = "J/ApJS/255/30/comp"
    fake_vizier(table, honour_constraints=True)

    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "vlass",
                "options": {
                    "flux_limit": 0.0025,
                    "allow_full_catalog": True,
                    "row_selection": row_selection or former_selection("vlass"),
                    "vizier_host": VIZIER_HOST,
                    **stated("vlass"),
                },
            }
        ],
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping["obs_time"] = {
        "start_time": start,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    loaded = np.asarray(
        Simulator.from_mapping(mapping, base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )

    def explicit(rows):
        rows = np.asarray(rows)
        n = len(rows)
        return create_from_arrays(
            ra_rad=np.deg2rad(ra_deg[rows]),
            dec_rad=np.deg2rad(dec_deg[rows]),
            flux=flux_mjy[rows] * 1e-3,
            spectral_index=np.full(n, -0.7),
            ref_freq=np.full(n, 3.0e9),
            major_arcsec=np.zeros(n),
            minor_arcsec=np.zeros(n),
            pa_deg=np.zeros(n),
            model_name="explicit",
            reference_frequency=3.0e9,
            precision=PRECISION,
        )

    def run(sky):
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: sky)
        return np.asarray(
            Simulator.from_mapping(mapping, base_dir=tmp_path)
            .run(progress=False)
            .visibilities
        )

    once = run(explicit([0, 2]))
    copy_only = run(explicit([1]))
    twice = run(explicit([0, 1, 2]))
    scale = np.max(np.abs(once))
    np.testing.assert_allclose(loaded, once, rtol=0, atol=1e-12 * scale)
    # The copy's own visibility is what loading it would add.
    np.testing.assert_allclose(twice - once, copy_only, rtol=0, atol=1e-12 * scale)
    assert np.max(np.abs(twice - loaded)) > 0.3 * scale


# ---------------------------------------------------------------------------
# Row 75: the duplicate-partner rule, a stated option off unless written
# ---------------------------------------------------------------------------

_ARCSEC = 1.0 / 3600.0


def _partner_table() -> Table:
    """Pairs of a preferred (DupFlag 1) and an other (DupFlag 2) entry 1 arcsec
    apart, as Gordon et al. 2021, Sect. II.2 pairs them (within 2 arcsec):

    - P1 an empty island, O1 a good component: O1 stands in.
    - P2 flagged as a possible sidelobe (QualFlag 1), O2 clean: O2 stands in.
    - P3 in the main sample, O3 clean: P3 loads, O3 does not.
    - P4 an empty island, O4 below 5 sigma (QualFlag 2): nothing loads.
    - O5 an other entry with no preferred entry within 2 arcsec: not loaded.
    - U a component that is not duplicated.
    """
    rows = [
        # name, ra, dec, Ftot mJy, DupFlag, QualFlag, MainSample, SCode
        ("P1", 150.00, 2.0, 0.0, 1, 0, 0, "E"),
        ("O1", 150.00 + _ARCSEC, 2.0, 5.0, 2, 0, 0, "S"),
        ("P2", 150.01, 2.0, 3.0, 1, 1, 0, "S"),
        ("O2", 150.01 + _ARCSEC, 2.0, 4.0, 2, 0, 0, "S"),
        ("P3", 150.02, 2.0, 6.0, 1, 0, 1, "S"),
        ("O3", 150.02 + _ARCSEC, 2.0, 7.0, 2, 0, 0, "S"),
        ("P4", 150.03, 2.0, 0.0, 1, 0, 0, "E"),
        ("O4", 150.03 + _ARCSEC, 2.0, 8.0, 2, 2, 0, "S"),
        ("O5", 150.04, 2.0, 9.0, 2, 0, 0, "S"),
        ("U", 150.05, 2.0, 2.0, 0, 0, 1, "S"),
    ]
    table = Table(
        rows=[r[1:] for r in rows],
        names=[
            "RAJ2000",
            "DEJ2000",
            "Ftot",
            "DupFlag",
            "QualFlag",
            "MainSample",
            "SCode",
        ],
    )
    for column in ("DCMaj", "DCMin", "DCPA"):
        table[column] = np.zeros(len(table))
    table.meta["name"] = "J/ApJS/255/30/comp"
    return table


@pytest.mark.parametrize("partners", [False, True])
def test_a_stated_duplicate_partner_option_loads_the_other_entry(fake_vizier, partners):
    """With the option, O1 and O2 load beside P3 and U; without it (the
    parent's only behaviour), P3 and U alone. The option is recorded with
    what it added."""
    fake_vizier(_partner_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        0.001,
        region=SkyRegion.sky_circle(150.025, 2.0, 0.05),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection="main_sample",
        load_duplicate_partners=partners,
        **stated("vlass"),
    )
    flux_mjy = sorted(np.round(np.asarray(sky.point.flux) * 1e3, 6).tolist())
    notes = sky.provenance.notes
    if partners:
        assert flux_mjy == [2.0, 4.0, 5.0, 6.0]
        assert "load_duplicate_partners=true" in notes
        assert (
            "load_duplicate_partners added 2 other entries (0.009 Jy) whose "
            "preferred entry is an empty island or fails row_selection=main_sample"
        ) in notes
    else:
        assert flux_mjy == [2.0, 6.0]
        assert "load_duplicate_partners" not in notes


def test_the_partner_report_says_when_nothing_was_added(fake_vizier):
    """The parent said the sample "no longer equals the authors' published
    one" after adding no entry. The region holds P3 to U: P4's other entry
    O4 is below 5 sigma, so nothing stands in."""
    fake_vizier(_partner_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        0.001,
        region=SkyRegion.sky_circle(150.035, 2.0, 0.0175),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection="main_sample",
        load_duplicate_partners=True,
        **stated("vlass"),
    )
    notes = sky.provenance.notes.split("; ")
    (report,) = [part for part in notes if part.startswith("load_duplicate_partners")]
    assert report == (
        "load_duplicate_partners added no other entry: no preferred entry here "
        "is an empty island or fails row_selection=main_sample with another entry "
        "that "
        "passes it, so the sample is the selection's own"
    )


def test_the_duplicate_partner_option_is_refused_for_another_catalogue():
    with pytest.raises(ValueError, match="load_duplicate_partners applies only"):
        vizier_core._load_from_vizier_catalog(
            "wenss",
            0.1,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            row_selection="sources",
            load_duplicate_partners=True,
            **stated("wenss"),
        )
