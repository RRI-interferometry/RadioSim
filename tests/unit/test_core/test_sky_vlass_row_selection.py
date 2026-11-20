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

import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.operations.region import ConeRegion, SkyRegion
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from tests.fixtures.vizier_responses import (
    CATALOG_NOT_FOUND_STATUS,
    CATALOG_NOT_FOUND_VOTABLE,
    EMPTY_SELECTION_STATUS,
    EMPTY_SELECTION_VOTABLE,
)
from tests.fixtures.vlass_cone import (
    VLASS_CONE_CENTER_DEG,
    VLASS_CONE_RADIUS_DEG,
    vlass_cone_table,
)

PRECISION = PrecisionConfig.standard()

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
    if constraint.startswith("="):
        allowed = [float(item) for item in constraint[1:].split(",")]
        return np.isin(values.astype(np.float64), allowed)
    raise AssertionError(f"unexpected constraint {constraint!r}")


class _FakeResponse:
    """The two attributes of ``requests.Response`` the loader reads."""

    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content


class _FakeVizier:
    """Stands in for ``astroquery.vizier.Vizier`` and records each request.

    It always returns only the requested columns, as VizieR does. With
    ``honour_constraints`` it also applies ``column_filters`` and then
    ``row_limit``, like the server; without it, it returns every row. Like
    astroquery, it drops a table with no rows, so a query that selects nothing
    returns an empty list. The ``*_async`` methods return ``raw_answer``, a
    raw VizieR response (by default the captured empty-selection VOTable).
    """

    instances: list[_FakeVizier] = []
    table: Table = Table()
    honour_constraints: bool = False
    raw_answer: _FakeResponse = _FakeResponse(
        EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE
    )

    def __init__(self, columns, row_limit):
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

    def query_region(self, center, **kwargs):
        self.queries.append({"center": center, **kwargs})
        return self._answer()

    def get_catalogs(self, vizier_id):
        self.queries.append({"vizier_id": vizier_id})
        return self._answer()

    def query_region_async(self, center, **kwargs):
        self.raw_queries.append({"center": center, **kwargs})
        return self.raw_answer

    def get_catalogs_async(self, vizier_id):
        self.raw_queries.append({"vizier_id": vizier_id})
        return self.raw_answer


@pytest.fixture
def fake_vizier(monkeypatch):
    def install(
        table: Table,
        *,
        honour_constraints: bool = False,
        raw_answer: _FakeResponse | None = None,
    ):
        _FakeVizier.instances = []
        _FakeVizier.table = table
        _FakeVizier.honour_constraints = honour_constraints
        _FakeVizier.raw_answer = raw_answer or _FakeResponse(
            EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE
        )
        monkeypatch.setattr(vizier_core, "Vizier", _FakeVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _FakeVizier

    return install


def _cone_region(radius_deg: float = VLASS_CONE_RADIUS_DEG + 0.01) -> ConeRegion:
    ra, dec = VLASS_CONE_CENTER_DEG
    return SkyRegion.cone(ra, dec, radius_deg)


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
        flux_limit=0.0, region=_cone_region(), precision=PRECISION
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
    fake_vizier(table)
    kwargs = {} if row_selection is None else {"row_selection": row_selection}
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, region=_cone_region(), precision=PRECISION, **kwargs
    )
    expected = table[definition(table)]
    assert len(expected) == n_expected
    assert sky.n_point_sources == n_expected
    assert _loaded_keys(sky) == _table_keys(expected)
    assert sky.point is not None
    np.testing.assert_allclose(
        np.sort(np.asarray(sky.point.flux)),
        np.sort(np.asarray(expected["Ftot"], float) * 1e-3),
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
            )
        )
        for name in ("main_sample", "most_reliable", "all")
    }
    assert loaded["most_reliable"] < loaded["main_sample"] < loaded["all"]


def test_unknown_row_selection_is_rejected_before_any_download(fake_vizier):
    fake = fake_vizier(vlass_cone_table())
    with pytest.raises(ValueError, match="Unknown row_selection 'bogus'"):
        loader_registry.loader("vlass")(
            region=_cone_region(), precision=PRECISION, row_selection="bogus"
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
        ("all", {"DupFlag": "=0,1"}),
    ],
    ids=["default", "main_sample", "most_reliable", "all"],
)
def test_rules_are_sent_to_vizier_with_the_flux_cut(
    fake_vizier, row_selection, expected_rule_filters
):
    fake = fake_vizier(vlass_cone_table(), honour_constraints=True)
    kwargs = {} if row_selection is None else {"row_selection": row_selection}
    loader_registry.loader("vlass")(
        region=_cone_region(), max_rows=7, precision=PRECISION, **kwargs
    )
    (request,) = fake.instances
    filters = dict(request.column_filters)
    assert filters.pop("Ftot") == ">=2.5"
    assert filters == expected_rule_filters
    assert request.row_limit == 7
    for column in expected_rule_filters:
        assert column in request.columns


def test_max_rows_counts_rows_that_pass_the_selection(fake_vizier):
    """VizieR applies the rules before ``row_limit``: ``max_rows=30`` gives the
    first 30 selected rows, never fewer because flagged rows used up the limit."""
    table = vlass_cone_table()
    fake_vizier(table, honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, max_rows=30, region=_cone_region(), precision=PRECISION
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
        catalog_key="vlass",
        info=VIZIER_POINT_CATALOGS["vlass"],
        catalog=table,
        flux_limit=2.5e-3,
        row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
    )
    np.testing.assert_array_equal(sources.flux_jy, [3.0e-3])


# ---------------------------------------------------------------------------
# 5. The loader's own row check
# ---------------------------------------------------------------------------


def test_rows_a_server_lets_through_are_dropped_with_a_warning(fake_vizier, caplog):
    fake_vizier(vlass_cone_table(), honour_constraints=False)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        loader_registry.loader("vlass")(
            flux_limit=0.0, region=_cone_region(), precision=PRECISION
        )
    assert "16 row(s) that fail the catalog's row rules" in caplog.text


def test_no_warning_when_the_server_applied_the_rules(fake_vizier, caplog):
    fake_vizier(vlass_cone_table(), honour_constraints=True)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = loader_registry.loader("vlass")(
            flux_limit=0.0, region=_cone_region(), precision=PRECISION
        )
    assert sky.n_point_sources == 41
    assert "fail the catalog's row rules" not in caplog.text


def test_missing_flag_column_raises():
    table = vlass_cone_table()
    table.remove_column("DupFlag")
    with pytest.raises(RuntimeError, match="no 'DupFlag' column"):
        vizier_core._extract_vizier_sources(
            catalog_key="vlass",
            info=VIZIER_POINT_CATALOGS["vlass"],
            catalog=table,
            flux_limit=0.0,
            row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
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
        catalog_key="vlass",
        info=VIZIER_POINT_CATALOGS["vlass"],
        catalog=table,
        flux_limit=0.0,
        row_rules=VIZIER_POINT_CATALOGS["vlass"].resolve_row_rules("all"),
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
        [SkyRegion.cone(ra - 0.1, dec, 0.7), SkyRegion.cone(ra + 0.1, dec, 0.7)]
    )
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, region=region, precision=PRECISION
    )
    (request,) = fake.instances
    assert len(request.queries) == 2
    assert _loaded_keys(sky) == _table_keys(table[_main_sample_definition(table)])
    assert sky.n_point_sources == 41


@pytest.mark.parametrize("row_selection", ["main_sample", "most_reliable", "all"])
def test_provenance_records_the_selection(fake_vizier, row_selection):
    fake_vizier(vlass_cone_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_region(),
        precision=PRECISION,
        row_selection=row_selection,
    )
    assert sky.provenance.notes == f"vizier/vlass (row_selection={row_selection})"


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


def _cone_around(row: Table) -> ConeRegion:
    return SkyRegion.cone(
        float(row["RAJ2000"][0]), float(row["DEJ2000"][0]), 10.0 / 3600.0
    )


def test_region_with_no_selected_row_loads_an_empty_model(fake_vizier):
    row = _quality_flagged_row()
    fake = fake_vizier(row, honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, region=_cone_around(row), precision=PRECISION
    )
    assert sky.n_point_sources == 0
    assert sky.provenance.notes == "vizier/vlass (row_selection=main_sample)"
    (request,) = fake.instances
    assert request.queries and len(request.raw_queries) == 1
    # The same cone with every quality flag allowed loads the component.
    every = loader_registry.loader("vlass")(
        flux_limit=0.0,
        region=_cone_around(row),
        precision=PRECISION,
        row_selection="all",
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
            flux_limit=0.0, region=_cone_around(row), precision=PRECISION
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
            flux_limit=0.0, region=_cone_around(row), precision=PRECISION
        )


def test_flux_limit_above_every_source_loads_an_empty_model(fake_vizier):
    fake = fake_vizier(vlass_cone_table(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=1.0e3, region=_cone_region(), precision=PRECISION
    )
    assert sky.n_point_sources == 0
    assert sky.provenance.notes == "vizier/vlass (row_selection=main_sample)"
    assert len(fake.instances[0].raw_queries) == 1


def test_whole_catalog_query_with_no_selected_row_loads_an_empty_model(fake_vizier):
    """The ``max_rows`` path uses ``get_catalogs`` and its raw twin."""
    fake = fake_vizier(_quality_flagged_row(), honour_constraints=True)
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, max_rows=5, precision=PRECISION
    )
    assert sky.n_point_sources == 0
    assert fake.instances[0].raw_queries == [{"vizier_id": "J/ApJS/255/30"}]


def test_union_of_empty_cones_checks_every_cone(fake_vizier):
    row = _quality_flagged_row()
    fake = fake_vizier(row, honour_constraints=True)
    ra, dec = float(row["RAJ2000"][0]), float(row["DEJ2000"][0])
    region = SkyRegion.union(
        [SkyRegion.cone(ra, dec, 10.0 / 3600.0), SkyRegion.cone(ra + 1.0, dec, 0.01)]
    )
    sky = loader_registry.loader("vlass")(
        flux_limit=0.0, region=region, precision=PRECISION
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
    fake_vizier(table, honour_constraints=True)
    sky = loader_registry.loader("nvss")(
        flux_limit=1.0e3, region=_cone_region(), precision=PRECISION
    )
    assert sky.n_point_sources == 0
    assert sky.provenance.notes == "vizier/nvss"


def test_vizier_answer_errors_reads_the_captured_answers():
    assert (
        vizier_core._vizier_answer_errors(
            EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE
        )
        == []
    )
    errors = vizier_core._vizier_answer_errors(
        CATALOG_NOT_FOUND_STATUS, CATALOG_NOT_FOUND_VOTABLE
    )
    assert errors[0] == "Table or Catalog not found: J/ApJS/255/999"
    # Blank Error INFOs still count as errors.
    assert "(no message)" in errors
    query_status = (
        b'<?xml version="1.0"?><VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        b'<RESOURCE><INFO name="QUERY_STATUS" value="ERROR"/></RESOURCE></VOTABLE>'
    )
    assert vizier_core._vizier_answer_errors(200, query_status) == ["ERROR"]


def test_raise_if_vizier_error_needs_an_http_response():
    with pytest.raises(ValueError, match="no HTTP response"):
        vizier_core._raise_if_vizier_error(None)
    vizier_core._raise_if_vizier_error(
        _FakeResponse(EMPTY_SELECTION_STATUS, EMPTY_SELECTION_VOTABLE)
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
    assert list(info.row_selections) == ["main_sample", "most_reliable", "all"]
    assert info.default_row_selection == "main_sample"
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
        for name in (None, "main_sample", "most_reliable", "all")
    }
    assert columns == {
        None: ["DupFlag", "MainSample"],
        "main_sample": ["DupFlag", "MainSample"],
        "most_reliable": ["DupFlag", "QualFlag"],
        "all": ["DupFlag"],
    }
    with pytest.raises(ValueError, match="Unknown row_selection"):
        vlass.resolve_row_rules("bogus")
    nvss = VIZIER_POINT_CATALOGS["nvss"]
    assert nvss.resolve_row_rules(None) == ()
    with pytest.raises(ValueError, match="has no row selections"):
        nvss.resolve_row_rules("all")


def test_no_other_vizier_catalog_has_row_rules():
    import inspect

    for key, info in VIZIER_POINT_CATALOGS.items():
        if key == "vlass":
            continue
        assert info.required_row_rules == (), key
        assert info.row_selections == {}, key
        assert info.default_row_selection is None, key
        assert "row_selection" not in info.config_fields, key
    for name in ("vlssr", "tgss", "wenss", "sumss", "nvss", "3c", "gleam", "mals"):
        params = inspect.signature(loader_registry.loader(name)).parameters
        assert "row_selection" not in params, name


def test_other_catalog_requests_are_unchanged(fake_vizier):
    """NVSS asks VizieR for the same columns and constraint as before the fix."""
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
    fake = fake_vizier(table)
    sky = loader_registry.loader("nvss")(
        flux_limit=1.0, region=_cone_region(), precision=PRECISION
    )
    (request,) = fake.instances
    assert request.columns == ["RAJ2000", "DEJ2000", "S1.4", "MajAxis", "MinAxis", "PA"]
    assert request.column_filters == {"S1.4": ">=1000.0"}
    assert sky.n_point_sources == 1
    assert sky.provenance.notes == "vizier/nvss"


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
    from radiosim.core.sky.registry import VizierCatalogEntry

    fields = {
        "vizier_id": "X/1",
        "description": "test",
        "loader_name": "x",
        "ra_col": "RA",
        "dec_col": "DE",
        "flux_col": "S",
        "freq_mhz": 1000.0,
    }
    fields.update(overrides)
    return VizierCatalogEntry(**fields)


def test_catalog_entry_rejects_inconsistent_row_metadata():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRowRule, VizierRowSelection

    flag = VizierRowRule(column="Flag", keep_values=(0,), description="d")
    selections = {"a": VizierRowSelection(description="a", rules=(flag,))}
    fields = {
        "flux_limit": "flux_limit",
        "max_rows": "max_rows",
        "allow_full_catalog": "allow_full_catalog",
        "row_selection": "row_selection",
    }
    good = _entry(
        row_selections=selections, default_row_selection="a", config_fields=fields
    )
    assert good.resolve_row_rules(None) == (flag,)
    with pytest.raises(ValidationError, match="is not one of"):
        _entry(
            row_selections=selections, default_row_selection="b", config_fields=fields
        )
    with pytest.raises(ValidationError, match="must expose config field"):
        _entry(row_selections=selections, default_row_selection="a")
    with pytest.raises(ValidationError, match="row_selections is empty"):
        _entry(default_row_selection="a")
    with pytest.raises(ValidationError, match="needs row_selections"):
        _entry(config_fields=fields)
    with pytest.raises(ValidationError, match="repeat a column or the flux column"):
        _entry(
            required_row_rules=(
                VizierRowRule(column="S", keep_values=(0,), description="d"),
            )
        )
    with pytest.raises(ValidationError, match="repeat a column or the flux column"):
        _entry(
            required_row_rules=(flag,),
            row_selections=selections,
            default_row_selection="a",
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
        {"kind": "vlass", "options": {"row_selection": "most_reliable", "max_rows": 5}}
    )
    assert config.options["row_selection"] == "most_reliable"
    with pytest.raises((ValidationError, ValueError), match="main_sample"):
        parse_sky_source_config(
            {"kind": "vlass", "options": {"row_selection": "bogus"}}
        )
    with pytest.raises(ValidationError, match="row_selection"):
        parse_sky_source_config({"kind": "nvss", "options": {"row_selection": "all"}})


@pytest.mark.parametrize("row_selection", ["main_sample", "most_reliable", "all"])
def test_yaml_row_selection_reaches_the_loader(row_selection):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {"kind": "vlass", "options": {"row_selection": row_selection}}
    )
    kind, kwargs = config._build_loader_request(SkyLoaderRequestContext())
    assert kind == "vlass"
    assert kwargs["row_selection"] == row_selection
    # Omitted, the option is not sent and the loader default applies.
    _, default_kwargs = parse_sky_source_config(
        {"kind": "vlass", "options": {}}
    )._build_loader_request(SkyLoaderRequestContext())
    assert "row_selection" not in default_kwargs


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
        21.4283 * u.deg, -30.72152 * u.deg, 1073.0 * u.m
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
                    **(
                        {}
                        if row_selection is None
                        else {"row_selection": row_selection}
                    ),
                },
            }
        ],
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping["obs_time"] = {
        "start_time": start,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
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
