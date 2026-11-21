"""MALS DR1 rows: one spectral window, one detection per source, own frequency.

Audit major 28. The DR1 table ``J/ApJS/270/33/catalog`` (Deka et al. 2024,
ApJS 270, 33) is the SPW2 catalogue (1006.0 MHz) followed by the SPW9
catalogue (1380.9 MHz), and each lists a source once per pointing that
detected it. The unfixed loader read every row as its own source and labelled
all of them 1200 MHz.

Every expected value here comes from the captured VizieR answers
(``tests/fixtures/mals_dr1``) and the catalogue's own definitions, computed
with plain numpy written in this file, never from RadioSim. The fake VizieR
parses the captured bytes as astroquery does and applies the constraints it is
sent with its own parser; ``test_fake_server_matches_the_real_server`` checks
that parser against the server's own constrained answers.

Module-level imports name only symbols that predate the fix, so this file can
also run against the parent commit as the control.
"""

from __future__ import annotations

import logging
from decimal import Decimal

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from tests.fixtures.mals_dr1_answers import (
    CONES_DEG,
    EMPTY_ANSWERS,
    MALS_DR1_TABLE,
    answer_bytes,
    full_cone,
    parse_answer,
)

PRECISION = PrecisionConfig.standard()
SPW_COLUMN = "SPW/WB"
SPW_OF = {"spw2": "LSPW_2", "spw9": "LSPW_9"}
# Deka et al. 2024, Table 1: reference frequency of the SPW2 / SPW9 images.
NOMINAL_MHZ = {"spw2": 1006.0, "spw9": 1380.9}
# Deka et al. 2024: rows of different pointings match within 6 arcsec (the
# SPW2-SPW9 match radius, Sect. 5.2; also the catalogue's smallest
# within-image neighbour distance, SepNN >= 0.1 arcmin), or, for an M-type
# (multi-Gaussian) row, within half its fitted major axis ("a crossmatching
# radius equal to half the Maj parameter", Sect. 5).
REPEAT_RADIUS_ARCSEC = 6.0
EXTENDED_FRACTION = 0.5
OLD_LABEL_HZ = 1.2e9


# ---------------------------------------------------------------------------
# Independent expectations from the catalogue definitions
# ---------------------------------------------------------------------------


def _column(table: Table, name: str) -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.array(table[name]).astype(float), np.nan))


def _text(table: Table, name: str) -> np.ndarray:
    return np.asarray(table[name]).astype(str)


def _printed_hz(table: Table) -> np.ndarray:
    """``Freq`` as VizieR prints it (F7.2 MHz), in Hz, from its decimal text."""
    return np.array(
        [float(Decimal(f"{value:.2f}") * 10**6) for value in np.asarray(table["Freq"])]
    )


def _separation_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Haversine separation of positions given in degrees."""
    ra1, dec1, ra2, dec2 = (
        np.deg2rad(np.asarray(x, float)) for x in (ra1, dec1, ra2, dec2)
    )
    hav = (
        np.sin((dec2 - dec1) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    )
    return np.rad2deg(2 * np.arcsin(np.sqrt(hav))) * 3600.0


def _expected_rows(
    table: Table,
    spw: str,
    *,
    extended_fraction: float | None = EXTENDED_FRACTION,
    chain: bool = True,
    across_pointings_only: bool = True,
):
    """Rows of one spectral window, each repeat group kept from one pointing.

    A row's radius is 6 arcsec, or for an ``Scode = M`` row the larger of that
    and ``extended_fraction`` times its ``MajFWHM`` (None: 6 arcsec for every
    row, the rule of commit 573918d). Two rows of different pointings are
    linked when they lie within the larger of their radii; linked rows form a
    group (breadth-first search). A group keeps its rows from the pointing of
    its row with the smallest (SepPtg, pointing name).

    The switches build the mutants the tests must tell apart: ``chain=False``
    drops a row only if a row it is linked to directly is preferred to it;
    ``across_pointings_only=False`` also links rows of one pointing and keeps
    only the group's preferred row.
    """
    rows = table[_text(table, SPW_COLUMN) == spw]
    n = len(rows)
    ra, dec = _column(rows, "RAJ2000"), _column(rows, "DEJ2000")
    pointing, sep_ptg = _text(rows, "Pointing"), _column(rows, "SepPtg")
    radius = np.full(n, REPEAT_RADIUS_ARCSEC)
    if extended_fraction is not None:
        extended = _text(rows, "Scode") == "M"
        size = extended_fraction * _column(rows, "MajFWHM")
        radius = np.where(extended, np.maximum(radius, size), radius)
    rank = sorted(range(n), key=lambda k: (float(sep_ptg[k]), str(pointing[k])))
    preferred = np.empty(n, dtype=int)
    preferred[rank] = np.arange(n)  # lower is preferred
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        sep = _separation_arcsec(ra[i], dec[i], ra, dec)
        linked = sep <= np.maximum(radius, radius[i])
        if across_pointings_only:
            linked &= pointing != pointing[i]
        linked[i] = False
        neighbours[i] = [int(j) for j in np.flatnonzero(linked)]
    keep = np.ones(n, dtype=bool)
    if not chain:
        for i in range(n):
            keep[i] = all(preferred[j] > preferred[i] for j in neighbours[i])
        return rows[keep]
    seen = np.zeros(n, dtype=bool)
    for start in range(n):
        if seen[start]:
            continue
        group, queue = [], [start]
        seen[start] = True
        while queue:
            row = queue.pop()
            group.append(row)
            for other in neighbours[row]:
                if not seen[other]:
                    seen[other] = True
                    queue.append(other)
        best = min(group, key=lambda k: preferred[k])
        for row in group:
            if across_pointings_only:
                keep[row] = pointing[row] == pointing[best]
            else:
                keep[row] = row == best
    return rows[keep]


def _keys(ra_deg, dec_deg, flux_mjy) -> set[tuple[float, float, float]]:
    """(RA, Dec, flux) rounded to the precision VizieR prints (1e-9 deg, 1e-3 mJy)."""
    return set(
        zip(
            np.round(np.asarray(ra_deg, float), 9).tolist(),
            np.round(np.asarray(dec_deg, float), 9).tolist(),
            np.round(np.asarray(flux_mjy, float), 3).tolist(),
            strict=True,
        )
    )


def _table_keys(table: Table):
    return _keys(table["RAJ2000"], table["DEJ2000"], table["Flux"])


def _loaded_keys(sky):
    point = sky.point
    if point is None:
        return set()
    return _keys(
        np.rad2deg(np.asarray(point.ra_rad)),
        np.rad2deg(np.asarray(point.dec_rad)),
        np.asarray(point.flux) * 1e3,
    )


def _by_key(sky) -> dict[tuple[float, float, float], tuple[float, float]]:
    """Loaded (ref_freq Hz, spectral index) of each source, by its key."""
    point = sky.point
    assert point is not None
    keys = sorted(_loaded_keys(sky))
    ra = np.round(np.rad2deg(np.asarray(point.ra_rad)), 9)
    out = {}
    for key in keys:
        (index,) = np.flatnonzero(ra == key[0])
        out[key] = (float(point.ref_freq[index]), float(point.spectral_index[index]))
    return out


# ---------------------------------------------------------------------------
# A fake VizieR answering from the captured bytes
# ---------------------------------------------------------------------------


def _passes(values: np.ndarray, constraint: str) -> np.ndarray:
    """VizieR constraint semantics for the forms the loader sends: ``>=x`` on a
    number, ``=text`` (exact) on a text column, ``=a,b`` (list) on integers."""
    if constraint.startswith(">="):
        return np.asarray(values, float) >= float(constraint[2:])
    assert constraint.startswith("="), constraint
    if values.dtype.kind in "US":
        return values.astype(str) == constraint[1:]
    return np.isin(values.astype(float), [float(v) for v in constraint[1:].split(",")])


class _Response:
    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content


class _FakeVizier:
    """Stands in for ``astroquery.vizier.Vizier``; records every request.

    Parsed queries answer from ``table`` (a captured full cone): with
    ``honour_constraints`` the column constraints and then ``row_limit`` are
    applied as VizieR does, and only the requested columns are returned; a
    selection with no row is an empty list, as astroquery returns. A raw
    (``*_async``) query returns the next captured empty answer.
    """

    instances: list[_FakeVizier] = []
    table: Table = Table()
    honour_constraints: bool = True
    raw_answers: list[bytes] = []

    def __init__(self, columns, row_limit):
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}
        self.queries: list[dict] = []
        self.raw_queries: list[dict] = []
        _FakeVizier.instances.append(self)

    def _parsed(self) -> list[Table]:
        table = self.table
        if self.honour_constraints:
            keep = np.ones(len(table), dtype=bool)
            for column, constraint in self.column_filters.items():
                keep &= _passes(np.asarray(table[column]), constraint)
            table = table[keep]
            if self.row_limit is not None and self.row_limit >= 0:
                table = table[: self.row_limit]
        missing = [c for c in self.columns if c not in table.colnames]
        assert not missing, f"fake VizieR has no columns {missing}"
        answer = table[self.columns]
        answer.meta["name"] = self.table.meta.get("name", MALS_DR1_TABLE)
        return [answer] if len(answer) else []

    def _raw(self):
        return _Response(200, self.raw_answers.pop(0))

    def query_region(self, center, **kwargs):
        self.queries.append({"center": center, **kwargs})
        return self._parsed()

    def get_catalogs(self, name):
        self.queries.append({"name": name})
        return self._parsed()

    def query_region_async(self, center, **kwargs):
        self.raw_queries.append({"center": center, **kwargs})
        return self._raw()

    def get_catalogs_async(self, name):
        self.raw_queries.append({"name": name})
        return self._raw()


@pytest.fixture
def fake_vizier(monkeypatch):
    def install(
        table: Table,
        *,
        honour_constraints: bool = True,
        raw_answers: list[bytes] | None = None,
    ):
        _FakeVizier.instances = []
        _FakeVizier.table = table
        _FakeVizier.honour_constraints = honour_constraints
        _FakeVizier.raw_answers = list(raw_answers or [])
        monkeypatch.setattr(vizier_core, "Vizier", _FakeVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _FakeVizier

    return install


def _cone(name: str):
    ra, dec, radius = CONES_DEG[name]
    return SkyRegion.cone(ra, dec, radius)


def _load(name: str, fake_vizier, selection: str | None = None):
    """Load a captured cone; ``"spw2"`` (the default) is not passed, so this
    also runs on the unfixed loader, which has no ``row_selection``."""
    kwargs = {} if selection in (None, "spw2") else {"row_selection": selection}
    fake_vizier(full_cone(name))
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone(name),
        precision=PRECISION,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. The captured answers (guards the facts the tests rely on)
# ---------------------------------------------------------------------------


def test_audit_cone_holds_one_source_three_times():
    """Two SPW2 detections from two pointings 0.27 arcsec apart and one SPW9
    detection 0.60 arcsec away: 45.801 mJy in all."""
    table = full_cone("audit_10as")
    assert len(table) == 3
    assert _text(table, SPW_COLUMN).tolist() == ["LSPW_2", "LSPW_2", "LSPW_9"]
    assert _printed_hz(table).tolist() == [1006.07e6, 1006.00e6, 1381.01e6]
    assert len(set(_text(table, "Pointing")[:2])) == 2
    np.testing.assert_allclose(_column(table, "Flux").sum(), 45.801, rtol=0, atol=1e-12)
    sep = _separation_arcsec(
        table["RAJ2000"][0], table["DEJ2000"][0], table["RAJ2000"], table["DEJ2000"]
    )
    np.testing.assert_allclose(sep, [0.0, 0.2744, 0.6013], rtol=0, atol=1e-4)
    # ID is a row number, not a source identifier: one value per row.
    assert len(set(np.asarray(table["ID"]).tolist())) == 3


@pytest.mark.parametrize("name", sorted(CONES_DEG))
def test_freq_is_one_value_per_pointing_and_window(name):
    """``Freq`` is the reference frequency of one pointing's image in one SPW."""
    table = full_cone(name)
    images = set(zip(_text(table, "Pointing"), _text(table, SPW_COLUMN), strict=True))
    for pointing, spw in images:
        rows = (_text(table, "Pointing") == pointing) & (
            _text(table, SPW_COLUMN) == spw
        )
        assert len(set(_printed_hz(table[rows]).tolist())) == 1
    assert set(_text(table, SPW_COLUMN)) <= {"LSPW_2", "LSPW_9"}


def test_overlap_cones_hold_every_repeat_case():
    """The cones have pairs inside 2 arcsec, between 2 and 6 arcsec (so a
    2 arcsec radius would differ) and beyond 6 arcsec but within 12 arcsec,
    groups of three pointings, and no two rows of one image within 6 arcsec."""
    counts = {"lt2": 0, "2to6": 0, "6to12": 0}
    three = 0
    for name in ("j2319_6am", "j0636_6am"):
        table = full_cone(name)
        for spw in ("LSPW_2", "LSPW_9"):
            rows = table[_text(table, SPW_COLUMN) == spw]
            ra, dec = _column(rows, "RAJ2000"), _column(rows, "DEJ2000")
            pointing = _text(rows, "Pointing")
            for i in range(len(rows)):
                sep = _separation_arcsec(ra[i], dec[i], ra, dec)
                other = pointing != pointing[i]
                assert not np.any((sep <= 6.0) & ~other & (np.arange(len(rows)) != i))
                later = np.arange(len(rows)) > i
                counts["lt2"] += int(np.sum(later & other & (sep <= 2.0)))
                counts["2to6"] += int(
                    np.sum(later & other & (sep > 2.0) & (sep <= 6.0))
                )
                counts["6to12"] += int(
                    np.sum(later & other & (sep > 6.0) & (sep <= 12.0))
                )
                three += int(len(set(pointing[(sep <= 6.0)])) == 3)
    assert counts["lt2"] > 0 and counts["2to6"] >= 2 and counts["6to12"] >= 1
    assert three >= 3  # each member of at least one three-pointing group


# ---------------------------------------------------------------------------
# 2. The fake answers as the server does
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "filters"),
    [
        ("j2319_6am_spw2_0jy", {"Flux": ">=0.0", SPW_COLUMN: "=LSPW_2"}),
        ("j2319_6am_spw9_5mjy", {"Flux": ">=5.0", SPW_COLUMN: "=LSPW_9"}),
    ],
)
def test_fake_server_matches_the_real_server(fake_vizier, answer, filters):
    real = parse_answer(answer_bytes(answer))
    assert real is not None
    fake = fake_vizier(full_cone("j2319_6am"))(columns=real.colnames, row_limit=-1)
    fake.column_filters = filters
    (served,) = fake.query_region(None)
    assert served.colnames == real.colnames
    for column in real.colnames:
        assert served[column].dtype == real[column].dtype
        np.testing.assert_array_equal(
            np.asarray(served[column]), np.asarray(real[column])
        )


# ---------------------------------------------------------------------------
# 3. One source, one point source
# ---------------------------------------------------------------------------


def test_default_load_counts_the_audit_source_once(fake_vizier):
    """Fails on the unfixed loader, which loads all 3 rows (45.801 mJy)."""
    table = full_cone("audit_10as")
    sky = _load("audit_10as", fake_vizier)
    assert sky.n_point_sources == 1
    # The kept detection is the one nearest its pointing centre (34.45 arcmin,
    # not 76.58 arcmin from its own pointing).
    assert _loaded_keys(sky) == _table_keys(table[:1])
    # Flux is the catalogue's mJy value times the registry's 1e-3 to Jy.
    np.testing.assert_array_equal(sky.point.flux, [17.660 * 1e-3])


@pytest.mark.parametrize("name", ["j2319_6am", "j0636_6am", "j0951_3am"])
@pytest.mark.parametrize("selection", ["spw2", "spw9"])
def test_each_window_loads_one_detection_per_source(fake_vizier, name, selection):
    table = full_cone(name)
    expected = _expected_rows(table, SPW_OF[selection])
    sky = _load(name, fake_vizier, selection)
    assert _loaded_keys(sky) == _table_keys(expected)
    assert sky.n_point_sources == len(expected)
    # No two loaded sources lie within the repeat radius of each other.
    point = sky.point
    ra, dec = (
        np.rad2deg(np.asarray(point.ra_rad)),
        np.rad2deg(np.asarray(point.dec_rad)),
    )
    for i in range(len(ra)):
        sep = _separation_arcsec(ra[i], dec[i], ra, dec)
        assert np.sum(sep <= REPEAT_RADIUS_ARCSEC) == 1


def test_single_pointing_cone_drops_nothing(fake_vizier, caplog):
    """J0951 is one pointing: every SPW2 row is a distinct source."""
    table = full_cone("j0951_3am")
    with caplog.at_level(logging.INFO, logger=vizier_core.__name__):
        sky = _load("j0951_3am", fake_vizier)
    assert _loaded_keys(sky) == _table_keys(table[_text(table, SPW_COLUMN) == "LSPW_2"])
    assert not any("repeat detection" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("selection", "kept_mjy", "dropped_mjy"),
    [("spw2", 1437.323, 1118.722), ("spw9", 1124.185, 969.179)],
)
def test_an_extended_source_in_two_pointings_is_loaded_once(
    fake_vizier, selection, kept_mjy, dropped_mjy
):
    """J2319-4206, the central source of pointing J231907.55-420640.5, is an
    M-type source seen by J231915.61-423750.4 too, 15.3 arcsec (SPW2) and
    9.7 arcsec (SPW9) away: beyond 6 arcsec but within half its MajFWHM.
    Fails on commit 573918d, which loads both detections."""
    table = full_cone("j2319_target_2am")
    spw = SPW_OF[selection]
    six_only = _table_keys(_expected_rows(table, spw, extended_fraction=None))
    expected = _table_keys(_expected_rows(table, spw))
    assert expected < six_only  # the fixture tells the two rules apart
    sky = _load("j2319_target_2am", fake_vizier, selection)
    assert _loaded_keys(sky) == expected
    flux_mjy = np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist()
    assert kept_mjy in flux_mjy and dropped_mjy not in flux_mjy


@pytest.mark.parametrize("name", ["j1955_chain_3am", "j2319_chain_3am"])
def test_a_captured_chained_group_keeps_one_pointing(fake_vizier, name):
    """Groups of three pointings linked through each other, as captured. On
    the whole table, dropping only rows linked directly to a preferred row
    gives the same rows, so the synthetic case below is the one that tells
    chaining apart."""
    table = full_cone(name)
    assert len(set(_text(table, "Pointing"))) == 3
    expected = _table_keys(_expected_rows(table, "LSPW_2"))
    assert _loaded_keys(_load(name, fake_vizier)) == expected


def test_rows_of_one_pointing_in_a_group_are_all_kept(fake_vizier):
    """In the J2319 chained group, pointing J231907.55-420640.5 lists an M-type
    source (568.740 mJy, MajFWHM 327.8 arcsec) and a compact source
    (0.714 mJy) within half its size; both are kept. Merging within a
    pointing too would drop the compact one."""
    table = full_cone("j2319_chain_3am")
    expected = _table_keys(_expected_rows(table, "LSPW_2"))
    within = _table_keys(_expected_rows(table, "LSPW_2", across_pointings_only=False))
    assert within < expected
    sky = _load("j2319_chain_3am", fake_vizier)
    assert _loaded_keys(sky) == expected
    flux_mjy = np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist()
    assert 568.740 in flux_mjy and 0.714 in flux_mjy


def test_far_fragments_of_an_extended_source_remain(fake_vizier):
    """The documented residual: J1955-1926 is 1373.441 mJy (MajFWHM 108.0)
    in J195243.90-193623.7, but J195302.23-203633.0, 77 arcmin from its
    pointing centre, also lists a 484.646 mJy fragment 64.6 arcsec away,
    beyond half the size of either detection, and it is loaded too."""
    sky = _load("j1955_chain_3am", fake_vizier)
    flux_mjy = np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist()
    assert 1373.441 in flux_mjy and 484.646 in flux_mjy
    assert 1552.936 not in flux_mjy and 1131.627 not in flux_mjy


def test_a_tie_in_sepptg_is_broken_by_pointing_name(fake_vizier):
    """One source at SepPtg 55.44 arcmin from both its pointings: the
    pointing whose name sorts first is kept, whatever the row order (commit
    573918d kept the first row VizieR sent)."""
    table = full_cone("j0636_tie_10as")
    assert _column(table, "SepPtg")[0] == _column(table, "SepPtg")[1]
    for order in ([0, 1], [1, 0]):
        fake_vizier(table[order])
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr1",
            region=_cone("j0636_tie_10as"),
            precision=PRECISION,
        )
        assert np.round(sky.point.flux * 1e3, 3).tolist() == [0.942]


def test_an_extended_row_without_a_size_raises(fake_vizier):
    def blank(table):
        table["Scode"][0] = "M"
        table["MajFWHM"] = np.ma.masked_array(
            np.asarray(table["MajFWHM"]), mask=[True, False, False]
        )

    with pytest.raises(RuntimeError, match="has no 'MajFWHM' value"):
        _load_table(_audit_with(blank), fake_vizier)


def test_shuffled_rows_give_the_same_sky(fake_vizier):
    """The kept rows do not depend on the order VizieR returns rows in."""
    table = full_cone("j1955_chain_3am")
    rng = np.random.default_rng(28)
    loaded = []
    for _ in range(5):
        fake_vizier(table[rng.permutation(len(table))])
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr1",
            region=_cone("j1955_chain_3am"),
            precision=PRECISION,
        )
        loaded.append(_loaded_keys(sky))
    assert all(keys == loaded[0] for keys in loaded)


def _three_rows(pointings, sep_ptg, offsets_arcsec):
    """Three SPW2 rows on a line in Dec with the loader's columns."""
    dec = -42.0 + np.asarray(offsets_arcsec, float) / 3600.0
    table = Table(
        {
            "RAJ2000": np.full(3, 349.8),
            "DEJ2000": dec,
            "Flux": np.array([10.0, 20.0, 30.0]),
            "SpMALS": np.ma.masked_array(np.zeros(3, np.float32), mask=True),
            "Freq": np.full(3, 1006.0, np.float32),
            "Pointing": np.array(pointings),
            "SepPtg": np.array(sep_ptg, np.float32),
            "Scode": np.array(["S"] * 3),
            "MajFWHM": np.full(3, 10.0),
            SPW_COLUMN: np.array(["LSPW_2"] * 3),
        }
    )
    table["Freq"].unit = u.MHz
    table["Freq"].meta["precision"] = "2"
    table.meta["name"] = MALS_DR1_TABLE
    return table


@pytest.mark.parametrize(
    ("pointings", "sep_ptg", "expected_flux"),
    [
        # Rows 0 and 2 are one image's two sources (8 arcsec apart), both
        # linked to row 1 of another image. The group keeps the rows of the
        # image whose detection is nearest its centre.
        (["P1", "P2", "P1"], [5.0, 40.0, 50.0], [10.0, 30.0]),
        (["P1", "P2", "P1"], [50.0, 4.0, 60.0], [20.0]),
        # Three different images: one row is kept.
        (["P1", "P2", "P3"], [30.0, 20.0, 10.0], [30.0]),
        # A chain: row 2 is linked only to row 1, which it is preferred to,
        # but the group's preferred row is row 0. Chaining keeps row 0 alone;
        # dropping only rows linked directly to a preferred row would also
        # keep row 2 (fluxes 10 and 30).
        (["P1", "P2", "P3"], [5.0, 50.0, 20.0], [10.0]),
    ],
)
def test_a_group_keeps_the_rows_of_one_image(
    fake_vizier, pointings, sep_ptg, expected_flux
):
    table = _three_rows(pointings, sep_ptg, [0.0, 4.0, 8.0])
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0, release="dr1", allow_full_catalog=True, precision=PRECISION
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), expected_flux)


@pytest.mark.parametrize(
    ("ra_deg", "dec_deg"),
    [
        # 0.72 arcsec apart across RA = 0 / 360 deg.
        ([359.9999, 0.0001, 180.0], [0.0, 0.0, 0.0]),
        # 0.36 arcsec apart near the pole, 180 deg apart in RA.
        ([10.0, 190.0, 100.0], [89.99995, 89.99995, 0.0]),
    ],
    ids=["ra_wrap", "pole"],
)
def test_repeats_are_found_across_ra_zero_and_near_the_pole(
    fake_vizier, ra_deg, dec_deg
):
    table = _three_rows(["P1", "P2", "P1"], [5.0, 40.0, 50.0], [0.0, 0.0, 0.0])
    table["RAJ2000"] = ra_deg
    table["DEJ2000"] = dec_deg
    sep = _separation_arcsec(ra_deg[0], dec_deg[0], ra_deg[1], dec_deg[1])
    assert 0.3 < float(sep) < 0.8
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0, release="dr1", allow_full_catalog=True, precision=PRECISION
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [10.0, 30.0])


def test_rows_of_one_image_are_never_merged(fake_vizier):
    table = _three_rows(["P1", "P1", "P1"], [5.0, 6.0, 7.0], [0.0, 1.0, 2.0])
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0, release="dr1", allow_full_catalog=True, precision=PRECISION
    )
    assert sky.n_point_sources == 3


# ---------------------------------------------------------------------------
# 4. Every row at its own frequency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CONES_DEG))
@pytest.mark.parametrize("selection", ["spw2", "spw9"])
def test_rows_carry_their_catalogued_frequency(fake_vizier, name, selection):
    """Fails on the unfixed loader, whose every row says 1200 MHz."""
    table = full_cone(name)
    expected = _expected_rows(table, SPW_OF[selection])
    if not len(expected):
        pytest.skip("no row of this window in the cone")
    sky = _load(name, fake_vizier, selection)
    loaded = _by_key(sky)
    keys = zip(
        np.round(_column(expected, "RAJ2000"), 9).tolist(),
        np.round(_column(expected, "DEJ2000"), 9).tolist(),
        np.round(_column(expected, "Flux"), 3).tolist(),
        strict=True,
    )
    spmals = _column(expected, "SpMALS")
    for key, hz, alpha_row in zip(keys, _printed_hz(expected), spmals, strict=True):
        ref_freq, alpha = loaded[key]
        assert ref_freq == hz  # the printed MHz value, exactly, in Hz
        # SpMALS (default 0.0 where the catalogue has none) for this row.
        assert alpha == (alpha_row if np.isfinite(alpha_row) else 0.0)
    assert not np.any(np.asarray(sky.point.ref_freq) == OLD_LABEL_HZ)
    assert sky.reference_frequency == NOMINAL_MHZ[selection] * 1e6
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_MHZ[selection] * 1e6
    assert sky.provenance.notes == f"vizier/mals_dr1 (row_selection={selection})"


def test_audit_frequencies_are_the_catalogue_values(fake_vizier):
    spw2 = _load("audit_10as", fake_vizier)
    spw9 = _load("audit_10as", fake_vizier, "spw9")
    assert spw2.point.ref_freq.tolist() == [1006070000.0]
    assert spw9.point.ref_freq.tolist() == [1381010000.0]
    assert spw9.point.flux.tolist() == [13.357 * 1e-3]


def _audit_with(change):
    table = full_cone("audit_10as")
    change(table)
    return table


def _load_table(table, fake_vizier):
    fake_vizier(table)
    return loader_registry.loader("mals")(
        flux_limit=0.0, release="dr1", region=_cone("audit_10as"), precision=PRECISION
    )


@pytest.mark.parametrize("unit", [None, u.km])
def test_frequency_without_a_frequency_unit_raises(fake_vizier, unit):
    def set_unit(table):
        table["Freq"].unit = unit

    with pytest.raises(RuntimeError, match="not one of"):
        _load_table(_audit_with(set_unit), fake_vizier)


def test_frequency_in_ghz_is_converted(fake_vizier):
    def as_ghz(table):
        table["Freq"] = np.array([1.00607, 1.006, 1.38101]) * u.GHz

    sky = _load_table(_audit_with(as_ghz), fake_vizier)
    assert sky.point.ref_freq.tolist() == [1.00607 * 1e9]


def test_single_precision_frequency_without_declared_precision_raises(fake_vizier):
    def drop_precision(table):
        del table["Freq"].meta["precision"]

    with pytest.raises(RuntimeError, match="cannot be recovered"):
        _load_table(_audit_with(drop_precision), fake_vizier)


def test_double_precision_frequency_is_read_as_it_is(fake_vizier):
    def as_double(table):
        table["Freq"] = np.array([1006.07, 1006.0, 1381.01]) * u.MHz

    sky = _load_table(_audit_with(as_double), fake_vizier)
    assert sky.point.ref_freq.tolist() == [1006.07 * 1e6]


def test_a_row_without_a_frequency_raises(fake_vizier):
    def blank(table):
        table["Freq"] = np.ma.masked_array(
            np.asarray(table["Freq"]), mask=[True, False, False]
        )
        table["Freq"].unit = u.MHz
        table["Freq"].meta["precision"] = "2"

    with pytest.raises(RuntimeError, match="no positive 'Freq'"):
        _load_table(_audit_with(blank), fake_vizier)


def test_a_row_without_a_pointing_raises(fake_vizier):
    def blank(table):
        table["Pointing"][0] = ""

    with pytest.raises(RuntimeError, match="repeat detections cannot be resolved"):
        _load_table(_audit_with(blank), fake_vizier)


# ---------------------------------------------------------------------------
# 5. The selection is sent to VizieR and checked on the rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("selection", [None, "spw2", "spw9"])
def test_request_names_one_window(fake_vizier, selection):
    kwargs = {} if selection is None else {"row_selection": selection}
    fake_vizier(full_cone("j2319_6am"))
    loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone("j2319_6am"),
        precision=PRECISION,
        **kwargs,
    )
    (instance,) = _FakeVizier.instances
    spw = SPW_OF[selection or "spw2"]
    assert instance.column_filters == {"Flux": ">=0.0", SPW_COLUMN: f"={spw}"}
    assert instance.columns == [
        "RAJ2000",
        "DEJ2000",
        "Flux",
        "SpMALS",
        "Freq",
        "Pointing",
        "SepPtg",
        "Scode",
        "MajFWHM",
        SPW_COLUMN,
    ]


def test_a_server_ignoring_the_window_constraint_cannot_mix_windows(
    fake_vizier, caplog
):
    table = full_cone("j2319_6am")
    fake_vizier(table, honour_constraints=False)
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr1",
            region=_cone("j2319_6am"),
            precision=PRECISION,
        )
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "LSPW_2"))
    assert any("fail the catalog's row rules" in r.getMessage() for r in caplog.records)


def test_an_answer_of_only_the_other_window_raises(fake_vizier):
    """Rows came back and none is of the window requested: the server did not
    apply the constraint, so the answer cannot show an empty selection."""
    table = full_cone("j2319_6am")
    fake_vizier(table[_text(table, SPW_COLUMN) == "LSPW_9"], honour_constraints=False)
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr1",
            region=_cone("j2319_6am"),
            precision=PRECISION,
        )


@pytest.mark.parametrize("server_filters", [True, False])
def test_a_bytes_window_column_selects_as_text(fake_vizier, server_filters):
    """A parser that returns ``SPW/WB`` as bytes loads the same sky, whether
    the server sent only SPW2 rows or rows of both windows."""
    table = full_cone("j2319_6am")
    as_bytes = table.copy()
    as_bytes[SPW_COLUMN] = np.char.encode(_text(table, SPW_COLUMN), "ascii")
    assert np.asarray(as_bytes[SPW_COLUMN]).dtype.kind == "S"
    if server_filters:
        as_bytes = as_bytes[_text(table, SPW_COLUMN) == "LSPW_2"]
    fake_vizier(as_bytes, honour_constraints=False)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone("j2319_6am"),
        precision=PRECISION,
    )
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "LSPW_2"))


def test_unknown_window_is_rejected_before_any_download(fake_vizier):
    fake_vizier(full_cone("audit_10as"))
    with pytest.raises(ValueError, match="Unknown row_selection 'spw5'"):
        loader_registry.loader("mals")(
            release="dr1",
            region=_cone("audit_10as"),
            precision=PRECISION,
            row_selection="spw5",
        )
    assert _FakeVizier.instances == []


def test_dr2_rejects_a_dr1_window(fake_vizier):
    fake_vizier(full_cone("audit_10as"))
    with pytest.raises(ValueError, match="Unknown row_selection 'spw2'"):
        loader_registry.loader("mals")(
            release="dr2",
            region=_cone("audit_10as"),
            precision=PRECISION,
            row_selection="spw2",
        )


# ---------------------------------------------------------------------------
# 6. A selection that matches nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("region", "max_rows", "answers"),
    [
        (SkyRegion.cone(169.7877, -6.0254, 10 / 3600), None, ["empty_cone_10as"]),
        (SkyRegion.cone(169.7877, -6.0254, 1.0), None, ["empty_cone_1deg"]),
        (SkyRegion.cone(169.7877, -6.0254, 3.0), None, ["empty_cone_3deg"]),
        (SkyRegion.box(169.7877, -6.0254, 2.0, 2.0), None, ["empty_box_2deg"]),
        (None, 50, ["empty_max_rows"]),
        (
            SkyRegion.union(
                [
                    SkyRegion.cone(169.7877, -6.0254, 10 / 3600),
                    SkyRegion.cone(349.4047, -42.2960, 0.5),
                ]
            ),
            None,
            ["empty_cone_10as", "empty_union_second_cone"],
        ),
    ],
    ids=["cone10as", "cone1deg", "cone3deg", "box2deg", "max_rows", "union"],
)
@pytest.mark.parametrize("selection", ["spw2", "spw9"])
def test_empty_selection_gives_an_empty_model_and_one_warning(
    fake_vizier, caplog, region, max_rows, answers, selection
):
    assert set(answers) <= set(EMPTY_ANSWERS)
    fake_vizier(full_cone("audit_10as"), raw_answers=[answer_bytes(a) for a in answers])
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=1e6,
            release="dr1",
            region=region,
            max_rows=max_rows,
            precision=PRECISION,
            row_selection=selection,
        )
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "loaded 0 sources" in warnings[0].getMessage()
    assert sky.reference_frequency == NOMINAL_MHZ[selection] * 1e6
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_MHZ[selection] * 1e6


# ---------------------------------------------------------------------------
# 7. Registry metadata
# ---------------------------------------------------------------------------


def test_registry_declares_the_window_frequency_and_repeat_rule():
    from radiosim.core.sky.registry import VizierRepeatDetections

    info = VIZIER_POINT_CATALOGS["mals_dr1"]
    assert info.freq_col == "Freq"
    for key, other in VIZIER_POINT_CATALOGS.items():
        # MALS DR2 declares its own (tests/unit/test_core/test_sky_mals_dr2_rows.py).
        if key not in ("mals_dr1", "mals_dr2"):
            assert other.freq_col is None and other.repeat_detections is None
    assert info.default_row_selection == "spw2"
    assert {name: s.freq_mhz for name, s in info.row_selections.items()} == NOMINAL_MHZ
    assert info.repeat_detections == VizierRepeatDetections(
        image_col="Pointing",
        radius_arcsec=6.0,
        preferred_min_col="SepPtg",
        extended_col="Scode",
        extended_values=("M",),
        size_col="MajFWHM",
        size_fraction=0.5,
        description=info.repeat_detections.description,
    )
    assert info.resolve_freq_mhz(None) == 1006.0
    assert info.resolve_freq_mhz("spw9") == 1380.9
    # A selection without its own frequency, and a catalog without selections.
    assert VIZIER_POINT_CATALOGS["vlass"].resolve_freq_mhz("all") == 3000.0
    assert VIZIER_POINT_CATALOGS["nvss"].resolve_freq_mhz(None) == 1400.0
    with pytest.raises(ValueError, match="Unknown row_selection"):
        info.resolve_freq_mhz("spw5")


def test_text_rule_keeps_exactly_one_value():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRowRule

    rule = VizierRowRule(column=SPW_COLUMN, keep_values=("LSPW_2",), description="x")
    assert rule.vizier_constraint == "=LSPW_2"
    for bad in (("LSPW_2", "LSPW_9"), ("",)):
        with pytest.raises(ValidationError, match="exactly one non-empty value"):
            VizierRowRule(column=SPW_COLUMN, keep_values=bad, description="x")
    with pytest.raises(ValidationError, match="sorted"):
        VizierRowRule(column="DupFlag", keep_values=(1, 0), description="x")
    assert VizierRowRule(
        column="DupFlag", keep_values=(0, 1), description="x"
    ).keep_values == (0, 1)


def test_a_size_rule_is_given_whole():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRepeatDetections

    base = {
        "image_col": "Pointing",
        "radius_arcsec": 6.0,
        "preferred_min_col": "SepPtg",
        "description": "x",
    }
    whole = {
        "extended_col": "Scode",
        "extended_values": ("M",),
        "size_col": "MajFWHM",
        "size_fraction": 0.5,
    }
    VizierRepeatDetections(**base, **whole)
    VizierRepeatDetections(**base)
    for missing in whole:
        partial = {k: v for k, v in whole.items() if k != missing}
        with pytest.raises(ValidationError, match="together or not at all"):
            VizierRepeatDetections(**base, **partial)
    with pytest.raises(ValidationError, match="extended_values needs extended_col"):
        VizierRepeatDetections(**base, extended_values=("M",))


def test_missing_per_row_array_is_reported():
    sources = vizier_core._empty_vizier_sources().arrays()
    sources["ref_freq_hz"] = None
    with pytest.raises(ValueError, match="'ref_freq_hz' is missing"):
        vizier_core._sources_from_arrays(sources)


# Requests of every other catalogue at the parent commit (ce7453a), recorded
# with a cone and flux limit 1 mJy through a recording fake. MALS DR2's own
# request is checked in tests/unit/test_core/test_sky_mals_dr2_rows.py.
_OTHER_REQUESTS = {
    ("vlssr", None): (("RAJ2000", "DEJ2000", "Sp"), {"Sp": ">=0.001"}),
    ("tgss", None): (
        ("RAJ2000", "DEJ2000", "Stotal", "Maj", "Min", "PA"),
        {"Stotal": ">=1.0"},
    ),
    ("wenss", None): (("RAJ2000", "DEJ2000", "Sint"), {"Sint": ">=1.0"}),
    ("sumss", None): (
        ("RAJ2000", "DEJ2000", "St", "dMajAxis", "dMinAxis", "dPA"),
        {"St": ">=1.0"},
    ),
    ("nvss", None): (
        ("RAJ2000", "DEJ2000", "S1.4", "MajAxis", "MinAxis", "PA"),
        {"S1.4": ">=1.0"},
    ),
    ("vlass", None): (
        (
            "RAJ2000",
            "DEJ2000",
            "Ftot",
            "DCMaj",
            "DCMin",
            "DCPA",
            "DupFlag",
            "MainSample",
        ),
        {"Ftot": ">=1.0", "DupFlag": "=0,1", "MainSample": "=1"},
    ),
    ("vlass", "most_reliable"): (
        ("RAJ2000", "DEJ2000", "Ftot", "DCMaj", "DCMin", "DCPA", "DupFlag", "QualFlag"),
        {"Ftot": ">=1.0", "DupFlag": "=0,1", "QualFlag": "=0"},
    ),
    ("vlass", "all"): (
        ("RAJ2000", "DEJ2000", "Ftot", "DCMaj", "DCMin", "DCPA", "DupFlag"),
        {"Ftot": ">=1.0", "DupFlag": "=0,1"},
    ),
    ("lotss_dr1", None): (("RAJ2000", "DEJ2000", "Sint"), {"Sint": ">=1.0"}),
    ("lotss_dr2", None): (("RAJ2000", "DEJ2000", "SpeakTot"), {"SpeakTot": ">=1.0"}),
    ("3c", None): (("RA1950", "DE1950", "S178MHz"), {"S178MHz": ">=0.001"}),
    ("gleam_egc", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha"),
        {"Fpwide": ">=0.001"},
    ),
    ("gleam_x_dr1", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha-SP"),
        {"Fpwide": ">=0.001"},
    ),
    ("gleam_x_dr2", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha-SP"),
        {"Fpwide": ">=0.001"},
    ),
    ("gleam_gal", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha"),
        {"Fpwide": ">=0.001"},
    ),
}


@pytest.mark.parametrize(("key", "selection"), sorted(_OTHER_REQUESTS, key=str))
def test_other_catalogues_send_the_same_request(fake_vizier, key, selection):
    columns, filters = _OTHER_REQUESTS[(key, selection)]
    fake_vizier(Table(), honour_constraints=False)
    info = VIZIER_POINT_CATALOGS[key]
    # The empty fake table cannot answer; the request is what is checked.
    with pytest.raises(RuntimeError, match="fake VizieR has no columns"):
        vizier_core._load_from_vizier_catalog(
            key,
            0.001,
            precision=PRECISION,
            region=SkyRegion.cone(150.0, 2.0, 0.5),
            row_selection=selection,
        )
    (instance,) = _FakeVizier.instances
    assert tuple(instance.columns) == columns
    assert instance.column_filters == filters
    assert info.freq_mhz * 1e6 not in (1006.0e6, 1380.9e6)


# ---------------------------------------------------------------------------
# 8. YAML
# ---------------------------------------------------------------------------


def test_yaml_row_selection_is_validated_and_reaches_the_loader():
    from pydantic import ValidationError

    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {"kind": "mals_dr1", "options": {"row_selection": "spw9"}}
    )
    kind, kwargs = config._build_loader_request(SkyLoaderRequestContext())
    assert kind == "mals_dr1"
    assert kwargs["row_selection"] == "spw9"
    name, resolved = loader_registry.resolve_request(kind, dict(kwargs))
    assert name == "mals"
    assert resolved["release"] == "dr1" and resolved["row_selection"] == "spw9"
    with pytest.raises((ValidationError, ValueError), match="spw2"):
        parse_sky_source_config(
            {"kind": "mals_dr1", "options": {"row_selection": "all"}}
        )


@pytest.mark.parametrize("release", ["dr1", "DR1"])
def test_yaml_kind_mals_with_release_dr1_selects_a_window(release):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {"kind": "mals", "release": release, "row_selection": "spw9"}
    )
    name, kwargs = loader_registry.resolve_request(
        *config._build_loader_request(SkyLoaderRequestContext())
    )
    assert name == "mals"
    assert kwargs["release"] == release and kwargs["row_selection"] == "spw9"
    # Omitted, nothing is sent and the loader default (spw2) applies.
    _, default = parse_sky_source_config(
        {"kind": "mals", "release": release}
    )._build_loader_request(SkyLoaderRequestContext())
    assert "row_selection" not in default


@pytest.mark.parametrize(
    ("release", "row_selection"),
    [("dr2", "spw9"), ("dr1", "all"), ("dr3", "spw2")],
)
def test_yaml_kind_mals_rejects_a_window_the_release_lacks(release, row_selection):
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises(ValidationError, match="is not available for MALS release"):
        parse_sky_source_config(
            {"kind": "mals", "release": release, "row_selection": row_selection}
        )


# ---------------------------------------------------------------------------
# 9. End to end: YAML (kind: mals_dr1) -> Simulator -> rime visibilities
# ---------------------------------------------------------------------------


def test_simulator_visibilities_use_one_detection_at_its_frequency(
    tmp_path, monkeypatch, fake_vizier
):
    """Source A, extended (Scode M, MajFWHM 100 arcsec), is listed twice in
    SPW2 (pointings P1 and P2, centroids 15 arcsec apart) and once in SPW9;
    source B once in SPW2. The visibilities at 100-101 MHz equal those of an
    explicit sky of A (from P1, nearest its pointing centre) and B, each at
    its own catalogued frequency and spectral index."""
    from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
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
    ra_deg = float(zenith.ra.deg) + np.array([0.5, 0.5, 0.5, -1.5])
    dec_deg = float(zenith.dec.deg) + np.array([1.0, 1.0 + 15.0 / 3600.0, 1.0, -2.0])
    flux_mjy = np.array([2000.0, 1800.0, 1700.0, 1500.0])
    spmals = np.ma.masked_array(
        np.array([-0.75, -0.5, -0.875, 0.0], np.float32),
        mask=[False, False, False, True],
    )
    table = Table(
        {
            "RAJ2000": ra_deg,
            "DEJ2000": dec_deg,
            "Flux": flux_mjy,
            "SpMALS": spmals,
            "Freq": np.array([1006.07, 1006.0, 1381.01, 1005.96], np.float32),
            "Pointing": np.array(["P1", "P2", "P1", "P1"]),
            "SepPtg": np.array([10.0, 50.0, 10.0, 20.0], np.float32),
            "Scode": np.array(["M", "M", "M", "S"]),
            "MajFWHM": np.array([100.0, 100.0, 100.0, 10.0]),
            SPW_COLUMN: np.array(["LSPW_2", "LSPW_2", "LSPW_9", "LSPW_2"]),
        }
    )
    table["Freq"].unit = u.MHz
    table["Freq"].meta["precision"] = "2"
    table.meta["name"] = MALS_DR1_TABLE
    fake_vizier(table)

    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "mals_dr1",
                "options": {"flux_limit": 0.001, "allow_full_catalog": True},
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

    def explicit(rows, ref_freq_hz):
        rows = np.asarray(rows)
        n = len(rows)
        return create_from_arrays(
            ra_rad=np.deg2rad(ra_deg[rows]),
            dec_rad=np.deg2rad(dec_deg[rows]),
            flux=flux_mjy[rows] * 1e-3,
            spectral_index=np.array([-0.75, -0.5, -0.875, 0.0])[rows],
            ref_freq=np.asarray(ref_freq_hz, float),
            major_arcsec=np.zeros(n),
            minor_arcsec=np.zeros(n),
            pa_deg=np.zeros(n),
            model_name="explicit",
            reference_frequency=1006.0e6,
            precision=PRECISION,
        )

    def run(sky):
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: sky)
        return np.asarray(
            Simulator.from_mapping(mapping, base_dir=tmp_path)
            .run(progress=False)
            .visibilities
        )

    once = run(explicit([0, 3], [1006.07e6, 1005.96e6]))
    scale = np.max(np.abs(once))
    np.testing.assert_allclose(loaded, once, rtol=0, atol=1e-12 * scale)
    # The unfixed loader's sky: every row, all at 1200 MHz.
    old = run(explicit([0, 1, 2, 3], [OLD_LABEL_HZ] * 4))
    assert np.max(np.abs(old - loaded)) > 0.5 * scale
    # The 1200 MHz label alone, on the right rows, moves the 100 MHz flux of A.
    mislabelled = run(explicit([0, 3], [OLD_LABEL_HZ] * 2))
    assert np.max(np.abs(mislabelled - loaded)) > 0.05 * scale
