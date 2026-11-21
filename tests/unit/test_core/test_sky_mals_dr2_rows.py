"""MALS DR2 rows: real rows only, one detection per source, each at its own frequency.

The DR2 table ``J/A+A/690/A163/all`` (Wagenveld et al. 2024, A&A 690, A163) is
the wideband catalogue of 391 pointings. It flags 58,122 of its 971,980 rows
as false detections (``Real = false``) and lists a source once per pointing
that detected it. The unfixed loader read every row as its own source and
labelled all of them 1284 MHz, while each row's flux is at its image's
``RefFreq`` (1270.42-1270.75 MHz).

Every expected value here comes from the captured VizieR answers
(``tests/fixtures/mals_dr2``) and the catalogue's own definitions, computed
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
from tests.fixtures.mals_dr2_answers import (
    CONES_DEG,
    EMPTY_ANSWERS,
    MALS_DR2_TABLE,
    answer_bytes,
    full_cone,
    parse_answer,
)

PRECISION = PrecisionConfig.standard()
# Wagenveld et al. 2024, Sect. 2: "The zeroth order Taylor term image
# represents the total intensity at the central frequency, 1.27 GHz".
NOMINAL_HZ = 1270.0e6
OLD_LABEL_HZ = 1284.0e6
# Rows of different pointings are one source within 6 arcsec, or, for an
# SCode = M row, within its fitted MajFWHM (derived on the whole table; see
# the registry entry's description and the changelog).
REPEAT_RADIUS_ARCSEC = 6.0
EXTENDED_FRACTION = 1.0
LOADER_COLUMNS = [
    "RAJ2000",
    "DEJ2000",
    "FluxTot",
    "SpIndex",
    "RefFreq",
    "Pointing",
    "DistPtg",
    "SCode",
    "MajFWHM",
]


# ---------------------------------------------------------------------------
# Independent expectations from the catalogue definitions
# ---------------------------------------------------------------------------


def _column(table: Table, name: str) -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.array(table[name]).astype(float), np.nan))


def _text(table: Table, name: str) -> np.ndarray:
    return np.asarray(table[name]).astype(str)


def _printed_hz(table: Table) -> np.ndarray:
    """``RefFreq`` as VizieR prints it (``F14.9`` MHz), in Hz, from its text."""
    return np.array(
        [
            float(Decimal(f"{value:.9f}") * 10**6)
            for value in np.asarray(table["RefFreq"])
        ]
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
    selection: str = "real",
    *,
    extended_fraction: float | None = EXTENDED_FRACTION,
    preference: str = "DistPtg",
) -> Table:
    """The rows a load keeps, from the catalogue definitions.

    ``real`` keeps ``Real = true`` rows, ``all`` every row. A row's radius is
    6 arcsec, or for an ``SCode = M`` row the larger of that and
    ``extended_fraction`` times its ``MajFWHM`` (None: 6 arcsec for every
    row). Two rows of different pointings are linked when they lie within
    the larger of their radii; linked rows form a group (breadth-first
    search). A group keeps its rows from the pointing of its row with the
    smallest (``preference`` column, pointing name).
    """
    if selection == "real":
        table = table[_text(table, "Real") == "true"]
    n = len(table)
    ra, dec = _column(table, "RAJ2000"), _column(table, "DEJ2000")
    pointing, rank_value = _text(table, "Pointing"), _column(table, preference)
    radius = np.full(n, REPEAT_RADIUS_ARCSEC)
    if extended_fraction is not None:
        extended = _text(table, "SCode") == "M"
        size = extended_fraction * _column(table, "MajFWHM")
        radius = np.where(extended, np.maximum(radius, size), radius)
    order = sorted(range(n), key=lambda k: (float(rank_value[k]), str(pointing[k])))
    preferred = np.empty(n, dtype=int)
    preferred[order] = np.arange(n)  # lower is preferred
    neighbours: list[list[int]] = []
    for i in range(n):
        sep = _separation_arcsec(ra[i], dec[i], ra, dec)
        linked = (sep <= np.maximum(radius, radius[i])) & (pointing != pointing[i])
        neighbours.append([int(j) for j in np.flatnonzero(linked)])
    keep = np.ones(n, dtype=bool)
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
            keep[row] = pointing[row] == pointing[best]
    return table[keep]


def _keys(ra_deg, dec_deg, flux_mjy) -> set[tuple[float, float, float]]:
    """(RA, Dec, flux) rounded to 1e-9 deg and 1e-9 mJy."""
    return set(
        zip(
            np.round(np.asarray(ra_deg, float), 9).tolist(),
            np.round(np.asarray(dec_deg, float), 9).tolist(),
            np.round(np.asarray(flux_mjy, float), 9).tolist(),
            strict=True,
        )
    )


def _table_keys(table: Table):
    return _keys(table["RAJ2000"], table["DEJ2000"], table["FluxTot"])


def _loaded_keys(sky):
    point = sky.point
    if point is None:
        return set()
    return _keys(
        np.rad2deg(np.asarray(point.ra_rad)),
        np.rad2deg(np.asarray(point.dec_rad)),
        np.asarray(point.flux) * 1e3,
    )


def _loaded_mjy(sky) -> list[float]:
    return sorted(np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist())


# ---------------------------------------------------------------------------
# A fake VizieR answering from the captured bytes
# ---------------------------------------------------------------------------


def _passes(values: np.ndarray, constraint: str) -> np.ndarray:
    """VizieR constraint semantics for the forms the loader sends: ``>=x`` on a
    number, ``=text`` (exact) on a text column."""
    if constraint.startswith(">="):
        return np.asarray(values, float) >= float(constraint[2:])
    assert constraint.startswith("="), constraint
    assert values.dtype.kind in "US", values.dtype
    return values.astype(str) == constraint[1:]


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
        answer.meta["name"] = self.table.meta.get("name", MALS_DR2_TABLE)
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


def _load_table(table: Table, fake_vizier, region, selection: str | None = None):
    """Load ``table``; ``"real"`` (the default) is not passed, so this also runs
    on the unfixed loader, which has no DR2 ``row_selection``."""
    kwargs = {} if selection in (None, "real") else {"row_selection": selection}
    fake_vizier(table)
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        region=region,
        precision=PRECISION,
        **kwargs,
    )


def _load(name: str, fake_vizier, selection: str | None = None):
    return _load_table(full_cone(name), fake_vizier, _cone(name), selection)


# ---------------------------------------------------------------------------
# 1. The captured answers (guards the facts the tests rely on)
# ---------------------------------------------------------------------------


def test_audit_cone_holds_flagged_rows_and_repeats():
    """33 rows (84.111 mJy): two Real = false rows and two sources detected by
    both pointings, 0.648 and 0.631 arcsec apart."""
    table = full_cone("audit_9am")
    assert len(table) == 33
    np.testing.assert_allclose(
        _column(table, "FluxTot").sum(), 84.11065376198, rtol=1e-15
    )
    flagged = table[_text(table, "Real") == "false"]
    np.testing.assert_array_equal(
        np.sort(_column(flagged, "FluxTot")), [0.35853720929, 0.43649684508000003]
    )
    assert set(_text(table, "Real")) == {"true", "false"}
    ra, dec = _column(table, "RAJ2000"), _column(table, "DEJ2000")
    pointing = _text(table, "Pointing")
    pairs = []
    for i in range(len(table)):
        sep = _separation_arcsec(ra[i], dec[i], ra, dec)
        for j in np.flatnonzero((sep < 6.0) & (pointing != pointing[i])):
            if j > i:
                pairs.append(round(float(sep[j]), 3))
    assert sorted(pairs) == [0.631, 0.648]


@pytest.mark.parametrize("name", sorted(CONES_DEG))
def test_reffreq_is_one_value_per_pointing(name):
    """``RefFreq`` is the reference frequency of one pointing's image."""
    table = full_cone(name)
    for pointing in set(_text(table, "Pointing")):
        rows = table[_text(table, "Pointing") == pointing]
        assert len(set(_printed_hz(rows).tolist())) == 1
    hz = _printed_hz(table)
    assert np.all((hz > 1270.42e6) & (hz < 1270.75e6))
    assert table["RefFreq"].unit == u.MHz
    assert table["RefFreq"].meta["precision"] == "9"


def test_extended_cones_tell_the_rules_apart():
    """j0220: a fixed 6 arcsec radius keeps a repeat; j1218 and j1740: half
    the size (the MALS DR1 rule) keeps one that the full size merges."""
    j0220 = full_cone("j0220_target_2am")
    assert _table_keys(_expected_rows(j0220)) < _table_keys(
        _expected_rows(j0220, extended_fraction=None)
    )
    for name in ("j1218_ext_2am", "j1740_ext_2am"):
        table = full_cone(name)
        assert _table_keys(_expected_rows(table)) < _table_keys(
            _expected_rows(table, extended_fraction=0.5)
        )


# ---------------------------------------------------------------------------
# 2. The fake answers as the server does
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "filters"),
    [
        ("audit_9am_real_0jy", {"FluxTot": ">=0.0", "Real": "=true"}),
        ("audit_9am_real_5mjy", {"FluxTot": ">=5.0", "Real": "=true"}),
        ("audit_9am_all_0jy", {"FluxTot": ">=0.0"}),
    ],
)
def test_fake_server_matches_the_real_server(fake_vizier, answer, filters):
    real = parse_answer(answer_bytes(answer))
    assert real is not None
    fake = fake_vizier(full_cone("audit_9am"))(columns=real.colnames, row_limit=-1)
    fake.column_filters = filters
    (served,) = fake.query_region(None)
    assert served.colnames == real.colnames
    for column in real.colnames:
        assert served[column].dtype == real[column].dtype
        np.testing.assert_array_equal(
            np.asarray(served[column]), np.asarray(real[column])
        )


# ---------------------------------------------------------------------------
# 3. Rows the catalogue flags as false detections
# ---------------------------------------------------------------------------


def test_default_load_drops_rows_flagged_not_real(fake_vizier):
    """Fails on the unfixed loader, which loads the two Real = false rows."""
    table = full_cone("audit_9am")
    flagged = _table_keys(table[_text(table, "Real") == "false"])
    sky = _load("audit_9am", fake_vizier)
    assert not flagged & _loaded_keys(sky)
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "real"))


def test_all_selection_keeps_flagged_rows(fake_vizier):
    table = full_cone("audit_9am")
    flagged = _table_keys(table[_text(table, "Real") == "false"])
    sky = _load("audit_9am", fake_vizier, "all")
    assert flagged <= _loaded_keys(sky)
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "all"))


def test_the_real_rule_applies_before_repeats_are_merged(fake_vizier):
    """J1328-4814: pointing J132846.53-485638.7 (58.0 arcmin) lists a real
    88.603 mJy row and, 2.19 arcsec away, a flagged 16.421 mJy row; pointing
    J134145.53-481815.9 (89.8 arcmin) lists the source at 117.935 mJy. The
    nearer pointing is kept either way; its flagged row loads only with
    ``all``."""
    assert _loaded_mjy(_load("j1328_real_10as", fake_vizier)) == [88.603]
    assert _loaded_mjy(_load("j1328_real_10as", fake_vizier, "all")) == [
        16.421,
        88.603,
    ]


@pytest.mark.parametrize("selection", [None, "real", "all"])
def test_request_carries_the_selection(fake_vizier, selection):
    kwargs = {} if selection is None else {"row_selection": selection}
    fake_vizier(full_cone("audit_9am"))
    loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        region=_cone("audit_9am"),
        precision=PRECISION,
        **kwargs,
    )
    (instance,) = _FakeVizier.instances
    if selection == "all":
        assert instance.column_filters == {"FluxTot": ">=0.0"}
        assert instance.columns == LOADER_COLUMNS
    else:
        assert instance.column_filters == {"FluxTot": ">=0.0", "Real": "=true"}
        assert instance.columns == [*LOADER_COLUMNS, "Real"]


def test_a_server_ignoring_the_real_constraint_cannot_load_flagged_rows(
    fake_vizier, caplog
):
    table = full_cone("audit_9am")
    fake_vizier(table, honour_constraints=False)
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            region=_cone("audit_9am"),
            precision=PRECISION,
        )
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "real"))
    assert any("fail the catalog's row rules" in r.getMessage() for r in caplog.records)


def test_an_answer_of_only_flagged_rows_raises(fake_vizier):
    """Rows came back and none is real: the server did not apply the
    constraint, so the answer cannot show an empty selection."""
    table = full_cone("audit_9am")
    fake_vizier(table[_text(table, "Real") == "false"], honour_constraints=False)
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            region=_cone("audit_9am"),
            precision=PRECISION,
        )


@pytest.mark.parametrize("server_filters", [True, False])
def test_a_bytes_real_column_selects_as_text(fake_vizier, server_filters):
    table = full_cone("audit_9am")
    as_bytes = table.copy()
    as_bytes["Real"] = np.char.encode(_text(table, "Real"), "ascii")
    assert np.asarray(as_bytes["Real"]).dtype.kind == "S"
    if server_filters:
        as_bytes = as_bytes[_text(table, "Real") == "true"]
    fake_vizier(as_bytes, honour_constraints=False)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        region=_cone("audit_9am"),
        precision=PRECISION,
    )
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "real"))


@pytest.mark.parametrize("selection", ["spw2", "spw9", "true"])
def test_a_selection_dr2_lacks_is_rejected_before_any_download(fake_vizier, selection):
    fake_vizier(full_cone("audit_9am"))
    with pytest.raises(ValueError, match=f"Unknown row_selection '{selection}'"):
        loader_registry.loader("mals")(
            release="dr2",
            region=_cone("audit_9am"),
            precision=PRECISION,
            row_selection=selection,
        )
    assert _FakeVizier.instances == []


# ---------------------------------------------------------------------------
# 4. One source, one point source
# ---------------------------------------------------------------------------


def test_audit_repeats_load_once(fake_vizier):
    """Fails on the unfixed loader, which loads both detections of the two
    sources seen by J111917.36-052707.9 and J111457.57-051721.4. Each keeps
    the detection nearer its pointing centre (34.46 and 38.82 arcmin, not
    76.58 and 73.83)."""
    sky = _load("audit_9am", fake_vizier)
    flux = _loaded_mjy(sky)
    assert 15.71 in flux and 14.65 in flux
    assert 15.536 not in flux and 15.896 not in flux
    assert sky.n_point_sources == 29


@pytest.mark.parametrize("name", sorted(CONES_DEG))
@pytest.mark.parametrize("selection", ["real", "all"])
def test_each_cone_loads_one_detection_per_source(fake_vizier, name, selection):
    table = full_cone(name)
    expected = _expected_rows(table, selection)
    sky = _load(name, fake_vizier, selection)
    assert _loaded_keys(sky) == _table_keys(expected)
    assert sky.n_point_sources == len(expected)


def test_an_extended_central_source_in_two_pointings_is_loaded_once(fake_vizier):
    """J0220-3833 (1088.083 mJy, SCode M, MajFWHM 33.65 arcsec) is the central
    source of J022057.85-383302.4; J021231.86-382256.6, 99 arcmin from its own
    centre, lists it as two rows 12.5 and 15.7 arcsec away (884.701 and
    721.947 mJy). A fixed 6 arcsec radius would load all three."""
    flux = _loaded_mjy(_load("j0220_target_2am", fake_vizier))
    assert 1088.083 in flux
    assert 884.701 not in flux and 721.947 not in flux


@pytest.mark.parametrize(
    ("name", "kept_mjy", "dropped_mjy"),
    [
        # 623.339 mJy lies 39.4 arcsec (0.53 MajFWHM) from the kept source.
        ("j1218_ext_2am", 1479.591, (623.339, 1111.621)),
        # 605.682 mJy lies 62.5 arcsec (0.76 MajFWHM) from the kept source.
        ("j1740_ext_2am", 660.475, (605.679, 1097.355)),
    ],
)
def test_a_fragment_within_the_size_of_an_extended_source_is_merged(
    fake_vizier, name, kept_mjy, dropped_mjy
):
    """Half the size (the MALS DR1 rule) would load the far fragment too."""
    flux = _loaded_mjy(_load(name, fake_vizier))
    assert kept_mjy in flux
    assert not set(dropped_mjy) & set(flux)


def test_three_pointings_keep_the_central_detection(fake_vizier):
    """J1953-2036 is detected by three pointings; the one whose central source
    it is (0.01 arcmin) is kept: 556.719 mJy, not 585.431 (60.3 arcmin) or
    1007.966 (125.1 arcmin)."""
    assert _loaded_mjy(_load("j1953_three_10as", fake_vizier)) == [556.719]


def test_a_single_pointing_cone_drops_nothing(fake_vizier, caplog):
    table = full_cone("j0001_3am")
    with caplog.at_level(logging.INFO, logger=vizier_core.__name__):
        sky = _load("j0001_3am", fake_vizier)
    assert _loaded_keys(sky) == _table_keys(table)
    assert not any("repeat detection" in r.getMessage() for r in caplog.records)


def test_the_documented_residual_of_two_smeared_rows_remains(fake_vizier):
    """Two single-Gaussian rows of two pointings 7.7 arcsec apart, both about
    96 arcmin from their pointing centres, are beyond the 6 arcsec radius of
    an S row and both load (the changelog's residual)."""
    table = full_cone("j0151_smeared_10as")
    assert set(_text(table, "SCode")) == {"S"}
    sky = _load("j0151_smeared_10as", fake_vizier)
    assert _loaded_mjy(sky) == [48.009, 63.432]


def test_nearest_centre_is_kept_not_the_smaller_flux_error(fake_vizier):
    """In j2319 two sources' nearer detections (17.58 and 24.55 arcmin) have
    the larger ``e_FluxTot``; they are the ones loaded."""
    table = full_cone("j2319_6am")
    by_error = _table_keys(_expected_rows(table, preference="e_FluxTot"))
    expected = _table_keys(_expected_rows(table))
    assert by_error != expected
    sky = _load("j2319_6am", fake_vizier)
    assert _loaded_keys(sky) == expected
    flux = np.round(np.asarray(sky.point.flux) * 1e3, 6).tolist()
    assert 0.217551 in flux and 1.016827 in flux
    assert 0.13531 not in flux and 0.698766 not in flux


def _dr2_rows(pointings, dist_ptg, offsets_arcsec, *, scode=("S", "S", "S")):
    """Three DR2 rows on a line in Dec with the loader's columns."""
    dec = -42.0 + np.asarray(offsets_arcsec, float) / 3600.0
    table = Table(
        {
            "RAJ2000": np.full(3, 349.8),
            "DEJ2000": dec,
            "FluxTot": np.array([10.0, 20.0, 30.0]),
            "SpIndex": np.ma.masked_array(np.zeros(3), mask=True),
            "RefFreq": np.full(3, 1270.5),
            "Pointing": np.array(pointings),
            "DistPtg": np.array(dist_ptg, float),
            "SCode": np.array(scode),
            "MajFWHM": np.full(3, 10.0),
            "Real": np.array(["true"] * 3),
        }
    )
    table["RefFreq"].unit = u.MHz
    table["RefFreq"].meta["precision"] = "9"
    table.meta["name"] = MALS_DR2_TABLE
    return table


def test_a_tie_in_distptg_is_broken_by_pointing_name(fake_vizier):
    """No DR2 group has a tie (DistPtg is a double); the rule still does not
    depend on row order."""
    table = _dr2_rows(["P2", "P1", "P3"], [30.0, 30.0, 0.0], [0.0, 1.0, 300.0])
    for order in ([0, 1, 2], [1, 0, 2]):
        fake_vizier(table[order])
        sky = loader_registry.loader("mals")(
            flux_limit=0.0, release="dr2", allow_full_catalog=True, precision=PRECISION
        )
        np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [20.0, 30.0])


def test_shuffled_rows_give_the_same_sky(fake_vizier):
    table = full_cone("j2319_6am")
    rng = np.random.default_rng(690)
    loaded = []
    for _ in range(5):
        sky = _load_table(
            table[rng.permutation(len(table))], fake_vizier, _cone("j2319_6am")
        )
        loaded.append(_loaded_keys(sky))
    assert all(keys == loaded[0] for keys in loaded)


# ---------------------------------------------------------------------------
# 5. Every row at its own frequency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CONES_DEG))
@pytest.mark.parametrize("selection", ["real", "all"])
def test_rows_carry_their_image_reference_frequency(fake_vizier, name, selection):
    """Fails on the unfixed loader, whose every row says 1284 MHz."""
    table = full_cone(name)
    expected = _expected_rows(table, selection)
    sky = _load(name, fake_vizier, selection)
    point = sky.point
    ra = np.round(np.rad2deg(np.asarray(point.ra_rad)), 9)
    for row_ra, hz, alpha in zip(
        np.round(_column(expected, "RAJ2000"), 9),
        _printed_hz(expected),
        _column(expected, "SpIndex"),
        strict=True,
    ):
        (index,) = np.flatnonzero(ra == row_ra)
        # The printed MHz value in Hz, to the last bit of a float64.
        np.testing.assert_allclose(
            point.ref_freq[index], hz, rtol=0, atol=np.spacing(hz)
        )
        # SpIndex (the registry default 0.0 where the catalogue has none).
        assert point.spectral_index[index] == (alpha if np.isfinite(alpha) else 0.0)
    assert not np.any(np.asarray(point.ref_freq) == OLD_LABEL_HZ)
    assert sky.reference_frequency == NOMINAL_HZ
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_HZ
    assert sky.provenance.notes == f"vizier/mals_dr2 (row_selection={selection})"


def test_the_audit_frequency_is_the_catalogue_value(fake_vizier):
    """Pointing J111917.36-052707.9's image is at 1270.660988124 MHz, 1.05%
    below the old 1284 MHz label."""
    sky = _load("audit_9am", fake_vizier)
    index = int(np.argmax(sky.point.flux))
    # The catalogue's mJy value times the registry's 1e-3 to Jy.
    assert sky.point.flux[index] == 15.70989945562999779 * 1e-3
    np.testing.assert_allclose(
        sky.point.ref_freq[index], 1270660988.124, rtol=0, atol=np.spacing(1.27e9)
    )


def test_a_row_without_a_reference_frequency_raises(fake_vizier):
    table = full_cone("audit_9am")
    values = np.asarray(table["RefFreq"])
    mask = np.zeros(len(table), dtype=bool)
    mask[_text(table, "Real") == "true"] = [True] + [False] * 30
    table["RefFreq"] = np.ma.masked_array(values, mask=mask)
    table["RefFreq"].unit = u.MHz
    table["RefFreq"].meta["precision"] = "9"
    with pytest.raises(RuntimeError, match="no positive 'RefFreq'"):
        _load_table(table, fake_vizier, _cone("audit_9am"))


# ---------------------------------------------------------------------------
# 6. A selection that matches nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("region", "max_rows", "answers"),
    [
        (SkyRegion.cone(169.7877, -6.0254, 10 / 3600), None, ["cone_10as"]),
        (SkyRegion.cone(169.7877, -6.0254, 1.0), None, ["cone_1deg"]),
        (SkyRegion.cone(169.7877, -6.0254, 3.0), None, ["cone_3deg"]),
        (SkyRegion.box(169.7877, -6.0254, 2.0, 2.0), None, ["box_2deg"]),
        (None, 50, ["max_rows"]),
        (
            SkyRegion.union(
                [
                    SkyRegion.cone(169.7877, -6.0254, 10 / 3600),
                    SkyRegion.cone(349.4047, -42.2960, 0.5),
                ]
            ),
            None,
            ["cone_10as", "union_second_cone"],
        ),
    ],
    ids=["cone10as", "cone1deg", "cone3deg", "box2deg", "max_rows", "union"],
)
@pytest.mark.parametrize("selection", ["real", "all"])
def test_empty_selection_gives_an_empty_model_and_one_warning(
    fake_vizier, caplog, region, max_rows, answers, selection
):
    assert set(answers) <= set(EMPTY_ANSWERS)
    fake_vizier(
        full_cone("audit_9am"),
        raw_answers=[answer_bytes(f"empty_{selection}_{a}") for a in answers],
    )
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=1e6,
            release="dr2",
            region=region,
            max_rows=max_rows,
            precision=PRECISION,
            row_selection=selection,
        )
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "loaded 0 sources" in warnings[0].getMessage()
    assert sky.reference_frequency == NOMINAL_HZ
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_HZ


# ---------------------------------------------------------------------------
# 7. Registry metadata
# ---------------------------------------------------------------------------


def test_registry_declares_the_selection_frequency_and_repeat_rule():
    from radiosim.core.sky.registry import VizierRepeatDetections, VizierRowRule

    info = VIZIER_POINT_CATALOGS["mals_dr2"]
    assert info.vizier_table == MALS_DR2_TABLE
    assert info.freq_col == "RefFreq"
    assert info.freq_mhz * 1e6 == NOMINAL_HZ
    assert info.default_row_selection == "real"
    assert info.required_row_rules == ()
    assert info.resolve_row_rules(None) == (
        VizierRowRule(
            column="Real",
            keep_values=("true",),
            description=info.row_selections["real"].rules[0].description,
        ),
    )
    assert info.resolve_row_rules("all") == ()
    assert {name: s.freq_mhz for name, s in info.row_selections.items()} == {
        "real": None,
        "all": None,
    }
    assert info.repeat_detections == VizierRepeatDetections(
        image_col="Pointing",
        radius_arcsec=REPEAT_RADIUS_ARCSEC,
        preferred_min_col="DistPtg",
        extended_col="SCode",
        extended_values=("M",),
        size_col="MajFWHM",
        size_fraction=EXTENDED_FRACTION,
        description=info.repeat_detections.description,
    )
    assert info.config_fields["row_selection"] == "row_selection"


# ---------------------------------------------------------------------------
# 8. YAML
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document",
    [
        {"kind": "mals"},
        {"kind": "mals", "release": "dr2"},
        {"kind": "mals", "release": "DR2"},
        {"kind": "mals_dr2"},
        {"kind": "mals_dr2", "options": {"flux_limit": 0.001}},
    ],
)
def test_yaml_spellings_reaching_dr2_validate_and_use_the_default(document):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(document)
    name, kwargs = loader_registry.resolve_request(
        *config._build_loader_request(SkyLoaderRequestContext())
    )
    assert name == "mals"
    assert kwargs.get("release", "dr2").lower() == "dr2"
    assert "row_selection" not in kwargs


@pytest.mark.parametrize("selection", ["real", "all"])
@pytest.mark.parametrize(
    "document",
    [
        {"kind": "mals"},
        {"kind": "mals", "release": "dr2"},
        {"kind": "mals_dr2", "options": {}},
    ],
)
def test_yaml_row_selection_reaches_the_dr2_loader(document, selection):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    if "options" in document:
        document = {**document, "options": {"row_selection": selection}}
    else:
        document = {**document, "row_selection": selection}
    config = parse_sky_source_config(document)
    name, kwargs = loader_registry.resolve_request(
        *config._build_loader_request(SkyLoaderRequestContext())
    )
    assert name == "mals"
    assert kwargs["release"].lower() == "dr2" and kwargs["row_selection"] == selection


@pytest.mark.parametrize(
    "document",
    [
        {"kind": "mals_dr2", "options": {"row_selection": "spw2"}},
        {"kind": "mals_dr1", "options": {"row_selection": "real"}},
        {"kind": "mals_dr1", "options": {"row_selection": "all"}},
        {"kind": "mals", "release": "dr2", "row_selection": "spw9"},
        {"kind": "mals", "release": "dr1", "row_selection": "real"},
    ],
)
def test_yaml_rejects_a_selection_of_the_other_release(document):
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises((ValidationError, ValueError), match="not available for"):
        parse_sky_source_config(document)


def test_the_alias_check_passes_what_it_cannot_judge():
    """No selection, and a kind that names no VizieR catalog entry, pass; a
    selection of the alias's own catalog passes; another raises."""
    from radiosim.io.config import _check_alias_row_selection

    _check_alias_row_selection("mals_dr1", None)
    _check_alias_row_selection("not_a_catalog", "spw2")
    _check_alias_row_selection("mals_dr2", "all")
    _check_alias_row_selection("vlass", "main_sample")
    with pytest.raises(ValueError, match="allowed: \\['all', 'real'\\]"):
        _check_alias_row_selection("mals_dr2", "spw9")
    with pytest.raises(ValueError, match="allowed: none"):
        _check_alias_row_selection("nvss", "all")


# ---------------------------------------------------------------------------
# 9. End to end: YAML (kind: mals_dr2) -> Simulator -> rime visibilities
# ---------------------------------------------------------------------------


def test_simulator_visibilities_use_real_rows_once_at_their_frequency(
    tmp_path, monkeypatch, fake_vizier
):
    """Source A (SCode M, MajFWHM 100 arcsec) is listed by P1 and, 60 arcsec
    away (0.6 of its size), by P2; source B by P1 and P2 0.5 arcsec apart;
    C is a Real = false row. The visibilities at 100-101 MHz equal those of
    an explicit sky of A and B from P1 (nearest its pointing centre), each at
    its own RefFreq and SpIndex."""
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
    ra_deg = float(zenith.ra.deg) + np.array([0.5, 0.5, -1.5, -1.5, 1.0])
    dec_deg = float(zenith.dec.deg) + np.array(
        [1.0, 1.0 + 60.0 / 3600.0, -2.0, -2.0 + 0.5 / 3600.0, 0.5]
    )
    flux_mjy = np.array([2000.0, 2600.0, 1500.0, 1900.0, 1700.0])
    spindex = np.ma.masked_array(
        np.array([-0.75, -0.8, 0.0, -0.4, -0.9]),
        mask=[False, False, True, False, False],
    )
    ref_freq_mhz = np.array(
        [1270.566654122, 1270.421004462, 1270.566654122, 1270.421004462, 1270.5]
    )
    table = Table(
        {
            "RAJ2000": ra_deg,
            "DEJ2000": dec_deg,
            "FluxTot": flux_mjy,
            "SpIndex": spindex,
            "RefFreq": ref_freq_mhz,
            "Pointing": np.array(["P1", "P2", "P1", "P2", "P1"]),
            "DistPtg": np.array([10.0, 95.0, 20.0, 90.0, 30.0]),
            "SCode": np.array(["M", "M", "S", "S", "S"]),
            "MajFWHM": np.array([100.0, 40.0, 9.0, 9.0, 9.0]),
            "Real": np.array(["true", "true", "true", "true", "false"]),
        }
    )
    table["RefFreq"].unit = u.MHz
    table["RefFreq"].meta["precision"] = "9"
    table.meta["name"] = MALS_DR2_TABLE
    fake_vizier(table)

    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "mals_dr2",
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
            spectral_index=np.array([-0.75, -0.8, 0.0, -0.4, -0.9])[rows],
            ref_freq=np.asarray(ref_freq_hz, float),
            major_arcsec=np.zeros(n),
            minor_arcsec=np.zeros(n),
            pa_deg=np.zeros(n),
            model_name="explicit",
            reference_frequency=NOMINAL_HZ,
            precision=PRECISION,
        )

    def run(sky):
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: sky)
        return np.asarray(
            Simulator.from_mapping(mapping, base_dir=tmp_path)
            .run(progress=False)
            .visibilities
        )

    once = run(explicit([0, 2], ref_freq_mhz[[0, 2]] * 1e6))
    scale = np.max(np.abs(once))
    np.testing.assert_allclose(loaded, once, rtol=0, atol=1e-12 * scale)
    # The unfixed loader's sky: every row, all at 1284 MHz.
    old = run(explicit([0, 1, 2, 3, 4], [OLD_LABEL_HZ] * 5))
    assert np.max(np.abs(old - loaded)) > 0.5 * scale
    # The 1284 MHz label alone, on the right rows, moves the visibilities.
    mislabelled = run(explicit([0, 2], [OLD_LABEL_HZ] * 2))
    assert np.max(np.abs(mislabelled - loaded)) > 1e-3 * scale
