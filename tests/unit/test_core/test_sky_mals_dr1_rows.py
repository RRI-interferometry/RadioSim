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
from collections.abc import Callable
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
    pointing_names,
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
# The image footprint of each window, measured on the whole table (735,646
# rows, IDIA mirror, 2026-11-25 UTC): the smallest ellipse aligned with RA and
# Dec about each pointing centre, in that pointing's SIN plane, that holds
# every row of every pointing of the window, rounded up to the arcsecond
# (SPW2 81.99 x 85.76 arcmin, SPW9 57.74 x 60.28 arcmin, east x north
# semi-axes). Deka et al. 2024, Sect. 3.2: the primary-beam-corrected images
# have an "extent ~1.92 deg and ~2.73 deg in diameter" (SPW9, SPW2).
FOOTPRINT_ARCSEC = {"LSPW_2": (4920.0, 5146.0), "LSPW_9": (3465.0, 3618.0)}
# A pointing claims a row only if its sigma20 is at most this many times the
# sigma20 of the row's own pointing in the same window.
CLAIM_NOISE_RATIO = 3.0
# Synthetic rows sit at the centre of pointing LONE, whose nearest neighbour is
# 18.9 deg away, so no other pointing images them; FAR1 and FAR2 are real
# pointings 30 and 70 deg away.
LONE = "J130028.50+283010.5"
FAR1 = "J154912.59+304715.1"
FAR2 = "J201918.06+112712.9"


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


def _pointing_names() -> list[str]:
    """The catalogue's 391 pointings: the captured pointing table ``tablea1``."""
    return pointing_names()


def _captured_sigma20(spw: str) -> dict[str, float]:
    """Each pointing's sigma20 in window ``spw`` as the captured rows print it
    (``F7.2``, served in single precision, so rounded back to two decimals),
    for the pointings with a row in some capture."""
    noise: dict[str, float] = {}
    for name in sorted(CONES_DEG):
        table = full_cone(name)
        if "sigma20" not in table.colnames:
            continue
        rows = table[_text(table, SPW_COLUMN) == spw]
        for pointing, value in zip(
            _text(rows, "Pointing"), _column(rows, "sigma20"), strict=True
        ):
            assert noise.setdefault(str(pointing), round(float(value), 2)) == round(
                float(value), 2
            )
    return noise


def _sigma20(spw: str) -> dict[str, float]:
    """Each pointing's sigma20 in window ``spw`` from the registry data, for
    the synthetic cases (checked against every captured row in
    ``test_registry_noise_is_the_catalogue_sigma20``)."""
    from radiosim.core.sky.registry import mals_dr1_pointings as data

    values = {
        "LSPW_2": data.MALS_DR1_SIGMA20_SPW2,
        "LSPW_9": data.MALS_DR1_SIGMA20_SPW9,
    }[spw]
    return dict(zip(data.MALS_DR1_POINTINGS, values, strict=True))


def _name_centre_deg(name: str) -> tuple[float, float]:
    """Centre encoded by a ``JHHMMSS.ss+DDMMSS.s`` pointing name."""
    sign = -1.0 if name[10] == "-" else 1.0
    ra = 15.0 * (int(name[1:3]) + int(name[3:5]) / 60 + float(name[5:10]) / 3600)
    dec = int(name[11:13]) + int(name[13:15]) / 60 + float(name[15:]) / 3600
    return ra, sign * dec


def _claimers(
    ra_deg: float,
    dec_deg: float,
    own: str,
    spw: str,
    *,
    footprint: str = "ellipse",
    semi_axes_arcsec: tuple[float, float] | None = None,
    nearer: bool = True,
    noise_ratio: float | None = CLAIM_NOISE_RATIO,
    allowed: set[str] | None = None,
    noise: dict[str, float] | None = None,
) -> set[str]:
    """Pointings other than ``own`` that image (ra, dec) in window ``spw``
    with a centre nearer than ``own``'s and noise at most ``noise_ratio``
    times ``own``'s.

    A pointing images a position when its SIN-plane offsets (l east, m
    north) from the pointing centre lie inside the footprint, on the near
    hemisphere. ``noise`` is each pointing's sigma20 (default: as the
    captures print it; a claimer of unknown noise raises). ``footprint``,
    ``semi_axes_arcsec``, ``nearer``, ``noise_ratio`` (None: no noise
    condition) and ``allowed`` (None: every pointing; else only these may
    claim) build the mutants."""
    names = np.array(_pointing_names())
    east_arcsec, north_arcsec = semi_axes_arcsec or FOOTPRINT_ARCSEC[spw]
    centres = np.array([_name_centre_deg(str(n)) for n in names])
    sep = _separation_arcsec(ra_deg, dec_deg, centres[:, 0], centres[:, 1])
    own_sep = sep[names == own][0]
    ra0, dec0 = np.deg2rad(centres[:, 0]), np.deg2rad(centres[:, 1])
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    l_coord = np.cos(dec) * np.sin(ra - ra0)
    m_coord = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0)
    east, north = np.deg2rad(east_arcsec / 3600.0), np.deg2rad(north_arcsec / 3600.0)
    if footprint == "ellipse":
        inside = (l_coord / east) ** 2 + (m_coord / north) ** 2 <= 1.0
    elif footprint == "circle":
        inside = np.hypot(l_coord, m_coord) <= north
    else:
        assert footprint == "square", footprint
        inside = (np.abs(l_coord) <= north) & (np.abs(m_coord) <= north)
    closer = sep < own_sep if nearer else sep > own_sep
    found = closer & (cos_c > 0.0) & inside & (names != own)
    if allowed is not None:
        found &= np.isin(names, sorted(allowed))
    claimers = {str(n) for n in names[found]}
    if noise_ratio is not None and claimers:
        noise = _captured_sigma20(spw) if noise is None else noise
        claimers = {n for n in claimers if noise[n] <= noise_ratio * noise[own]}
    return claimers


def _expected_rows(
    table: Table,
    spw: str,
    *,
    extended_fraction: float | None = EXTENDED_FRACTION,
    chain: bool = True,
    across_pointings_only: bool = True,
    coverage: bool = True,
    exclude_group: bool = True,
    present_only: bool = False,
    **claim_options,
):
    """Rows of one spectral window, each source and each piece of sky taken
    from one pointing.

    A row's radius is 6 arcsec, or for an ``Scode = M`` row the larger of that
    and ``extended_fraction`` times its ``MajFWHM`` (None: 6 arcsec for every
    row, the rule of commit 573918d). Two rows of different pointings are
    linked when they lie within the larger of their radii; linked rows form a
    group (breadth-first search). A group keeps its rows from the pointing of
    its row with the smallest (SepPtg, pointing name). With ``coverage``, a
    kept row is then dropped when a pointing claims it (:func:`_claimers`),
    unless (``exclude_group``) that pointing has a row in its group.

    The switches build the mutants the tests must tell apart: ``chain=False``
    drops a row only if a row it is linked to directly is preferred to it
    (and applies no coverage); ``across_pointings_only=False`` also links rows
    of one pointing and keeps only the group's preferred row;
    ``present_only`` lets only pointings with a row in the answer claim;
    ``claim_options`` go to :func:`_claimers`.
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
        in_group = {str(pointing[k]) for k in group}
        for row in group:
            if across_pointings_only:
                keep[row] = pointing[row] == pointing[best]
            else:
                keep[row] = row == best
            if keep[row] and coverage:
                claimers = _claimers(
                    float(ra[row]),
                    float(dec[row]),
                    str(pointing[row]),
                    spw,
                    allowed={str(p) for p in pointing} if present_only else None,
                    **claim_options,
                )
                if exclude_group:
                    claimers -= in_group
                keep[row] = not claimers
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

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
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
    return SkyRegion.sky_circle(ra, dec, radius)


def _load(name: str, fake_vizier, selection: str | None = None):
    """Load a captured cone; ``"spw2"`` (the default) is not passed, so this
    also runs on the unfixed loader, which has no ``row_selection``."""
    kwargs = {"row_selection": selection or former_selection("mals_dr1")}
    # A window with no row in the cone is answered with a captured empty VOTable.
    fake_vizier(full_cone(name), raw_answers=[answer_bytes("empty_cone_10as")])
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone(name),
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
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
    # 17.660 mJy as VizieR prints it: the double nearest 0.017660 Jy.
    np.testing.assert_array_equal(sky.point.flux, [0.017660])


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
    # The fixture tells the two merge rules apart (the coverage rule would
    # also drop the farther detection, so they are compared without it).
    six_only = _expected_rows(table, spw, extended_fraction=None, coverage=False)
    merged = _expected_rows(table, spw, coverage=False)
    assert _table_keys(merged) < _table_keys(six_only)
    expected = _table_keys(_expected_rows(table, spw))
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


# J1955-1926 (1373.441 mJy, MajFWHM 108.0, in J195243.90-193623.7 at 37.27
# arcmin) and the five fragments J195302.23-203633.0 lists 64.6-95.1 arcsec
# around it, 77 arcmin from its own centre: beyond half the size of either
# detection, so no repeat group holds them (591.048 mJy in all).
J1955_FRAGMENTS_MJY = (484.646, 46.106, 21.071, 19.913, 19.312)


@pytest.mark.parametrize("name", ["j1955_chain_3am", "j1955_15am"])
def test_far_fragments_of_an_extended_source_load_once(fake_vizier, name):
    """Fails on 6a37ca2, which loads the fragments beside J1955-1926: the
    nearer J195243.90-193623.7 images them and has no row in their groups."""
    table = full_cone(name)
    flux = np.round(_column(table, "Flux"), 3).tolist()
    assert 1373.441 in flux and all(f in flux for f in J1955_FRAGMENTS_MJY)
    expected = _table_keys(_expected_rows(table, "LSPW_2"))
    merge_only = _table_keys(_expected_rows(table, "LSPW_2", coverage=False))
    farther = _table_keys(_expected_rows(table, "LSPW_2", nearer=False))
    assert expected < merge_only and farther != expected
    sky = _load(name, fake_vizier)
    assert _loaded_keys(sky) == expected
    flux_mjy = np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist()
    assert 1373.441 in flux_mjy
    assert not any(f in flux_mjy for f in J1955_FRAGMENTS_MJY)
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
            row_selection=former_selection("mals_dr1"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
            row_selection=former_selection("mals_dr1"),
        )
        loaded.append(_loaded_keys(sky))
    assert all(keys == loaded[0] for keys in loaded)


def _three_rows(pointings, sep_ptg, offsets_arcsec):
    """Three SPW2 rows on a line in Dec through LONE's centre with the
    loader's columns."""
    ra0, dec0 = _name_centre_deg(LONE)
    dec = dec0 + np.asarray(offsets_arcsec, float) / 3600.0
    table = Table(
        {
            "RAJ2000": np.full(3, ra0),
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
        # P2's row is kept; P1, whose centre is nearer it, has rows in the
        # group, so it does not claim it.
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
    names = {"P1": LONE, "P2": FAR1, "P3": FAR2}
    table = _three_rows([names[p] for p in pointings], sep_ptg, [0.0, 4.0, 8.0])
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), expected_flux)


@pytest.mark.parametrize(
    ("ra_deg", "dec_deg"),
    [
        # 0.72 arcsec apart across RA = 0 / 360 deg; the third row at LONE's
        # centre, which no other pointing images.
        ([359.9999, 0.0001, 195.11875], [0.0, 0.0, 28.50292]),
        # 0.36 arcsec apart near the pole, 180 deg apart in RA.
        ([10.0, 190.0, 100.0], [89.99995, 89.99995, 0.0]),
    ],
    ids=["ra_wrap", "pole"],
)
def test_repeats_are_found_across_ra_zero_and_near_the_pole(
    fake_vizier, ra_deg, dec_deg
):
    table = _three_rows([LONE, FAR1, LONE], [5.0, 40.0, 50.0], [0.0, 0.0, 0.0])
    table["RAJ2000"] = ra_deg
    table["DEJ2000"] = dec_deg
    sep = _separation_arcsec(ra_deg[0], dec_deg[0], ra_deg[1], dec_deg[1])
    assert 0.3 < float(sep) < 0.8
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [10.0, 30.0])


def test_rows_of_one_image_are_not_linked_to_each_other(
    fake_vizier: Callable[..., None],
) -> None:
    """a1 and a2 of LONE are 5 arcsec apart; FAR1's row b is 3 arcsec from a2
    and 8 arcsec from a1. {a2, b} keeps FAR1 (the smaller ``SepPtg``) and a1
    is a source of its own: [10, 30]. Linking the rows of one image would put
    a1 in the group and drop it: [30]. (With one image only, as in the test
    below, such a link changes nothing, since a group keeps every row of the
    image it chooses.)"""
    table = _three_rows([LONE, LONE, FAR1], [60.0, 50.0, 10.0], [0.0, 5.0, 8.0])
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [10.0, 30.0])


@pytest.mark.parametrize(
    ("scode", "maj_fwhm", "expected_flux"),
    [
        # 10 arcsec apart is beyond 6 arcsec: not a repeat. FAR1's row lies
        # at LONE's centre and LONE has no row in its group, so LONE's image
        # claims it.
        ("S", 40.0, [10.0, 30.0]),
        # An M row's radius is half its major axis, 12 arcsec: the two rows
        # are one source, kept from FAR1 (the smaller SepPtg).
        ("M", 24.0, [20.0, 30.0]),
        # Half of 19 arcsec is 9.5, short of 10.
        ("M", 19.0, [10.0, 30.0]),
    ],
)
def test_only_an_m_row_matches_within_half_its_major_axis(
    fake_vizier: Callable[..., None],
    scode: str,
    maj_fwhm: float,
    expected_flux: list[float],
) -> None:
    table = _three_rows([LONE, FAR1, LONE], [50.0, 4.0, 60.0], [0.0, 10.0, 100.0])
    table["Scode"][0] = scode
    table["MajFWHM"][0] = maj_fwhm
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), expected_flux)


def test_rows_of_one_image_are_never_merged(fake_vizier):
    table = _three_rows([LONE, LONE, LONE], [5.0, 6.0, 7.0], [0.0, 1.0, 2.0])
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    assert sky.n_point_sources == 3


# ---------------------------------------------------------------------------
# 3b. Each piece of sky from one pointing (coverage rule)
# ---------------------------------------------------------------------------

COVERAGE_CONES = (
    "j1955_15am",
    "j1955_fragment_10as",
    "j0249_edge_10as",
    "j2314_edge_10as",
    "j0235_size_10as",
    "j2317_group_30as",
    "j0637_group_10as",
    "j0021_noisy_10as",
)


def test_pointing_names_are_the_image_centres():
    """The registry's names are the 391 pointings of ``tablea1``; every
    captured row's Pointing is one of them, and its SepPtg (F5.2 arcmin) is
    the separation from the centre the name encodes, to 1.01 arcsec
    (measured on the whole table) plus half the last printed digit."""
    from radiosim.core.sky.registry.mals_dr1_pointings import MALS_DR1_POINTINGS

    names = _pointing_names()
    assert len(names) == 391
    assert list(MALS_DR1_POINTINGS) == names
    for name in sorted(CONES_DEG):
        table = full_cone(name)
        for pointing, ra, dec, sep in zip(
            _text(table, "Pointing"),
            _column(table, "RAJ2000"),
            _column(table, "DEJ2000"),
            _column(table, "SepPtg"),
            strict=True,
        ):
            assert pointing in names
            centre = _name_centre_deg(str(pointing))
            offset = float(_separation_arcsec(ra, dec, *centre)) - float(sep) * 60.0
            assert abs(offset) <= 1.01 + 0.3


def test_registry_noise_is_the_catalogue_sigma20():
    """Every row captured with ``sigma20`` prints its pointing's registry
    value for its window, and that value is one per pointing and window."""
    checked = 0
    for spw in ("LSPW_2", "LSPW_9"):
        registry = _sigma20(spw)
        for pointing, value in _captured_sigma20(spw).items():
            assert registry[pointing] == value
            checked += 1
    assert checked >= 15


@pytest.mark.parametrize("name", sorted(COVERAGE_CONES))
@pytest.mark.parametrize("selection", ["spw2", "spw9"])
def test_each_coverage_cone_loads_the_expected_rows(fake_vizier, name, selection):
    table = full_cone(name)
    expected = _table_keys(_expected_rows(table, SPW_OF[selection]))
    sky = _load(name, fake_vizier, selection)
    assert _loaded_keys(sky) == expected


def test_a_fragment_is_claimed_by_a_pointing_with_no_row_in_the_answer(
    fake_vizier, caplog
):
    """The 10 arcsec cone holds only the 484.646 mJy fragment of
    J195302.23-203633.0. J195243.90-193623.7 and J200008.58-192138.3, whose
    images cover it with nearer centres, have no row in the answer, and
    still claim it: the centres are packaged, not read from the answer.
    Fails on 6a37ca2."""
    table = full_cone("j1955_fragment_10as")
    assert _text(table, "Pointing").tolist() == ["J195302.23-203633.0"]
    assert np.round(_column(table, "Flux"), 3).tolist() == [484.646]
    assert _claimers(
        float(_column(table, "RAJ2000")[0]),
        float(_column(table, "DEJ2000")[0]),
        "J195302.23-203633.0",
        "LSPW_2",
    ) == {"J195243.90-193623.7", "J200008.58-192138.3"}
    present_only = _expected_rows(table, "LSPW_2", present_only=True)
    assert len(present_only) == 1
    with caplog.at_level(logging.WARNING):
        sky = _load("j1955_fragment_10as", fake_vizier)
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "loaded 0 sources" in warnings[0].getMessage()


@pytest.mark.parametrize(
    ("name", "selection", "own", "nearer", "kept_mjy"),
    [
        (
            "j0249_edge_10as",
            "spw2",
            "J024939.93+044028.9",
            "J025509.79+025345.9",
            20.53,
        ),
        (
            "j2314_edge_10as",
            "spw9",
            "J231621.00-433746.8",
            "J231915.61-423750.4",
            12.666,
        ),
    ],
)
def test_a_nearer_pointing_claims_only_inside_its_ellipse(
    fake_vizier, name, selection, own, nearer, kept_mjy
):
    """A row east of the end of a nearer pointing's image: its centre is
    nearer and the row lies within the north semi-axis of it, but outside
    the ellipse. A circle or a square of that size, the east and north axes
    swapped, or the other window's (larger) footprint would drop it."""
    spw = SPW_OF[selection]
    table = full_cone(name)
    rows = table[_text(table, SPW_COLUMN) == spw]
    (row,) = np.flatnonzero(np.round(_column(rows, "Flux"), 3) == kept_mjy)
    ra, dec = float(_column(rows, "RAJ2000")[row]), float(_column(rows, "DEJ2000")[row])
    assert str(_text(rows, "Pointing")[row]) == own
    assert _claimers(ra, dec, own, spw) == set()
    east, north = FOOTPRINT_ARCSEC[spw]
    other = FOOTPRINT_ARCSEC["LSPW_2" if spw == "LSPW_9" else "LSPW_9"]
    for mutant in (
        {"footprint": "circle"},
        {"footprint": "square"},
        {"semi_axes_arcsec": (north, east)},
    ):
        assert _claimers(ra, dec, own, spw, **mutant) == {nearer}
    if spw == "LSPW_9":
        assert _claimers(ra, dec, own, spw, semi_axes_arcsec=other) == {nearer}
    sky = _load(name, fake_vizier, selection)
    assert kept_mjy in np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist()


def test_an_spw2_image_reaches_beyond_an_spw9_one(fake_vizier):
    """J024027.19+095713.0 images this SPW2 row of J024122.37+101845.7 (81.21
    arcmin out) 71.1 arcmin from its own centre: inside the SPW2 ellipse,
    outside the SPW9 one. Fails on 6a37ca2 (the row is loaded) and with the
    SPW9 footprint."""
    table = full_cone("j0235_size_10as")
    rows = table[_text(table, SPW_COLUMN) == "LSPW_2"]
    assert len(rows) == 1 and _text(rows, "Pointing")[0] == "J024122.37+101845.7"
    ra, dec = float(_column(rows, "RAJ2000")[0]), float(_column(rows, "DEJ2000")[0])
    own = "J024122.37+101845.7"
    assert _claimers(ra, dec, own, "LSPW_2") == {"J024027.19+095713.0"}
    spw9_axes = FOOTPRINT_ARCSEC["LSPW_9"]
    assert _claimers(ra, dec, own, "LSPW_2", semi_axes_arcsec=spw9_axes) == set()
    sky = _load("j0235_size_10as", fake_vizier)
    assert sky.n_point_sources == 0


@pytest.mark.parametrize(
    ("name", "selection", "kept", "nearer"),
    [
        ("j2317_group_30as", "spw2", "J231907.55-420640.5", "J231915.61-423750.4"),
        ("j0637_group_10as", "spw9", "J063602.28-311312.5", "J063613.53-310646.3"),
    ],
)
def test_a_pointing_in_the_group_does_not_claim_its_row(
    fake_vizier, name, selection, kept, nearer
):
    """The group keeps ``kept``'s row (nearest its own centre by SepPtg), and
    ``nearer``, whose centre is nearer that row and whose image covers it,
    has a row in the group: the group already chose between them, so the row
    stays. Without the exception the source would not load at all."""
    spw = SPW_OF[selection]
    table = full_cone(name)
    expected = _expected_rows(table, spw)
    assert _text(expected, "Pointing").tolist() == [kept]
    assert len(_expected_rows(table, spw, exclude_group=False)) == 0
    ra = float(_column(expected, "RAJ2000")[0])
    dec = float(_column(expected, "DEJ2000")[0])
    assert nearer in _claimers(ra, dec, kept, spw)
    sky = _load(name, fake_vizier, selection)
    assert _loaded_keys(sky) == _table_keys(expected)


def test_a_much_noisier_pointing_does_not_claim(fake_vizier):
    """A 676.438 mJy SPW2 source of J001708.03-125624.9 (sigma20 139.60
    uJy/beam) inside the image of J002546.66-124725.2, whose centre is nearer
    but whose SPW2 sigma20 is 921.12, 6.6 times higher (one of the pointings
    Deka et al. flag for problematic SPW2 images): it lists nothing within
    10 arcsec, so it cannot claim the source. NVSS lists it as two sources
    24.2 and 25.4 arcsec away (203.6 and 199.6 mJy at 1.4 GHz). Without the
    noise condition the source would not load."""
    table = full_cone("j0021_noisy_10as")
    rows = table[_text(table, SPW_COLUMN) == "LSPW_2"]
    assert _text(rows, "Pointing").tolist() == ["J001708.03-125624.9"]
    own, noisy = "J001708.03-125624.9", "J002546.66-124725.2"
    noise = _sigma20("LSPW_2")
    assert (noise[own], noise[noisy]) == (139.60, 921.12)
    assert noise[noisy] > CLAIM_NOISE_RATIO * noise[own]
    ra, dec = float(_column(rows, "RAJ2000")[0]), float(_column(rows, "DEJ2000")[0])
    assert _claimers(ra, dec, own, "LSPW_2", noise=noise) == set()
    assert _claimers(ra, dec, own, "LSPW_2", noise_ratio=None) == {noisy}
    sky = _load("j0021_noisy_10as", fake_vizier)
    assert np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist() == [676.438]


# A noisy pointing (SPW2 sigma20 461.41 uJy/beam) whose nearest neighbour is
# 13.4 deg away, so it is the only pointing imaging the sky about its centre.
NOISY_LONE = "J183339.98-210339.9"


def _pair_with_ratio(ratio_low: float, ratio_high: float) -> tuple[str, float]:
    """A pointing such that NOISY_LONE's SPW2 sigma20 is between
    ``ratio_low`` and ``ratio_high`` times its own, and that ratio."""
    noise = _sigma20("LSPW_2")
    for name in _pointing_names():
        ratio = noise[NOISY_LONE] / noise[name]
        if ratio_low < ratio < ratio_high and name != NOISY_LONE:
            return name, ratio
    raise AssertionError("no such pointing")


@pytest.mark.parametrize(
    ("ratio_low", "ratio_high", "claimed"),
    [(2.5, 3.0, True), (3.0, 3.6, False), (1.0, 2.0, True), (0.1, 0.33, True)],
)
def test_the_claim_noise_ratio_is_3(fake_vizier, ratio_low, ratio_high, claimed):
    """Rows of a real pointing placed 30 arcmin from NOISY_LONE's centre:
    NOISY_LONE's image covers them with a nearer centre, and claims them
    exactly when its SPW2 sigma20 is at most 3 times the rows' own
    pointing's. A ratio of 2
    or 5, or the condition turned round (the row's own pointing at most 3
    times noisier), would give a different answer for one of the cases."""
    own, ratio = _pair_with_ratio(ratio_low, ratio_high)
    ra0, dec0 = _name_centre_deg(NOISY_LONE)
    table = _three_rows([own, own, own], [80.0, 80.0, 80.0], [0.0, 100.0, 200.0])
    table["RAJ2000"] = np.full(3, ra0)
    table["DEJ2000"] = dec0 + (1800.0 + np.array([0.0, 100.0, 200.0])) / 3600.0
    assert _claimers(
        float(ra0), float(dec0 + 0.5), own, "LSPW_2", noise=_sigma20("LSPW_2")
    ) == ({NOISY_LONE} if claimed else set())
    assert (ratio <= CLAIM_NOISE_RATIO) == claimed
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
    )
    assert sky.n_point_sources == (0 if claimed else 3)


def _sin_offset(centre, l_arcsec, m_arcsec):
    """The position at SIN-plane offsets (l east, m north) from ``centre``."""
    ra0, dec0 = np.deg2rad(centre)
    l_rad, m_rad = np.deg2rad(l_arcsec / 3600.0), np.deg2rad(m_arcsec / 3600.0)
    n_coord = np.sqrt(1.0 - l_rad**2 - m_rad**2)
    dec = np.arcsin(m_rad * np.cos(dec0) + n_coord * np.sin(dec0))
    ra = ra0 + np.arctan2(l_rad, n_coord * np.cos(dec0) - m_rad * np.sin(dec0))
    return float(np.rad2deg(ra) % 360.0), float(np.rad2deg(dec))


@pytest.mark.parametrize("selection", ["spw2", "spw9"])
@pytest.mark.parametrize(
    ("l_scale", "m_scale", "covered"),
    [
        (0.999, 0.0, True),
        (1.001, 0.0, False),
        (0.0, -0.999, True),
        (0.0, -1.001, False),
        (0.705, 0.705, True),
        (0.712, 0.712, False),
    ],
)
def test_the_ellipse_edge_in_each_window(
    fake_vizier, selection, l_scale, m_scale, covered
):
    """A row of FAR1 at SIN-plane offsets (l_scale x east, m_scale x north
    semi-axis) from LONE's centre: LONE's centre is nearer, so the row is
    dropped exactly when it lies inside LONE's ellipse in that window."""
    spw = SPW_OF[selection]
    east, north = FOOTPRINT_ARCSEC[spw]
    position = _sin_offset(_name_centre_deg(LONE), l_scale * east, m_scale * north)
    noise = _sigma20(spw)
    assert noise[LONE] <= CLAIM_NOISE_RATIO * noise[FAR1]
    assert _claimers(*position, FAR1, spw, noise=noise) == (
        {LONE} if covered else set()
    )
    table = _three_rows([FAR1, FAR1, FAR1], [80.0, 80.0, 80.0], [0.0, 0.0, 0.0])
    table = table[:1]
    table["RAJ2000"] = [position[0]]
    table["DEJ2000"] = [position[1]]
    table[SPW_COLUMN] = [spw]
    table["Freq"] = np.array([NOMINAL_MHZ[selection]], np.float32)
    table["Freq"].unit = u.MHz
    table["Freq"].meta["precision"] = "2"
    fake_vizier(table, raw_answers=[answer_bytes("empty_cone_10as")])
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        row_selection=selection,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
    )
    assert sky.n_point_sources == (0 if covered else 1)


def test_a_row_of_an_unknown_pointing_raises(fake_vizier):
    table = _three_rows(["J000000.00+000000.0"] * 3, [1.0, 2.0, 3.0], [0, 9, 18])
    fake_vizier(table)
    with pytest.raises(RuntimeError, match="not among the catalog's image centres"):
        loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr1",
            allow_full_catalog=True,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
            row_selection=former_selection("mals_dr1"),
        )


def test_an_elliptical_coverage_rule_is_given_whole():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRepeatDetections

    base = {
        "image_col": "Pointing",
        "radius_arcsec": 6.0,
        "preferred_min_col": "SepPtg",
        "description": "x",
    }
    centres = (LONE, FAR1)
    VizierRepeatDetections(
        **base,
        image_centres=centres,
        image_semi_axes_arcsec=(4920.0, 5146.0),
        image_noise=(1.0, 2.0),
        claim_noise_ratio=3.0,
    )
    with pytest.raises(ValidationError, match="not both"):
        VizierRepeatDetections(
            **base,
            image_centres=centres,
            image_semi_axes_arcsec=(4920.0, 5146.0),
            image_half_side_arcsec=6000.0,
        )
    with pytest.raises(ValidationError, match="together or not at all"):
        VizierRepeatDetections(**base, image_semi_axes_arcsec=(4920.0, 5146.0))
    for axes in ((0.0, 5146.0), (4920.0, float("inf")), (-1.0, 1.0)):
        with pytest.raises(ValidationError, match="finite and positive"):
            VizierRepeatDetections(
                **base, image_centres=centres, image_semi_axes_arcsec=axes
            )
    with pytest.raises(ValidationError, match="position name"):
        VizierRepeatDetections(
            **base, image_centres=("P1",), image_semi_axes_arcsec=(1.0, 1.0)
        )
    footprint = {"image_centres": centres, "image_semi_axes_arcsec": (1.0, 1.0)}
    with pytest.raises(ValidationError, match="together or not at all"):
        VizierRepeatDetections(**base, **footprint, image_noise=(1.0, 2.0))
    with pytest.raises(ValidationError, match="together or not at all"):
        VizierRepeatDetections(**base, **footprint, claim_noise_ratio=3.0)
    with pytest.raises(ValidationError, match="one value per"):
        VizierRepeatDetections(
            **base, **footprint, image_noise=(1.0,), claim_noise_ratio=3.0
        )
    for noise in ((0.0, 1.0), (float("nan"), 1.0)):
        with pytest.raises(ValidationError, match="finite and positive"):
            VizierRepeatDetections(
                **base, **footprint, image_noise=noise, claim_noise_ratio=3.0
            )


_NESTED_REGIONS = [
    SkyRegion.sky_circle(298.81, -19.43, 0.02),
    SkyRegion.sky_circle(298.82, -19.42, 0.05),
    SkyRegion.sky_circle(298.70, -19.50, 0.10),
    SkyRegion.sky_circle(298.90, -19.35, 0.08),
    SkyRegion.sky_circle(298.7953, -19.4380, 0.2),
    SkyRegion.coordinate_range(298.7, 298.90000000000003, -19.515, -19.365000000000002),
    SkyRegion.union(
        [
            SkyRegion.sky_circle(298.81, -19.43, 0.03),
            SkyRegion.sky_circle(298.65, -19.50, 0.06),
        ]
    ),
]


@pytest.mark.parametrize("selection", ["spw2", "spw9"])
@pytest.mark.parametrize("flux_limit", [0.0, 0.005])
@pytest.mark.parametrize(
    "region", _NESTED_REGIONS, ids=[f"r{k}" for k in range(len(_NESTED_REGIONS))]
)
def test_a_region_inside_a_cone_loads_that_cones_rows_there(
    fake_vizier, selection, flux_limit, region
):
    """Loading a region inside the 15 arcmin J1955 cone gives the rows the
    whole cone loads in that region, with and without a flux limit: the
    coverage rule judges each row by the packaged pointings, not by the rows
    the region happens to hold."""
    table = full_cone("j1955_15am")
    kwargs = {"row_selection": selection}
    raw = [answer_bytes("empty_cone_10as")] * 4

    def load(where):
        fake_vizier(table, raw_answers=raw)
        return loader_registry.loader("mals")(
            flux_limit=flux_limit,
            release="dr1",
            region=where,
            precision=PRECISION,
            **kwargs,
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
        )

    whole = load(_cone("j1955_15am")).point
    assert whole is not None
    inside = np.asarray(region.contains(whole.ra_rad, whole.dec_rad))
    expected = _keys(
        np.rad2deg(np.asarray(whole.ra_rad))[inside],
        np.rad2deg(np.asarray(whole.dec_rad))[inside],
        (np.asarray(whole.flux) * 1e3)[inside],
    )
    assert _loaded_keys(load(region)) == expected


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
    # SpMALS is served in single precision and printed with four decimals of
    # its mantissa (``precision="E4"``): -4.1492e-01 loads as -0.41492, not as
    # the single-precision -0.41492000222206116.
    spmals = [float(f"{value:.4e}") for value in _column(expected, "SpMALS")]
    for key, hz, alpha_row in zip(keys, _printed_hz(expected), spmals, strict=True):
        ref_freq, alpha = loaded[key]
        assert ref_freq == hz  # the printed MHz value, exactly, in Hz
        # SpMALS (default 0.0 where the catalogue has none) for this row.
        assert alpha == (alpha_row if np.isfinite(alpha_row) else 0.0)
    assert not np.any(np.asarray(sky.point.ref_freq) == OLD_LABEL_HZ)
    assert sky.reference_frequency == NOMINAL_MHZ[selection] * 1e6
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_MHZ[selection] * 1e6
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "mals_dr1", VIZIER_HOST, selection
    )


def test_audit_frequencies_are_the_catalogue_values(fake_vizier):
    spw2 = _load("audit_10as", fake_vizier)
    spw9 = _load("audit_10as", fake_vizier, "spw9")
    assert spw2.point.ref_freq.tolist() == [1006070000.0]
    assert spw9.point.ref_freq.tolist() == [1381010000.0]
    assert spw9.point.flux.tolist() == [0.013357]


def _audit_with(change):
    table = full_cone("audit_10as")
    change(table)
    return table


def _load_table(table, fake_vizier):
    fake_vizier(table)
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone("audit_10as"),
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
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
    kwargs = {"row_selection": selection or former_selection("mals_dr1")}
    fake_vizier(full_cone("j2319_6am"))
    loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        region=_cone("j2319_6am"),
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
    )
    (instance,) = _FakeVizier.instances
    spw = SPW_OF[selection or "spw2"]
    assert instance.column_filters == {"Flux": ">=0", SPW_COLUMN: f"={spw}"}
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
            row_selection=former_selection("mals_dr1"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
            row_selection=former_selection("mals_dr1"),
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
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=former_selection("mals_dr1"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
        )


# ---------------------------------------------------------------------------
# 6. A selection that matches nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("region", "max_rows", "answers"),
    [
        (SkyRegion.sky_circle(169.7877, -6.0254, 10 / 3600), None, ["empty_cone_10as"]),
        (SkyRegion.sky_circle(169.7877, -6.0254, 1.0), None, ["empty_cone_1deg"]),
        (SkyRegion.sky_circle(169.7877, -6.0254, 3.0), None, ["empty_cone_3deg"]),
        (
            SkyRegion.coordinate_range(168.7877, 170.7877, -7.0254, -5.0254),
            None,
            ["empty_box_2deg"],
        ),
        (None, 50, ["empty_max_rows"]),
        (
            SkyRegion.union(
                [
                    SkyRegion.sky_circle(169.7877, -6.0254, 10 / 3600),
                    SkyRegion.sky_circle(349.4047, -42.2960, 0.5),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr1"),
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
    assert "default_row_selection" not in type(info).model_fields
    assert {name: s.freq_mhz for name, s in info.row_selections.items()} == NOMINAL_MHZ
    # Each window carries its own rule: its images' footprint and noise.
    assert info.repeat_detections is None
    for selection, spw in SPW_OF.items():
        rule = info.row_selections[selection].repeat_detections
        assert rule is not None
        assert info.resolve_repeat_detections(selection) is rule
        assert rule == VizierRepeatDetections(
            image_col="Pointing",
            radius_arcsec=6.0,
            preferred_min_col="SepPtg",
            extended_col="Scode",
            extended_values=("M",),
            size_col="MajFWHM",
            size_fraction=0.5,
            image_centres=tuple(_pointing_names()),
            image_semi_axes_arcsec=FOOTPRINT_ARCSEC[spw],
            image_noise=tuple(_sigma20(spw).values()),
            claim_noise_ratio=CLAIM_NOISE_RATIO,
            # The noise-aware repeat winner starts at 3 (owner D27, row 79).
            winner_noise_ratio=3.0,
            description=rule.description,
        )
    # No default window (row 75): a load names one.
    with pytest.raises(ValueError, match="row_selection is required"):
        info.resolve_repeat_detections(None)
    # A selection without its own rule uses the catalog's.
    dr2 = VIZIER_POINT_CATALOGS["mals_dr2"]
    assert dr2.resolve_repeat_detections("all") is dr2.repeat_detections
    assert info.resolve_freq_mhz("spw2") == 1006.0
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
# with a cone and flux limit 1 mJy through a recording fake, with the flux cut
# as it is now sent: 1 mJy is the integer 1 on WENSS's integer Sint; on a
# float column it is lowered by a part in 2**21 and rounded down to 9
# decimals, 1 - 1/2097152 = 0.99999952316... mJy and 0.00099999952316... Jy.
# MALS DR2's own request is checked in tests/unit/test_core/test_sky_mals_dr2_rows.py.
# The catalogues with size columns load points here (``source_sizes`` 'none'),
# so they ask for no size column.
_OTHER_REQUESTS = {
    ("vlssr", None): (("RAJ2000", "DEJ2000", "Sp"), {"Sp": ">=0.000999999"}),
    ("tgss", None): (
        ("RAJ2000", "DEJ2000", "Stotal"),
        {"Stotal": ">=0.999999523"},
    ),
    # WENSS reads each row's survey part (Frame) and, by default, drops the
    # component rows (flg1) since its whole-source selection.
    ("wenss", None): (
        ("RAJ2000", "DEJ2000", "Sint", "Frame", "flg1"),
        {"Sint": ">=1", "flg1": "!=C"},
    ),
    ("sumss", None): (
        ("RAJ2000", "DEJ2000", "St"),
        {"St": ">=0.999999523"},
    ),
    ("nvss", None): (
        ("RAJ2000", "DEJ2000", "S1.4"),
        {"S1.4": ">=0.999999523"},
    ),
    ("vlass", None): (
        (
            "RAJ2000",
            "DEJ2000",
            "Ftot",
            "DupFlag",
            "MainSample",
        ),
        {"Ftot": ">=0.999999523", "DupFlag": "=0,1", "MainSample": "=1"},
    ),
    ("vlass", "most_reliable"): (
        ("RAJ2000", "DEJ2000", "Ftot", "DupFlag", "QualFlag"),
        {"Ftot": ">=0.999999523", "DupFlag": "=0,1", "QualFlag": "=0"},
    ),
    ("vlass", "all"): (
        ("RAJ2000", "DEJ2000", "Ftot", "DupFlag"),
        {"Ftot": ">=0.999999523", "DupFlag": "=0,1"},
    ),
    ("lotss_dr1", None): (("RAJ2000", "DEJ2000", "Sint"), {"Sint": ">=0.999999523"}),
    ("lotss_dr2", None): (
        ("RAJ2000", "DEJ2000", "SpeakTot"),
        {"SpeakTot": ">=0.999999523"},
    ),
    ("3c", None): (("RA1950", "DE1950", "S178MHz"), {"S178MHz": ">=0.000999999"}),
    ("gleam_egc", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha"),
        {"Fpwide": ">=0.000999999"},
    ),
    ("gleam_x_dr1", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha-SP"),
        {"Fpwide": ">=0.000999999"},
    ),
    ("gleam_x_dr2", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha-SP"),
        {"Fpwide": ">=0.000999999"},
    ),
    ("gleam_gal", None): (
        ("RAJ2000", "DEJ2000", "Fpwide", "alpha"),
        {"Fpwide": ">=0.000999999"},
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
            region=SkyRegion.sky_circle(150.0, 2.0, 0.5),
            row_selection=selection or former_selection(key),
            vizier_host=VIZIER_HOST,
            **stated(key),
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
        {
            "kind": "mals_dr1",
            "options": {
                "row_selection": "spw9",
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr1"),
                "flux_limit": former_flux_limit("mals_dr1"),
            },
        }
    )
    kind, kwargs = config._build_loader_request(SkyLoaderRequestContext())
    assert kind == "mals_dr1"
    assert kwargs["row_selection"] == "spw9"
    name, resolved = loader_registry.resolve_request(kind, dict(kwargs))
    assert name == "mals"
    assert resolved["release"] == "dr1" and resolved["row_selection"] == "spw9"
    with pytest.raises((ValidationError, ValueError), match="spw2"):
        parse_sky_source_config(
            {
                "kind": "mals_dr1",
                "options": {
                    "row_selection": "all",
                    "vizier_host": VIZIER_HOST,
                    **stated("mals_dr1"),
                    "flux_limit": former_flux_limit("mals_dr1"),
                },
            }
        )


@pytest.mark.parametrize("release", ["dr1", "DR1"])
def test_yaml_kind_mals_with_release_dr1_selects_a_window(release):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    config = parse_sky_source_config(
        {
            "kind": "mals",
            "release": release,
            "row_selection": "spw9",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr1"),
            "flux_limit": former_flux_limit("mals_dr2"),
        }
    )
    name, kwargs = loader_registry.resolve_request(
        *config._build_loader_request(SkyLoaderRequestContext())
    )
    assert name == "mals"
    assert kwargs["release"] == release and kwargs["row_selection"] == "spw9"
    # Omitted, the source is refused: there is no default window (row 75).
    with pytest.raises(ValueError, match="row_selection"):
        parse_sky_source_config(
            {
                "kind": "mals",
                "release": release,
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr1"),
                "flux_limit": former_flux_limit("mals_dr2"),
            }
        )


@pytest.mark.parametrize(
    ("release", "row_selection"),
    [("dr2", "spw9"), ("dr1", "all"), ("dr3", "spw2")],
)
def test_yaml_kind_mals_rejects_a_window_the_release_lacks(release, row_selection):
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises(ValidationError, match="is not available for MALS release"):
        parse_sky_source_config(
            {
                "kind": "mals",
                "release": release,
                "row_selection": row_selection,
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "flux_limit": former_flux_limit("mals_dr2"),
            }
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
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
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
            "Pointing": np.array([LONE, FAR1, LONE, LONE]),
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
                "options": {
                    "flux_limit": 0.001,
                    "allow_full_catalog": True,
                    "vizier_host": VIZIER_HOST,
                    **stated("mals_dr1"),
                    "row_selection": former_selection("mals_dr1"),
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


@pytest.mark.parametrize(("selection", "other"), [("spw2", "spw9"), ("spw9", "spw2")])
def test_a_load_carries_its_own_windows_footprint(fake_vizier, selection, other):
    """The two windows image different sky about the same pointings (Deka et
    al. 2024: 2289 and 1132 deg2), so a load reports its own window's packaged
    footprint, never the other's or their union."""
    from radiosim.core.sky.containers import SkyCoverage
    from radiosim.core.sky.registry import load_catalog_footprint_asset

    table = _three_rows([LONE, FAR1, FAR2], [5.0, 50.0, 20.0], [0.0, 4.0, 8.0])
    table[SPW_COLUMN] = np.array([SPW_OF[selection]] * 3)
    table["Freq"] = np.full(3, NOMINAL_MHZ[selection], np.float32)
    table["Freq"].unit = u.MHz
    table["Freq"].meta["precision"] = "2"
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr1"),
        row_selection=selection,
    )
    own = load_catalog_footprint_asset(f"mals_dr1_{selection}.npz")
    provenance = sky.provenance
    assert provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
    assert provenance.coverage_footprint == own
    assert provenance.coverage_fraction == own.coverage_fraction
    assert provenance.coverage_footprint != load_catalog_footprint_asset(
        f"mals_dr1_{other}.npz"
    )
