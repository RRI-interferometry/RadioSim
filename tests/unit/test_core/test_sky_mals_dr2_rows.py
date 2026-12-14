"""MALS DR2 rows: real rows only, each source and each piece of sky once, own frequency.

The DR2 table ``J/A+A/690/A163/all`` (Wagenveld et al. 2024, A&A 690, A163) is
the wideband catalogue of 391 pointings. It flags 58,122 of its 971,980 rows
as false detections (``Real = false``) and lists a source once per pointing
that detected it; a pointing far from its centre lists a bright source as
several rows tens of arcseconds from where a nearer pointing lists it. The
unfixed loader read every row as its own source and labelled all of them
1284 MHz, while each row's flux is at its image's ``RefFreq``
(1270.42-1270.75 MHz). Commit 74ea709 merged repeats but kept those far
fragments. Commit 6a37ca2 let any covering pointing with a nearer centre
claim a row, so the survey's noisiest image (J124448.99-044610.2, sigma20
384.7 uJy/beam) removed survey-confirmed sources of its quieter neighbours
where it lists nothing.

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
import math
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
from tests.fixtures.mals_dr2_answers import (
    CONES_DEG,
    EMPTY_ANSWERS,
    MALS_DR2_TABLE,
    answer_bytes,
    full_cone,
    parse_answer,
)
from tests.support.catalogue_conventions import (
    expected_notes,
    former_flux_limit,
    former_selection,
    stated,
)

# The VizieR host every load of this file states (no request leaves the
# test process: the client is replaced).
VIZIER_HOST = "vizier.example.invalid"

PRECISION = PrecisionConfig.double()
# Wagenveld et al. 2024, Sect. 2: "The zeroth order Taylor term image
# represents the total intensity at the central frequency, 1.27 GHz".
NOMINAL_HZ = 1270.0e6
OLD_LABEL_HZ = 1284.0e6
# Rows of different pointings are one source within 8 arcsec, or, for an
# SCode = M row, within its fitted MajFWHM; a row is also dropped when
# another pointing's image (6000 x 6000 pixels of 2 arcsec, Sect. 2) covers it
# with a nearer centre, unless that pointing has a row in its group or its
# sigma20 is more than 5 times that of the row's own pointing (derived on the
# whole table; see the registry entry's description and the changelog).
REPEAT_RADIUS_ARCSEC = 8.0
EXTENDED_FRACTION = 1.0
HALF_SIDE_ARCSEC = 6000.0
CLAIM_NOISE_RATIO = 5.0
SELECTIONS = ("real", "all", "real_within_1.1deg")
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


def _pointing_names() -> tuple[str, ...]:
    """The catalogue's 391 pointings (registry data, checked against the
    fixtures in ``test_pointing_names_are_the_image_centres``)."""
    from radiosim.core.sky.registry.mals_dr2_pointings import MALS_DR2_POINTINGS

    return MALS_DR2_POINTINGS


def _captured_sigma20() -> dict[str, float]:
    """Each pointing's sigma20 (uJy/beam) as the captured rows print it, for
    the pointings with a row in some capture; one value per pointing."""
    noise: dict[str, float] = {}
    for name in sorted(CONES_DEG):
        table = full_cone(name)
        for pointing, value in zip(
            _text(table, "Pointing"), _column(table, "sigma20"), strict=True
        ):
            assert noise.setdefault(str(pointing), float(value)) == float(value)
    return noise


def _sigma20() -> dict[str, float]:
    """Each pointing's sigma20 from the registry data, for pointings with no
    captured row (checked against every captured row in
    ``test_registry_noise_is_the_catalogue_sigma20``)."""
    from radiosim.core.sky.registry import mals_dr2_pointings as data

    return dict(zip(data.MALS_DR2_POINTINGS, data.MALS_DR2_SIGMA20, strict=True))


def _noise(names) -> dict[str, float]:
    """Each of ``names``' sigma20: as captured, or, for a pointing with no
    captured row, the registry's."""
    captured = _captured_sigma20()
    missing = set(names) - set(captured)
    registry = _sigma20() if missing else {}
    return {name: captured.get(name, registry.get(name, np.nan)) for name in names}


def _name_centre_deg(name: str) -> tuple[float, float]:
    """Centre encoded by a ``JHHMMSS.ss+DDMMSS.s`` pointing name."""
    sign = -1.0 if name[10] == "-" else 1.0
    ra = 15.0 * (int(name[1:3]) + int(name[3:5]) / 60 + float(name[5:10]) / 3600)
    dec = int(name[11:13]) + int(name[13:15]) / 60 + float(name[15:]) / 3600
    return ra, sign * dec


def _covering_nearer(ra_deg, dec_deg, own: str) -> set[str]:
    """Pointings whose image covers (ra, dec) and whose centre is nearer than
    ``own``'s: the SIN-plane offsets from the centre are both within the half
    side, on the near hemisphere."""
    own_ra, own_dec = _name_centre_deg(own)
    own_sep = float(_separation_arcsec(ra_deg, dec_deg, own_ra, own_dec))
    half = np.deg2rad(HALF_SIDE_ARCSEC / 3600.0)
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    found = set()
    for name in _pointing_names():
        if name == own:
            continue
        c_ra, c_dec = _name_centre_deg(name)
        if float(_separation_arcsec(ra_deg, dec_deg, c_ra, c_dec)) >= own_sep:
            continue
        a0, d0 = np.deg2rad(c_ra), np.deg2rad(c_dec)
        cos_c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
        l_coord = np.cos(dec) * np.sin(ra - a0)
        m_coord = np.sin(dec) * np.cos(d0) - np.cos(dec) * np.sin(d0) * np.cos(ra - a0)
        if cos_c > 0 and abs(l_coord) <= half and abs(m_coord) <= half:
            found.add(name)
    return found


def _claimers(
    ra_deg,
    dec_deg,
    own: str,
    *,
    noise_ratio: float | None = CLAIM_NOISE_RATIO,
    noise: dict[str, float] | None = None,
) -> set[str]:
    """Pointings of :func:`_covering_nearer` whose sigma20 is at most
    ``noise_ratio`` times ``own``'s (None: no noise condition). ``noise``
    defaults to :func:`_noise`."""
    found = _covering_nearer(ra_deg, dec_deg, own)
    if noise_ratio is None or not found:
        return found
    noise = _noise({own, *found}) if noise is None else noise
    return {name for name in found if noise[name] <= noise_ratio * noise[own]}


def _expected_rows(
    table: Table,
    selection: str = "real",
    *,
    extended_fraction: float | None = EXTENDED_FRACTION,
    preference: str = "DistPtg",
    radius_arcsec: float = REPEAT_RADIUS_ARCSEC,
    coverage: bool = True,
    exclude_group: bool = True,
    noise_ratio: float | None = CLAIM_NOISE_RATIO,
) -> Table:
    """The rows a load keeps, from the catalogue definitions.

    ``real`` keeps ``Real = true`` rows, ``real_within_1.1deg`` those with
    ``DistPtg <= 66`` arcmin, ``all`` every row. A row's radius is
    ``radius_arcsec``, or for an ``SCode = M`` row the larger of that and
    ``extended_fraction`` times its ``MajFWHM`` (None: no size rule). Two rows
    of different pointings are linked when they lie within the larger of
    their radii; linked rows form a group (breadth-first search). A group
    keeps its rows from the pointing of its row with the smallest
    (``preference`` column, pointing name). With ``coverage``, a kept row is
    then dropped when a pointing whose image covers it has a nearer centre
    and a sigma20 at most ``noise_ratio`` times its own pointing's (None: any
    noise), unless (``exclude_group``) that pointing has a row in its group.
    """
    if selection in ("real", "real_within_1.1deg"):
        table = table[_text(table, "Real") == "true"]
    if selection == "real_within_1.1deg":
        table = table[_column(table, "DistPtg") <= 66.0]
    n = len(table)
    ra, dec = _column(table, "RAJ2000"), _column(table, "DEJ2000")
    pointing, rank_value = _text(table, "Pointing"), _column(table, preference)
    radius = np.full(n, radius_arcsec)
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
        in_group = {str(pointing[k]) for k in group}
        for row in group:
            keep[row] = pointing[row] == pointing[best]
            if keep[row] and coverage:
                claimers = _claimers(
                    ra[row], dec[row], str(pointing[row]), noise_ratio=noise_ratio
                )
                if exclude_group:
                    claimers -= in_group
                keep[row] = not claimers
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
    """VizieR constraint semantics for the forms the loader sends: ``>=x`` and
    ``<=x`` on a number, ``=text`` (exact) on a text column."""
    if constraint.startswith(">="):
        return np.asarray(values, float) >= float(constraint[2:])
    if constraint.startswith("<="):
        return np.asarray(values, float) <= float(constraint[2:])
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
    return SkyRegion.sky_circle(ra, dec, radius)


def _load_table(table: Table, fake_vizier, region, selection: str | None = None):
    """Load ``table``; ``"real"`` (the default) is not passed, so this also runs
    on the unfixed loader, which has no DR2 ``row_selection``. A selection
    that leaves no row is answered with a captured empty VOTable."""
    kwargs = {"row_selection": selection or former_selection("mals_dr2")}
    fake_vizier(table, raw_answers=[answer_bytes("empty_real_cone_10as")])
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        region=region,
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr2"),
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
    """Without coverage, j0220: a fixed radius keeps a repeat; j1218 and j1740:
    half the size (the MALS DR1 rule) keeps one that the full size merges.
    j2000, j1345 and j2310: the far fragments survive every merge and only
    the coverage rule removes them all."""
    j0220 = full_cone("j0220_target_2am")
    assert _table_keys(_expected_rows(j0220, coverage=False)) < _table_keys(
        _expected_rows(j0220, extended_fraction=None, coverage=False)
    )
    for name in ("j1218_ext_2am", "j1740_ext_2am"):
        table = full_cone(name)
        assert _table_keys(_expected_rows(table, coverage=False)) < _table_keys(
            _expected_rows(table, extended_fraction=0.5, coverage=False)
        )
    for name in ("j2000_target_3am", "j1345_frag_2am", "j2310_frag_1am"):
        table = full_cone(name)
        merged = _table_keys(_expected_rows(table, coverage=False))
        final = _table_keys(_expected_rows(table))
        assert final < merged
        # A larger size fraction still leaves fragments.
        assert final < _table_keys(
            _expected_rows(table, extended_fraction=1.5, coverage=False)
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
        (
            "audit_9am_cut_0jy",
            {"FluxTot": ">=0.0", "Real": "=true", "DistPtg": "<=66.0"},
        ),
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


@pytest.mark.parametrize("selection", [None, *SELECTIONS])
def test_request_carries_the_selection(fake_vizier, selection):
    kwargs = {"row_selection": selection or former_selection("mals_dr2")}
    fake_vizier(full_cone("audit_9am"))
    loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        region=_cone("audit_9am"),
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr2"),
    )
    # The load's query, then (but for ``all``) its selection report's.
    instance = _FakeVizier.instances[0]
    assert len(_FakeVizier.instances) == (1 if selection == "all" else 2)
    if selection == "all":
        assert instance.column_filters == {"FluxTot": ">=0"}
        assert instance.columns == LOADER_COLUMNS
    elif selection == "real_within_1.1deg":
        # DistPtg is read for the repeat preference and for the cut: asked once.
        assert instance.column_filters == {
            "FluxTot": ">=0",
            "Real": "=true",
            "DistPtg": "<=66.0",
        }
        assert instance.columns == [*LOADER_COLUMNS, "Real"]
    else:
        assert instance.column_filters == {"FluxTot": ">=0", "Real": "=true"}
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
            row_selection=former_selection("mals_dr2"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
            row_selection=former_selection("mals_dr2"),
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
        vizier_host=VIZIER_HOST,
        **stated("mals_dr2"),
        row_selection=former_selection("mals_dr2"),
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
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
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
@pytest.mark.parametrize("selection", SELECTIONS)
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
    721.947 mJy). Without the size rule and the coverage rule, a fixed
    radius would load all three."""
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


def test_two_smeared_rows_load_from_the_nearer_pointing(fake_vizier):
    """Two single-Gaussian rows of two pointings 7.7 arcsec apart, both about
    96 arcmin from their pointing centres, are beyond the 8 arcsec radius of
    an S row; the coverage rule keeps the row of the pointing whose centre is
    nearer. Fails on 74ea709, which loads both."""
    table = full_cone("j0151_smeared_10as")
    assert set(_text(table, "SCode")) == {"S"}
    sky = _load("j0151_smeared_10as", fake_vizier)
    assert _loaded_mjy(sky) == [48.009]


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


# Synthetic rows sit at the centre of pointing J000141.57-154040.6, which no
# other pointing's image covers, so only the repeat merge acts on them; FAR is
# a real pointing whose image is 40 deg away.
LONE = "J000141.57-154040.6"
FAR = "J231907.55-420640.5"


def _dr2_rows(pointings, dist_ptg, offsets_arcsec, *, scode=None):
    """Rows on a line in Dec through LONE's centre with the loader's columns."""
    n = len(pointings)
    ra0, dec0 = _name_centre_deg(LONE)
    table = Table(
        {
            "RAJ2000": np.full(n, ra0),
            "DEJ2000": dec0 + np.asarray(offsets_arcsec, float) / 3600.0,
            "FluxTot": 10.0 * np.arange(1, n + 1, dtype=float),
            "SpIndex": np.ma.masked_array(np.zeros(n), mask=True),
            "RefFreq": np.full(n, 1270.5),
            "Pointing": np.array(pointings),
            "DistPtg": np.array(dist_ptg, float),
            "SCode": np.array(scode or ["S"] * n),
            "MajFWHM": np.full(n, 10.0),
            "Real": np.array(["true"] * n),
        }
    )
    table["RefFreq"].unit = u.MHz
    table["RefFreq"].meta["precision"] = "9"
    table.meta["name"] = MALS_DR2_TABLE
    return table


def _load_synthetic(table, fake_vizier, **kwargs):
    fake_vizier(table)
    kwargs.setdefault("row_selection", former_selection("mals_dr2"))
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        allow_full_catalog=True,
        precision=PRECISION,
        **kwargs,
        vizier_host=VIZIER_HOST,
        **stated("mals_dr2"),
    )


def test_a_tie_in_distptg_is_broken_by_pointing_name(fake_vizier):
    """No DR2 group has a tie (DistPtg is a double); the rule still does not
    depend on row order. LONE sorts before FAR."""
    table = _dr2_rows([FAR, LONE, LONE], [30.0, 30.0, 0.0], [0.0, 1.0, 300.0])
    for order in ([0, 1, 2], [1, 0, 2]):
        sky = _load_synthetic(table[order], fake_vizier)
        np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [20.0, 30.0])


@pytest.mark.parametrize(
    ("offset_arcsec", "expected_mjy"),
    [
        # 7.9 arcsec: within the 8 arcsec radius, one source; FAR's row is
        # nearer its centre by DistPtg and is kept (LONE is in its group).
        (7.9, [20.0]),
        # 8.1 arcsec: two sources; LONE's image covers FAR's row with a
        # nearer centre and FAR has no row in its group, so it is dropped.
        (8.1, [10.0]),
        # 5 arcsec, inside any radius above it.
        (5.0, [20.0]),
    ],
)
def test_the_compact_radius_is_8_arcsec(fake_vizier, offset_arcsec, expected_mjy):
    """Fails for a radius of 6 or 4 arcsec (7.9 arcsec gives [10.0])."""
    table = _dr2_rows([LONE, FAR], [60.0, 10.0], [0.0, offset_arcsec])
    sky = _load_synthetic(table, fake_vizier)
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), expected_mjy)


def test_rows_of_one_pointing_are_never_linked(fake_vizier):
    """Rows a1 and a2 of LONE are 6 arcsec apart; FAR's row b2 is 3 arcsec
    from a2 and 9 arcsec from a1. {a2, b2} keep FAR (nearer by DistPtg) and
    a1 stays a source of its own: [10, 30]. Linking rows of one pointing
    would join a1 to the group and drop it: [30]."""
    table = _dr2_rows([LONE, LONE, FAR], [60.0, 50.0, 10.0], [0.0, 6.0, 9.0])
    sky = _load_synthetic(table, fake_vizier)
    np.testing.assert_array_equal(np.sort(sky.point.flux * 1e3), [10.0, 30.0])


def _two_images(position, own=FAR, own_dist=120.0):
    """One row of ``own`` at ``position`` (deg)."""
    table = _dr2_rows([own], [own_dist], [0.0])
    table["RAJ2000"] = [position[0]]
    table["DEJ2000"] = [position[1]]
    return table


def _offset(centre, l_arcsec, m_arcsec):
    """The position at SIN-plane offsets (l, m) from ``centre`` (deg)."""
    ra0, dec0 = np.deg2rad(centre)
    l_rad, m_rad = np.deg2rad(l_arcsec / 3600.0), np.deg2rad(m_arcsec / 3600.0)
    n_coord = np.sqrt(1.0 - l_rad**2 - m_rad**2)
    dec = np.arcsin(m_rad * np.cos(dec0) + n_coord * np.sin(dec0))
    ra = ra0 + np.arctan2(l_rad, n_coord * np.cos(dec0) - m_rad * np.sin(dec0))
    return float(np.rad2deg(ra) % 360.0), float(np.rad2deg(dec))


@pytest.mark.parametrize(
    ("l_arcsec", "m_arcsec", "covered"),
    [
        (5999.0, 0.0, True),
        (6001.0, 0.0, False),
        (0.0, -5999.0, True),
        (0.0, -6001.0, False),
        (5999.0, 5999.0, True),
        (6001.0, 5999.0, False),
    ],
)
def test_a_nearer_image_drops_a_row_only_inside_its_square(
    fake_vizier, l_arcsec, m_arcsec, covered
):
    """A row of FAR placed at SIN-plane offsets from LONE's centre: LONE's
    centre is nearer, so the row is dropped exactly when it lies inside LONE's
    6000 arcsec half-side square."""
    position = _offset(_name_centre_deg(LONE), l_arcsec, m_arcsec)
    assert _covering_nearer(*position, FAR) == ({LONE} if covered else set())
    sky = _load_synthetic(_two_images(position), fake_vizier)
    assert sky.n_point_sources == (0 if covered else 1)


def test_an_image_on_the_far_hemisphere_covers_nothing(fake_vizier):
    """Pointings J063602.28-311312.5 and J063613.53-310646.3 are 6.87 arcmin
    apart. At the antipode of the first, the second's centre is nearer
    (179.89 deg against 180 deg) and its SIN offsets are within the square,
    but it lies on the far hemisphere, so it does not image the row."""
    own, other = "J063602.28-311312.5", "J063613.53-310646.3"
    ra0, dec0 = _name_centre_deg(own)
    antipode = ((ra0 + 180.0) % 360.0, -dec0)
    assert _separation_arcsec(*antipode, *_name_centre_deg(other)) < (
        _separation_arcsec(*antipode, ra0, dec0)
    )
    assert _covering_nearer(*antipode, own) == set()
    sky = _load_synthetic(_two_images(antipode, own=own), fake_vizier)
    assert sky.n_point_sources == 1


def test_a_row_of_an_unknown_pointing_raises(fake_vizier):
    table = _dr2_rows(["J000000.00+000000.0"], [10.0], [0.0])
    with pytest.raises(RuntimeError, match="not among the catalog's image centres"):
        _load_synthetic(table, fake_vizier)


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
# 4b. Each piece of sky from one pointing
# ---------------------------------------------------------------------------


def test_pointing_names_are_the_image_centres():
    """The registry's 391 pointings name their centres: in every captured
    row, the separation from the centre its Pointing names equals DistPtg to
    0.74 arcsec (the whole-table maximum), and every captured pointing is
    listed."""
    names = _pointing_names()
    assert len(names) == len(set(names)) == 391
    for cone in CONES_DEG:
        table = full_cone(cone)
        for row in table:
            assert row["Pointing"] in names
            centre = _name_centre_deg(str(row["Pointing"]))
            sep = _separation_arcsec(row["RAJ2000"], row["DEJ2000"], *centre)
            assert abs(float(sep) - 60.0 * float(row["DistPtg"])) <= 0.74


@pytest.mark.parametrize(
    ("name", "kept_mjy", "fragments_mjy"),
    [
        # The central source of J200008.58-192138.3, and three rows of
        # J195302.23-203633.0 124 arcmin from its centre.
        ("j2000_target_3am", 927.298, (458.485, 176.632, 106.88)),
        # A J134743.00-302754.6 source and seven rows of J133806.20-294439.1
        # 104-105 arcmin from its centre.
        (
            "j1345_frag_2am",
            1698.168,
            (395.563, 396.205, 96.918, 89.618, 86.635, 70.6, 55.62),
        ),
        # A J231621.00-433746.8 source (72.6 arcmin) and four rows of two
        # pointings 95-106 arcmin from their centres.
        ("j2310_frag_1am", 496.621, (413.748, 568.748, 71.787, 553.285)),
    ],
)
def test_far_fragments_of_a_source_load_once(
    fake_vizier, name, kept_mjy, fragments_mjy
):
    """Fails on 74ea709, which loads the fragments beside the source: no
    match radius or size links them, but the nearer pointing's image covers
    them."""
    table = full_cone(name)
    assert _table_keys(_expected_rows(table, coverage=False)) > _table_keys(
        _expected_rows(table)
    )
    flux = _loaded_mjy(_load(name, fake_vizier))
    assert kept_mjy in flux
    assert not set(fragments_mjy) & set(flux)
    assert _loaded_keys(_load(name, fake_vizier)) == _table_keys(_expected_rows(table))


def test_a_pointing_in_the_group_does_not_claim_its_row(fake_vizier):
    """J1639+1229: the kept detection (J163956.36+112758.7, 89.73 arcmin from
    its centre) lies nearer the centre of J163906.46+114409.2, whose own
    detection the merge dropped. That pointing is in the group, so it does
    not claim the row; otherwise the source would load from neither."""
    table = full_cone("j1639_straddle_10as")
    assert len(_expected_rows(table, exclude_group=False)) == 0
    assert _loaded_mjy(_load("j1639_straddle_10as", fake_vizier)) == [28.262]


NOISIEST = "J124448.99-044610.2"


@pytest.mark.parametrize("selection", SELECTIONS)
def test_a_much_noisier_pointing_does_not_claim(fake_vizier, selection):
    """J124448.99-044610.2 (sigma20 384.7 uJy/beam, 15 times the survey's
    median) covers this 178.391 mJy row of J125203.09-040638.5 (sigma20 35.6)
    with a nearer centre and lists nothing within 10 arcsec. It is more than
    5 times noisier, so it cannot claim the row, which loads; NVSS lists an
    80.0 mJy source within 30 arcsec. Fails on 0536093, which drops it, and
    with the condition turned round or a ratio of 30. The row lies beyond
    66 arcmin, so ``real_within_1.1deg`` never selects it."""
    table = full_cone("j1250_noisy_10as")
    own = "J125203.09-040638.5"
    assert _text(table, "Pointing").tolist() == [own]
    ra, dec = float(table["RAJ2000"][0]), float(table["DEJ2000"][0])
    noise = _captured_sigma20()
    assert noise[NOISIEST] > 10.0 * noise[own]
    assert _covering_nearer(ra, dec, own) == {NOISIEST}
    assert _claimers(ra, dec, own) == set()
    expected = [] if selection == "real_within_1.1deg" else [178.391]
    assert _table_keys(_expected_rows(table, selection)) == (
        _table_keys(table) if expected else set()
    )
    sky = _load("j1250_noisy_10as", fake_vizier, selection)
    assert (_loaded_mjy(sky) if sky.n_point_sources else []) == expected


@pytest.mark.parametrize("selection", ["real", "all"])
def test_a_noisy_pointing_still_takes_its_own_detection(fake_vizier, selection):
    """J124448.99-044610.2 detects this source itself (159.126 mJy, 40.0
    arcmin from its centre), 0.04 arcsec from J125203.09-040638.5's detection
    (192.793 mJy, 84.2 arcmin). The two are one group, the nearer detection is
    kept, and the noise condition, which only decides claims, does not bring
    the other back: the source loads once."""
    table = full_cone("j1244_dup_2am")
    pointing = dict(
        zip(
            np.round(_column(table, "FluxTot"), 3),
            _text(table, "Pointing"),
            strict=True,
        )
    )
    assert pointing[159.126] == NOISIEST
    assert pointing[192.793] == "J125203.09-040638.5"
    sky = _load("j1244_dup_2am", fake_vizier, selection)
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, selection))
    flux = _loaded_mjy(sky)
    assert 159.126 in flux
    assert 192.793 not in flux
    assert flux.count(159.126) == 1


def test_fragments_beside_a_noisy_pointing_detection_load(fake_vizier):
    """The cost of the noise condition, measured on the whole table as its
    largest one (3 rows, 0.054 Jy): J125203.09-040638.5 lists the source above
    also as three real rows 37-71 arcsec away (17.472, 20.430, 16.390 mJy),
    beyond any match radius. J124448.99-044610.2, whose centre is nearer,
    lists nothing there, and is more than 5 times noisier, so they load
    beside its 159.126 mJy detection. 0536093 drops them."""
    table = full_cone("j1244_dup_2am")
    expected = _expected_rows(table)
    assert _table_keys(_expected_rows(table, noise_ratio=None)) < _table_keys(expected)
    sky = _load("j1244_dup_2am", fake_vizier)
    assert _loaded_keys(sky) == _table_keys(expected)
    assert _loaded_mjy(sky) == [16.39, 17.472, 20.43, 159.126]


# A noisy pointing (sigma20 68.0 uJy/beam) whose nearest neighbour is 13.4 deg
# away, so it is the only pointing imaging the sky about its centre.
NOISY_LONE = "J183339.98-210339.9"


def _pointing_with_ratio(ratio_low: float, ratio_high: float) -> tuple[str, float]:
    """A pointing such that NOISY_LONE's sigma20 is between ``ratio_low`` and
    ``ratio_high`` times its own, and that ratio."""
    noise = _sigma20()
    for name in _pointing_names():
        ratio = noise[NOISY_LONE] / noise[name]
        if ratio_low < ratio < ratio_high and name != NOISY_LONE:
            return name, ratio
    raise AssertionError("no such pointing")


@pytest.mark.parametrize(
    ("ratio_low", "ratio_high", "claimed"),
    [
        (4.0, 5.0, True),
        (5.0, 6.0, False),
        (3.0, 4.0, True),
        (1.0, 2.0, True),
        (0.1, 0.33, True),
    ],
)
def test_the_claim_noise_ratio_is_5(fake_vizier, ratio_low, ratio_high, claimed):
    """Rows of a real pointing placed 30 arcmin north of NOISY_LONE's centre:
    NOISY_LONE's image covers them with a nearer centre, and claims them
    exactly when its sigma20 is at most 5 times the rows' own pointing's. A
    ratio of 3 or 30, no condition, or the condition turned round (the row's
    own pointing at most 5 times noisier) gives a different answer for one
    of the cases."""
    own, ratio = _pointing_with_ratio(ratio_low, ratio_high)
    ra0, dec0 = _name_centre_deg(NOISY_LONE)
    table = _dr2_rows([own, own, own], [80.0, 80.0, 80.0], [0.0, 100.0, 200.0])
    table["RAJ2000"] = np.full(3, ra0)
    table["DEJ2000"] = dec0 + (1800.0 + np.array([0.0, 100.0, 200.0])) / 3600.0
    assert _covering_nearer(ra0, dec0 + 0.5, own) == {NOISY_LONE}
    assert _claimers(ra0, dec0 + 0.5, own, noise=_sigma20()) == (
        {NOISY_LONE} if claimed else set()
    )
    assert (ratio <= CLAIM_NOISE_RATIO) == claimed
    sky = _load_synthetic(table, fake_vizier)
    assert sky.n_point_sources == (0 if claimed else 3)


def _exact_ratio_pointing() -> tuple[str, float]:
    """A pointing ``own`` and the ratio ``r`` of NOISY_LONE's sigma20 to its
    own for which ``r * sigma20(own)`` is NOISY_LONE's sigma20 exactly in
    binary64, while the next smaller double falls short."""
    noise = _sigma20()
    for name in _pointing_names():
        ratio = noise[NOISY_LONE] / noise[name]
        if (
            name != NOISY_LONE
            and 1.0 < ratio < 10.0
            and ratio * noise[name] == noise[NOISY_LONE]
            and math.nextafter(ratio, 0.0) * noise[name] < noise[NOISY_LONE]
        ):
            return name, ratio
    raise AssertionError("no such pointing")


@pytest.mark.parametrize(("step", "claimed"), [(0, True), (-1, False), (1, True)])
def test_a_pointing_exactly_at_the_noise_ratio_claims(
    fake_vizier: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    step: int,
    claimed: bool,
) -> None:
    """The claim holds when the claimer's sigma20 is *at most* the ratio times
    the row's own pointing's: at exactly the ratio it claims, one double below
    it does not. Rows of ``own`` 30 arcmin north of NOISY_LONE's centre, with
    the ratio set to that pair's own noise ratio (row 46: the registry's 5 and
    a test between real pairs left ``<=`` against ``<`` open)."""
    own, ratio = _exact_ratio_pointing()
    for _ in range(abs(step)):
        ratio = math.nextafter(ratio, math.inf if step > 0 else 0.0)
    entry = VIZIER_POINT_CATALOGS["mals_dr2"]
    repeats = entry.repeat_detections
    assert repeats is not None
    monkeypatch.setitem(
        VIZIER_POINT_CATALOGS,
        "mals_dr2",
        entry.model_copy(
            update={
                "repeat_detections": repeats.model_copy(
                    update={"claim_noise_ratio": ratio}
                )
            }
        ),
    )
    ra0, dec0 = _name_centre_deg(NOISY_LONE)
    table = _dr2_rows([own, own, own], [80.0, 80.0, 80.0], [0.0, 100.0, 200.0])
    table["RAJ2000"] = np.full(3, ra0)
    table["DEJ2000"] = dec0 + (1800.0 + np.array([0.0, 100.0, 200.0])) / 3600.0
    assert _covering_nearer(ra0, dec0 + 0.5, own) == {NOISY_LONE}
    sky = _load_synthetic(table, fake_vizier)
    assert sky.n_point_sources == (0 if claimed else 3)


def test_a_source_the_nearest_pointing_flags_is_dropped_from_the_others(
    fake_vizier,
):
    """J111925.22-030251.6 (59 arcmin) lists this source only as a Real =
    false row; under ``real`` it still claims the position, so the 12.895
    and 15.627 mJy detections of two farther pointings do not load. ``all``
    loads its flagged 2.787 mJy row."""
    assert _load("j1117_claimed_10as", fake_vizier).n_point_sources == 0
    assert _loaded_mjy(_load("j1117_claimed_10as", fake_vizier, "all")) == [2.787]


# ---------------------------------------------------------------------------
# 4c. The 1.1 deg selection and the upper-bound rule
# ---------------------------------------------------------------------------


def test_the_cut_selection_loads_rows_within_66_arcmin(fake_vizier):
    table = full_cone("audit_9am")
    sky = _load("audit_9am", fake_vizier, "real_within_1.1deg")
    expected = _expected_rows(table, "real_within_1.1deg")
    assert np.all(_column(expected, "DistPtg") <= 66.0)
    assert _loaded_keys(sky) == _table_keys(expected)
    # j2310's source is 72.6 arcmin from its nearest pointing centre.
    assert (
        _load("j2310_frag_1am", fake_vizier, "real_within_1.1deg").n_point_sources == 0
    )


def test_a_server_ignoring_the_cut_cannot_load_rows_beyond_it(fake_vizier, caplog):
    table = full_cone("audit_9am")
    fake_vizier(table, honour_constraints=False)
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            region=_cone("audit_9am"),
            precision=PRECISION,
            row_selection="real_within_1.1deg",
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
        )
    assert _loaded_keys(sky) == _table_keys(_expected_rows(table, "real_within_1.1deg"))
    assert any("fail the catalog's row rules" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", [np.nan, np.inf, None])
def test_an_unusable_distance_fails_the_cut(fake_vizier, bad):
    table = full_cone("audit_9am")
    values = _column(table, "DistPtg").copy()
    mask = np.zeros(len(table), dtype=bool)
    near = int(np.flatnonzero((values <= 66.0) & (_text(table, "Real") == "true"))[0])
    if bad is None:
        mask[near] = True
    else:
        values[near] = bad
    table["DistPtg"] = np.ma.masked_array(values, mask=mask)
    sky = _load_table(table, fake_vizier, _cone("audit_9am"), "real_within_1.1deg")
    kept = _table_keys(_expected_rows(full_cone("audit_9am"), "real_within_1.1deg"))
    row = table[near : near + 1]
    key = _keys(row["RAJ2000"], row["DEJ2000"], row["FluxTot"])
    assert key <= kept  # the row loads when its distance is usable
    assert not key & _loaded_keys(sky)


def test_a_text_distance_column_raises(fake_vizier):
    table = full_cone("audit_9am")
    table["DistPtg"] = np.asarray(table["DistPtg"]).astype(str)
    fake_vizier(table, honour_constraints=False)
    with pytest.raises(RuntimeError, match="not a number"):
        loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            region=_cone("audit_9am"),
            precision=PRECISION,
            row_selection="real_within_1.1deg",
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
        )


def test_an_upper_bound_rule_is_given_alone():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRowRule

    rule = VizierRowRule(column="DistPtg", max_value=66.0, description="x")
    assert rule.vizier_constraint == "<=66.0"
    assert rule.keep_values == ()
    with pytest.raises(ValidationError, match="not both"):
        VizierRowRule(
            column="DistPtg", keep_values=(1,), max_value=6.0, description="x"
        )
    with pytest.raises(ValidationError, match="keep_values is empty and max_value"):
        VizierRowRule(column="DistPtg", description="x")
    with pytest.raises(ValidationError):
        VizierRowRule(column="DistPtg", max_value=float("nan"), description="x")


def test_a_coverage_rule_is_given_whole():
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRepeatDetections

    base = {
        "image_col": "Pointing",
        "radius_arcsec": 8.0,
        "preferred_min_col": "DistPtg",
        "description": "x",
    }
    VizierRepeatDetections(**base, image_centres=(LONE,), image_half_side_arcsec=6000.0)
    with pytest.raises(ValidationError, match="together or not at all"):
        VizierRepeatDetections(**base, image_centres=(LONE,))
    with pytest.raises(ValidationError, match="together or not at all"):
        VizierRepeatDetections(**base, image_half_side_arcsec=6000.0)
    with pytest.raises(ValidationError, match="repeat a name"):
        VizierRepeatDetections(
            **base, image_centres=(LONE, LONE), image_half_side_arcsec=6000.0
        )
    with pytest.raises(ValidationError, match="position name"):
        VizierRepeatDetections(
            **base, image_centres=("P1",), image_half_side_arcsec=6000.0
        )


def test_a_position_name_is_parsed_to_its_centre():
    from radiosim.core.sky.registry import j2000_name_position_deg

    ra, dec = j2000_name_position_deg("J231907.55-420640.5")
    assert ra == 15.0 * (23 + 19 / 60 + 7.55 / 3600)
    assert dec == -(42 + 6 / 60 + 40.5 / 3600)
    assert (
        j2000_name_position_deg("J000647.35+172815.4")[1] == 17 + 28 / 60 + 15.4 / 3600
    )
    with pytest.raises(ValueError, match="position name"):
        j2000_name_position_deg("J2319-4206")


# ---------------------------------------------------------------------------
# 5. Every row at its own frequency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CONES_DEG))
@pytest.mark.parametrize("selection", SELECTIONS)
def test_rows_carry_their_image_reference_frequency(fake_vizier, name, selection):
    """Fails on the unfixed loader, whose every row says 1284 MHz."""
    table = full_cone(name)
    expected = _expected_rows(table, selection)
    sky = _load(name, fake_vizier, selection)
    assert sky.reference_frequency == NOMINAL_HZ
    assert sky.provenance.notes.split("; ")[0] == expected_notes(
        "mals_dr2", VIZIER_HOST, selection
    )
    if not len(expected):
        assert sky.n_point_sources == 0
        return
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
    assert sky.provenance.notes.split("; ")[0] == expected_notes(
        "mals_dr2", VIZIER_HOST, selection
    )


def test_the_audit_frequency_is_the_catalogue_value(fake_vizier):
    """Pointing J111917.36-052707.9's image is at 1270.660988124 MHz, 1.05%
    below the old 1284 MHz label."""
    sky = _load("audit_9am", fake_vizier)
    index = int(np.argmax(sky.point.flux))
    # VizieR prints 1.570989945562999779e+01 mJy.
    assert sky.point.flux[index] == float("1.570989945562999779e-02")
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
        (SkyRegion.sky_circle(169.7877, -6.0254, 10 / 3600), None, ["cone_10as"]),
        (SkyRegion.sky_circle(169.7877, -6.0254, 1.0), None, ["cone_1deg"]),
        (SkyRegion.sky_circle(169.7877, -6.0254, 3.0), None, ["cone_3deg"]),
        (
            SkyRegion.coordinate_range(168.7877, 170.7877, -7.0254, -5.0254),
            None,
            ["box_2deg"],
        ),
        (None, 50, ["max_rows"]),
        (
            SkyRegion.union(
                [
                    SkyRegion.sky_circle(169.7877, -6.0254, 10 / 3600),
                    SkyRegion.sky_circle(349.4047, -42.2960, 0.5),
                ]
            ),
            None,
            ["cone_10as", "union_second_cone"],
        ),
    ],
    ids=["cone10as", "cone1deg", "cone3deg", "box2deg", "max_rows", "union"],
)
@pytest.mark.parametrize("selection", SELECTIONS)
def test_empty_selection_gives_an_empty_model_and_one_warning(
    fake_vizier, caplog, region, max_rows, answers, selection
):
    assert set(answers) <= set(EMPTY_ANSWERS)
    # The load's raw repeats, then (but for ``all``) those of its selection
    # report's query, which asks for the rows ``all`` keeps.
    asked = [selection] if selection == "all" else [selection, "all"]
    fake_vizier(
        full_cone("audit_9am"),
        raw_answers=[answer_bytes(f"empty_{s}_{a}") for s in asked for a in answers],
    )
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=1e6,
            release="dr2",
            region=region,
            max_rows=max_rows,
            precision=PRECISION,
            row_selection=selection,
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
        )
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "loaded 0 sources (VizieR selected no row)" in warnings[0].getMessage()
    assert sky.reference_frequency == NOMINAL_HZ
    assert sky.provenance.flux_completeness_freq_hz == NOMINAL_HZ


CLAIMED_WORDING = (
    "was dropped as a repeat of a detection kept from another 'Pointing' or as "
    "sky that a 'Pointing' with a nearer centre covers"
)
FILTERED_WORDING = "no fetched row passed the flux limit, row rules and region"


@pytest.mark.parametrize(
    ("kwargs", "n_fetched", "stopped"),
    [
        ({"region": SkyRegion.sky_circle(169.4435, -3.9414, 10.0 / 3600.0)}, 2, False),
        ({"max_rows": 1, "allow_full_catalog": True}, 1, True),
    ],
    ids=["cone", "max_rows"],
)
def test_an_empty_load_says_rows_were_claimed(
    fake_vizier, caplog, kwargs, n_fetched, stopped
):
    """J111925.22-030251.6 lists this source only as a Real = false row, so
    under ``real`` it claims the two farther detections: every fetched row is
    dropped by the coverage rule, and the one warning says so, not that no row
    passed the flux limit (as on 0536093). A load stopped at ``max_rows`` says
    that too, in a warning of its own and in the empty model's notes."""
    fake_vizier(full_cone("j1117_claimed_10as"))
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            precision=PRECISION,
            **kwargs,
            vizier_host=VIZIER_HOST,
            row_selection=former_selection("mals_dr2"),
            **stated("mals_dr2"),
        )
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 + stopped
    assert ("max_rows=1" in warnings[0].getMessage()) == stopped
    assert ("max_rows=1" in sky.provenance.notes) == stopped
    message = warnings[-1].getMessage()
    assert f"each of the {n_fetched} fetched row(s)" in message
    assert CLAIMED_WORDING in message
    assert FILTERED_WORDING not in message


def test_an_empty_load_of_trimmed_rows_says_so(fake_vizier, caplog):
    """The server answers a cone query with rows that all lie outside the
    region (the fake ignores the region): the client-side region trim leaves
    none, and the warning says that no row passed the region."""
    fake_vizier(full_cone("j1117_claimed_10as"))
    with caplog.at_level(logging.WARNING):
        sky = loader_registry.loader("mals")(
            flux_limit=0.0,
            release="dr2",
            region=_cone("j0001_3am"),
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            **stated("mals_dr2"),
            row_selection=former_selection("mals_dr2"),
        )
    assert sky.n_point_sources == 0
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert FILTERED_WORDING in warnings[0].getMessage()
    assert CLAIMED_WORDING not in warnings[0].getMessage()


# ---------------------------------------------------------------------------
# 7. Registry metadata
# ---------------------------------------------------------------------------


def test_registry_declares_the_selection_frequency_and_repeat_rule():
    from radiosim.core.sky.registry import VizierRepeatDetections, VizierRowRule

    info = VIZIER_POINT_CATALOGS["mals_dr2"]
    assert info.vizier_table == MALS_DR2_TABLE
    assert info.freq_col == "RefFreq"
    assert info.freq_mhz * 1e6 == NOMINAL_HZ
    assert "default_row_selection" not in type(info).model_fields
    assert info.required_row_rules == ()
    assert info.resolve_row_rules("real") == (
        VizierRowRule(
            column="Real",
            keep_values=("true",),
            description=info.row_selections["real"].rules[0].description,
        ),
    )
    assert info.resolve_row_rules("all") == ()
    assert info.resolve_row_rules("real_within_1.1deg") == (
        info.resolve_row_rules("real")[0],
        VizierRowRule(
            column="DistPtg",
            max_value=66.0,
            description=info.row_selections["real_within_1.1deg"].rules[1].description,
        ),
    )
    assert {name: s.freq_mhz for name, s in info.row_selections.items()} == {
        "real": None,
        "real_within_1.1deg": None,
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
        image_centres=_pointing_names(),
        image_half_side_arcsec=HALF_SIDE_ARCSEC,
        image_noise=tuple(_sigma20()[name] for name in _pointing_names()),
        claim_noise_ratio=CLAIM_NOISE_RATIO,
        description=info.repeat_detections.description,
    )
    assert info.config_fields["row_selection"] == "row_selection"


def test_registry_noise_is_the_catalogue_sigma20():
    """Every captured row prints its pointing's registry sigma20, one value
    per pointing; DR1's values (another survey's images) differ."""
    from radiosim.core.sky.registry import mals_dr1_pointings as dr1

    registry = _sigma20()
    captured = _captured_sigma20()
    assert len(captured) >= 20
    for pointing, value in captured.items():
        assert registry[pointing] == value
    dr1_spw2 = dict(zip(dr1.MALS_DR1_POINTINGS, dr1.MALS_DR1_SIGMA20_SPW2, strict=True))
    assert all(dr1_spw2[p] != registry[p] for p in captured)
    # The paper's extremes (Wagenveld et al. 2024, Fig. 5): J2339-5523 lowest,
    # J1244-0446 highest; 41 pointings above 45 uJy/beam (Sect. 2.2).
    assert min(registry, key=registry.__getitem__) == "J233913.22-552350.4"
    assert max(registry, key=registry.__getitem__) == NOISIEST
    assert sum(value > 45.0 for value in registry.values()) == 41


def test_a_pointing_without_a_noise_value_is_rejected():
    """The DR2 rule with one pointing's noise left out does not validate, so
    no pointing can fall back to a default noise."""
    from pydantic import ValidationError

    from radiosim.core.sky.registry import VizierRepeatDetections

    rule = VIZIER_POINT_CATALOGS["mals_dr2"].repeat_detections
    assert rule is not None
    fields = rule.model_dump()
    fields["image_noise"] = rule.image_noise[:-1]
    with pytest.raises(ValidationError, match="one value per"):
        VizierRepeatDetections(**fields)
    fields["image_noise"] = (*rule.image_noise[:-1], 0.0)
    with pytest.raises(ValidationError, match="finite and positive"):
        VizierRepeatDetections(**fields)


# ---------------------------------------------------------------------------
# 8. YAML
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document",
    [
        {
            "kind": "mals",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
            "row_selection": former_selection("mals_dr2"),
        },
        {
            "kind": "mals",
            "release": "dr2",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
            "row_selection": former_selection("mals_dr2"),
        },
        {
            "kind": "mals",
            "release": "DR2",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
            "row_selection": former_selection("mals_dr2"),
        },
        {
            "kind": "mals_dr2",
            "options": {
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "flux_limit": former_flux_limit("mals_dr2"),
                "row_selection": former_selection("mals_dr2"),
            },
        },
        {
            "kind": "mals_dr2",
            "options": {
                "flux_limit": 0.001,
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "row_selection": former_selection("mals_dr2"),
            },
        },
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
    # Each document names its selection: there is no default (row 75).
    assert kwargs["row_selection"] == "real"


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize(
    "document",
    [
        {
            "kind": "mals",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
            "row_selection": former_selection("mals_dr2"),
        },
        {
            "kind": "mals",
            "release": "dr2",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
            "row_selection": former_selection("mals_dr2"),
        },
        {
            "kind": "mals_dr2",
            "options": {
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "flux_limit": former_flux_limit("mals_dr2"),
                "row_selection": former_selection("mals_dr2"),
            },
        },
    ],
)
def test_yaml_row_selection_reaches_the_dr2_loader(document, selection):
    from radiosim.io.config import SkyLoaderRequestContext, parse_sky_source_config

    if "options" in document:
        document = {
            **document,
            "options": {
                "row_selection": selection,
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "flux_limit": former_flux_limit("mals_dr2"),
            },
        }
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
        {
            "kind": "mals_dr2",
            "options": {
                "row_selection": "spw2",
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr2"),
                "flux_limit": former_flux_limit("mals_dr2"),
            },
        },
        {
            "kind": "mals_dr1",
            "options": {
                "row_selection": "real",
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr1"),
                "flux_limit": former_flux_limit("mals_dr1"),
            },
        },
        {
            "kind": "mals_dr1",
            "options": {
                "row_selection": "all",
                "vizier_host": VIZIER_HOST,
                **stated("mals_dr1"),
                "flux_limit": former_flux_limit("mals_dr1"),
            },
        },
        {
            "kind": "mals",
            "release": "dr2",
            "row_selection": "spw9",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr2"),
            "flux_limit": former_flux_limit("mals_dr2"),
        },
        {
            "kind": "mals",
            "release": "dr1",
            "row_selection": "real",
            "vizier_host": VIZIER_HOST,
            **stated("mals_dr1"),
            "flux_limit": former_flux_limit("mals_dr1"),
        },
    ],
)
def test_yaml_rejects_a_selection_of_the_other_release(document):
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises((ValidationError, ValueError), match="not available for"):
        parse_sky_source_config(document)


@pytest.mark.parametrize(
    ("document", "allowed"),
    [
        (
            {
                "kind": "mals_dr2",
                "options": {
                    "row_selection": "bogus",
                    "vizier_host": VIZIER_HOST,
                    **stated("mals_dr2"),
                    "flux_limit": former_flux_limit("mals_dr2"),
                },
            },
            "['all', 'real', 'real_within_1.1deg']",
        ),
        (
            {
                "kind": "mals_dr1",
                "options": {
                    "row_selection": "bogus",
                    "vizier_host": VIZIER_HOST,
                    **stated("mals_dr1"),
                    "flux_limit": former_flux_limit("mals_dr1"),
                },
            },
            "['spw2', 'spw9']",
        ),
        (
            {
                "kind": "vlass",
                "options": {
                    "row_selection": "bogus",
                    "vizier_host": VIZIER_HOST,
                    **stated("vlass"),
                    "flux_limit": former_flux_limit("vlass"),
                },
            },
            "['all', 'main_sample', 'main_with_sidelobes', 'most_reliable']",
        ),
    ],
)
def test_an_invalid_alias_selection_names_only_its_own_catalogs(document, allowed):
    """The loader annotation accepts both MALS releases' names; the error
    lists only the selections of the catalog the alias names."""
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises((ValidationError, ValueError)) as info:
        parse_sky_source_config(document)
    message = str(info.value)
    assert f"allowed: {allowed}" in message
    for other in {"spw2", "spw9", "real", "real_within_1.1deg", "main_sample"} - set(
        allowed.strip("[]").replace("'", "").split(", ")
    ):
        assert f"'{other}'" not in message


def test_the_alias_check_passes_what_it_cannot_judge():
    """No selection passes; a kind that names no VizieR catalog has no alias
    selections; a selection of the alias's own catalog passes; another
    raises."""
    from radiosim.io.config import _alias_row_selections, _check_alias_row_selection

    assert _check_alias_row_selection("mals_dr1", None) is None
    assert _alias_row_selections("not_a_catalog") == ()
    assert _check_alias_row_selection("mals_dr2", "all") == "all"
    assert _check_alias_row_selection("vlass", "main_sample") == "main_sample"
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
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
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
            # Real pointing names; no pointing's image covers this sky, so
            # only the repeat merge acts (the coverage rule has its own tests).
            "Pointing": np.array([LONE, FAR, LONE, FAR, LONE]),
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
                "options": {
                    "flux_limit": 0.001,
                    "allow_full_catalog": True,
                    "vizier_host": VIZIER_HOST,
                    **stated("mals_dr2"),
                    "row_selection": former_selection("mals_dr2"),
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


# ---------------------------------------------------------------------------
# Row 74: the coverage noise ratio is settable, and flux far from the
# pointing centre is reported
# ---------------------------------------------------------------------------


def test_a_stated_coverage_noise_ratio_decides_the_claim(fake_vizier):
    """The pair of ``test_the_claim_noise_ratio_is_5`` whose noise ratio lies
    between 5 and 6: NOISY_LONE does not claim at the starting value, and does
    at a stated ratio of 6; the ratio used is in the notes. The parent had no
    ``coverage_noise_ratio`` and raised on it."""
    own, ratio = _pointing_with_ratio(5.0, 6.0)
    assert 5.0 < ratio < 6.0
    ra0, dec0 = _name_centre_deg(NOISY_LONE)
    table = _dr2_rows([own, own, own], [80.0, 80.0, 80.0], [0.0, 100.0, 200.0])
    table["RAJ2000"] = np.full(3, ra0)
    table["DEJ2000"] = dec0 + (1800.0 + np.array([0.0, 100.0, 200.0])) / 3600.0
    unclaimed = _load_synthetic(table, fake_vizier)
    claimed = _load_synthetic(table, fake_vizier, coverage_noise_ratio=6.0)
    assert unclaimed.n_point_sources == 3
    assert claimed.n_point_sources == 0
    assert "coverage_noise_ratio=5" in unclaimed.provenance.notes
    assert "coverage_noise_ratio=6" in claimed.provenance.notes


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True])
def test_a_coverage_noise_ratio_that_is_not_a_positive_number_is_refused(
    fake_vizier, bad
):
    table = _dr2_rows([LONE], [10.0], [0.0])
    with pytest.raises(ValueError, match="coverage_noise_ratio must be"):
        _load_synthetic(table, fake_vizier, coverage_noise_ratio=bad)


def test_a_coverage_noise_ratio_for_another_catalogue_is_refused():
    with pytest.raises(ValueError, match="coverage_noise_ratio applies only"):
        vizier_core._load_from_vizier_catalog(
            "nvss",
            0.01,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            coverage_noise_ratio=3.0,
            **stated("nvss"),
        )


def test_the_flux_beyond_66_arcmin_is_reported(fake_vizier, caplog):
    """Four rows of one pointing at DistPtg 10, 70, 80 and exactly 66 arcmin
    (10, 20, 30, 40 mJy): the two beyond 66 arcmin hold 0.05 of 0.1 Jy, which
    the notes and a warning report (Wagenveld et al. 2024, Sect. 4.1: fluxes
    read high there). The parent reported nothing."""
    from fractions import Fraction

    table = _dr2_rows([LONE] * 4, [10.0, 70.0, 80.0, 66.0], [0.0, 100.0, 200.0, 300.0])
    flux_mjy = [Fraction(10), Fraction(20), Fraction(30), Fraction(40)]
    beyond = [d > 66 for d in (10, 70, 80, 66)]
    flux_beyond = float(
        sum(f for f, b in zip(flux_mjy, beyond, strict=True) if b) / 1000
    )
    flux_total = float(sum(flux_mjy) / 1000)
    sky = _load_synthetic(table, fake_vizier)
    assert sky.n_point_sources == 4
    report = (
        f"{flux_beyond:.6g} Jy of {flux_total:.6g} Jy (2 of 4 rows) loaded beyond "
        "66 arcmin of the pointing centre (DistPtg), where fluxes read high, "
        "outside the 1.1 deg the paper's own sample keeps (Wagenveld et al. "
        "2024, Sect. 4.1)"
    )
    assert report.startswith("0.05 Jy of 0.1 Jy")
    # After the settings, the selection report (row 75), then this one.
    assert sky.provenance.notes.split("; ")[2] == report
    assert any(report in r.getMessage() for r in caplog.records)


def test_peak_loads_fluxp_printed_with_more_digits_than_a_double_holds(fake_vizier):
    """VizieR declares ``FluxP`` ``F24.18`` and prints each value to 18
    decimals (20 significant digits from 10 mJy/beam up). The parent refused
    every such answer; each row now loads the double nearest the printed
    value in Jy."""
    from decimal import Decimal

    texts = ["15.378602823979997893", "7.044767934739999404", "0.092874542340000005"]
    table = _dr2_rows([LONE] * 3, [10.0] * 3, [0.0, 300.0, 600.0])
    table["FluxP"] = np.array([float(t) for t in texts])
    table["FluxP"].meta["precision"] = "18"
    fake_vizier(table)
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        allow_full_catalog=True,
        precision=PRECISION,
        row_selection=former_selection("mals_dr2"),
        vizier_host=VIZIER_HOST,
        **(stated("mals_dr2") | {"flux_quantity": "peak"}),
    )
    order = np.argsort(np.asarray(sky.point.dec_rad))
    assert np.asarray(sky.point.flux)[order].tolist() == [
        float(Decimal(t) / 1000) for t in texts
    ]
    assert "flux_quantity=peak (FluxP)" in sky.provenance.notes
