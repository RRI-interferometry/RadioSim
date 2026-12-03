"""Region loads ask the server for a region that contains the request.

D30 item 1 (queue row 80): a VizieR or RACS load with a region asks the server
for a region guaranteed to contain the requested one, and RadioSim's exact trim
alone decides membership. Every oracle here is independent of the code under
test: exact rational arithmetic on the printed coordinates, a haversine
distance written out below, and SQLite evaluating the TAP query text.
"""

from __future__ import annotations

import math
import re
import sqlite3
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import requests
from astropy.config.paths import set_temp_cache
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.loaders.vizier import racs as racs_module
from radiosim.core.sky.loaders.vizier.point_catalogs import load_nvss
from radiosim.core.sky.loaders.vizier.racs import load_racs
from radiosim.core.sky.operations.region import SkyRegion
from tests.fixtures.vizier_region_answers import answer_bytes, capture_log
from tests.support.catalogue_conventions import stated

VIZIER_HOST = "vizier.cfa.harvard.edu"
# One arcminute: the margin every server query adds around the region
# (``radiosim.core.sky.support.server_region.PAD_DEG``, checked
# equal below). Stated here so that the load tests run on a tree without it.
PAD_DEG = 1.0 / 60.0
DEG = math.pi / 180.0


def _separation_deg(ra1, dec1, ra2, dec2):
    """Great-circle distance by the haversine formula, inputs in degrees."""
    ra1, dec1, ra2, dec2 = (
        np.asarray(x, dtype=np.float64) * DEG for x in (ra1, dec1, ra2, dec2)
    )
    h = (
        np.sin((dec2 - dec1) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    )
    return 2 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))) / DEG


def _in_coordinate_box(ra, dec, ra0, dec0, width, height):
    """Declination within height/2 of the centre and wrapped right-ascension
    offset within width/2 (the box RadioSim documents)."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    offset = np.abs(((ra - ra0 + 180.0) % 360.0) - 180.0)
    return (np.abs(dec - dec0) <= height / 2) & (offset <= width / 2)


def _range(ra0, dec0, width, height):
    """The coordinate range of right ascension ``ra0 +/- width / 2`` (every
    right ascension from 360 deg on) and declination ``dec0 +/- height / 2``
    cut at the poles: the region the retired box with these numbers selected.
    """
    if width >= 360.0:
        lo, hi = 0.0, 360.0
    else:
        lo = (ra0 - width / 2) % 360.0
        hi = (ra0 + width / 2) % 360.0 or 360.0
    return SkyRegion.coordinate_range(
        lo, hi, max(dec0 - height / 2, -90.0), min(dec0 + height / 2, 90.0)
    )


def _box_points(ra0, dec0, width, height, n=721):
    """The edges of a coordinate box and a grid over it, in degrees."""
    d_lo, d_hi = max(dec0 - height / 2, -90.0), min(dec0 + height / 2, 90.0)
    t = np.linspace(-width / 2, width / 2, n)
    d = np.linspace(d_lo, d_hi, n)
    grid_ra, grid_dec = np.meshgrid(t[::12], d[::12])
    ra = np.concatenate(
        [t, t, np.full(n, -width / 2), np.full(n, width / 2), grid_ra.ravel()]
    )
    dec = np.concatenate([np.full(n, d_lo), np.full(n, d_hi), d, d, grid_dec.ravel()])
    return ra0 + ra, dec


# =========================================================================
# VizieR: a coordinate range is sent as a cone that contains it (recorded live)
# =========================================================================

NVSS_BOX = (45.0, 70.0, 20.0, 2.0)


def _sexagesimal_deg(text: str, *, hours: bool) -> Fraction:
    """A printed ``dd mm ss.s`` or ``hh mm ss.ss`` value as an exact rational."""
    sign = -1 if text.strip().startswith("-") else 1
    a, b, c = text.strip().lstrip("+-").split()
    value = Fraction(a) + Fraction(b) / 60 + Fraction(c) / 3600
    return sign * value * (15 if hours else 1)


def _printed_rows(content: bytes) -> list[tuple[Fraction, Fraction, Fraction]]:
    """(RA deg, Dec deg, S1.4 mJy) of every row, exactly as printed."""
    rows = []
    for row in re.findall(rb"<TR>(.*?)</TR>", content, flags=re.S):
        cells = re.findall(rb"<TD>([^<]*)</TD>", row)
        rows.append(
            (
                _sexagesimal_deg(cells[0].decode(), hours=True),
                _sexagesimal_deg(cells[1].decode(), hours=False),
                Fraction(cells[2].decode()),
            )
        )
    return rows


def _in_box_exact(ra: Fraction, dec: Fraction) -> bool:
    ra0, dec0, width, height = (Fraction(x) for x in NVSS_BOX)
    return abs(dec - dec0) <= height / 2 and abs(ra - ra0) <= width / 2


@pytest.fixture
def recorded_vizier(monkeypatch, tmp_path):
    """Serve each recorded answer to its own recorded request, and nothing else."""
    answers = {
        entry["data"]: (entry["status"], answer_bytes(name))
        for name, entry in capture_log().items()
    }
    sent: list[str] = []

    def request(self, method, url, **kwargs):
        assert url == f"https://{VIZIER_HOST}/viz-bin/votable"
        data = kwargs["data"]
        sent.append(data)
        assert data in answers, f"no recorded answer for request {data!r}"
        status, content = answers[data]
        response = requests.Response()
        response.status_code = status
        response._content = content
        response.request = requests.PreparedRequest()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
    with set_temp_cache(tmp_path):
        yield sent


def test_a_box_load_keeps_every_row_the_box_holds(recorded_vizier):
    """NVSS at or above 20 mJy in a 20 x 2 deg box at declination +70.

    The oracle reads the recorded cone answer's printed positions and fluxes
    as exact rationals and keeps the rows in the coordinate box. VizieR's own
    box answer (the parent's request) lacks 9 of those 134 rows, all near the
    box's northern edge, so a load through it loses them.
    """
    sky = load_nvss(
        0.02,
        precision=PrecisionConfig.standard(),
        vizier_host=VIZIER_HOST,
        region=_range(*NVSS_BOX),
        **stated("nvss"),
    )
    expected = [
        (ra, dec)
        for ra, dec, flux in _printed_rows(answer_bytes("nvss_cone_query"))
        if flux >= 20 and _in_box_exact(ra, dec)
    ]
    point = sky.point
    assert point is not None
    loaded_ra = np.degrees(np.asarray(point.ra_rad, dtype=np.float64))
    loaded_dec = np.degrees(np.asarray(point.dec_rad, dtype=np.float64))
    assert len(expected) == 134
    missing = [
        (float(ra), float(dec))
        for ra, dec in expected
        if not np.any(
            _separation_deg(float(ra), float(dec), loaded_ra, loaded_dec) < 1e-9
        )
    ]
    assert missing == [], f"{len(missing)} rows in the box were not loaded"
    assert point.n_sources == len(expected)


def test_a_box_is_sent_as_a_cone_that_contains_it(recorded_vizier):
    """The request names a cone (``-c.rd``), never VizieR's box (``-c.bd``), and
    its radius exceeds the largest distance from the centre to the box (a
    sampled haversine maximum) by the pad."""
    load_nvss(
        0.02,
        precision=PrecisionConfig.standard(),
        vizier_host=VIZIER_HOST,
        region=_range(*NVSS_BOX),
        **stated("nvss"),
    )
    (data,) = recorded_vizier
    assert "\n-c.b" not in data
    radius = float(re.search(r"\n-c\.rd=([0-9.eE+-]+)\n", data).group(1))
    ra, dec = _box_points(*NVSS_BOX)
    farthest = float(_separation_deg(NVSS_BOX[0], NVSS_BOX[1], ra, dec).max())
    assert radius >= farthest + PAD_DEG - 1e-9
    assert radius <= farthest + PAD_DEG + 1e-6


def test_the_recorded_box_answer_lacks_rows_of_the_box():
    """The fixture itself: rows of the coordinate box that VizieR's own box left
    out (the defect), all of them in the cone answer."""
    box_answer = {
        (ra, dec)
        for ra, dec, f in _printed_rows(answer_bytes("nvss_box_query"))
        if f >= 20
    }
    cone_answer = {
        (ra, dec)
        for ra, dec, f in _printed_rows(answer_bytes("nvss_cone_query"))
        if f >= 20
    }
    in_box = {p for p in cone_answer if _in_box_exact(*p)}
    assert {p for p in box_answer if _in_box_exact(*p)} <= in_box
    lost = in_box - box_answer
    assert len(lost) == 9
    # Each lost row lies within 0.2 deg of the northern edge (declination 71).
    assert all(71 - dec < Fraction(1, 5) for _ra, dec in lost)


# =========================================================================
# RACS: plain coordinate ranges, evaluated by SQLite
# =========================================================================


def _gnomonic_box_contains(ra, dec, ra0, dec0, width, height):
    """A box with great-circle sides: gnomonic coordinates about the centre
    within tan(width/2) and tan(height/2). It stands for a server whose BOX is
    not a coordinate range."""
    a, d, a0, d0 = (x * DEG for x in (ra, dec, ra0, dec0))
    cos_c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(a - a0)
    if cos_c <= 0:
        return False
    xi = math.cos(d) * math.sin(a - a0) / cos_c
    eta = (
        math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(a - a0)
    ) / cos_c
    return abs(xi) <= math.tan(width / 2 * DEG) and abs(eta) <= math.tan(
        height / 2 * DEG
    )


class _SqliteTap:
    """A TAP service answering a query by running its text in SQLite.

    ADQL geometry (``POINT``, ``CONTAINS``, ``CIRCLE``, ``BOX``) is defined as
    SQL functions: ``CIRCLE`` by great-circle distance, ``BOX`` with
    great-circle sides (:func:`_gnomonic_box_contains`).
    """

    queries: list[str] = []

    def __init__(self, table: dict[str, np.ndarray]) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.create_function("POINT", 3, lambda _f, ra, dec: f"{ra!r} {dec!r}")
        self.db.create_function(
            "BOX", 5, lambda _f, ra, dec, w, h: f"B {ra!r} {dec!r} {w!r} {h!r}"
        )
        self.db.create_function(
            "CIRCLE", 4, lambda _f, ra, dec, r: f"C {ra!r} {dec!r} {r!r}"
        )
        self.db.create_function("CONTAINS", 2, self._contains)
        self.columns = list(table)
        self.db.execute(
            f"CREATE TABLE src ({', '.join(c + ' REAL' for c in self.columns)})"
        )
        self.db.executemany(
            f"INSERT INTO src VALUES ({', '.join('?' for _ in self.columns)})",
            list(zip(*(table[c].tolist() for c in self.columns), strict=True)),
        )

    @staticmethod
    def _contains(point: str, shape: str) -> int:
        ra, dec = (float(x) for x in point.split())
        kind, *values = shape.split()
        v = [float(x) for x in values]
        if kind == "C":
            return int(float(_separation_deg(ra, dec, v[0], v[1])) <= v[2])
        return int(_gnomonic_box_contains(ra, dec, *v))

    def run(self, adql: str) -> Table:
        type(self).queries.append(adql)
        match = re.fullmatch(r"SELECT TOP (\d+) (.*?) FROM \S+ (WHERE .*)", adql)
        assert match, adql
        sql = (
            f"SELECT {match.group(2)} FROM src {match.group(3)} LIMIT {match.group(1)}"
        )
        rows = self.db.execute(sql).fetchall()
        names = [c.strip() for c in match.group(2).split(",")]
        return Table(rows=rows or None, names=names, dtype=[float] * len(names))


def _synthetic_racs_table(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Rows spread over the sky below declination +30, plus dense rows near
    right ascension 0 and the south pole."""
    ra = np.concatenate(
        [
            rng.uniform(0, 360, 60000),
            rng.uniform(0, 4, 4000),
            rng.uniform(356, 360, 4000),
            rng.uniform(0, 360, 4000),
        ]
    )
    sin_dec = np.concatenate(
        [
            rng.uniform(-1, math.sin(30 * DEG), 60000),
            rng.uniform(math.sin(-60 * DEG), math.sin(-40 * DEG), 8000),
            rng.uniform(-1, math.sin(-87 * DEG), 4000),
        ]
    )
    return {
        "ra": ra,
        "dec": np.degrees(np.arcsin(sin_dec)),
        "peak_flux": np.full(ra.size, 100.0),
    }


@pytest.fixture
def sqlite_casda(monkeypatch):
    table = _synthetic_racs_table(np.random.default_rng(20261203))
    tap = _SqliteTap(table)
    _SqliteTap.queries = []

    class _Job:
        def __init__(self, adql: str) -> None:
            self.adql = adql

        def get_results(self) -> Table:
            return tap.run(self.adql)

    class _TapPlus:
        def __init__(self, url: str) -> None:
            self.url = url

        def launch_job(self, adql: str) -> _Job:
            return _Job(adql)

    monkeypatch.setattr(racs_module, "TapPlus", _TapPlus)
    monkeypatch.setattr(racs_module, "require_service", lambda *_a, **_k: None)
    return table


RACS_REGIONS = [
    ("box crossing RA 0", ("box", (0.0, -50.0, 20.0, 2.0))),
    ("box crossing RA 0, centre below 360", ("box", (359.0, -45.0, 6.0, 4.0))),
    ("wide box", ("box", (100.0, -50.0, 40.0, 4.0))),
    ("box at the pole", ("box", (0.0, -89.0, 360.0, 2.0))),
    ("cone crossing RA 0", ("cone", (359.5, -50.0, 2.0))),
    ("cone holding the south pole", ("cone", (10.0, -88.5, 2.0))),
    (
        "union of a box and a cone apart",
        ("union", (("box", (2.0, -55.0, 3.0, 2.0)), ("cone", (250.0, -20.0, 2.0)))),
    ),
    (
        "union of a cone crossing RA 0 and a box",
        ("union", (("cone", (359.5, -50.0, 1.5)), ("box", (2.0, -45.0, 3.0, 2.0)))),
    ),
]


def _racs_case(
    kind: str, values: Any, ra: np.ndarray, dec: np.ndarray
) -> tuple[SkyRegion, np.ndarray]:
    """The region of a ``RACS_REGIONS`` entry and the oracle's mask of rows."""
    want: np.ndarray
    if kind == "union":
        members = [_racs_case(str(k), v, ra, dec) for k, v in values]
        want = np.logical_or.reduce([m for _r, m in members])
        return SkyRegion.union([r for r, _m in members]), want
    if kind == "box":
        want = _in_coordinate_box(ra, dec, *values)
        return _range(*values), want
    want = _separation_deg(values[0], values[1], ra, dec) <= values[2]
    return SkyRegion.sky_circle(*values), want


@pytest.mark.parametrize(
    ("label", "spec"), RACS_REGIONS, ids=[r[0] for r in RACS_REGIONS]
)
def test_a_racs_region_load_keeps_every_row_the_region_holds(sqlite_casda, label, spec):
    """The load equals the oracle's rows, and the query holds no ADQL geometry.

    The parent sent ``CONTAINS(POINT(...), BOX(...))`` or ``CIRCLE(...)``, so
    its loads followed the server's shapes. The counts here describe this
    test's model server, whose ``BOX`` has great-circle sides: against it the
    parent's box loads lose 10, 3, 27 and 1,814 rows (the four boxes in
    order), and its cone loads, against an exact ``CIRCLE``, lose none and fail
    on the geometry check alone. CASDA's own ``BOX`` is not that shape: it
    matched the coordinate box in 6 of 7 live boxes (review of fix 50,
    2026-12-03). The two unions hold parts that share no row, so joining the
    parts' ranges with ``AND`` instead of ``OR`` loads nothing.
    """
    kind, values = spec
    table = sqlite_casda
    ra, dec = table["ra"], table["dec"]
    region, want = _racs_case(kind, values, ra, dec)
    # RACS-Mid: one TAP table per kind, so the load makes one query.
    sky = load_racs(
        "mid",
        0.05,
        precision=PrecisionConfig.standard(),
        region=region,
        **stated("racs_mid"),
    )
    (adql,) = _SqliteTap.queries
    point = sky.point
    got_ra = (
        np.degrees(np.asarray(point.ra_rad, dtype=np.float64)) if point else np.zeros(0)
    )
    got_dec = (
        np.degrees(np.asarray(point.dec_rad, dtype=np.float64))
        if point
        else np.zeros(0)
    )
    assert int(want.sum()) > 50
    missing = [
        (float(a), float(d))
        for a, d in zip(ra[want], dec[want], strict=True)
        if not np.any(_separation_deg(a, d, got_ra, got_dec) < 1e-9)
    ]
    assert missing == [], f"{len(missing)} rows of the {label} were not loaded"
    assert got_ra.size == int(want.sum())
    assert not re.search(r"\b(CONTAINS|BOX|CIRCLE|POINT|POLYGON)\s*\(", adql)


# =========================================================================
# The geometry, against brute force
# =========================================================================


def _random_boxes(rng, n):
    for _ in range(n):
        yield (
            float(rng.uniform(0, 360)),
            float(rng.uniform(-90, 90)),
            float(rng.choice([rng.uniform(0.01, 5), rng.uniform(5, 360), 360.0])),
            float(rng.choice([rng.uniform(0.01, 5), rng.uniform(5, 180)])),
        )


def test_the_pad_is_one_arcminute():
    from radiosim.core.sky.support.server_region import SERVER_QUERY_PAD_DEG

    assert SERVER_QUERY_PAD_DEG == PAD_DEG


def test_the_enclosing_cone_of_a_box_is_its_farthest_point_plus_the_pad():
    """600 random boxes (narrow, wide, whole-circle, polar): the cone radius is
    the sampled maximum distance from the centre plus the pad, within the
    sampling resolution, or 180 deg when that reaches the whole sky."""
    from radiosim.core.sky.support.server_region import enclosing_cone

    rng = np.random.default_rng(80)
    for ra0, dec0, width, height in _random_boxes(rng, 600):
        region = _range(ra0, dec0, width, height)
        cone = enclosing_cone(region)
        if region.ra_span_deg < 360.0 or abs(region.dec_min_deg) < 90 > abs(
            region.dec_max_deg
        ):
            # Centred at the range's mid right ascension and mid declination.
            mid_dec = (region.dec_min_deg + region.dec_max_deg) / 2
            assert cone.dec_deg == pytest.approx(mid_dec, abs=1e-12)
        ra, dec = _box_points(ra0, dec0, width, height)
        farthest = float(_separation_deg(cone.ra_deg, cone.dec_deg, ra, dec).max())
        if cone.radius_deg == 180.0:
            # The whole sky: the region holds a point at or within the pad of
            # 180 deg from the centre, here the centre's antipode itself (the
            # grid may not sample it).
            antipode_ra, antipode_dec = (cone.ra_deg + 180.0) % 360.0, -cone.dec_deg
            assert _in_coordinate_box(
                antipode_ra, antipode_dec, ra0, dec0, width, height
            ) or (farthest + PAD_DEG >= 180.0 - 0.6)
            continue
        assert cone.radius_deg - PAD_DEG >= farthest - 1e-9
        # The grid spacing bounds how far the sampled maximum can fall short.
        assert cone.radius_deg - PAD_DEG <= farthest + 0.6


def test_the_enclosing_cone_of_a_cone_adds_the_pad():
    from radiosim.core.sky.support.server_region import enclosing_cone

    for radius in (0.001, 1.0, 45.0, 179.99, 180.0):
        cone = enclosing_cone(SkyRegion.sky_circle(12.5, -30.0, radius))
        assert cone.radius_deg == min(radius + PAD_DEG, 180.0)


def _inside_bounds(bounds, ra, dec):
    ra = np.mod(ra, 360.0)
    ok = (dec >= bounds.dec_min_deg) & (dec <= bounds.dec_max_deg)
    if bounds.ra_ranges is None:
        return ok
    in_ra = np.zeros(ra.shape, dtype=bool)
    for lo, hi in bounds.ra_ranges:
        in_ra |= (ra >= lo) & (ra <= hi)
    return ok & in_ra


def test_coordinate_bounds_hold_every_point_of_a_box():
    from radiosim.core.sky.support.server_region import coordinate_bounds

    rng = np.random.default_rng(81)
    for ra0, dec0, width, height in _random_boxes(rng, 400):
        bounds = coordinate_bounds(_range(ra0, dec0, width, height))
        ra, dec = _box_points(ra0, dec0, width, height, n=181)
        assert np.all(_inside_bounds(bounds, ra, dec)), (ra0, dec0, width, height)
        for lo, hi in bounds.ra_ranges or ():
            assert 0.0 <= lo <= hi <= 360.0


def test_coordinate_bounds_hold_every_point_of_a_cone_and_the_pad():
    """Points at distance up to radius + 0.999 pad from random centres (built by
    rotating a polar cap, then checked by haversine) all fall in the bounds."""
    from radiosim.core.sky.support.server_region import coordinate_bounds

    rng = np.random.default_rng(82)
    for _ in range(400):
        ra0, dec0 = float(rng.uniform(0, 360)), float(rng.uniform(-90, 90))
        radius = float(rng.choice([rng.uniform(0.001, 3), rng.uniform(3, 179)]))
        reach = min(radius + 0.999 * PAD_DEG, 180.0) * DEG
        theta = np.concatenate(
            [np.arccos(rng.uniform(math.cos(reach), 1, 500)), np.full(360, reach)]
        )
        phi = np.concatenate(
            [rng.uniform(0, 2 * math.pi, 500), np.linspace(0, 2 * math.pi, 360)]
        )
        x, y, z = (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        )
        tilt = math.pi / 2 - dec0 * DEG
        x1, z1 = (
            math.cos(tilt) * x + math.sin(tilt) * z,
            -math.sin(tilt) * x + math.cos(tilt) * z,
        )
        spin = ra0 * DEG
        x2, y2 = (
            math.cos(spin) * x1 - math.sin(spin) * y,
            math.sin(spin) * x1 + math.cos(spin) * y,
        )
        ra = np.degrees(np.arctan2(y2, x2)) % 360.0
        dec = np.degrees(np.arcsin(np.clip(z1, -1.0, 1.0)))
        assert np.allclose(
            _separation_deg(ra0, dec0, ra, dec), np.degrees(theta), atol=1e-8
        )
        bounds = coordinate_bounds(SkyRegion.sky_circle(ra0, dec0, radius))
        assert np.all(_inside_bounds(bounds, ra, dec)), (ra0, dec0, radius)
