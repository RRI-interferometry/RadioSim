"""The VizieR loaders' flux cut: which rows a flux limit selects, and what the
server is sent.

The definition tested here: a row loads exactly when its loaded flux, the
double nearest the printed value in Jy, is at or above the limit. The server's
constraint must never exclude such a row and must be a token VizieR accepts on
the column (an integer for WENSS's ``int32`` ``Sint``); rows it returns below
the limit are dropped by the loader without tripping the rule that raises when
every returned row fails the row rules.

Expected tokens are written out by hand or follow from the definition with
``fractions`` arithmetic, and a float token is held to what it must do under
several models of the server's comparison; expected rows are read from the
captured answers' text (``tests/fixtures/flux_cut``, recorded from the CfA
mirror). Before the flux-cut fix the loader sent ``>={flux_limit / factor}``.

Module-level imports name only symbols that predate the fix, so this file can
also run against an earlier commit as the control.
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from collections.abc import Callable
from decimal import (
    ROUND_HALF_DOWN,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    Decimal,
    localcontext,
)
from fractions import Fraction

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table
from astropy.utils.metadata import MergeConflictWarning
from astroquery.vizier.core import VizierClass

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS
from tests.fixtures.flux_cut_answers import (
    CASES,
    answer_bytes,
    capture_log,
    unrecognisable_token_answer,
)
from tests.fixtures.vizier_answers import field_attributes
from tests.support.catalogue_conventions import (
    expected_notes,
    former_flux,
    former_selection,
    stated,
    without_index_report,
)

# The VizieR host every load of this file states (no request leaves the
# test process: the client is replaced).
VIZIER_HOST = "vizier.example.invalid"

PRECISION = PrecisionConfig.double()
MAX_TOKEN = ">=1000000000000000"


# ---------------------------------------------------------------------------
# The token, worked out independently
# ---------------------------------------------------------------------------


def _loaded_jy(value: Fraction, exponent: int) -> float:
    """The loaded flux of a row printed ``value``: the nearest double in Jy."""
    return float(value * Fraction(10) ** exponent)


def _expected_integer_token(limit: float, exponent: int) -> str | None:
    """The least integer whose loaded flux is at or above ``limit``, found by
    bisection on the definition, or the documented bounds."""
    in_unit = Fraction(limit) / Fraction(10) ** exponent
    if in_unit > 10**15:
        return MAX_TOKEN
    if in_unit < -(10**15):
        return None
    low, high = -(10**15) - 1, 10**15 + 1  # low fails, high passes
    while high - low > 1:
        middle = (low + high) // 2
        if _loaded_jy(Fraction(middle), exponent) >= limit:
            high = middle
        else:
            low = middle
    return f">={high}"


# How a server may compare a printed value with the number it was sent: as they
# stand, after rounding the cut to the column's decimals (CfA and IDIA; a tie
# goes either way), or both in single precision.
SERVER_MODELS: dict[str, Callable[[Decimal, Decimal, int], bool]] = {
    "exact": lambda value, cut, places: value >= cut,
    "half-even": lambda value, cut, places: value
    >= _rounded(cut, places, ROUND_HALF_EVEN),
    "half-up": lambda value, cut, places: value >= _rounded(cut, places, ROUND_HALF_UP),
    "half-down": lambda value, cut, places: value
    >= _rounded(cut, places, ROUND_HALF_DOWN),
    "float32": lambda value, cut, places: np.float32(value) >= np.float32(cut),
}


def _rounded(cut: Decimal, places: int, rounding: str) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        return cut.quantize(Decimal(1).scaleb(-places), rounding=rounding)


def _lowest_qualifying(limit: float, exponent: int, places: int) -> Fraction:
    """The least number of ``places`` decimals whose loaded flux is at or above
    ``limit`` (found from just below the limit upwards)."""
    step = Fraction(1, 10**places)
    n = math.floor(Fraction(limit) / Fraction(10) ** exponent / step) - 1
    while _loaded_jy(n * step, exponent) < limit:
        n += 1
    return n * step


# ---------------------------------------------------------------------------
# A fake VizieR that records the request and stops
# ---------------------------------------------------------------------------


class _Sent(Exception):
    """Raised by the recording fake once it has the request."""


class _RecordingVizier:
    filters: list[dict[str, str]] = []

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def get_catalogs(self, catalog):
        _RecordingVizier.filters.append(dict(self.column_filters))
        raise _Sent

    def query_region(self, center, **kwargs):
        return self.get_catalogs(kwargs["catalog"])


@pytest.fixture
def recording(monkeypatch):
    _RecordingVizier.filters = []
    monkeypatch.setattr(vizier_core, "Vizier", _RecordingVizier)
    monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
    return _RecordingVizier


def _sent_flux_constraint(key: str, limit: float) -> str | None:
    """The flux constraint the fetch sends for ``key`` at ``limit`` Jy."""
    info = VIZIER_POINT_CATALOGS[key]
    _RecordingVizier.filters = []
    with pytest.raises(RuntimeError) as raised:
        vizier_core._fetch_vizier_catalog(
            catalog_key=key,
            info=info,
            flux=former_flux(key),
            flux_limit=limit,
            region=None,
            max_rows=1,
            allow_full_catalog=False,
            row_rules=(),
            repeats=None,
            vizier_host=VIZIER_HOST,
        )
    assert isinstance(raised.value.__cause__, _Sent)
    (filters,) = _RecordingVizier.filters
    return filters.get(former_flux(key).column)


# ---------------------------------------------------------------------------
# 1. The token table, by hand
# ---------------------------------------------------------------------------

# WENSS Sint (int32 mJy): the least integer whose loaded flux reaches the
# limit. 0.043 Jy: 43 mJy loads as 0.043 and 42 mJy is below; 0.0425 Jy: 43;
# 0.1 + 0.2 = 0.30000000000000004 Jy: 300 mJy loads as 0.3, below it, so 301;
# 1/3 Jy: 334.
# NVSS S1.4 (float mJy) and GLEAM Fpwide (float Jy): q = limit in the column's
# unit, q - |q| / 2**21, rounded down to 9 decimals. 1 mJy is q = 1 (and 2e-17):
# 1 - 1/2097152 = 0.999999523162841796875; 2.5 mJy: 2.5 - 0.00000119209...;
# 1 Jy on NVSS: 1000 * (1 - 2**-21) = 999.999523162841796875; 1e6 Jy:
# 1e9 * (1 - 2**-21) = 999999523.162841796875;
# -5 mJy is q = -5 (less 1e-16): -5.0000023841857... rounds down to -5.000002385;
# 0.1 + 0.2 on NVSS: 300.00000000000004 - 0.00014305114746... = 299.99985694...;
# 1e-12 Jy is 9.99999999999999959e-10 mJy, lowered below 1e-9: 0.
TOKEN_TABLE: list[tuple[float, str | None, str | None, str | None]] = [
    # (limit in Jy, WENSS Sint, NVSS S1.4, GLEAM Fpwide)
    (0.0, ">=0", ">=0", ">=0"),
    (0.001, ">=1", ">=0.999999523", ">=0.000999999"),
    (0.0025, ">=3", ">=2.499998807", ">=0.002499998"),
    (0.043, ">=43", ">=42.999979496", ">=0.042999979"),
    (0.0425, ">=43", ">=42.499979734", ">=0.042499979"),
    (0.1, ">=100", ">=99.999952316", ">=0.099999952"),
    (1.0, ">=1000", ">=999.999523162", ">=0.999999523"),
    (4.001, ">=4001", ">=4000.998092174", ">=4.000998092"),
    (0.1 + 0.2, ">=301", ">=299.999856948", ">=0.299999856"),
    (1 / 3, ">=334", ">=333.333174387", ">=0.333333174"),
    (-0.005, ">=-5", ">=-5.000002385", ">=-0.005000003"),
    (5e-324, ">=1", ">=0", ">=0"),
    (1e-12, ">=1", ">=0", ">=0"),
    (1e6, ">=1000000000", ">=999999523.162841796", ">=999999.523162841"),
    (1e300, MAX_TOKEN, MAX_TOKEN, MAX_TOKEN),
    (-1e300, None, None, None),
]


@pytest.mark.parametrize(
    ("limit", "wenss", "nvss", "gleam"),
    TOKEN_TABLE,
    ids=[repr(r[0]) for r in TOKEN_TABLE],
)
def test_token_table(recording, limit, wenss, nvss, gleam):
    assert _sent_flux_constraint("wenss", limit) == wenss
    assert _sent_flux_constraint("nvss", limit) == nvss
    assert _sent_flux_constraint("gleam_egc", limit) == gleam


def test_the_hand_table_agrees_with_the_definition():
    """The hand-written integer tokens are those the definition gives."""
    for limit, wenss, _nvss, _gleam in TOKEN_TABLE:
        assert _expected_integer_token(limit, -3) == wenss, limit


# ---------------------------------------------------------------------------
# 2. The token grid, by the definition
# ---------------------------------------------------------------------------


def _grid() -> list[float]:
    whole_mjy = [k / 1000 for k in range(1, 20001)]
    fractional_mjy = [k / 10000 for k in range(1, 20001) if k % 10]
    small = [5e-324, 2.2250738585072014e-308, 1e-300, 1e-12, 1e-9, 4.9e-10, 1e-6]
    large = [1e6, 999999999.999, 1e12, 1e15, 1.0000000000000002e15, 1e18, 1e300]
    large.append(1.7976931348623157e308)
    # Floats a user may type or compute that are not the decimal they print.
    inexact = [0.1 + 0.2, 1 / 3, 2 / 3, 0.07, 1.1, 0.3, 4.35, 123.456, math.pi / 100]
    positive = whole_mjy + fractional_mjy + small + large + inexact
    return [0.0, -0.0, *positive, *(-x for x in small + large + inexact + [0.043])]


def test_integer_token_grid(recording):
    wrong = [
        (limit, sent, want)
        for limit in _grid()
        if (sent := _sent_flux_constraint("wenss", limit))
        != (want := _expected_integer_token(limit, -3))
    ]
    assert wrong == [], f"{len(wrong)} wrong token(s), e.g. {wrong[:5]}"


@pytest.mark.parametrize(
    ("key", "exponent", "places"),
    [("nvss", -3, 1), ("lotss_dr2", -3, 3), ("vlssr", 0, 2), ("gleam_egc", 0, 6)],
)
def test_no_server_model_loses_a_row_a_float_token_must_keep(
    recording, key, exponent, places
):
    """The least printed value that loads passes the token sent, however the
    server compares; whatever it lets through below the limit lies within a
    part in 2**20 of it, 2e-9, and half a printed unit when it rounds."""
    lost, loose = [], []
    for limit in _grid():
        if abs(limit) > 1e6:
            continue
        token = _sent_flux_constraint(key, limit)
        assert token is not None
        cut = Decimal(token[2:])
        lowest = _lowest_qualifying(limit, exponent, places)
        value = Decimal(lowest.numerator) / Decimal(lowest.denominator)
        lost += [
            (limit, token, model)
            for model, keeps in SERVER_MODELS.items()
            if not keeps(value, cut, places)
        ]
        in_unit = Fraction(limit) / Fraction(10) ** exponent
        if Fraction(cut) < in_unit - abs(in_unit) / 2**20 - Fraction(2, 10**9):
            loose.append((limit, token))
    assert lost == [], f"{len(lost)} lost, e.g. {lost[:5]}"
    assert loose == [], f"{len(loose)} loose, e.g. {loose[:5]}"


def test_every_token_is_a_plain_number(recording):
    """No exponent, no ``inf``/``nan`` text: VizieR rejects ``>=4.3e1`` on an
    integer column and ``>=inf``/``>=nan`` everywhere (IDIA and CfA,
    2026-11-26)."""
    plain = re.compile(r">=-?\d+(\.\d+)?")
    for key in ("wenss", "nvss", "gleam_egc"):
        for limit in _grid():
            token = _sent_flux_constraint(key, limit)
            assert token is None or plain.fullmatch(token), (key, limit, token)
            if key == "wenss" and token is not None:
                # VizieR accepts ``Sint>=43`` and ``Sint>=43.0``, not ``>=42.5``.
                value = Decimal(token[2:])
                assert value == value.to_integral(), (limit, token)


@pytest.mark.parametrize("limit", [math.nan, math.inf, -math.inf])
def test_a_non_finite_limit_raises_before_any_request(recording, limit):
    with pytest.raises(ValueError, match="flux_limit must be a finite number"):
        vizier_core._load_from_vizier_catalog(
            "nvss",
            limit,
            precision=PRECISION,
            max_rows=1,
            vizier_host=VIZIER_HOST,
            **stated("nvss"),
        )
    assert recording.filters == []


# ---------------------------------------------------------------------------
# 3. Loads answered with the captured answers
# ---------------------------------------------------------------------------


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


class _Response:
    def __init__(self, content: bytes, status_code: int = 200):
        self.status_code = status_code
        self.content = content


class _CapturedVizier:
    """Stands in for ``astroquery.vizier.Vizier`` with the captured answers.

    A request is answered with the next captured answer to exactly that
    request (the parent's and this loader's requests were both captured). As
    the real server does, a ``Sint`` constraint with a fraction is answered
    with VizieR's ``Unrecognisable token`` error answer; any other request
    that was not captured fails the test."""

    answers: dict[str, list[bytes]] = {}

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(self, method, center, **kwargs) -> _Response:
        sint = self.column_filters.get("Sint")
        if sint is not None and Decimal(sint[2:]) != Decimal(sint[2:]).to_integral():
            return _Response(unrecognisable_token_answer(sint))
        request = _request(
            method, center, self.columns, self.column_filters, self.row_limit, **kwargs
        )
        queue = self.answers.get(json.dumps(request, sort_keys=True))
        assert queue, f"no captured answer for {request}"
        return _Response(queue.pop(0))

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


@pytest.fixture
def captured(monkeypatch):
    def install(case: str):
        log = capture_log()
        names = sorted(
            (name for name in log if name.split(".", 1)[0] == case),
            key=lambda name: (name.rsplit("__", 1)[0], int(name.rsplit("__", 1)[1])),
        )
        answers: dict[str, list[bytes]] = {}
        for name in names:
            key = json.dumps(log[name]["request"], sort_keys=True)
            answers.setdefault(key, []).append(answer_bytes(name))
        _CapturedVizier.answers = answers
        monkeypatch.setattr(vizier_core, "Vizier", _CapturedVizier)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)

    return install


def _load(case: str, captured):
    key, region, limit, selection = CASES[case]
    captured(case)
    return vizier_core._load_from_vizier_catalog(
        key,
        limit,
        precision=PRECISION,
        region=region,
        row_selection=selection,
        vizier_host=VIZIER_HOST,
        **stated(key),
    )


def _printed_deg(text: str, *, hours: bool) -> float:
    """A printed coordinate in degrees: decimal, or ``hh mm ss.ss`` /
    ``+dd mm ss.s`` when it has spaces."""
    if " " not in text.strip():
        return float(text)
    sign = -1.0 if text.strip().startswith("-") else 1.0
    a, b, c = (float(x) for x in text.strip().lstrip("+-").split())
    return sign * (a + b / 60 + c / 3600) * (15.0 if hours else 1.0)


def _in_cone(region: SkyRegion, ra_deg: float, dec_deg: float) -> bool:
    """Great-circle separation from the cone's centre (haversine) within its
    radius."""
    ra0, dec0 = math.radians(region.center.ra.deg), math.radians(region.center.dec.deg)
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    h = (
        math.sin((dec - dec0) / 2) ** 2
        + math.cos(dec0) * math.cos(dec) * math.sin((ra - ra0) / 2) ** 2
    )
    return 2 * math.asin(min(1.0, math.sqrt(h))) <= region.radius.rad


def _answer_rows(name: str) -> tuple[list[str], list[list[str]]]:
    """The field names and the cells of each row of one captured answer that
    lies in its case's cone. The loader asks for the cone widened by its
    one-arcminute server margin, so the answer also holds rows outside it."""
    content = answer_bytes(name).decode()
    fields = re.findall(r'<FIELD name="([^"]+)"', content)
    region = CASES[name.split(".", 1)[0]][1]
    cells = [
        re.findall(r"<TD>([^<]*)</TD>", row)
        for row in re.findall(r"<TR>(.*?)</TR>", content, flags=re.S)
    ]
    if not cells:
        return fields, []
    ra_index, dec_index = fields.index("RAJ2000"), fields.index("DEJ2000")
    inside = [
        row
        for row in cells
        if _in_cone(
            region,
            _printed_deg(row[ra_index], hours=True),
            _printed_deg(row[dec_index], hours=False),
        )
    ]
    return fields, inside


def _answer_column(name: str, column: str) -> list[str]:
    """The text of ``column`` in each row of one captured answer inside its
    case's cone (:func:`_answer_rows`)."""
    fields, rows = _answer_rows(name)
    if not rows:
        return []
    index = fields.index(column)
    return [row[index] for row in rows]


def _loaded_mjy(sky) -> list[int]:
    if sky.point is None or sky.n_point_sources == 0:
        return []
    return sorted(round(float(f) * 1000) for f in np.asarray(sky.point.flux))


@pytest.mark.parametrize(
    ("case", "limit_mjy"),
    [("wenss_43mjy", Decimal("43")), ("wenss_42p5mjy", Decimal("42.5"))],
)
def test_wenss_limits_the_parent_could_not_send_load(captured, case, limit_mjy):
    """The parent sent ``Sint>=42.99999999999999`` / ``>=42.5``, which VizieR
    rejects, and raised. Every row of the answer to ``Sint>=43`` (the
    ``sources`` rows of the 1 deg cone) is at or above the limit and loads."""
    sky = _load(case, captured)
    sint = [int(text) for text in _answer_column("wenss_43mjy.new__0", "Sint")]
    assert len(sint) == 40 and min(sint) == 43
    assert all(Decimal(s) >= limit_mjy for s in sint)
    assert _loaded_mjy(sky) == sorted(sint)


def test_wenss_4001_mjy_loads(captured):
    """The parent sent ``Sint>=4001.0000000000005`` (rejected)."""
    sky = _load("wenss_4001mjy", captured)
    sint = sorted(int(text) for text in _answer_column("wenss_4001mjy.new__0", "Sint"))
    assert sint == [4041, 6932]
    assert _loaded_mjy(sky) == sint


def test_the_fake_rejects_fractional_sint_as_the_real_server_did():
    """Every captured answer to a ``Sint`` constraint with a fraction is
    VizieR's error naming that token, and the fake's answer to the token
    reports the same errors."""
    log = capture_log()
    sint = {
        name: entry["request"]["filters"]["Sint"]
        for name, entry in log.items()
        if "Sint" in entry["request"]["filters"]
    }
    fractional = {
        name: token
        for name, token in sint.items()
        if Decimal(token[2:]) != Decimal(token[2:]).to_integral()
    }
    # The parent's whole-number token ``Sint>=383.0`` was accepted.
    assert answer_bytes("wenss_at_383.parent__0").count(b"<TR>") == 1
    assert set(fractional.values()) == {
        ">=42.99999999999999",
        ">=42.5",
        ">=4001.0000000000005",
        ">=383.00000000000006",
    }
    for name, token in fractional.items():
        content = answer_bytes(name).decode()
        assert (
            f'name="Error" value="Unrecognisable token in: &gt;{token[1:]}"' in content
        )
        assert "<TR>" not in content
        errors = re.findall(r'<INFO name="Error".*?/>', content)
        faked = unrecognisable_token_answer(token).decode()
        assert errors and re.findall(r'<INFO name="Error".*?/>', faked) == errors


def test_a_fractional_sint_constraint_raises_with_the_servers_own_words(monkeypatch):
    """A loader that sent a fraction on ``Sint`` would raise naming its token."""
    monkeypatch.setattr(vizier_core, "Vizier", _CapturedVizier)
    monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
    monkeypatch.setattr(
        vizier_core, "_vizier_flux_constraint", lambda *_a, **_k: ">=123.75"
    )
    with pytest.raises(RuntimeError, match=r"Unrecognisable token in: >=123\.75"):
        vizier_core._load_from_vizier_catalog(
            "wenss",
            0.12375,
            precision=PRECISION,
            region=CASES["wenss_43mjy"][1],
            vizier_host=VIZIER_HOST,
            **stated("wenss"),
            row_selection=former_selection("wenss"),
        )


def test_a_wenss_row_at_the_limit_loads(captured):
    sky = _load("wenss_at_383", captured)
    assert _answer_column("wenss_at_383.new__0", "Sint") == ["383"]
    assert _loaded_mjy(sky) == [383]


def test_a_wenss_limit_just_above_the_brightest_row_is_an_empty_model(captured, caplog):
    """10 arcsec on the 383 mJy source, at the double after 383 * 0.001: the
    server is asked for ``Sint>=384`` and answers no row (parent: rejected
    ``Sint>=383.00000000000006``, a raise)."""
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = _load("wenss_above_383", captured)
    assert sky.n_point_sources == 0
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "VizieR selected no row" in warned[0].getMessage()


def test_a_mals_dr2_row_at_the_limit_loads(captured):
    """The limit is the row's own loaded flux. VizieR answered the parent's
    ``FluxTot>=0.26449669445999996`` (the row's value) with no row, since it
    compares a value a few ulps from the one it prints; the answer to the
    lowered ``FluxTot>=0.264496568`` holds it, and it loads."""
    key, _region, limit, _selection = CASES["mals_dr2_at_row"]
    printed = _answer_column("mals_dr2_at_row.new__0", "FluxTot")
    assert printed == ["2.644966944599999592e-01"]
    assert _loaded_jy(Fraction(printed[0]), -3) == limit
    assert _answer_column("mals_dr2_at_row.parent__0", "FluxTot") == []
    sky = _load("mals_dr2_at_row", captured)
    assert np.asarray(sky.point.flux).tolist() == [limit]


def test_rows_the_server_returns_below_the_limit_give_an_empty_model(captured, caplog):
    """At the double after the MALS DR2 row's loaded flux the server still
    returns the row (the cut it is sent is lowered), and the loader drops it:
    a legitimate empty selection with one warning, not an error."""
    assert len(_answer_column("mals_dr2_above_row.new__0", "FluxTot")) == 1
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = _load("mals_dr2_above_row", captured)
    assert sky.n_point_sources == 0
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1
    assert "no fetched row passed the flux limit" in warned[0].getMessage()


def test_a_row_printed_at_the_typed_limit_loads(captured):
    """NVSS ``S1.4`` is ``F8.1``. The 4.1 mJy row loads as 0.0041 Jy, which is
    at the limit 0.0041 typed; times 0.001 it was 0.0040999999999999995 and did
    not load."""
    printed = [Fraction(t) for t in _answer_column("nvss_4p1mjy.new__0", "S1.4")]
    assert len(printed) == 21 and min(printed) == Fraction("4.1")
    assert 4.1 * 1e-3 < 0.0041
    sky = _load("nvss_4p1mjy", captured)
    loaded = sorted(np.asarray(sky.point.flux).tolist())
    assert loaded == sorted(_loaded_jy(p, -3) for p in printed)
    assert loaded[0] == 0.0041


# ---------------------------------------------------------------------------
# 3b. A server that rounds the cut, then limits the rows
# ---------------------------------------------------------------------------


def _answer_inside(name: str) -> bytes:
    """One captured answer without its rows outside the case's cone."""
    content = answer_bytes(name)
    fields, inside = _answer_rows(name)
    keep = {tuple(row) for row in inside}
    del fields

    def kept(match: re.Match[bytes]) -> bytes:
        cells = tuple(re.findall(r"<TD>([^<]*)</TD>", match.group(0).decode()))
        return match.group(0) if cells in keep else b""

    return re.sub(rb"<TR>.*?</TR>\n", kept, content, flags=re.S)


# The rows of the 0.5 deg cone only: the model below sends every row it keeps.
NVSS_ANSWER = _answer_inside("nvss_4p1mjy.new__2")
NVSS_INTRINSIC = {"source_sizes": "intrinsic", "size_upper_limits": "zero"}


class _ModelServer:
    """VizieR on an NVSS cone, modelled: it compares ``S1.4`` with the cut as
    ``model`` says, keeps at most ``row_limit`` of the rows that pass, in table
    order, and says when it stopped there (``OVERFLOW``), as CfA and IDIA do.
    The answer is the captured one with its rows replaced."""

    fluxes: list[str] = []
    model: str = "exact"

    def __init__(self, columns, row_limit, vizier_server=None):
        self.vizier_server = vizier_server
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(self) -> _Response:
        cut = Decimal(self.column_filters["S1.4"][2:])
        keeps = SERVER_MODELS[self.model]
        captured_rows = re.findall(rb"<TR>.*?</TR>\n", NVSS_ANSWER)
        rows = [
            re.sub(
                rb"(</TD><TD>)[0-9.]+(</TD>)",
                rb"\g<1>%s\2" % text.encode(),
                row,
                count=1,
            )
            for row, text in zip(captured_rows, self.fluxes, strict=False)
        ]
        passing = [
            row
            for row, text in zip(rows, self.fluxes, strict=True)
            if keeps(Decimal(text), cut, 1)
        ]
        stopped = 0 <= self.row_limit <= len(passing)
        sent = passing[: self.row_limit] if stopped else passing
        head, tail = (
            NVSS_ANSWER.split(captured_rows[0])[0],
            NVSS_ANSWER.split(b"</TR>")[-1],
        )
        body = head + b"".join(sent) + tail
        if stopped:
            body = body.replace(
                b"  </TABLE>", b'<INFO name="QUERY_STATUS" value="OVERFLOW"/>  </TABLE>'
            )
        return _Response(body)

    def query_region_async(self, center, **kwargs):
        return self._answer()

    def query_region(self, center, **kwargs):
        return VizierClass()._parse_result(self._answer())

    def get_catalogs_async(self, catalog):
        return self._answer()

    def get_catalogs(self, catalog):
        return VizierClass()._parse_result(self._answer())


@pytest.fixture
def model_server(monkeypatch):
    def install(model: str, fluxes: list[str]):
        _ModelServer.model, _ModelServer.fluxes = model, fluxes
        monkeypatch.setattr(vizier_core, "Vizier", _ModelServer)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)

    return install


PRINTED = ["3.9", "4.0", "4.1", "4.2", "4.3", "8.2", "2.5", "16.1", "4.1"]


@pytest.mark.parametrize("model", sorted(SERVER_MODELS))
@pytest.mark.parametrize(
    "limit",
    [0.0041, 0.00405, 0.00415, 0.0041000000000000003, 0.0082, 0.0161, 0.0025, 0.0],
)
def test_whatever_the_server_does_with_the_cut_the_printed_rows_decide(
    model_server, model, limit
):
    model_server(model, PRINTED)
    sky = vizier_core._load_from_vizier_catalog(
        "nvss",
        limit,
        precision=PRECISION,
        region=CASES["nvss_4p1mjy"][1],
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )
    expected = sorted(
        flux for t in PRINTED if (flux := _loaded_jy(Fraction(t), -3)) >= limit
    )
    assert sorted(np.asarray(sky.point.flux).tolist()) == expected


def test_max_rows_counts_a_row_the_rounded_cut_lets_through(model_server, caplog):
    """The cut for 4.05 mJy is rounded to 4.0, so the server sends the 4.0 mJy
    row and counts it: three rows sent, two loaded, and the load says that it
    stopped. Without a limit every row from 4.1 mJy up loads."""
    model_server("half-even", PRINTED)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = vizier_core._load_from_vizier_catalog(
            "nvss",
            0.00405,
            precision=PRECISION,
            max_rows=3,
            vizier_host=VIZIER_HOST,
            **stated("nvss"),
        )
    assert np.asarray(sky.point.flux).tolist() == [0.0041, 0.0042]
    (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "VizieR stopped the query at max_rows=3" in record.getMessage()
    assert "not a complete sample" in record.getMessage()
    assert without_index_report(sky.provenance.notes) == (
        expected_notes("nvss", VIZIER_HOST)
        + "; VizieR stopped the query at max_rows=3; the rows are not a "
        "complete sample and an identical request may return others"
    )


def test_a_load_below_max_rows_says_nothing(model_server, caplog):
    model_server("half-even", PRINTED)
    with caplog.at_level(logging.WARNING, logger=vizier_core.logger.name):
        sky = vizier_core._load_from_vizier_catalog(
            "nvss",
            0.00405,
            precision=PRECISION,
            max_rows=8,
            vizier_host=VIZIER_HOST,
            **stated("nvss"),
        )
    # 4.0 (let through, dropped), 4.1, 4.2, 4.3, 8.2, 16.1 and 4.1: 7 rows sent.
    assert sky.n_point_sources == 6
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert without_index_report(sky.provenance.notes) == expected_notes(
        "nvss", VIZIER_HOST
    )


def test_a_union_says_how_many_of_its_queries_stopped(model_server, monkeypatch):
    """``max_rows`` is per query; the two cones' answers hold 3 and 2 rows."""
    model_server("exact", PRINTED)
    answers = iter([["4.1", "4.2", "4.3", "8.2"], ["4.1", "4.2"]])

    def query_region(self, center, **kwargs):
        _ModelServer.fluxes = next(answers)
        return VizierClass()._parse_result(self._answer())

    monkeypatch.setattr(_ModelServer, "query_region", query_region)
    region = SkyRegion.union(
        [SkyRegion.sky_circle(150.0, 2.0, 0.5), SkyRegion.sky_circle(150.4, 2.0, 0.5)]
    )
    sky = vizier_core._load_from_vizier_catalog(
        "nvss",
        0.004,
        precision=PRECISION,
        region=region,
        max_rows=3,
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )
    assert "stopped 1 of 2 queries at max_rows=3;" in sky.provenance.notes


def test_a_union_load_merges_its_answers_without_a_warning(model_server):
    """Two answers with a blank ``PA`` each carry ``null="NaN"`` in that
    column's metadata, and NaN never equals NaN: astropy's merge warned of a
    conflict. The rows with a blank position angle are those whose axes are
    both upper limits, which load as points (angle 0) under
    ``size_upper_limits`` 'zero'."""
    model_server("exact", PRINTED)
    region = SkyRegion.union(
        [SkyRegion.sky_circle(150.0, 2.0, 0.5), SkyRegion.sky_circle(150.4, 2.0, 0.5)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", MergeConflictWarning)
        sky = vizier_core._load_from_vizier_catalog(
            "nvss",
            0.0041,
            precision=PRECISION,
            region=region,
            vizier_host=VIZIER_HOST,
            **(stated("nvss") | NVSS_INTRINSIC),
        )
    single = vizier_core._load_from_vizier_catalog(
        "nvss",
        0.0041,
        precision=PRECISION,
        region=SkyRegion.sky_circle(150.0, 2.0, 0.5),
        vizier_host=VIZIER_HOST,
        **(stated("nvss") | NVSS_INTRINSIC),
    )
    assert sorted(np.asarray(sky.point.flux)) == sorted(np.asarray(single.point.flux))
    np.testing.assert_array_equal(
        np.sort(sky.point.morphology.pa_deg), np.sort(single.point.morphology.pa_deg)
    )


# ---------------------------------------------------------------------------
# 4. Rows below the limit and the row rules
# ---------------------------------------------------------------------------


def _wenss_table(rows: list[tuple[int, str]]) -> Table:
    """WENSS rows (Sint mJy, flg1) in the main part, as VizieR serves them."""
    n = len(rows)
    table = Table(
        {
            "RAJ2000": ["11 54 09.08"] * n,
            "DEJ2000": ["+50 11 56.0"] * n,
            "Sint": MaskedColumn([s for s, _ in rows], dtype=np.int32),
            "Frame": ["WNH50_197"] * n,
            "flg1": [f for _, f in rows],
        }
    )
    table.meta["name"] = "VIII/62/wenss"
    return table


def _extract(table: Table, key: str, limit: float, selection: str | None):
    info = VIZIER_POINT_CATALOGS[key]
    return vizier_core._extract_vizier_sources(
        position_frame="icrs",
        catalog_key=key,
        info=info,
        catalog=table,
        flux=former_flux(key),
        flux_limit=limit,
        freq_mhz=info.resolve_freq_mhz(selection),
        row_rules=info.resolve_row_rules(selection),
        repeats=info.resolve_repeat_detections(selection),
    )


def test_a_row_below_the_limit_cannot_hide_a_server_that_ignored_the_rules():
    """The only row at or above 43 mJy is a component (``flg1=C``), which the
    ``sources`` rule the server was sent excludes: the server did not apply
    it. The 40 mJy single row below the limit passes the rule but is no
    evidence; the parent let it mask the failure and returned nothing."""
    table = _wenss_table([(50, "C"), (40, "S")])
    with pytest.raises(RuntimeError, match="none satisfies the row rules"):
        _extract(table, "wenss", 0.043, "sources")


def test_a_row_below_the_limit_that_fails_the_rules_is_an_empty_selection():
    """No row reaches 43 mJy, so the selection is empty whatever the rules
    did; the parent raised because the one row below the limit failed them."""
    sources = _extract(_wenss_table([(40, "C")]), "wenss", 0.043, "sources")
    assert sources.n_sources == 0


def test_rows_at_or_above_the_limit_are_judged_as_before():
    sources = _extract(
        _wenss_table([(50, "S"), (60, "C"), (40, "S")]), "wenss", 0.043, "sources"
    )
    assert sources.n_sources == 1
    assert sources.flux_jy.tolist() == [0.05]


@pytest.mark.parametrize("flag", ["", "Q"], ids=["blank", "undocumented"])
def test_an_unreadable_flag_below_the_limit_is_not_judged(flag):
    """``flg1`` of a row below the limit may be anything; the row at the limit
    loads. At or above the limit the same flag raises."""
    sources = _extract(_wenss_table([(50, "S"), (40, flag)]), "wenss", 0.043, "sources")
    assert sources.flux_jy.tolist() == [0.05]
    with pytest.raises(RuntimeError, match="blank, masked or not one of"):
        _extract(_wenss_table([(50, "S"), (43, flag)]), "wenss", 0.043, "sources")


def test_a_masked_flag_below_the_limit_is_not_judged():
    table = _wenss_table([(50, "S"), (40, "S")])
    table["flg1"] = MaskedColumn(["S", "S"], mask=[False, True])
    assert _extract(table, "wenss", 0.043, "sources").flux_jy.tolist() == [0.05]
    with pytest.raises(RuntimeError, match="blank, masked or not one of"):
        _extract(table, "wenss", 0.040, "sources")


def test_a_masked_integer_flux_does_not_load():
    table = _wenss_table([(50, "S"), (60, "S")])
    table["Sint"] = MaskedColumn([50, 60], dtype=np.int32, mask=[False, True])
    assert _extract(table, "wenss", 0.0, "sources").flux_jy.tolist() == [0.05]


# ---------------------------------------------------------------------------
# 5. The served column type is the declared one
# ---------------------------------------------------------------------------


def test_a_float_sint_raises():
    """The integer cut sent for WENSS would exclude rows between two integers
    of a float column."""
    table = _wenss_table([(50, "S")])
    table["Sint"] = MaskedColumn([50.5], dtype=np.float64)
    with pytest.raises(RuntimeError, match="declares an integer column"):
        _extract(table, "wenss", 0.043, "sources")


def test_an_integer_nvss_flux_raises():
    table = Table(
        {
            "RAJ2000": [150.0],
            "DEJ2000": [2.0],
            "S1.4": MaskedColumn([5], dtype=np.int32),
        }
    )
    table.meta["name"] = "VIII/65/nvss"
    with pytest.raises(RuntimeError, match="declares a float column"):
        _extract(table, "nvss", 0.001, None)


def test_the_registry_declares_the_flux_column_type_the_server_does():
    """``datatype`` of every entry's flux column in its own captured answer:
    an integer one is declared (WENSS) and no other."""
    for key in VIZIER_POINT_CATALOGS:
        flux = former_flux(key)
        served = field_attributes(key)[flux.column]["datatype"]
        assert served in ("int", "short", "long", "float", "double"), key
        assert flux.integer == (served in ("int", "short", "long")), key
    assert former_flux("wenss").integer
