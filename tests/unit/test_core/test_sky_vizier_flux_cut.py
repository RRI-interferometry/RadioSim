"""The VizieR loaders' flux cut: which rows a flux limit selects, and what the
server is sent.

The definition tested here: a row loads exactly when its loaded flux, the
catalogued value times the unit factor in float64, is at or above the limit.
The server's constraint must never exclude such a row and must be a token
VizieR accepts on the column (an integer for WENSS's ``int32`` ``Sint``);
rows it returns below the limit are dropped by the loader without tripping
the rule that raises when every returned row fails the row rules.

Expected tokens are written out by hand or computed here with ``decimal``
arithmetic at 2000 digits; expected rows are read from the captured answers'
text (``tests/fixtures/flux_cut``, recorded from the CfA mirror). The parent
commit sent ``>={flux_limit / factor}``; every test that names a parent
behaviour fails on it for that reason.

Module-level imports name only symbols that predate the fix, so this file can
also run against the parent commit as the control.
"""

from __future__ import annotations

import json
import logging
import math
import re
from decimal import ROUND_FLOOR, Decimal, localcontext

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table
from astroquery.vizier.core import VizierClass

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS
from tests.fixtures.flux_cut_answers import (
    CASES,
    UNRECOGNISABLE_TOKEN_ANSWER,
    answer_bytes,
    capture_log,
)

PRECISION = PrecisionConfig.standard()
MAX_TOKEN = ">=1000000000000000"


# ---------------------------------------------------------------------------
# The token, worked out independently
# ---------------------------------------------------------------------------


def _quotient(limit: float, factor: float) -> Decimal:
    """``limit / factor`` of the two doubles, to 2000 digits (exact for every
    terminating quotient here; a non-terminating one cannot sit on the 9-digit
    grid the float token is rounded to)."""
    return Decimal(limit) / Decimal(factor)


def _expected_integer_token(limit: float, factor: float) -> str | None:
    """The least integer n with ``float(n) * factor >= limit`` (the product
    rounded to a double by ``decimal``), or the documented bounds."""
    with localcontext() as ctx:
        ctx.prec = 2000
        quotient = _quotient(limit, factor)
        if quotient > 10**15:
            return MAX_TOKEN
        if quotient < -(10**15):
            return None
        n = int(quotient.to_integral_value(rounding=ROUND_FLOOR)) - 1
        while float(Decimal(n) * Decimal(factor)) < limit:
            n += 1
    return f">={n}"


def _expected_float_token(limit: float, factor: float) -> str | None:
    """``limit / factor`` lowered by a part in 2**21 of its magnitude, rounded
    down to 9 decimals, written without exponent or trailing zeros."""
    with localcontext() as ctx:
        ctx.prec = 2000
        quotient = _quotient(limit, factor)
        if quotient > 10**15:
            return MAX_TOKEN
        if quotient < -(10**15):
            return None
        lowered = quotient - abs(quotient) / Decimal(2**21)
        token = lowered.quantize(Decimal("1e-9"), rounding=ROUND_FLOOR)
    text = format(token, "f").rstrip("0").rstrip(".")
    return ">=" + ("0" if text in ("", "-0") else text)


# ---------------------------------------------------------------------------
# A fake VizieR that records the request and stops
# ---------------------------------------------------------------------------


class _Sent(Exception):
    """Raised by the recording fake once it has the request."""


class _RecordingVizier:
    filters: list[dict[str, str]] = []

    def __init__(self, columns, row_limit):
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
            flux_limit=limit,
            region=None,
            max_rows=1,
            allow_full_catalog=False,
            row_rules=(),
            repeats=None,
        )
    assert isinstance(raised.value.__cause__, _Sent)
    (filters,) = _RecordingVizier.filters
    return filters.get(info.flux_col)


# ---------------------------------------------------------------------------
# 1. The token table, by hand
# ---------------------------------------------------------------------------

# WENSS Sint (int32 mJy): the least integer whose loaded flux reaches the
# limit. 0.043 Jy: 43 * 0.001 rounds to 0.043000000000000003 >= 0.043 and
# 42 mJy is below; 0.0425 Jy: 43; 0.1 + 0.2 = 0.30000000000000004 Jy: 300 *
# 0.001 rounds to 0.3, below it, so 301; 1/3 Jy: 334.
# NVSS S1.4 (float mJy) and GLEAM Fpwide (float Jy): q = limit / factor,
# q - |q| / 2**21, rounded down to 9 decimals. 1 mJy is q = 1 exactly:
# 1 - 1/2097152 = 0.999999523162841796875; 2.5 mJy: 2.5 - 0.00000119209...;
# 1 Jy on NVSS: 1000 * (1 - 2**-21) less 2e-14 = 999.99952316284...;
# -5 mJy is q = -5 exactly: -5.0000023841857... rounds down to -5.000002385;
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
    (1e6, ">=1000000000", ">=999999523.162841776", ">=999999.523162841"),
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


def test_the_hand_table_agrees_with_the_decimal_derivation():
    """The two independent derivations of the expected tokens agree."""
    for limit, wenss, nvss, gleam in TOKEN_TABLE:
        assert _expected_integer_token(limit, 1e-3) == wenss, limit
        assert _expected_float_token(limit, 1e-3) == nvss, limit
        assert _expected_float_token(limit, 1.0) == gleam, limit


# ---------------------------------------------------------------------------
# 2. The token grid, by decimal arithmetic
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


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("wenss", _expected_integer_token),
        ("nvss", _expected_float_token),
        ("gleam_egc", _expected_float_token),
    ],
    ids=["integer mJy", "float mJy", "float Jy"],
)
def test_token_grid(recording, key, expected):
    factor = VIZIER_POINT_CATALOGS[key].flux_unit_conversion_factor
    wrong = [
        (limit, sent, want)
        for limit in _grid()
        if (sent := _sent_flux_constraint(key, limit))
        != (want := expected(limit, factor))
    ]
    assert wrong == [], f"{len(wrong)} wrong token(s), e.g. {wrong[:5]}"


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
            "nvss", limit, precision=PRECISION, max_rows=1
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

    def __init__(self, columns, row_limit):
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(self, method, center, **kwargs) -> _Response:
        sint = self.column_filters.get("Sint")
        if sint is not None and Decimal(sint[2:]) != Decimal(sint[2:]).to_integral():
            return _Response(UNRECOGNISABLE_TOKEN_ANSWER)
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
        key, limit, precision=PRECISION, region=region, row_selection=selection
    )


def _answer_column(name: str, column: str) -> list[str]:
    """The text of ``column`` in each row of one captured answer."""
    content = answer_bytes(name).decode()
    fields = re.findall(r'<FIELD name="([^"]+)"', content)
    rows = re.findall(r"<TR>(.*?)</TR>", content, flags=re.S)
    if not rows:
        return []
    index = fields.index(column)
    return [re.findall(r"<TD>([^<]*)</TD>", row)[index] for row in rows]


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
    VizieR's error, and the fake answers such a request with one of them."""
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
    assert UNRECOGNISABLE_TOKEN_ANSWER == answer_bytes("wenss_43mjy.parent__0")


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
    assert float(printed[0]) * 1e-3 == limit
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


def test_a_float_column_row_below_the_limit_by_its_conversion_does_not_load(
    captured,
):
    """NVSS ``S1.4`` is ``F8.1``; VizieR rounds a cut on it to one decimal, so
    the answer holds the 4.1 mJy row. Its loaded flux, 4.1 * 0.001 =
    0.0040999999999999995, is below 0.0041 Jy, so by the definition it does
    not load; every row of 4.2 mJy and up does."""
    printed = [Decimal(t) for t in _answer_column("nvss_4p1mjy.new__0", "S1.4")]
    assert len(printed) == 21 and min(printed) == Decimal("4.1")
    assert float(Decimal("4.1")) * 1e-3 < 0.0041
    sky = _load("nvss_4p1mjy", captured)
    loaded = sorted(np.asarray(sky.point.flux).tolist())
    assert loaded == sorted(float(p) * 1e-3 for p in printed if p > Decimal("4.1"))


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
        catalog_key=key,
        info=info,
        catalog=table,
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
    assert sources.flux_jy.tolist() == [50 * 0.001]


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


def test_only_wenss_declares_an_integer_flux_column():
    """VizieR serves every other registry flux column as float32 or float64
    (IDIA and CfA answers, 2026-11-25/26)."""
    integer = sorted(k for k, e in VIZIER_POINT_CATALOGS.items() if e.flux_col_integer)
    assert integer == ["wenss"]
