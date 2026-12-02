"""Raw VizieR answers for the ``realistic_foreground`` bright-catalog tests
(``tests/fixtures/realistic_foreground/``), and a VizieR double built on them.

Served by the CfA mirror ``vizier.cfa.harvard.edu`` (VizieR 7.6.1) on
2026-11-26 (UTC, ``request_date`` 05:39:18 to 05:39:21) and stored byte for
byte. Each file is the answer to the GLEAM EGC loader's own request
(``VIII/100/gleamegc``, columns ``RAJ2000 DEJ2000 Fpwide alpha``) through
astroquery; ``capture_log.json`` records each request, the HTTP status, the
byte count, the SHA-256, the server's ``request_date`` and the row count.

- ``superset_3p0jy__0``: the whole table at 3.0 Jy (``Fpwide>=2.999998569``,
  no row limit), 2,080 rows. The double answers every request from it.
- ``whole_sky_3p3jy__0``: the whole table at the recipe's default 3.3 Jy floor
  (``Fpwide>=3.299998426``), 1,745 rows: the request ``realistic_foreground``
  sends at its literal defaults.
- ``cone_3p3jy__0``: the 10 deg cone at (RA, Dec) = (180, -30) at 3.3 Jy,
  18 rows (astroquery sent the centre as FK5 ``180.00000955 -30.00000253``).
- ``max_rows_50_3p3jy__0``: the whole table at 3.3 Jy with ``row_limit`` 50.

On these four answers the server behaves as :class:`ReplayGleamVizier` does:
it keeps, in table order, each row whose printed ``Fpwide`` is at or above the
cut rounded to the nearest of the column's 6 decimals and, for a cone, whose
printed position lies within the radius of the FK5 centre, then truncates to
``row_limit``. The double's answers to the three 3.3 Jy requests have exactly
the server's rows (``test_sky_recipes.py`` checks this).

A cut halfway between two 6-decimal values is a separate matter; none of the
recorded requests sends one. Measured on the CfA mirror on 2026-12-02 (UTC),
one request per row (a 5 arcsec cone at the row's printed position):

- Off a tie, 14 rows drawn at random from ``superset_3p0jy__0``, each with a
  cut above its own printed value by 0.2, 0.4, 0.49, 0.499 (row kept, 56 of
  56), 0.501, 0.51, 0.6, 0.9 and 1.0 (row dropped, 70 of 70) units of the last
  decimal: rounding to nearest.
- At a tie, 354 distinct values of that answer, each with a cut half a unit
  above it. All 187 values with an even last digit were kept, as half-to-even
  rounding says. Of the 167 with an odd one, half-to-even says drop, but 127
  were kept (``3.759209`` with ``>=3.7592095`` among them) and 40 dropped, and
  no rounding rule tried (decimal half-even, half-down and half-up, C
  ``sprintf`` of the double or float32 cut, and ``rint`` of the scaled cut)
  reproduces which.

So the double rounds a tie down onto an even digit, and refuses a tie whose
lower neighbour has an odd last digit and is some recorded row's value, the
one case in which the direction decides a row and is not known.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

FIXTURE_DIR = Path(__file__).parent / "realistic_foreground"
SUPERSET = "superset_3p0jy__0"
WHOLE_SKY = "whole_sky_3p3jy__0"
CONE = "cone_3p3jy__0"
MAX_ROWS_50 = "max_rows_50_3p3jy__0"
GLEAM_TABLE = "VIII/100/gleamegc"

_ROW = re.compile(rb"<TR>.*?</TR>\n", flags=re.S)
_CELL = re.compile(rb"<TD>([^<]*)</TD>")


def capture_log() -> dict[str, dict[str, Any]]:
    """The request and checksum of every captured answer, by file stem."""
    log: dict[str, dict[str, Any]] = json.loads(
        (FIXTURE_DIR / "capture_log.json").read_text()
    )
    return log


def answer_bytes(name: str) -> bytes:
    """The bytes of one captured answer."""
    return (FIXTURE_DIR / f"{name}.vot").read_bytes()


def _rows_of(content: bytes) -> list[bytes]:
    return [match.group(0) for match in _ROW.finditer(content)]


def answer_rows(name: str) -> list[bytes]:
    """The ``<TR>`` elements of one captured answer, in the server's order."""
    return _rows_of(answer_bytes(name))


def row_cells(row: bytes) -> list[str]:
    """The text of each ``<TD>`` of one row (RAJ2000, DEJ2000, Fpwide, alpha)."""
    return [match.group(1).decode() for match in _CELL.finditer(row)]


class Response:
    """The two attributes of an HTTP response astroquery's parser reads."""

    def __init__(self, content: bytes, status_code: int = 200):
        self.status_code = status_code
        self.content = content


def parse_answer(response: Response) -> Any:
    """astroquery's own parse of a VizieR answer (its ``TableList``), as the
    loader receives it live. astroquery ships no type information."""
    vizier_class = importlib.import_module("astroquery.vizier.core").VizierClass
    parse: Callable[[Response], Any] = vizier_class()._parse_result
    return parse(response)


def _field_precision(content: bytes, name: str) -> int:
    match = re.search(
        rb'<FIELD name="' + name.encode() + rb'"[^>]*precision="(\d+)"', content
    )
    assert match, name
    return int(match.group(1))


def _separation_deg(
    ra_deg: npt.NDArray[np.float64],
    dec_deg: npt.NDArray[np.float64],
    ra0_deg: float,
    dec0_deg: float,
) -> npt.NDArray[np.float64]:
    """Great-circle distance (deg), by the haversine formula."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    hav = (
        np.sin((dec - dec0) / 2) ** 2
        + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))


class ReplayGleamVizier:
    """Stands in for ``astroquery.vizier.Vizier`` on GLEAM EGC.

    Answers each request from the recorded 3.0 Jy whole-table answer the way
    the server answers: the ``Fpwide`` cut, the cone and ``row_limit`` the
    request carries select the rows, and the answer is the recorded VOTable
    holding only those rows, parsed by astroquery as a live answer is. A
    request the recording cannot answer (another table or column set, a cut
    below 3.0 Jy, a box, a constraint on another column, no matching row, a tie
    the server does not round by a known rule) fails the test. Every request
    is appended to :attr:`requests`.
    """

    requests: list[dict[str, Any]] = []

    def __init__(
        self, columns: list[str], row_limit: int, vizier_server: str | None = None
    ):
        self.vizier_server = vizier_server
        self.columns = list(columns)
        self.row_limit = row_limit
        self.column_filters: dict[str, str] = {}

    def _answer(
        self, method: str, catalog: Any, center: Any = None, radius: Any = None
    ) -> Response:
        self.requests.append(
            {
                "method": method,
                "catalog": catalog,
                "center": center,
                "radius": radius,
                "columns": list(self.columns),
                "filters": dict(self.column_filters),
                "row_limit": self.row_limit,
            }
        )
        recorded = capture_log()[SUPERSET]["request"]
        assert catalog in (GLEAM_TABLE, [GLEAM_TABLE]), catalog
        assert self.columns == recorded["columns"], self.columns
        assert set(self.column_filters) == {"Fpwide"}, self.column_filters

        content = answer_bytes(SUPERSET)
        decimals = Decimal(1).scaleb(-_field_precision(content, "Fpwide"))
        cut = Decimal(self.column_filters["Fpwide"].removeprefix(">="))
        floor = Decimal(str(recorded["filters"]["Fpwide"]).removeprefix(">="))
        assert cut >= floor, f"the recording holds no row below {floor} Jy"
        rows = _rows_of(content)
        cells = [row_cells(row) for row in rows]
        below = cut.quantize(decimals, rounding=ROUND_FLOOR)
        if cut - below == decimals / 2 and int(below / decimals) % 2 == 1:
            assert all(Decimal(c[2]) != below for c in cells), (
                f"whether the server keeps the {below} Jy row at the tie {cut} "
                "is not known"
            )
        cut = cut.quantize(decimals, rounding=ROUND_HALF_EVEN)
        keep = np.array([Decimal(c[2]) >= cut for c in cells], dtype=bool)
        if center is not None:
            fk5: Any = center.fk5
            sep = _separation_deg(
                np.array([float(c[0]) for c in cells]),
                np.array([float(c[1]) for c in cells]),
                float(fk5.ra.deg),
                float(fk5.dec.deg),
            )
            keep &= sep <= float(radius.to_value("deg"))
        selected = [row for row, kept in zip(rows, keep.tolist(), strict=True) if kept]
        if self.row_limit != -1:
            selected = selected[: self.row_limit]
        assert selected, "the recording has no answer for a selection of no row"

        start = content.index(rows[0])
        end = content.index(rows[-1]) + len(rows[-1])
        body = content[:start] + b"".join(selected) + content[end:]
        body = re.sub(
            rb'<INFO name="matches" value="\d+">',
            b'<INFO name="matches" value="%d">' % len(selected),
            body,
        )
        return Response(body)

    def get_catalogs_async(self, catalog: Any) -> Response:
        return self._answer("get_catalogs", catalog)

    def get_catalogs(self, catalog: Any) -> Any:
        return parse_answer(self.get_catalogs_async(catalog))

    def query_region_async(
        self,
        center: Any,
        *,
        catalog: Any,
        radius: Any = None,
        width: Any = None,
        height: Any = None,
    ) -> Response:
        assert radius is not None and width is None and height is None, "cone only"
        return self._answer("query_region", catalog, center=center, radius=radius)

    def query_region(self, center: Any, **kwargs: Any) -> Any:
        return parse_answer(self.query_region_async(center, **kwargs))


def install_replay(monkeypatch: pytest.MonkeyPatch) -> type[ReplayGleamVizier]:
    """Answer the VizieR loaders from the recording, offline."""
    from radiosim.core.sky.loaders.vizier import core as vizier_core

    def no_probe(*_args: object, **_kwargs: object) -> None:
        return None

    ReplayGleamVizier.requests = []
    monkeypatch.setattr(vizier_core, "Vizier", ReplayGleamVizier)
    monkeypatch.setattr(vizier_core, "require_service", no_probe)
    return ReplayGleamVizier
