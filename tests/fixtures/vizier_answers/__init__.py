"""One VizieR answer per registry entry, and the CDS error page of the same day.

``<catalogue key>.vot`` is the answer of the CfA mirror
``vizier.cfa.harvard.edu`` on 2026-12-01 (UTC) to the loader's own request for
``flux_limit=0.0, max_rows=25`` and the ``all`` row selection where the
catalogue has one (else its default), stored byte for byte; ``capture_log.json``
holds each request body, the HTTP status and the server's date. Each answer
holds 25 rows and says ``QUERY_STATUS="OVERFLOW"``.

``cds_404_page.txt`` is what the main host ``vizier.cds.unistra.fr`` answered
to a ``/viz-bin/votable`` request on the same day: HTTP 404 and an HTML page
("This page is currently unavailable"). It is stored as ``.txt`` because the
repository ignores ``*.html``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
CDS_404_STATUS = 404
CDS_404_PAGE = (FIXTURE_DIR / "cds_404_page.txt").read_bytes()


def capture_log() -> dict[str, dict]:
    """The request and status of every captured answer, by catalogue key."""
    return json.loads((FIXTURE_DIR / "capture_log.json").read_text())


def answer_bytes(key: str) -> bytes:
    """The captured answer of one catalogue."""
    return (FIXTURE_DIR / f"{key}.vot").read_bytes()


def table_names(content: bytes) -> list[str]:
    """The names of the answer's ``TABLE`` elements."""
    return re.findall(r'<TABLE [^>]*?name="([^"]+)"', content.decode())


def field_attributes(key: str) -> dict[str, dict[str, str]]:
    """The attributes of each ``FIELD`` of a catalogue's answer, by name."""
    fields = re.findall(r"<FIELD ([^>]*)>", answer_bytes(key).decode())
    attributes = [dict(re.findall(r'(\w+)="([^"]*)"', field)) for field in fields]
    return {a["name"]: a for a in attributes}


def printed_columns(content: bytes) -> dict[str, list[str]]:
    """The text of each column of an answer's one table, row by row."""
    text = content.decode()
    names = re.findall(r'<FIELD name="([^"]+)"', text)
    rows = [
        re.findall(r"<TD>([^<]*)</TD>", row)
        for row in re.findall(r"<TR>(.*?)</TR>", text, flags=re.S)
    ]
    assert all(len(row) == len(names) for row in rows)
    return {name: [row[k] for row in rows] for k, name in enumerate(names)}
