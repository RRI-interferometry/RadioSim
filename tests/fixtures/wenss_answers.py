"""Raw VizieR answers for the WENSS loader tests.

Source: VizieR ``VIII/62/wenss`` (WENSS collaboration 1998; Rengelink et al.
1997, A&AS 124, 259), served by the IDIA mirror ``vizier.idia.ac.za`` on
2026-11-25 (UTC) and stored byte for byte under ``tests/fixtures/wenss/``.
Each file is one answer to the WENSS loader's own request, recorded as the
loader made it through astroquery's ``query_region_async`` /
``get_catalogs_async``: the columns ``RAJ2000``, ``DEJ2000`` and ``Sint``, the
constraint ``Sint>=<flux limit in mJy>``, the region and the row limit.
``capture_log.json`` records each request, the HTTP status, the byte count,
the SHA-256 and the server's ``request_date``. ``<case>__<i>`` is the
``i``-th answer of one load: an empty selection is asked twice (parsed, then
raw), and a union once per cone.

The table (``Combined table from original tables``) concatenates the main
part (``Frame`` ``WNH...``, 211,234 rows, declination 28.6 to 75.8 deg) and
the polar part (``WNP...``, 18,186 rows, 74.5 to 89.8 deg). VizieR serves
``Sint`` and ``Speak`` as ``int32``, ``MajAxis``, ``MinAxis`` and ``PA`` as
``int16``, ``Nse`` as ``float32`` and the J2000 positions as text
(``"hh mm ss.ss"``, ``"+dd mm ss.s"``; ``COOSYS`` ``eq_FK5`` ``J2000``), and
astroquery parses every column to a masked column. No entry of any of these
columns is null in the whole table (229,420 rows, downloaded from the same
mirror on the same day), so no WENSS answer holds a masked value.

Catalogue definitions (VizieR ReadMe of VIII/62): ``Sint`` "Integrated flux
density 330MHz in mJy" (``I7``), with the note "The frequency is 325MHz in
the main part, and 352MHz in the polar part"; ``RAJ2000`` / ``DEJ2000``
"Right Ascension J2000" / "Declination J2000"; ``flg1`` the source type
(``S`` single, ``M`` multicomponent source, ``C`` component of a
multicomponent source, ``E`` extended); ``flg2`` ``*`` "problems in fitting
the source".

Cases (centre RA, Dec in deg; flux limit in Jy):

- ``cone_10as``: 10 arcsec around (178.5378333, 50.1988889), limit 0: one
  row, ``11 54 09.08`` ``+50 11 56.0``, 383 mJy.
- ``cone_1deg``: 1 deg around (180, 50), limit 0: 73 rows, the cone of the
  audit's frozen reference (``W2-16``; the same 73 rows were served by the
  CfA mirror on 2026-11-18).
- ``cone_1deg_100mjy``: the same cone at the default limit (0.1 Jy): 31 rows.
- ``cone_3deg``: 3 deg around (180, 50), limit 0.1 Jy: 221 rows.
- ``box_2deg``: a 2 x 2 deg box at (180, 50), limit 0: 51 rows.
- ``union``: cones of 0.5 deg around (180, 50) and (180.6, 50.3), which
  overlap, limit 0: one answer per cone.
- ``max_rows``: no region, ``max_rows=25``, limit 0.1 Jy: 25 rows.
- ``empty_*``: the same regions (a 10 arcsec cone at the ``cone_10as``
  centre, 1 and 3 deg cones, the box, ``max_rows=25`` with no region and the
  union) with a limit of 1e6 Jy (``Sint>=1000000000.0``), above every row
  (the largest ``Sint`` is 6,692,324 mJy); ``empty_blank_10as`` is a 10 arcsec
  cone at (180, 50) at limit 0, where WENSS lists nothing. Each is a VOTable
  with empty ``RESOURCE`` elements and no ``Error`` INFO.
"""

from __future__ import annotations

import json
from pathlib import Path

WENSS_TABLE = "VIII/62/wenss"
FIXTURE_DIR = Path(__file__).parent / "wenss"


def capture_log() -> dict[str, dict]:
    """The request and checksum of every captured answer, by file stem."""
    return json.loads((FIXTURE_DIR / "capture_log.json").read_text())


def answers(case: str) -> list[tuple[dict, bytes]]:
    """``(request, bytes)`` of every answer of one load, in request order."""
    log = capture_log()
    names = sorted(
        (name for name in log if name.rsplit("__", 1)[0] == case),
        key=lambda name: int(name.rsplit("__", 1)[1]),
    )
    assert names, f"no captured answer for {case!r}"
    return [
        (log[name]["request"], (FIXTURE_DIR / f"{name}.vot").read_bytes())
        for name in names
    ]
