"""Two VizieR answers for one NVSS box load, recorded live.

The load is ``load_nvss(0.02, region=SkyRegion.box(45.0, 70.0, 20.0, 2.0))``
(a coordinate box: right ascension 35 to 55 deg, declination 69 to 71 deg; since
the box was retired, ``SkyRegion.coordinate_range(35.0, 55.0, 69.0, 71.0)``,
which sends the same request)
against the CfA mirror ``vizier.cfa.harvard.edu`` on 2026-12-03 (UTC), each
answer stored byte for byte with its request body, HTTP status and server date
in ``capture_log.json``:

- ``nvss_box_query.vot`` answers the request of the parent commit ``9e7aa04``,
  which sent the box as VizieR's own box (``-c.bd=20.0x2.0``). The parent
  loaded 125 rows from it.
- ``nvss_cone_query.vot`` answers the request that sends the box as its
  enclosing cone (``-c.rd=3.6540064615515524``). The load keeps 134 rows from
  it.
- ``nvss_cone_points_query.vot`` answers the same cone request as a load of
  points (``source_sizes`` 'none') sends it, without the size columns,
  recorded on 2026-12-03 at 07:08 UTC (405 rows, as in the cone answer).
"""

from __future__ import annotations

import json
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent


def capture_log() -> dict[str, dict[str, object]]:
    """The request, status and date of each recorded answer, by name."""
    return json.loads((FIXTURE_DIR / "capture_log.json").read_text())


def answer_bytes(name: str) -> bytes:
    """One recorded answer, byte for byte."""
    return (FIXTURE_DIR / f"{name}.vot").read_bytes()
