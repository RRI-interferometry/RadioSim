"""Raw VizieR answers for the flux-cut tests (``tests/fixtures/flux_cut/``).

Served by the CfA mirror ``vizier.cfa.harvard.edu`` on 2026-11-26 (UTC) and
stored byte for byte. Each file is one answer to a VizieR loader's own request
through astroquery's ``query_region_async``, recorded twice per case: from the
loader with this flux cut (``<case>.new__<i>``) and from the parent commit's
loader (``<case>.parent__<i>``), which sent the float quotient
``flux_limit / factor`` as ``>=<repr>``. The ``new`` answers were captured
again on 2026-12-03 (UTC), when the loader began to ask for each cone widened
by a one-arcminute margin: they hold the rows of that wider cone, and the tests
read the rows inside the case's cone from them. ``capture_log.json`` records each
request, the HTTP status, the byte count, the SHA-256, the server's
``request_date`` and the number of rows (``<TR>``). An empty answer is asked
twice (parsed, then raw).

Cases (``CASES``: catalogue, region, flux limit in Jy, row selection):

- ``wenss_43mjy`` and ``wenss_42p5mjy``: the WENSS 1 deg cone at (180, 50),
  ``sources``, at 43 mJy and 42.5 mJy. The parent sent ``Sint>=42.99999999999999``
  and ``Sint>=42.5``, which VizieR rejects (``Unrecognisable token``: ``Sint``
  is ``int32``); both limits are now ``Sint>=43``.
- ``wenss_4001mjy``: a 3 deg cone at (180, 50) at 4.001 Jy (parent
  ``Sint>=4001.0000000000005``, rejected; now ``Sint>=4001``).
- ``wenss_at_383`` and ``wenss_above_383``: 10 arcsec on the 383 mJy WENSS
  source at ``11 54 09.08 +50 11 56.0``, at its loaded flux ``383 * 0.001`` and
  at the next double above it (parent ``Sint>=383.00000000000006``, rejected;
  now ``Sint>=384``, an empty answer).
- ``mals_dr2_at_row`` and ``mals_dr2_above_row``: 2 arcsec on the MALS DR2
  row at (169.49892297947, -5.94292790801), ``FluxTot``
  ``2.644966944599999592e-01`` mJy (``precision="E18"``), ``all``, at its
  loaded flux ``0.00026449669445999995`` Jy and at the next double above it.
  The parent's ``FluxTot>=0.26449669445999996`` and ``>=0.26449669446`` got
  no row: VizieR compares a value a few ulps from the one it prints. Now
  ``FluxTot>=0.264496568`` returns the row in both cases.
- ``nvss_4p1mjy``: the NVSS 0.5 deg cone at (150, 2) at 4.1 mJy. ``S1.4`` is
  ``F8.1``; VizieR rounds a cut on it to one decimal, so the parent's
  ``S1.4>=4.1000000000000005`` and the new ``S1.4>=4.099998044`` both return
  the 21 rows of the cone from 4.1 mJy up (the new answer, for the widened
  cone, holds 24). ``nvss_4p1mjy.new__1`` and ``new__2`` (2026-12-03, 07:07
  UTC) answer the same cone as a load of points (``source_sizes`` 'none', no
  size column) and of intrinsic sizes (``source_sizes`` 'intrinsic', which
  also asks for the upper-limit flags ``l_MajAxis`` and ``l_MinAxis``) ask
  for it, with the same 24 rows.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from radiosim.core.sky.operations.region import SkyRegion

FIXTURE_DIR = Path(__file__).parent / "flux_cut"
ARCSEC = 1.0 / 3600.0
MALS_ROW_JY = 0.00026449669445999995
WENSS_383_JY = 383 * 0.001

# case: (catalogue, region, flux limit in Jy, row selection)
CASES: dict[str, tuple[str, SkyRegion, float, str | None]] = {
    "wenss_43mjy": ("wenss", SkyRegion.sky_circle(180.0, 50.0, 1.0), 0.043, "sources"),
    "wenss_42p5mjy": (
        "wenss",
        SkyRegion.sky_circle(180.0, 50.0, 1.0),
        0.0425,
        "sources",
    ),
    "wenss_4001mjy": (
        "wenss",
        SkyRegion.sky_circle(180.0, 50.0, 3.0),
        4.001,
        "sources",
    ),
    "wenss_at_383": (
        "wenss",
        SkyRegion.sky_circle(178.5378333, 50.1988889, 10 * ARCSEC),
        WENSS_383_JY,
        "sources",
    ),
    "wenss_above_383": (
        "wenss",
        SkyRegion.sky_circle(178.5378333, 50.1988889, 10 * ARCSEC),
        float(np.nextafter(WENSS_383_JY, np.inf)),
        "sources",
    ),
    "mals_dr2_at_row": (
        "mals_dr2",
        SkyRegion.sky_circle(169.49892297947002, -5.94292790801, 2 * ARCSEC),
        MALS_ROW_JY,
        "all",
    ),
    "mals_dr2_above_row": (
        "mals_dr2",
        SkyRegion.sky_circle(169.49892297947002, -5.94292790801, 2 * ARCSEC),
        float(np.nextafter(MALS_ROW_JY, np.inf)),
        "all",
    ),
    "nvss_4p1mjy": ("nvss", SkyRegion.sky_circle(150.0, 2.0, 0.5), 0.0041, None),
}


def capture_log() -> dict[str, dict]:
    """The request and checksum of every captured answer, by file stem."""
    return json.loads((FIXTURE_DIR / "capture_log.json").read_text())


def answer_bytes(name: str) -> bytes:
    """The bytes of one captured answer (``<case>.<new|parent>__<i>``)."""
    return (FIXTURE_DIR / f"{name}.vot").read_bytes()


# VizieR's answer to ``Sint>=42.99999999999999`` on the integer column Sint:
# an error VOTable ("Unrecognisable token in: >=42.99999999999999").
UNRECOGNISABLE_TOKEN_ANSWER = answer_bytes("wenss_43mjy.parent__0")


def unrecognisable_token_answer(token: str) -> bytes:
    """VizieR's error answer to a constraint ``token`` it cannot read (``>=42.5``
    on an integer column): the captured one with the token it names replaced."""
    captured = escape(">=42.99999999999999").encode()
    assert captured in UNRECOGNISABLE_TOKEN_ANSWER
    return UNRECOGNISABLE_TOKEN_ANSWER.replace(captured, escape(token).encode())
