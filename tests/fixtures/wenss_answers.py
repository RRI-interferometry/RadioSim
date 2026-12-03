"""Raw VizieR answers for the WENSS loader tests.

Source: VizieR ``VIII/62/wenss`` (WENSS collaboration 1998; Rengelink et al.
1997, A&AS 124, 259), served by the CfA mirror ``vizier.cfa.harvard.edu`` on
2026-11-25 (UTC) and stored byte for byte under ``tests/fixtures/wenss/``. The
answers of the four box cases (``main_box``, ``overlap_box``, ``ra0_box``,
``empty_box``) were captured again on 2026-12-03 (UTC), when the loader began
to send a box as the cone that contains it with a one-arcminute margin; the
cone answers are those of 2026-11-25, captured without the margin.
Each file is one answer to the WENSS loader's own request, recorded as the
loader made it through astroquery's ``query_region_async`` /
``get_catalogs_async``: the columns ``RAJ2000``, ``DEJ2000``, ``Sint``,
``Frame`` and (for a selection with a rule) ``flg1``, the constraint
``Sint>=<flux limit in mJy>``, the selection's ``flg1`` constraint (``!=C``
for ``sources``, ``!=M`` for ``components``, none for ``all``), the region and
the row limit. ``capture_log.json`` records each request, the HTTP status, the
byte count, the SHA-256, the server's ``request_date`` and the number of rows.
``<case>.<selection>__<i>`` is the ``i``-th answer of one load: an empty
answer is asked twice (parsed, then raw), and a union once per cone.

The table (``Combined table from original tables``) concatenates the main
catalogue (``Frame`` ``WNH...``, 211,234 rows, declination +28.6 to +75.8 deg)
and the polar catalogue (``WNP...``, 18,186 rows, +74.5 to +89.8 deg); no other
``Frame`` prefix occurs in its 229,420 rows. VizieR serves ``Sint`` as
``int32`` (mJy), ``flg1`` and ``Frame`` as text and the J2000 positions as text
(``"hh mm ss.ss"``, ``"+dd mm ss.s"``).

Catalogue definitions (VizieR ReadMe of VIII/62): ``flg1`` is the source type,
``S`` single component, ``M`` multicomponent source, ``C`` component of a
multicomponent source, ``E`` extended (more than four components); "The
frequency is 325MHz in the main part, and 352MHz in the polar part".

Cases (``CASES``: region, flux limit in Jy or ``None`` for the loader default
of 0.1 Jy, ``max_rows``; centres as RA, Dec in deg):

- main part: ``main_10as`` (10 arcsec on the 383 mJy source at
  ``11 54 09.08 +50 11 56.0``), ``main_m_10as`` (10 arcsec on the M source
  B1154.8+4951, whose two C components lie 12 and 27 arcsec away),
  ``main_1deg`` (1 deg at (180, 50), the audit's reference cone),
  ``main_3deg`` (3 deg at the default limit), ``main_box`` (2 x 2 deg),
  ``main_union`` (two overlapping 0.5 deg cones), ``max_rows`` (no region, 25
  rows at the default limit);
- polar part: ``polar_1deg`` (1 deg at (90, 82)), ``pole_1deg`` (1 deg on the
  pole);
- the band both parts cover (+74.5 to +75.8 deg): ``overlap_1deg`` (1 deg at
  (0, 75.2), across RA 0), ``overlap_3deg`` (3 deg at (210, 75.2), default
  limit), ``overlap_box`` (4 x 1 deg at (120, 75.2)), ``overlap_union`` (0.4
  deg cones at (100, 74.9) and (100, 75.5), one in each part's share),
  ``overlap_pair_10as`` (10 arcsec on B1414.1+7520, listed by both parts 2
  arcsec apart), ``overlap_polar_10as`` (10 arcsec on the polar row
  B1159.7+7519 at +75.049 deg, which the main part does not list),
  ``main_only_0p25deg`` (0.25 deg around B0000.3+7459, a 642 mJy main-part
  source at +75.265 deg the polar part does not list), ``split_main_side`` and
  ``split_polar_side`` (4.5 arcsec around each row of B2345.3+7505, listed by
  the main part (96 mJy) and the polar part (98 mJy) 10.1 arcsec apart),
  ``main_m_polar_s`` (0.1 deg around the main M source B2118.4+7458, 4765 mJy
  with two C rows, which the polar part lists as one S row of 4286 mJy) and
  ``main_s_polar_m`` (0.05 deg around the main S source B0030.6+7521, 121
  mJy, which the polar part lists as an M source of 148 mJy with two C rows);
- across RA 0: ``ra0_box`` (2 x 1 deg at (0, 60));
- reference answers ``ref.<case>__0`` (``REFERENCES``): every documented
  column of a cone holding the case's region with a margin, no flux
  constraint;
- empty answers: ``empty_*`` at a limit of 1e6 Jy (``Sint>=1000000000.0``),
  above every row, in the same shapes, and ``empty_blank_10as``, 10 arcsec at
  (180, 50), where WENSS lists nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

from radiosim.core.sky.operations.region import SkyRegion

WENSS_TABLE = "VIII/62/wenss"
FIXTURE_DIR = Path(__file__).parent / "wenss"
SELECTIONS = ("sources", "components", "all")
ARCSEC = 1.0 / 3600.0
HIGH_JY = 1e6


def _union(*cones: tuple[float, float, float]) -> SkyRegion:
    return SkyRegion.union([SkyRegion.sky_circle(ra, dec, r) for ra, dec, r in cones])


# case: (region, flux limit in Jy or None for the loader default, max_rows)
CASES: dict[str, tuple[SkyRegion | None, float | None, int | None]] = {
    "main_10as": (
        SkyRegion.sky_circle(178.5378333, 50.1988889, 10 * ARCSEC),
        0.0,
        None,
    ),
    "main_m_10as": (
        SkyRegion.sky_circle(179.3643333, 49.5833889, 10 * ARCSEC),
        0.0,
        None,
    ),
    "main_1deg": (SkyRegion.sky_circle(180.0, 50.0, 1.0), 0.0, None),
    "main_3deg": (SkyRegion.sky_circle(180.0, 50.0, 3.0), None, None),
    "main_box": (SkyRegion.coordinate_range(179.0, 181.0, 49.0, 51.0), 0.0, None),
    "main_union": (_union((180.0, 50.0, 0.5), (180.6, 50.3, 0.5)), 0.0, None),
    "max_rows": (None, None, 25),
    "polar_1deg": (SkyRegion.sky_circle(90.0, 82.0, 1.0), 0.0, None),
    "pole_1deg": (SkyRegion.sky_circle(0.0, 90.0, 1.0), 0.0, None),
    "overlap_1deg": (SkyRegion.sky_circle(0.0, 75.2, 1.0), 0.0, None),
    "overlap_3deg": (SkyRegion.sky_circle(210.0, 75.2, 3.0), None, None),
    "overlap_box": (SkyRegion.coordinate_range(118.0, 122.0, 74.7, 75.7), 0.0, None),
    "overlap_union": (_union((100.0, 74.9, 0.4), (100.0, 75.5, 0.4)), 0.0, None),
    "overlap_pair_10as": (
        SkyRegion.sky_circle(213.6013, 75.1137, 10 * ARCSEC),
        0.0,
        None,
    ),
    "overlap_polar_10as": (
        SkyRegion.sky_circle(180.581417, 75.049, 10 * ARCSEC),
        0.0,
        None,
    ),
    "ra0_box": (SkyRegion.coordinate_range(359.0, 1.0, 59.5, 60.5), 0.0, None),
    "main_only_0p25deg": (SkyRegion.sky_circle(0.7243, 75.2653, 0.25), 0.0, None),
    "split_main_side": (
        SkyRegion.sky_circle(356.926125, 75.3656667, 4.5 * ARCSEC),
        0.0,
        None,
    ),
    "split_polar_side": (
        SkyRegion.sky_circle(356.9158333, 75.3646389, 4.5 * ARCSEC),
        0.0,
        None,
    ),
    "main_m_polar_s": (SkyRegion.sky_circle(319.56325, 75.1933333, 0.1), 0.0, None),
    "main_s_polar_m": (SkyRegion.sky_circle(8.445375, 75.6396389, 0.05), 0.0, None),
}

# Reference answers: every documented column (no flux constraint) of a cone that
# holds a load case's region with a margin of at least 0.15 deg, for the cases
# in the band both parts cover. Name, f_Name, flg1, flg2, Frame, the positions
# and Sint, from which a test finds the sources both parts list on its own.
REFERENCE_COLUMNS = (
    "Name",
    "f_Name",
    "RAJ2000",
    "DEJ2000",
    "flg1",
    "flg2",
    "Sint",
    "Frame",
)
REFERENCES: dict[str, SkyRegion] = {
    "overlap_1deg": SkyRegion.sky_circle(0.0, 75.2, 1.15),
    "overlap_3deg": SkyRegion.sky_circle(210.0, 75.2, 3.15),
    "overlap_box": SkyRegion.sky_circle(120.0, 75.2, 0.9),
    "overlap_union": SkyRegion.sky_circle(100.0, 75.2, 0.9),
    "overlap_pair_10as": SkyRegion.sky_circle(213.6013, 75.1137, 0.15),
    "overlap_polar_10as": SkyRegion.sky_circle(180.581417, 75.049, 0.15),
    "main_only_0p25deg": SkyRegion.sky_circle(0.7243, 75.2653, 0.4),
    "split_main_side": SkyRegion.sky_circle(356.926125, 75.3656667, 0.15),
    "split_polar_side": SkyRegion.sky_circle(356.9158333, 75.3646389, 0.15),
    "main_m_polar_s": SkyRegion.sky_circle(319.56325, 75.1933333, 0.25),
    "main_s_polar_m": SkyRegion.sky_circle(8.445375, 75.6396389, 0.2),
}

EMPTY_CASES: dict[str, tuple[SkyRegion | None, float | None, int | None]] = {
    "empty_blank_10as": (SkyRegion.sky_circle(180.0, 50.0, 10 * ARCSEC), 0.0, None),
    "empty_10as": (
        SkyRegion.sky_circle(178.5378333, 50.1988889, 10 * ARCSEC),
        HIGH_JY,
        None,
    ),
    "empty_1deg": (SkyRegion.sky_circle(0.0, 75.2, 1.0), HIGH_JY, None),
    "empty_box": (SkyRegion.coordinate_range(179.0, 181.0, 49.0, 51.0), HIGH_JY, None),
    "empty_union": (_union((180.0, 50.0, 0.5), (180.6, 50.3, 0.5)), HIGH_JY, None),
    "empty_max_rows": (None, HIGH_JY, 25),
}


def capture_log() -> dict[str, dict]:
    """The request and checksum of every captured answer, by file stem."""
    return json.loads((FIXTURE_DIR / "capture_log.json").read_text())


def answers(case: str) -> list[tuple[dict, bytes]]:
    """``(request, bytes)`` of every answer of one load (``<case>.<selection>``),
    in request order."""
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
