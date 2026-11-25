"""Raw VizieR answers for the MALS DR2 loader tests.

Source: VizieR ``J/A+A/690/A163/all`` (Wagenveld et al. 2024, A&A 690, A163),
served by the IDIA mirror ``vizier.idia.ac.za`` on 2026-11-21 (UTC; one cone on
2026-11-25, noted below) and stored
byte for byte under ``tests/fixtures/mals_dr2/``. ``capture_log.json`` there
records each request (the columns, constraints, region and row limit) and the
capture time. Every answer is an HTTP 200 VOTable as the server sent it to
astroquery's ``query_region_async`` / ``get_catalogs_async``.

``<cone>_full``: every row of the cone (``FluxTot >= 0``, both ``Real``
values), with the loader's columns plus independent columns for the tests:

- ``audit_9am``: 0.15 deg around (169.7877, -6.0254) deg, the audit's cone:
  33 rows of pointings J111917.36-052707.9 and J111457.57-051721.4, two of
  them ``Real = false`` and two sources detected in both pointings, 0.63 and
  0.65 arcsec apart.
- ``j2319_6am``: 6 arcmin around (349.4047, -42.2960) deg, where pointings
  J231907.55-420640.5, J231915.61-423750.4 and J231621.00-433746.8 overlap.
- ``j0001_3am``: 3 arcmin around the centre of pointing J000141.57-154040.6
  (0.42321, -15.67794) deg, which overlaps no other pointing.
- ``j0220_target_2am``: 2 arcmin around J0220-3833, the central source of
  pointing J022057.85-383302.4 (35.24079, -38.55068) deg: a multi-Gaussian
  (``SCode = M``, ``MajFWHM`` 33.65 arcsec) 1088.083 mJy source that pointing
  J021231.86-382256.6, 99 arcmin from its own centre, lists as two
  single-Gaussian rows 12.5 and 15.7 arcsec away (884.701 and 721.947 mJy).
- ``j1218_ext_2am``: 2 arcmin around (184.76021, -7.25387) deg, an
  ``M``-type 1479.591 mJy source (``MajFWHM`` 74.02 arcsec) of pointing
  J121836.18-063115.8 that J121514.42-062803.5 lists as two ``M`` rows, one
  (623.339 mJy) 39.4 arcsec away: beyond half the size, within the size.
- ``j1740_ext_2am``: 2 arcmin around (264.39562, 2.61081) deg, an ``M``-type
  660.474 mJy source (``MajFWHM`` 82.49 arcsec) of pointing
  J174037.19+031149.6 that J173225.03+005941.4, 124 arcmin from its own
  centre, lists as an ``M`` row 22.6 arcsec away and an ``S`` row
  (605.682 mJy) 62.5 arcsec away (0.76 of the size).
- ``j1328_real_10as``: 10 arcsec around (203.19216, -48.23860) deg, one
  source detected by J132846.53-485638.7 (58.0 arcmin from its centre,
  ``Real = false``, 16.421 mJy) and by J134145.53-481815.9 (89.8 arcmin,
  ``Real = true``, 117.935 mJy), 2.19 arcsec apart.
- ``j1953_three_10as``: 10 arcsec around (298.25907, -20.60908) deg, one
  compact source detected by three pointings, among them
  J195302.23-203633.0, whose central source it is (556.719 mJy).
- ``j0151_smeared_10as``: 10 arcsec around (27.8424, -8.32565) deg, two
  single-Gaussian rows of two pointings 7.7 arcsec apart, both about 96
  arcmin from their pointing centres (``MajFWHM`` 47.2 and 18.7 arcsec).
  No match radius links them; the coverage rule keeps the row of the
  pointing whose centre is nearer (48.009 mJy).
- ``j2000_target_3am``: 3 arcmin around (300.0355, -19.3605) deg, the
  central source of pointing J200008.58-192138.3 (927.298 mJy, 0.02 arcmin
  from its centre), which J195302.23-203633.0, 124 arcmin from its own
  centre, lists as three rows 18-35 arcsec away (458.485, 176.632 and
  106.880 mJy).
- ``j1345_frag_2am``: 2 arcmin around (206.4518, -30.2607) deg, a 1698.168
  mJy source of J134743.00-302754.6 (27.3 arcmin) that J133806.20-294439.1,
  104-105 arcmin from its centre, lists as seven rows (1191.159 mJy).
- ``j2310_frag_1am``: 1 arcmin around (347.6858, -42.9781) deg, a 496.621
  mJy source of J231621.00-433746.8 (72.6 arcmin) that J231915.61-423750.4
  (95-97 arcmin) lists as three rows and J231907.55-420640.5 (106 arcmin)
  as one.
- ``j1639_straddle_10as``: 10 arcsec around (251.09367, 12.49575) deg, one
  source detected by J163956.36+112758.7 (89.73 arcmin, 28.262 mJy) and
  J163906.46+114409.2 (89.75 arcmin, 26.122 mJy). The kept detection lies
  nearer the other pointing's centre, which detected it too.
- ``j1250_noisy_10as``: 10 arcsec around (192.504, -5.548) deg, a 178.391
  mJy row of J125203.09-040638.5 (91.5 arcmin) in sky that
  J124448.99-044610.2 (90.6 arcmin; sigma20 384.7 uJy/beam, the survey's
  noisiest pointing) covers but lists nothing in. NVSS (VIII/65, IDIA
  mirror, 2026-11-25 UTC) lists an 80.0 mJy source within 30 arcsec of it.
- ``j1244_dup_2am`` (captured 2026-11-25 UTC): 2 arcmin around (191.61223,
  -4.24171) deg, a source that J124448.99-044610.2 detects 40.0 arcmin from
  its centre (159.126 mJy, ``SCode = M``) and J125203.09-040638.5 84.2
  arcmin from its centre, 0.04 arcsec away (192.793 mJy), with four more
  rows of J125203.09-040638.5 37-71 arcsec away (17.472, 20.430 and
  16.390 mJy real, 17.622 mJy ``Real = false``) that J124448.99-044610.2
  does not list.
- ``j1117_claimed_10as``: 10 arcsec around (169.4435, -3.9414) deg, one
  source detected by J111457.57-051721.4 (91.1 arcmin, 12.895 mJy) and
  J111917.36-052707.9 (93.4 arcmin, 15.627 mJy) and, nearest its centre,
  by J111925.22-030251.6 (59.0 arcmin) as a ``Real = false`` row
  (2.787 mJy).

``audit_9am_real_0jy``, ``audit_9am_real_5mjy``, ``audit_9am_all_0jy`` and
``audit_9am_cut_0jy`` are the server's answers to the loader's own request
shape (its columns, with ``Real=true`` and ``FluxTot>=0.0`` or
``FluxTot>=5.0``, with no ``Real`` constraint, and with ``Real=true`` and
``DistPtg<=66.0``), used to check that the test double filters the full cone
as VizieR does.

``empty_<selection>_*`` are the server's answers to the loader's request with
a flux cut above every row (``FluxTot>=1000000000.0`` mJy), for the ``real``
selection (``Real=true``), for ``real_within_1.1deg`` (``Real=true`` and
``DistPtg<=66.0``) and for ``all``: a 10 arcsec, 1 deg and 3 deg cone
and a 2 x 2 deg box at the audit position, a ``max_rows=50`` request with no
region, and a 0.5 deg cone at the j2319 position (the second cone of a
union). Each is a VOTable with empty ``RESOURCE`` elements and no ``Error``
INFO.

Catalogue definitions used by the tests (VizieR column descriptions; Wagenveld
et al. 2024): ``Real`` "False detection flag (False: artifact, True: ok)";
``RefFreq`` "Reference frequency of the image" in MHz (``F14.9``); ``FluxTot``
"Total flux density of Gaussian components" in mJy; ``SpIndex`` "Spectral
index determined from MFS image"; ``Pointing`` "Pointing where the source is
found"; ``DistPtg`` "Distance of source from pointing centre" in arcmin;
``SCode`` the PyBDSF code (``M``: "fit with multiple Gaussians");
``MajFWHM`` the fitted "FWHM of major axis" in arcsec.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

from astropy.io import votable
from astropy.io.votable.exceptions import VOWarning
from astropy.table import Table

MALS_DR2_TABLE = "J/A+A/690/A163/all"
FIXTURE_DIR = Path(__file__).parent / "mals_dr2"

CONES_DEG: dict[str, tuple[float, float, float]] = {
    "audit_9am": (169.7877, -6.0254, 0.15),
    "j2319_6am": (349.4047, -42.2960, 0.1),
    "j0001_3am": (0.42321, -15.67794, 0.05),
    "j0220_target_2am": (35.24079, -38.55068, 2.0 / 60.0),
    "j1218_ext_2am": (184.76021, -7.25387, 2.0 / 60.0),
    "j1740_ext_2am": (264.39562, 2.61081, 2.0 / 60.0),
    "j1328_real_10as": (203.19216, -48.23860, 10.0 / 3600.0),
    "j1953_three_10as": (298.25907, -20.60908, 10.0 / 3600.0),
    "j0151_smeared_10as": (27.8424, -8.32565, 10.0 / 3600.0),
    "j2000_target_3am": (300.0355, -19.3605, 3.0 / 60.0),
    "j1345_frag_2am": (206.4518, -30.2607, 2.0 / 60.0),
    "j2310_frag_1am": (347.6858, -42.9781, 1.0 / 60.0),
    "j1639_straddle_10as": (251.09367, 12.49575, 10.0 / 3600.0),
    "j1250_noisy_10as": (192.504, -5.548, 10.0 / 3600.0),
    "j1117_claimed_10as": (169.4435, -3.9414, 10.0 / 3600.0),
    "j1244_dup_2am": (191.61223, -4.24171, 2.0 / 60.0),
}

EMPTY_ANSWERS = (
    "cone_10as",
    "cone_1deg",
    "cone_3deg",
    "box_2deg",
    "max_rows",
    "union_second_cone",
)


def answer_bytes(name: str) -> bytes:
    """The raw bytes of one captured answer."""
    return (FIXTURE_DIR / f"{name}.vot").read_bytes()


def parse_answer(content: bytes) -> Table | None:
    """Parse an answer as astroquery does, or ``None`` if it holds no rows.

    astroquery's VizieR parser reads every ``TABLE`` with rows through
    ``astropy.io.votable`` with ``use_names_over_ids=True`` and keeps
    VizieR's dtypes (``RefFreq`` is a double declaring ``precision="9"``;
    ``Real`` is the text ``true`` or ``false``).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VOWarning)
        tree = votable.parse(io.BytesIO(content), verify="warn")
        tables = [t for t in tree.iter_tables() if len(t.array) > 0]
        if not tables:
            return None
        assert len(tables) == 1, "a captured answer holds one table"
        table = tables[0].to_table(use_names_over_ids=True)
    table.meta["name"] = tables[0].name
    return table


def full_cone(name: str) -> Table:
    """Every row of a captured cone, as astroquery parses it."""
    table = parse_answer(answer_bytes(f"{name}_full"))
    assert table is not None
    return table
