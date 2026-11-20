"""Raw VizieR answers for the MALS DR1 loader tests (audit major 28).

Source: VizieR ``J/ApJS/270/33/catalog`` (Deka et al. 2024, ApJS 270, 33),
served by the IDIA mirror ``vizier.idia.ac.za`` on 2026-11-20 (UTC) and stored
byte for byte under ``tests/fixtures/mals_dr1/``. ``capture_log.json`` there
records each request (the URL VizieR echoes, the columns and constraints) and
the capture time. Every answer is an HTTP 200 VOTable as the server sent it to
astroquery's ``query_region_async`` / ``get_catalogs_async``.

``<cone>_full``: every row of the cone (``Flux >= 0``), both spectral windows,
with the loader's columns plus independent columns for the tests:

- ``audit_10as``: 10 arcsec around (169.7877, -6.0254) deg, the audit's cone:
  one source seen twice in SPW2 (pointings J111917.36-052707.9 and
  J111457.57-051721.4, 0.27 arcsec apart) and once in SPW9.
- ``j2319_6am``: 6 arcmin around (349.4047, -42.2960) deg, where pointings
  J231907.55-420640.5, J231915.61-423750.4 and J231621.00-433746.8 overlap.
- ``j0636_6am``: 6 arcmin around (99.0293, -31.6456) deg, where pointings
  J063602.28-311312.5 and J063613.53-310646.3 (0.115 deg apart) overlap.
- ``j0951_3am``: 3 arcmin around the centre of the single pointing
  J095123.18-325554.8 (147.8466, -32.9319) deg; no overlap.
- ``j2319_target_2am``: 2 arcmin around J2319-4206, the central source of
  pointing J231907.55-420640.5 (349.7815, -42.1112) deg: an extended
  (``Scode = M``) source detected in two pointings 15.3 arcsec apart in SPW2
  (1437.323 and 1118.722 mJy) and 9.7 arcsec apart in SPW9 (1124.185 and
  969.179 mJy).
- ``j1955_chain_3am``: 3 arcmin around (298.81375, -19.43474) deg, the
  extended source J1955-1926 detected in three pointings, a chained group,
  with fragments of it in the farthest pointing that lie beyond half its size.
- ``j2319_chain_3am``: 3 arcmin around (349.47000, -42.24108) deg, a chained
  group of three pointings in which one pointing has an extended source and
  a compact source within half its size.
- ``j0636_tie_10as``: 10 arcsec around (100.04582, -31.48571) deg, one
  source detected in two pointings at the same ``SepPtg`` (55.44 arcmin).

``j2319_6am_spw2_0jy`` and ``j2319_6am_spw9_5mjy`` are the server's answers to
the loader's own request shape (its columns, ``SPW/WB=LSPW_2`` with
``Flux>=0.0`` and ``SPW/WB=LSPW_9`` with ``Flux>=5.0``), used to check that
the test double filters the full cone as VizieR does.

``empty_*`` are the server's answers to the loader's request with a flux cut
above every row (``Flux>=1000000000.0`` mJy, ``SPW/WB=LSPW_2``): a 10 arcsec,
1 deg and 3 deg cone and a 2 x 2 deg box at the audit position, a
``max_rows=50`` request with no region, and a 0.5 deg cone at the j2319
position (the second cone of a union). Each is a VOTable with empty
``RESOURCE`` elements and no ``Error`` INFO.

Catalogue definitions used by the tests (VizieR ReadMe column notes, Deka et
al. 2024 Table 3): ``SPW/WB`` "LSPW_2 and LSPW_9 correspond to SPW2 and SPW9 of
the L band" (note 2); ``Freq`` "Reference frequency of the continuum image" in
MHz; ``Flux`` "Total integrated flux density of the source" in mJy;
``Pointing`` the MALS pointing ID; ``SepPtg`` "Distance of the source from the
pointing center" in arcmin; ``Scode`` the PyBDSF code (``M``: "a source fitted
with multiple Gaussian components"); ``MajFWHM`` the fitted "FWHM of the
major axis of the source" in arcsec; ``SpMALS`` the spectral index "based on Flux from
narrowband images from MALS and measurements from the literature" (TGSS ADR1).
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

from astropy.io import votable
from astropy.io.votable.exceptions import VOWarning
from astropy.table import Table

MALS_DR1_TABLE = "J/ApJS/270/33/catalog"
FIXTURE_DIR = Path(__file__).parent / "mals_dr1"

CONES_DEG: dict[str, tuple[float, float, float]] = {
    "audit_10as": (169.7877, -6.0254, 10.0 / 3600.0),
    "j2319_6am": (349.4047, -42.2960, 0.1),
    "j0636_6am": (99.0293, -31.6456, 0.1),
    "j0951_3am": (147.8466, -32.9319, 0.05),
    "j2319_target_2am": (349.7815, -42.1112, 2.0 / 60.0),
    "j1955_chain_3am": (298.81375, -19.43474, 0.05),
    "j2319_chain_3am": (349.47000, -42.24108, 0.05),
    "j0636_tie_10as": (100.04582, -31.48571, 10.0 / 3600.0),
}

EMPTY_ANSWERS = (
    "empty_cone_10as",
    "empty_cone_1deg",
    "empty_cone_3deg",
    "empty_box_2deg",
    "empty_max_rows",
    "empty_union_second_cone",
)


def answer_bytes(name: str) -> bytes:
    """The raw bytes of one captured answer."""
    return (FIXTURE_DIR / f"{name}.vot").read_bytes()


def parse_answer(content: bytes) -> Table | None:
    """Parse an answer as astroquery does, or ``None`` if it holds no rows.

    astroquery's VizieR parser reads every ``TABLE`` with rows through
    ``astropy.io.votable`` with ``use_names_over_ids=True`` (so the column is
    ``SPW/WB``, not its ID ``SPW_WB``) and keeps VizieR's dtypes (``Freq`` is
    a single-precision float declaring ``precision="2"``).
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
