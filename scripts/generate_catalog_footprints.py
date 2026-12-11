"""Generate packaged HEALPix footprint assets for catalog provenance.

Two generations of assets live side by side:

* ``catalog_footprints_v1`` (``nvss``, ``vlass``, ``tgss``, ``wenss``, ``sumss``,
  ``lotss_dr1``, ``racs_*``): declination and Galactic-latitude cuts, a pixel
  kept when its centre satisfies the cut.
* ``catalog_footprints_v2`` (``vlssr``, ``lotss_dr2``, ``gleam_*``, ``mals_*``):
  each from a citable source (a survey's own coverage MOC, or the region its
  paper states), a pixel kept when any part of it overlaps the region, so that
  every catalogued source lies inside its footprint. Each asset records its
  source URL, the SHA-256 of a downloaded source file, the retrieval date, the
  source and footprint orders, the citation, the exact and the published area,
  and the SHA-256 of its pixel list.

The MOC-derived v2 assets need the downloaded MOC files: pass their folder with
``--moc-dir`` (each file is checked against its recorded SHA-256 before use).
Without it, ``--check`` checks every other asset and lists the MOC-derived ones
as not checked.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import healpy as hp
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "src" / "radiosim" / "core" / "sky" / "data" / "footprints"
NSIDE = 256
COORDINATE_FRAME = "icrs"
GENERATOR_VERSION = "catalog_footprints_v1"


def _pixel_centers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npix = hp.nside2npix(NSIDE)
    ipix = np.arange(npix, dtype=np.int64)
    theta, phi = hp.pix2ang(NSIDE, ipix)
    ra_deg = np.degrees(phi)
    dec_deg = np.degrees(np.pi / 2.0 - theta)
    return ipix, ra_deg, dec_deg


def _ra_between(ra_deg: np.ndarray, lo_deg: float, hi_deg: float) -> np.ndarray:
    if lo_deg <= hi_deg:
        return (ra_deg >= lo_deg) & (ra_deg <= hi_deg)
    return (ra_deg >= lo_deg) | (ra_deg <= hi_deg)


def _mask_declination(
    dec_deg: np.ndarray,
    *,
    dec_min_deg: float | None = None,
    dec_max_deg: float | None = None,
) -> np.ndarray:
    mask = np.ones(dec_deg.shape, dtype=bool)
    if dec_min_deg is not None:
        mask &= dec_deg >= dec_min_deg
    if dec_max_deg is not None:
        mask &= dec_deg <= dec_max_deg
    return mask


def _sumss_mask(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    coords = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    gal_b_deg = coords.galactic.b.deg
    return (dec_deg <= -30.0) & (np.abs(gal_b_deg) > 10.0)


def _lotss_dr1_mask(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    return _ra_between(ra_deg, 161.0, 231.0) & (dec_deg >= 45.5) & (dec_deg <= 57.0)


def _survey_payloads() -> dict[str, dict[str, object]]:
    ipix, ra_deg, dec_deg = _pixel_centers()
    return {
        "nvss.npz": {
            "release": "NVSS",
            "reference_url": "https://www.cv.nrao.edu/nvss/",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_min_deg=-40.0)],
        },
        "vlass.npz": {
            "release": "VLASS Quick Look Epoch 1",
            "reference_url": "https://science.nrao.edu/science/surveys/vlass",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_min_deg=-40.0)],
        },
        "tgss.npz": {
            "release": "TGSS ADR1",
            "reference_url": "https://tgssadr.strw.leidenuniv.nl/",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_min_deg=-53.0)],
        },
        "wenss.npz": {
            "release": "WENSS",
            "reference_url": "https://www.sao.ru/cats/doc/WENSS.html",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_min_deg=30.0)],
        },
        "sumss.npz": {
            "release": "SUMSS",
            "reference_url": "https://ui.adsabs.harvard.edu/abs/2003MNRAS.342.1117M/abstract",
            "hpx_inds": ipix[_sumss_mask(ra_deg, dec_deg)],
        },
        "lotss_dr1.npz": {
            "release": "LoTSS DR1 HETDEX Spring Field",
            "reference_url": "https://www.aanda.org/articles/aa/full_html/2019/02/aa33973-18/aa33973-18.html",
            "hpx_inds": ipix[_lotss_dr1_mask(ra_deg, dec_deg)],
        },
        "racs_low.npz": {
            "release": "RACS-low1 DR1 curated catalogue",
            "reference_url": "https://research.csiro.au/racs/home/data-2/racs-low-dr1-data/",
            "hpx_inds": ipix[
                _mask_declination(dec_deg, dec_min_deg=-80.0, dec_max_deg=30.0)
            ],
        },
        "racs_mid.npz": {
            "release": "RACS-mid1 DR2 curated catalogue",
            "reference_url": "https://research.csiro.au/racs/home/data-2/racs-mid1-dr2/",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_max_deg=49.0)],
        },
        "racs_high.npz": {
            "release": "RACS-high DR1 curated catalogue",
            "reference_url": "https://www.atnf.csiro.au/daily-picture/2025/01/31/a-radio-galaxy-from-racs-high/",
            "hpx_inds": ipix[_mask_declination(dec_deg, dec_max_deg=48.0)],
        },
    }


def _expected_payload(raw: dict[str, object]) -> dict[str, object]:
    return {
        "nside": np.array(NSIDE, dtype=np.int64),
        "coordinate_frame": np.array(COORDINATE_FRAME),
        "hpx_inds": np.asarray(raw["hpx_inds"], dtype=np.int64),
        "release": np.array(str(raw["release"])),
        "reference_url": np.array(str(raw["reference_url"])),
        "generator_version": np.array(GENERATOR_VERSION),
    }


def _check_asset(path: Path, expected: dict[str, object]) -> bool:
    if not path.exists():
        print(f"missing: {path}", file=sys.stderr)
        return False
    with np.load(path, allow_pickle=False) as current:
        for key, expected_value in expected.items():
            actual_value = current[key]
            if isinstance(expected_value, np.ndarray):
                if not np.array_equal(actual_value, expected_value):
                    print(f"mismatch: {path.name}:{key}", file=sys.stderr)
                    return False
            elif actual_value != expected_value:
                print(f"mismatch: {path.name}:{key}", file=sys.stderr)
                return False
    return True


# =============================================================================
# catalog_footprints_v2
# =============================================================================

GENERATOR_VERSION_V2 = "catalog_footprints_v2"
FOOTPRINT_ORDER = 8  # NSIDE 256, the resolution of the v1 assets
SAMPLE_ORDER = 11  # analytic regions are sampled on the NSIDE 2048 grid
RETRIEVAL_DATE = "2026-12-11"
_NSIDE_SAMPLE = 2**SAMPLE_ORDER
_SKY_DEG2 = 4.0 * np.pi * (180.0 / np.pi) ** 2
#: Largest angular distance (deg) from a sample pixel's centre to its edge.
_SAMPLE_REACH_DEG = float(np.degrees(hp.max_pixrad(_NSIDE_SAMPLE)))

PIXEL_RULE_REGION = (
    "an NSIDE 256 RING pixel is kept when one of its 64 NSIDE 2048 sub-pixels "
    "has its centre within max_pixrad(2048) of the stated region, so every "
    "point of the region lies in a kept pixel"
)
PIXEL_RULE_MOC = (
    "an NSIDE 256 RING pixel is kept when any MOC cell overlaps it (cells finer "
    "than order 8 mark their parent, coarser cells all their children)"
)

# ICRS -> Galactic rotation matrix (the IAU 1958 frame as astropy realises it
# for ICRS input; agrees with astropy SkyCoord(...).galactic to 0.13 arcsec).
_ICRS_TO_GALACTIC = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)


def _hms_deg(hours: float, minutes: float, seconds: float) -> float:
    return 15.0 * (hours + minutes / 60.0 + seconds / 3600.0)


def _dms_deg(sign: int, degrees: float, minutes: float, seconds: float) -> float:
    return sign * (degrees + minutes / 60.0 + seconds / 3600.0)


def _galactic_deg(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gal = _ICRS_TO_GALACTIC @ vec
    lon = np.degrees(np.arctan2(gal[1], gal[0])) % 360.0
    lat = np.degrees(np.arcsin(np.clip(gal[2], -1.0, 1.0)))
    return lon, lat


def _separation_deg(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    cosine = np.sin(dec) * np.sin(dec0) + np.cos(dec) * np.cos(dec0) * np.cos(ra - ra0)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _ra_within(
    ra_deg: np.ndarray, dec_deg: np.ndarray, lo_deg: float, hi_deg: float, reach: float
) -> np.ndarray:
    """RA in ``[lo, hi]`` (wrapping through 0), widened by ``reach / cos(dec)``.

    With ``reach > 0`` the set holds every point within ``reach`` degrees of
    the RA range (every RA within ``reach`` of a pole).
    """
    cos_dec = np.cos(np.radians(np.minimum(np.abs(dec_deg) + reach, 90.0)))
    widen = np.where(cos_dec > 1e-9, reach / np.maximum(cos_dec, 1e-9), 360.0)
    span = (hi_deg - lo_deg) % 360.0 + 2.0 * widen
    offset = (ra_deg - (lo_deg - widen)) % 360.0
    return (span >= 360.0) | (offset <= span)


# A region predicate takes unit vectors (3, n), RA and Dec in degrees, and a
# reach in degrees: with reach 0 it is the region; with reach > 0 a set holding
# every point within ``reach`` of the region.
RegionPredicate = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]


# GLEAM EGC (Hurley-Walker et al. 2017, MNRAS 464, 1146, Sect. 4.2, Table 3).
_CEN_A = (_hms_deg(13, 25, 28), _dms_deg(-1, 43, 1, 9), 9.0)
_LMC = (_hms_deg(5, 23, 35), _dms_deg(-1, 69, 45, 22), 5.5)
_SMC = (_hms_deg(0, 52, 38), _dms_deg(-1, 72, 48, 1), 2.5)


def _gleam_egc(vec: np.ndarray, ra: np.ndarray, dec: np.ndarray, reach: float):
    _, lat = _galactic_deg(vec)
    keep = (dec < 30.0 + reach) & (np.abs(lat) >= 10.0 - reach)
    # The excluded boxes and circles shrink by ``reach``.
    ionosphere = (
        (dec > 0.0 + reach)
        & (dec < 30.0 - reach)
        & ~_ra_within(ra, dec, 0.0, 330.0, reach)
    )
    cen_a_sidelobe = (
        (dec > 20.0 + reach)
        & (dec < 30.0 - reach)
        & ~_ra_within(ra, dec, _hms_deg(13, 53, 0), _hms_deg(13, 7, 0), reach)
    )
    keep &= ~ionosphere & ~cen_a_sidelobe
    for ra0, dec0, radius in (_CEN_A, _LMC, _SMC):
        keep &= _separation_deg(ra, dec, ra0, dec0) >= radius - reach
    return keep


def _gleam_gal(vec: np.ndarray, ra: np.ndarray, dec: np.ndarray, reach: float):
    lon, lat = _galactic_deg(vec)
    abs_lat = np.abs(lat)
    lon_reach = reach / np.cos(np.radians(10.0 + reach))
    inner = (
        ((lon >= 345.0 - lon_reach) | (lon <= 67.0 + lon_reach))
        & (abs_lat >= 1.0 - reach)
        & (abs_lat <= 10.0 + reach)
    )
    outer = (
        (lon >= 180.0 - lon_reach)
        & (lon <= 240.0 + lon_reach)
        & (abs_lat <= 10.0 + reach)
    )
    return (inner | outer) & (dec <= 30.0 + reach)


def _gleam_x_dr1(vec: np.ndarray, ra: np.ndarray, dec: np.ndarray, reach: float):
    return (
        _ra_within(ra, dec, 60.0, 195.0, reach)
        & (dec >= -32.7 - reach)
        & (dec <= -20.7 + reach)
    )


def _gleam_x_dr2(vec: np.ndarray, ra: np.ndarray, dec: np.ndarray, reach: float):
    return _ra_within(ra, dec, 310.0, 100.0, reach) & (dec <= 30.0 + reach)


def _region_footprint(predicate: RegionPredicate) -> tuple[np.ndarray, float]:
    """RING pixels overlapping the region, and the region's area in deg2.

    The area counts the sample pixels whose centre lies in the region.
    """
    children = 4 ** (SAMPLE_ORDER - FOOTPRINT_ORDER)
    n_sample = 12 * _NSIDE_SAMPLE**2
    kept = np.zeros(12 * NSIDE**2, dtype=bool)
    n_inside = 0
    chunk = 1 << 22
    for start in range(0, n_sample, chunk):
        ipix = np.arange(start, min(start + chunk, n_sample), dtype=np.int64)
        vec = np.array(hp.pix2vec(_NSIDE_SAMPLE, ipix, nest=True))
        ra = np.degrees(np.arctan2(vec[1], vec[0])) % 360.0
        dec = np.degrees(np.arcsin(np.clip(vec[2], -1.0, 1.0)))
        n_inside += int(predicate(vec, ra, dec, 0.0).sum())
        near = predicate(vec, ra, dec, _SAMPLE_REACH_DEG)
        kept[ipix[near] // children] = True
    ring = np.sort(hp.nest2ring(NSIDE, np.flatnonzero(kept)))
    return ring.astype(np.int64), n_inside * _SKY_DEG2 / n_sample


def _sin_offsets(
    ra_rad: np.ndarray, dec_rad: np.ndarray, ra0_rad: float, dec0_rad: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SIN-plane (l, m) about a centre, and whether the point is on its near side."""
    dra = ra_rad - ra0_rad
    l_coord = np.cos(dec_rad) * np.sin(dra)
    m_coord = np.sin(dec_rad) * np.cos(dec0_rad) - np.cos(dec_rad) * np.sin(
        dec0_rad
    ) * np.cos(dra)
    near = (
        np.sin(dec_rad) * np.sin(dec0_rad)
        + np.cos(dec_rad) * np.cos(dec0_rad) * np.cos(dra)
    ) > 0.0
    return l_coord, m_coord, near


# An image shape takes SIN-plane (l, m) in radians and a reach in radians. The
# SIN projection never lengthens a distance, so a point within angle ``reach``
# of the image lies within ``reach`` of it in (l, m).
ImageShape = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def _sin_ellipse(east_arcsec: float, north_arcsec: float) -> ImageShape:
    east = np.radians(east_arcsec / 3600.0)
    north = np.radians(north_arcsec / 3600.0)
    # The ellipse of semi-axes (a + r e, b + r e), r = max/min, contains every
    # point within e of the ellipse (a, b).
    ratio = max(east, north) / min(east, north)

    def shape(l_coord: np.ndarray, m_coord: np.ndarray, reach: float) -> np.ndarray:
        return (l_coord / (east + ratio * reach)) ** 2 + (
            m_coord / (north + ratio * reach)
        ) ** 2 <= 1.0

    return shape


def _sin_square(half_side_arcsec: float) -> ImageShape:
    half = np.radians(half_side_arcsec / 3600.0)

    def shape(l_coord: np.ndarray, m_coord: np.ndarray, reach: float) -> np.ndarray:
        return (np.abs(l_coord) <= half + reach) & (np.abs(m_coord) <= half + reach)

    return shape


def _sky_circle(radius_deg: float) -> ImageShape:
    # A circle of angular radius r about the centre is the SIN-plane circle of
    # radius sin(r).
    radius = np.sin(np.radians(radius_deg))

    def shape(l_coord: np.ndarray, m_coord: np.ndarray, reach: float) -> np.ndarray:
        return np.hypot(l_coord, m_coord) <= radius + reach

    return shape


def _images_footprint(
    centres_deg: list[tuple[float, float]], shape: ImageShape, extent_deg: float
) -> tuple[np.ndarray, float]:
    """RING pixels overlapping the union of one image shape about each centre.

    ``extent_deg`` bounds the angular distance of any point of a shape from its
    centre; the returned area counts the union's sample pixels once.
    """
    children = 4 ** (SAMPLE_ORDER - FOOTPRINT_ORDER)
    reach_rad = float(np.radians(_SAMPLE_REACH_DEG))
    search = np.radians(extent_deg + 2.0 * float(np.degrees(hp.max_pixrad(NSIDE))))
    kept: set[int] = set()
    inside: set[int] = set()
    for ra0, dec0 in centres_deg:
        candidates = hp.query_disc(
            NSIDE, hp.ang2vec(ra0, dec0, lonlat=True), search, inclusive=True, nest=True
        )
        sample = (candidates[:, None] * children + np.arange(children)[None, :]).ravel()
        vec = np.array(hp.pix2vec(_NSIDE_SAMPLE, sample, nest=True))
        ra = np.arctan2(vec[1], vec[0])
        dec = np.arcsin(np.clip(vec[2], -1.0, 1.0))
        l_coord, m_coord, near = _sin_offsets(
            ra, dec, np.radians(ra0), np.radians(dec0)
        )
        inside.update(sample[near & shape(l_coord, m_coord, 0.0)].tolist())
        hit = near & shape(l_coord, m_coord, reach_rad)
        kept.update((sample[hit] // children).tolist())
    nest = np.array(sorted(kept), dtype=np.int64)
    ring = np.sort(hp.nest2ring(NSIDE, nest))
    return ring.astype(np.int64), len(inside) * _SKY_DEG2 / (12 * _NSIDE_SAMPLE**2)


def _read_moc_cells(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """(order, NESTED index, COORDSYS) of every cell of a FITS MOC (NUNIQ)."""
    with fits.open(path) as hdul:
        table = hdul[1]
        uniq = np.asarray(table.data[table.columns[0].name], dtype=np.int64)
        coordsys = str(table.header.get("COORDSYS", "C"))
    order = np.floor(np.log2(uniq // 4) / 2.0).astype(np.int64)
    return order, uniq - 4 * 4**order, coordsys


def _moc_footprint(path: Path) -> tuple[np.ndarray, float, int]:
    """RING pixels any MOC cell overlaps, the MOC's own area (deg2), its order."""
    order, nested, coordsys = _read_moc_cells(path)
    if coordsys != "C":
        raise ValueError(f"{path.name}: MOC COORDSYS {coordsys!r}, expected 'C'.")
    kept = np.zeros(12 * NSIDE**2, dtype=bool)
    for level in np.unique(order):
        cells = nested[order == level]
        if level <= FOOTPRINT_ORDER:
            shift = 2 * (FOOTPRINT_ORDER - int(level))
            first = cells << shift
            kept[(first[:, None] + np.arange(1 << shift)[None, :]).ravel()] = True
        else:
            kept[cells >> (2 * (int(level) - FOOTPRINT_ORDER))] = True
    area = float(np.sum(_SKY_DEG2 / (12.0 * 4.0**order)))
    ring = np.sort(hp.nest2ring(NSIDE, np.flatnonzero(kept)))
    return ring.astype(np.int64), area, int(order.max())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hpx_inds_sha256(hpx_inds: np.ndarray) -> str:
    """SHA-256 of a pixel list as little-endian int64 bytes."""
    return hashlib.sha256(np.asarray(hpx_inds, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class MocSource:
    """A downloaded coverage MOC and where it came from."""

    filename: str
    url: str
    sha256: str
    description: str


@dataclass(frozen=True)
class FootprintSpec:
    """One v2 asset: how it is built and what it is checked against."""

    release: str
    reference_url: str
    citation: str
    source_kind: str  # "moc" | "paper_region" | "image_union"
    published_area_deg2: float
    published_area_source: str
    region: RegionPredicate | None = None
    moc: MocSource | None = None
    images: Callable[[], tuple[list[tuple[float, float]], ImageShape, float]] | None = (
        None
    )
    source_url: str = ""


def _mals_images(
    key: str, selection: str | None
) -> Callable[[], tuple[list[tuple[float, float]], ImageShape, float]]:
    """The pointing centres and image shape the registry gives a MALS release.

    The geometry is the registry's own (``repeat_detections`` of the entry or
    of the row selection), so the footprint and the loader's coverage rule
    agree.
    """

    def build() -> tuple[list[tuple[float, float]], ImageShape, float]:
        from radiosim.core.sky.registry.catalogs import (
            VIZIER_POINT_CATALOGS,
            j2000_name_position_deg,
        )

        entry = VIZIER_POINT_CATALOGS[key]
        repeats = (
            entry.repeat_detections
            if selection is None
            else entry.row_selections[selection].repeat_detections
        )
        assert repeats is not None
        centres = [j2000_name_position_deg(name) for name in repeats.image_centres]
        if repeats.image_semi_axes_arcsec is not None:
            east, north = repeats.image_semi_axes_arcsec
            return centres, _sin_ellipse(east, north), max(east, north) / 3600.0 * 1.01
        assert repeats.image_half_side_arcsec is not None
        half = repeats.image_half_side_arcsec
        return centres, _sin_square(half), half * np.sqrt(2.0) / 3600.0 * 1.01

    return build


def _mals_circles(key: str, radius_deg: float):
    def build() -> tuple[list[tuple[float, float]], ImageShape, float]:
        from radiosim.core.sky.registry.catalogs import (
            VIZIER_POINT_CATALOGS,
            j2000_name_position_deg,
        )

        repeats = VIZIER_POINT_CATALOGS[key].repeat_detections
        assert repeats is not None
        centres = [j2000_name_position_deg(name) for name in repeats.image_centres]
        return centres, _sky_circle(radius_deg), radius_deg * 1.01

    return build


_MALS_DR1_CITATION = (
    "Deka et al. 2024, ApJS 270, 33, Sects. 2 and 3.2: 391 pointings, each "
    "imaged in SPW2 and SPW9 to where the primary beam falls to 0.05 ('images "
    "of extent ~1.92 deg and ~2.73 deg in diameter'). The image used is the "
    "registry's SIN-plane ellipse about each pointing (VIZIER_POINT_CATALOGS"
    "['mals_dr1'].row_selections[...].repeat_detections), which the rows of "
    "every pointing fill; the paper's rounded circles leave out 60 (SPW2) and "
    "13 (SPW9) catalogued rows"
)
_MALS_DR2_CITATION = (
    "Wagenveld et al. 2024, A&A 690, A163, Sect. 2: 391 pointings, each imaged "
    "on 6000 x 6000 pixels of 2 arcsec (SIN projection), the squares of "
    "VIZIER_POINT_CATALOGS['mals_dr2'].repeat_detections"
)


_V2_SPECS: dict[str, FootprintSpec] = {
    "vlssr.npz": FootprintSpec(
        release="VLSSr",
        reference_url="https://ui.adsabs.harvard.edu/abs/2014MNRAS.440..327L/abstract",
        citation=(
            "Lane et al. 2014, MNRAS 440, 327: coverage of the released image "
            "mosaics (Sects. 3.5 and 6: 'completely cover declinations "
            "dec > -10 deg for 18h < RA < 21h and dec > -20 deg for 15h < RA < "
            "18h', the rest 'for all declinations dec > -30 deg, with a scalloped "
            "edge extending to dec ~ -36 deg'), as the CDS HiPS of those images "
            "records it (ivo://CDS/P/VLSSr, images from NRAO and NRL through "
            "SkyView, MOC order 10)"
        ),
        source_kind="moc",
        published_area_deg2=9.38 * (180.0 / np.pi) ** 2,
        published_area_source="Lane et al. 2014, Table 6: total sky area 9.38 sr",
        moc=MocSource(
            filename="vlssr_cds_Moc.fits",
            url="https://alasky.cds.unistra.fr/VLSSr/Moc.fits",
            sha256="39a7b2213cca43a6130a08fc758ba4594c748d501b18648d31cc30fec91bba2e",
            description="CDS HiPS ivo://CDS/P/VLSSr coverage MOC (DATE 2014-12-16)",
        ),
    ),
    "lotss_dr2.npz": FootprintSpec(
        release="LoTSS DR2",
        reference_url="https://ui.adsabs.harvard.edu/abs/2022A&A...659A...1S/abstract",
        citation=(
            "Shimwell et al. 2022, A&A 659, A1 (Sects. 1 and 5: 5634 deg2 in two "
            "regions, RA-13 of 4178 deg2 about 12h45m +44d30m and RA-1 of 1457 "
            "deg2 about 1h00m +28d00m), as the coverage MOC of the survey's own "
            "6-arcsec DR2 mosaic HiPS records it (ivo://astron.nl/P/lotss_dr2_high, "
            "hips_creator Tim Shimwell, MOC order 14)"
        ),
        source_kind="moc",
        published_area_deg2=5634.0,
        published_area_source="Shimwell et al. 2022, Sect. 1 and abstract: 5634 deg2",
        moc=MocSource(
            filename="lotss_dr2_high_Moc.fits",
            url="https://hips.astron.nl/ASTRON/P/lotss_dr2_high/Moc.fits",
            sha256="8856129a7cf83535243cfff4dfa7798dc82f2be64b3c48557488402a4a1eefcc",
            description=(
                "ASTRON HiPS ivo://astron.nl/P/lotss_dr2_high coverage MOC "
                "(DATE 2020-03-06)"
            ),
        ),
    ),
    "gleam_egc.npz": FootprintSpec(
        release="GLEAM EGC (extragalactic catalogue, version 2)",
        reference_url="https://ui.adsabs.harvard.edu/abs/2017MNRAS.464.1146H/abstract",
        citation=(
            "Hurley-Walker et al. 2017, MNRAS 464, 1146, Sect. 4.2 and Table 3: "
            "Dec < +30 deg, minus |b| < 10 deg, the ionospherically distorted "
            "0 < Dec < +30 deg and 22h < RA < 0h, Centaurus A (13h25m28s "
            "-43d01m09s, r = 9 deg), its sidelobe reflection 13h07m < RA < 13h53m "
            "and 20 < Dec < +30 deg, the LMC (05h23m35s -69d45m22s, r = 5.5 deg) "
            "and the SMC (00h52m38s -72d48m01s, r = 2.5 deg). Not applied: the "
            "10-arcmin circles about peeled sources (Table 3: < 1 deg2, no list "
            "given)"
        ),
        source_kind="paper_region",
        region=_gleam_egc,
        published_area_deg2=24831.0,
        published_area_source=(
            "Hurley-Walker et al. 2017, Table 3: final catalogue area 24,831 deg2 "
            "(its Galactic-plane row, 4,776 deg2, is 178 deg2 below the |b| < 10 "
            "deg area within Dec < +30 deg, 4,954 deg2)"
        ),
    ),
    "gleam_gal.npz": FootprintSpec(
        release="GLEAM Galactic plane catalogue",
        reference_url="https://ui.adsabs.harvard.edu/abs/2019PASA...36...47H/abstract",
        citation=(
            "Hurley-Walker et al. 2019, PASA 36, e047, abstract, Sects. 2.1, 3 and "
            "3.5: 345 deg < l < 67 deg with 1 deg <= |b| <= 10 deg, and 180 deg < l "
            "< 240 deg with |b| <= 10 deg, within the GLEAM survey limit Dec <= "
            "+30 deg (Sect. 1)"
        ),
        source_kind="paper_region",
        region=_gleam_gal,
        published_area_deg2=2670.0,
        published_area_source=(
            "Hurley-Walker et al. 2019, Sect. 3.5: 22,037 sources over 2,670 deg2"
        ),
    ),
    "gleam_x_dr1.npz": FootprintSpec(
        release="GLEAM-X DR1",
        reference_url="https://ui.adsabs.harvard.edu/abs/2022PASA...39...35H/abstract",
        citation=(
            "Hurley-Walker et al. 2022, PASA 39, e035, abstract and Sect. 1: "
            "4h <= RA <= 13h, -32.7 deg <= Dec <= -20.7 deg"
        ),
        source_kind="paper_region",
        region=_gleam_x_dr1,
        published_area_deg2=1447.0,
        published_area_source="Hurley-Walker et al. 2022, abstract: 1,447 deg2",
    ),
    "gleam_x_dr2.npz": FootprintSpec(
        release="GLEAM-X DR2",
        reference_url="https://ui.adsabs.harvard.edu/abs/2024PASA...41...54R/abstract",
        citation=(
            "Ross et al. 2024, PASA 41, e054, abstract and Sects. 4-5: 20h40m <= "
            "RA <= 6h40m, -90 deg <= Dec <= +30 deg ('The catalogue is filtered "
            "to contain only sources within the defined region')"
        ),
        source_kind="paper_region",
        region=_gleam_x_dr2,
        published_area_deg2=12892.0,
        published_area_source="Ross et al. 2024, abstract and Sect. 4: 12,892 deg2",
    ),
    "mals_dr1_spw2.npz": FootprintSpec(
        release="MALS DR1, SPW2 (1006.0 MHz)",
        reference_url="https://ui.adsabs.harvard.edu/abs/2024ApJS..270...33D/abstract",
        citation=_MALS_DR1_CITATION + "; SPW2 semi-axes 4920 x 5146 arcsec",
        source_kind="image_union",
        images=_mals_images("mals_dr1", "spw2"),
        published_area_deg2=2289.0,
        published_area_source=(
            "Deka et al. 2024, Sect. 2: 2289 deg2 (391 images, overlaps counted "
            "in each)"
        ),
    ),
    "mals_dr1_spw9.npz": FootprintSpec(
        release="MALS DR1, SPW9 (1380.9 MHz)",
        reference_url="https://ui.adsabs.harvard.edu/abs/2024ApJS..270...33D/abstract",
        citation=_MALS_DR1_CITATION + "; SPW9 semi-axes 3465 x 3618 arcsec",
        source_kind="image_union",
        images=_mals_images("mals_dr1", "spw9"),
        published_area_deg2=1132.0,
        published_area_source=(
            "Deka et al. 2024, Sect. 2: 1132 deg2 (391 images, overlaps counted "
            "in each)"
        ),
    ),
    "mals_dr2.npz": FootprintSpec(
        release="MALS DR2 wideband continuum (1.27 GHz), whole images",
        reference_url="https://ui.adsabs.harvard.edu/abs/2024A&A...690A.163W/abstract",
        citation=_MALS_DR2_CITATION,
        source_kind="image_union",
        images=_mals_images("mals_dr2", None),
        published_area_deg2=4344.0,
        published_area_source=(
            "Wagenveld et al. 2024, abstract and Sect. 2: 4344 deg2 (391 images "
            "of 3.33 x 3.33 deg, overlaps counted in each)"
        ),
    ),
    "mals_dr2_within_1p1deg.npz": FootprintSpec(
        release="MALS DR2 wideband continuum (1.27 GHz), within 1.1 deg of each pointing",
        reference_url="https://ui.adsabs.harvard.edu/abs/2024A&A...690A.163W/abstract",
        citation=(
            "Wagenveld et al. 2024, A&A 690, A163, Sect. 4.1: 'we limit the "
            "inclusion of sources out to a radius of 1.1 deg from each MALS "
            "pointing centre' (DistPtg <= 66 arcmin), about the 391 pointings of "
            "VIZIER_POINT_CATALOGS['mals_dr2'].repeat_detections"
        ),
        source_kind="image_union",
        images=_mals_circles("mals_dr2", 1.1),
        published_area_deg2=391
        * 2.0
        * np.pi
        * (1.0 - np.cos(np.radians(1.1)))
        * (180.0 / np.pi) ** 2,
        published_area_source=(
            "not stated in the paper; 391 caps of radius 1.1 deg, overlaps "
            "counted in each"
        ),
    ),
}


def _spec_metadata(spec: FootprintSpec) -> dict[str, str]:
    if spec.moc is not None:
        return {
            "source_url": spec.moc.url,
            "source_sha256": spec.moc.sha256,
            "source_description": spec.moc.description,
        }
    return {
        "source_url": spec.reference_url,
        "source_sha256": "",
        "source_description": spec.citation,
    }


def _v2_payload(
    name: str, spec: FootprintSpec, moc_dir: Path | None
) -> dict[str, object]:
    if spec.moc is not None:
        if moc_dir is None:
            raise ValueError(f"{name}: needs --moc-dir")
        path = moc_dir / spec.moc.filename
        digest = _sha256_file(path)
        if digest != spec.moc.sha256:
            raise ValueError(
                f"{path}: SHA-256 {digest}, expected {spec.moc.sha256} "
                f"(download {spec.moc.url})"
            )
        hpx_inds, exact_area, source_order = _moc_footprint(path)
        pixel_rule = PIXEL_RULE_MOC
    elif spec.region is not None:
        hpx_inds, exact_area = _region_footprint(spec.region)
        source_order = SAMPLE_ORDER
        pixel_rule = PIXEL_RULE_REGION
    elif spec.images is not None:
        centres, shape, extent = spec.images()
        hpx_inds, exact_area = _images_footprint(centres, shape, extent)
        source_order = SAMPLE_ORDER
        pixel_rule = PIXEL_RULE_REGION
    else:
        raise ValueError(f"{name}: no source")
    meta = _spec_metadata(spec)
    return {
        "nside": np.array(NSIDE, dtype=np.int64),
        "coordinate_frame": np.array(COORDINATE_FRAME),
        "ordering": np.array("ring"),
        "hpx_inds": np.asarray(hpx_inds, dtype=np.int64),
        "hpx_inds_sha256": np.array(hpx_inds_sha256(hpx_inds)),
        "release": np.array(spec.release),
        "reference_url": np.array(spec.reference_url),
        "citation": np.array(spec.citation),
        "source_kind": np.array(spec.source_kind),
        "source_url": np.array(meta["source_url"]),
        "source_sha256": np.array(meta["source_sha256"]),
        "source_description": np.array(meta["source_description"]),
        "retrieval_date": np.array(RETRIEVAL_DATE),
        "source_order": np.array(source_order, dtype=np.int64),
        "footprint_order": np.array(FOOTPRINT_ORDER, dtype=np.int64),
        "pixel_rule": np.array(pixel_rule),
        "exact_area_deg2": np.array(round(exact_area, 3)),
        "published_area_deg2": np.array(round(spec.published_area_deg2, 3)),
        "published_area_source": np.array(spec.published_area_source),
        "generator_version": np.array(GENERATOR_VERSION_V2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate that committed assets match the generator output.",
    )
    parser.add_argument(
        "--moc-dir",
        type=Path,
        default=None,
        help="Folder holding the downloaded coverage MOCs of the v2 assets.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Asset file names to generate or check (default: all).",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    wanted = None if args.only is None else set(args.only)
    for filename, raw_payload in sorted(_survey_payloads().items()):
        if wanted is not None and filename not in wanted:
            continue
        expected = _expected_payload(raw_payload)
        path = OUT_DIR / filename
        if args.check:
            ok &= _check_asset(path, expected)
            continue
        np.savez_compressed(path, **expected)
        print(path.relative_to(ROOT))
    for filename, spec in sorted(_V2_SPECS.items()):
        if wanted is not None and filename not in wanted:
            continue
        path = OUT_DIR / filename
        if spec.moc is not None and args.moc_dir is None:
            if args.check:
                print(f"not checked (needs --moc-dir): {filename}", file=sys.stderr)
                continue
            print(f"{filename}: needs --moc-dir", file=sys.stderr)
            ok = False
            continue
        expected = _v2_payload(filename, spec, args.moc_dir)
        if args.check:
            ok &= _check_asset(path, expected)
            continue
        np.savez_compressed(path, **expected)
        print(path.relative_to(ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
