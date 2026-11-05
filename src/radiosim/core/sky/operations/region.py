"""Sky region filter for spatial subsetting of sky models.

Loader integration follows a dual convention (see
:mod:`radiosim.core.sky.support.region_filter`):

- **Network catalogs** (VizieR, RACS) push spatial constraints into the
  remote query, then apply a client-side trim so results match RadioSim
  region semantics exactly.
- **File and synthetic loaders** apply client-side filtering after the
  table or map is built (point paths via
  :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`,
  HEALPix paths via mask cropping).

Use :meth:`~radiosim.core.sky.containers.model.SkyModel.filter_region` to
subset an already-built model with the same semantics.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
from astropy.coordinates import Angle, SkyCoord

from ..containers.footprint import (
    DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    SkyFootprint,
    _normalize_coordinate_frame,
)
from ..support.healpix_geometry import pixel_solid_angle
from ..support.healpy import lazy_healpy as hp

logger = logging.getLogger(__name__)


def _healpix_pixel_centers(
    nside: int,
    pixel_indices: np.ndarray,
    *,
    coordinate_frame: str,
    nest: bool = False,
) -> SkyCoord:
    theta, phi = hp.pix2ang(nside, pixel_indices, nest=nest)
    lat_rad = np.pi / 2 - theta
    if coordinate_frame == "galactic":
        return SkyCoord(l=phi, b=lat_rad, unit="rad", frame="galactic")
    return SkyCoord(ra=phi, dec=lat_rad, unit="rad", frame="icrs")


def _cover_margin_rad(nside: int) -> float:
    """Distance bound from a pixel centre to any point of that pixel.

    ``healpy.max_pixrad`` is the largest centre-to-corner distance on the
    grid; HEALPix itself dilates by it for inclusive queries. The relative
    pad absorbs rounding only.
    """
    return float(hp.max_pixrad(nside)) * (1.0 + 1e-6)


class SkyRegion(ABC):
    """Sky region filter — cone, box, or union of multiple regions.

    Use the ``cone()``, ``box()``, or ``union()`` class methods to construct.

    Examples
    --------
    >>> region = SkyRegion.cone(ra_deg=83.6, dec_deg=22.0, radius_deg=5.0)
    >>> region = SkyRegion.box(
    ...     ra_deg=180.0, dec_deg=-30.0, width_deg=20.0, height_deg=10.0
    ... )
    >>> region = SkyRegion.union(
    ...     [
    ...         SkyRegion.cone(83.6, 22.0, 5.0),
    ...         SkyRegion.box(180.0, -30.0, 20.0, 10.0),
    ...     ]
    ... )
    """

    # ------------------------------------------------------------------
    # Constructors (preserving the original API)
    # ------------------------------------------------------------------

    @classmethod
    def cone(cls, ra_deg: float, dec_deg: float, radius_deg: float) -> ConeRegion:
        """Create a circular cone-search region.

        Parameters
        ----------
        ra_deg : float
            Right ascension of the cone centre (ICRS, degrees).
        dec_deg : float
            Declination of the cone centre (ICRS, degrees).
        radius_deg : float
            Cone radius (degrees, must be > 0).
        """
        return ConeRegion(ra_deg, dec_deg, radius_deg)

    @classmethod
    def box(
        cls,
        ra_deg: float,
        dec_deg: float,
        width_deg: float,
        height_deg: float,
    ) -> BoxRegion:
        """Create a rectangular box region centred at *(ra, dec)*.

        Parameters
        ----------
        ra_deg : float
            Right ascension of the box centre (ICRS, degrees).
        dec_deg : float
            Declination of the box centre (ICRS, degrees).
        width_deg : float
            Full width in the RA direction (degrees, must be > 0).
        height_deg : float
            Full height in the Dec direction (degrees, must be > 0).
        """
        return BoxRegion(ra_deg, dec_deg, width_deg, height_deg)

    @classmethod
    def union(cls, regions: list[SkyRegion]) -> SkyRegion:
        """Create a union of multiple regions.

        A source inside *any* sub-region is included.  Nested unions are
        flattened automatically.

        Parameters
        ----------
        regions : list of SkyRegion
            Two or more regions to combine.
        """
        return UnionRegion.create(regions)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        """Boolean mask — ``True`` for sources inside the region.

        Parameters
        ----------
        ra_rad, dec_rad : np.ndarray
            Source coordinates in radians (ICRS).

        Returns
        -------
        np.ndarray[bool]
        """

    @abstractmethod
    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        """Boolean mask for HEALPix pixels inside the region.

        Parameters
        ----------
        nside : int
            HEALPix NSIDE parameter.
        coordinate_frame : {"icrs", "galactic"}, default "icrs"
            Coordinate frame used by the HEALPix pixel indexing.
        nest : bool, default False
            HEALPix pixel ordering of the returned mask: RING when False,
            NESTED when True. Must match the ordering of the data the mask
            will index.

        Returns
        -------
        np.ndarray[bool]
            Length ``hp.nside2npix(nside)`` boolean mask, indexed in the
            requested ordering.
        """

    @abstractmethod
    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        """Boolean mask of a conservative HEALPix cover of the region.

        Unlike :meth:`healpix_mask`, which selects pixels whose *centre* lies
        inside the region, the cover contains **every pixel that intersects
        the region**, so a region smaller than a pixel, or the part of a
        boundary pixel whose centre lies outside, is never lost. It is a
        superset: a pixel is selected when its centre lies within
        ``healpy.max_pixrad(nside)`` (the largest centre-to-corner distance
        on the grid, the same safety distance ``query_disc(inclusive=True)``
        uses) of the region. For a cone that test is exact; for a box it is
        applied to the longitude/latitude bounding box of that disc, which
        may add a few pixels that only come close. Callers that need exact
        membership test positions with :meth:`contains`.

        Parameters
        ----------
        nside : int
            HEALPix NSIDE parameter.
        coordinate_frame : {"icrs", "galactic"}, default "icrs"
            Coordinate frame used by the HEALPix pixel indexing.
        nest : bool, default False
            HEALPix pixel ordering of the returned mask: RING when False,
            NESTED when True.

        Returns
        -------
        np.ndarray[bool]
            Length ``hp.nside2npix(nside)`` boolean mask, indexed in the
            requested ordering; always a superset of :meth:`healpix_mask`.
        """

    @abstractmethod
    def area_sr(self) -> float:
        """Approximate solid angle of the region in steradians."""

    # ------------------------------------------------------------------
    # Helpers used by subclasses / loaders
    # ------------------------------------------------------------------

    def _iter_atomic(self) -> list[SkyRegion]:
        """Return the list of non-union (cone/box) sub-regions."""
        return [self]

    def footprint(
        self,
        *,
        nside: int = DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
        coordinate_frame: str = DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    ) -> SkyFootprint:
        """Return a sparse HEALPix footprint for this region."""
        return SkyFootprint.from_mask(
            self.healpix_mask(nside, coordinate_frame=coordinate_frame),
            nside=nside,
            coordinate_frame=coordinate_frame,
        )


class ConeRegion(SkyRegion):
    """Circular cone-search region."""

    def __init__(self, ra_deg: float, dec_deg: float, radius_deg: float) -> None:
        if radius_deg <= 0:
            raise ValueError(f"radius_deg must be positive, got {radius_deg}")
        self.center = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
        self.radius = Angle(radius_deg, unit="deg")

    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        coords = SkyCoord(ra=ra_rad, dec=dec_rad, unit="rad", frame="icrs")
        return np.asarray(coords.separation(self.center) <= self.radius)

    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        npix = hp.nside2npix(nside)
        frame = _normalize_coordinate_frame(coordinate_frame)
        center = self.center.galactic if frame == "galactic" else self.center
        lon_rad = center.spherical.lon.rad
        lat_rad = center.spherical.lat.rad
        vec = hp.ang2vec(np.pi / 2 - lat_rad, lon_rad)
        ipix = hp.query_disc(nside, vec, self.radius.rad, nest=nest)
        mask = np.zeros(npix, dtype=bool)
        mask[ipix] = True
        return mask

    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        # Every point of a pixel lies within the margin of its centre, so a
        # pixel meets the cone only if its centre lies within
        # ``radius + margin`` of the cone centre: an exact centre-inside
        # query on the dilated disc.
        npix = hp.nside2npix(nside)
        frame = _normalize_coordinate_frame(coordinate_frame)
        center = self.center.galactic if frame == "galactic" else self.center
        vec = hp.ang2vec(np.pi / 2 - center.spherical.lat.rad, center.spherical.lon.rad)
        dilated = min(self.radius.rad + _cover_margin_rad(nside), np.pi)
        ipix = hp.query_disc(nside, vec, dilated, nest=nest)
        mask = np.zeros(npix, dtype=bool)
        mask[ipix] = True
        return mask

    def __repr__(self) -> str:
        return (
            f"SkyRegion.cone(ra={self.center.ra.deg:.4f}\u00b0, "
            f"dec={self.center.dec.deg:.4f}\u00b0, "
            f"radius={self.radius.deg:.4f}\u00b0)"
        )

    def area_sr(self) -> float:
        return float(2.0 * np.pi * (1.0 - np.cos(self.radius.rad)))


class BoxRegion(SkyRegion):
    """Rectangular box region centred at *(ra, dec)*."""

    def __init__(
        self,
        ra_deg: float,
        dec_deg: float,
        width_deg: float,
        height_deg: float,
    ) -> None:
        if width_deg <= 0 or height_deg <= 0:
            raise ValueError(
                f"width_deg and height_deg must be positive, "
                f"got width={width_deg}, height={height_deg}"
            )
        # Out-of-range extents are clamped symmetrically: a width spanning
        # more than the full RA circle saturates at 360 deg, and a height
        # spanning more than pole-to-pole saturates at 180 deg. Both
        # dimensions are handled the same way (clamp, not raise).
        if width_deg > 360:
            width_deg = 360.0
        if height_deg > 180:
            height_deg = 180.0
        self.center = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
        self.width = Angle(width_deg, unit="deg")
        self.height = Angle(height_deg, unit="deg")

    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        ra_deg = np.degrees(np.mod(ra_rad, 2 * np.pi))
        dec_deg = np.degrees(dec_rad)
        half_w = self.width.deg / 2
        half_h = self.height.deg / 2

        dec_ok = (dec_deg >= self.center.dec.deg - half_h) & (
            dec_deg <= self.center.dec.deg + half_h
        )

        ra_min = self.center.ra.deg - half_w
        ra_max = self.center.ra.deg + half_w

        if ra_min < 0:
            ra_ok = (ra_deg >= ra_min + 360) | (ra_deg <= ra_max)
        elif ra_max >= 360:
            ra_ok = (ra_deg >= ra_min) | (ra_deg <= ra_max - 360)
        else:
            ra_ok = (ra_deg >= ra_min) & (ra_deg <= ra_max)

        return ra_ok & dec_ok

    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        frame = _normalize_coordinate_frame(coordinate_frame)
        npix = hp.nside2npix(nside)
        half_h = self.height.rad / 2
        dec_c = self.center.dec.rad
        mask = np.zeros(npix, dtype=bool)
        if frame == "icrs":
            dec_min = max(dec_c - half_h, -np.pi / 2)
            dec_max = min(dec_c + half_h, np.pi / 2)
            ipix = np.asarray(
                hp.query_strip(
                    nside,
                    np.pi / 2 - dec_max,
                    np.pi / 2 - dec_min,
                    nest=nest,
                ),
                dtype=np.int64,
            )
            if ipix.size == 0:
                return mask
            centers = _healpix_pixel_centers(
                nside,
                ipix,
                coordinate_frame="icrs",
                nest=nest,
            )
            keep = self.contains(centers.ra.rad, centers.dec.rad)
            mask[ipix[keep]] = True
            return mask

        pixel_indices = np.arange(npix, dtype=np.int64)
        galactic = _healpix_pixel_centers(
            nside,
            pixel_indices,
            coordinate_frame="galactic",
            nest=nest,
        )
        icrs = galactic.icrs
        mask[:] = self.contains(icrs.ra.rad, icrs.dec.rad)
        return mask

    def _near_box(
        self, ra_rad: np.ndarray, dec_rad: np.ndarray, margin_rad: float
    ) -> np.ndarray:
        """``True`` where the disc of ``margin_rad`` around a point may meet the box.

        The disc's longitude/latitude bounding box spans ``dec +/- margin``
        and ``ra +/- arcsin(sin(margin) / cos(dec))`` (every longitude when
        the disc reaches a pole). A disc that meets the box has a bounding
        box overlapping it in both coordinates, so this is a superset test.
        """
        ra_rad = np.asarray(ra_rad, dtype=np.float64)
        dec_rad = np.asarray(dec_rad, dtype=np.float64)
        half_h = self.height.rad / 2
        dec_c = self.center.dec.rad
        dec_min = max(dec_c - half_h, -np.pi / 2)
        dec_max = min(dec_c + half_h, np.pi / 2)
        dec_ok = (dec_rad - margin_rad <= dec_max) & (dec_rad + margin_rad >= dec_min)

        half_w = self.width.rad / 2
        cos_dec = np.cos(dec_rad)
        sin_margin = np.sin(margin_rad)
        reaches_pole = cos_dec <= sin_margin
        ratio = np.where(reaches_pole, 1.0, sin_margin / np.maximum(cos_dec, 1e-300))
        half_span = np.arcsin(np.clip(ratio, 0.0, 1.0))
        offset = np.abs(np.mod(ra_rad - self.center.ra.rad + np.pi, 2 * np.pi) - np.pi)
        ra_ok = (
            reaches_pole
            | (half_w + half_span >= np.pi)
            | (offset <= half_w + half_span + 1e-12)
        )
        return dec_ok & ra_ok

    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        frame = _normalize_coordinate_frame(coordinate_frame)
        npix = hp.nside2npix(nside)
        margin = _cover_margin_rad(nside)
        mask = np.zeros(npix, dtype=bool)
        if frame == "icrs":
            half_h = self.height.rad / 2
            dec_c = self.center.dec.rad
            dec_min = max(dec_c - half_h - margin, -np.pi / 2)
            dec_max = min(dec_c + half_h + margin, np.pi / 2)
            ipix = np.asarray(
                hp.query_strip(
                    nside,
                    np.pi / 2 - dec_max,
                    np.pi / 2 - dec_min,
                    nest=nest,
                ),
                dtype=np.int64,
            )
            if ipix.size == 0:
                return mask
            centers = _healpix_pixel_centers(
                nside, ipix, coordinate_frame="icrs", nest=nest
            )
            keep = self._near_box(centers.ra.rad, centers.dec.rad, margin)
            mask[ipix[keep]] = True
            return mask

        galactic = _healpix_pixel_centers(
            nside,
            np.arange(npix, dtype=np.int64),
            coordinate_frame="galactic",
            nest=nest,
        )
        icrs = galactic.icrs
        mask[:] = self._near_box(icrs.ra.rad, icrs.dec.rad, margin)
        return mask

    def __repr__(self) -> str:
        return (
            f"SkyRegion.box(ra={self.center.ra.deg:.4f}\u00b0, "
            f"dec={self.center.dec.deg:.4f}\u00b0, "
            f"width={self.width.deg:.4f}\u00b0, "
            f"height={self.height.deg:.4f}\u00b0)"
        )

    def area_sr(self) -> float:
        half_h = self.height.rad / 2.0
        dec_c = self.center.dec.rad
        sin_d1 = np.sin(np.clip(dec_c + half_h, -np.pi / 2, np.pi / 2))
        sin_d2 = np.sin(np.clip(dec_c - half_h, -np.pi / 2, np.pi / 2))
        return float(self.width.rad * (sin_d1 - sin_d2))


class UnionRegion(SkyRegion):
    """Union of multiple regions — a source in *any* sub-region is included."""

    def __init__(self, sub_regions: list[SkyRegion]) -> None:
        self._sub_regions = sub_regions

    @classmethod
    def create(cls, regions: list[SkyRegion]) -> SkyRegion:
        """Create a union, flattening nested unions.

        Returns the sole element directly if *regions* has length 1.
        """
        if not regions:
            raise ValueError("union() requires at least one region")
        flat: list[SkyRegion] = []
        for r in regions:
            if isinstance(r, UnionRegion):
                flat.extend(r._sub_regions)
            else:
                flat.append(r)
        if len(flat) == 1:
            return flat[0]
        return cls(flat)

    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(ra_rad), dtype=bool)
        for sub in self._sub_regions:
            mask |= sub.contains(ra_rad, dec_rad)
        return mask

    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        npix = hp.nside2npix(nside)
        mask = np.zeros(npix, dtype=bool)
        for sub in self._sub_regions:
            mask |= sub.healpix_mask(
                nside, coordinate_frame=coordinate_frame, nest=nest
            )
        return mask

    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        npix = hp.nside2npix(nside)
        mask = np.zeros(npix, dtype=bool)
        for sub in self._sub_regions:
            mask |= sub.healpix_cover(
                nside, coordinate_frame=coordinate_frame, nest=nest
            )
        return mask

    def _iter_atomic(self) -> list[SkyRegion]:
        return list(self._sub_regions)

    def __repr__(self) -> str:
        n = len(self._sub_regions)
        return f"SkyRegion.union({n} sub-regions)"

    def area_sr(self, *, nside: int = 512) -> float:
        """Approximate the union area by counting HEALPix pixels in the mask.

        Parameters
        ----------
        nside
            HEALPix resolution used for the discretization. Larger ``nside``
            improves accuracy for unions of small regions; smaller ``nside``
            is sufficient for large unions and runs faster. Defaults to 512.
        """
        mask = self.healpix_mask(nside)
        return float(int(mask.sum()) * pixel_solid_angle(nside))
