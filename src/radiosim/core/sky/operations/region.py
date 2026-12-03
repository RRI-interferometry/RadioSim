"""Sky region filter for spatial subsetting of sky models.

Loader integration follows a dual convention (see
:mod:`radiosim.core.sky.support.region_filter`):

- **Network catalogs** (VizieR, RACS) ask the server for a region that
  contains the requested one, then apply a client-side trim that alone
  decides membership, so results match RadioSim region semantics exactly.
- **File and synthetic loaders** apply client-side filtering after the
  table or map is built (point paths via
  :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`,
  HEALPix paths via mask cropping).

Use :meth:`~radiosim.core.sky.containers.model.SkyModel.filter_region` to
subset an already-built model with the same semantics.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Any, cast

import numpy as np
from astropy.coordinates import Angle, SkyCoord

from ..containers.footprint import (
    DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    SkyFootprint,
    _normalize_coordinate_frame,
)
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
        """Solid angle of the region in steradians.

        Cones and boxes use their closed forms; a union is computed exactly
        (see :meth:`UnionRegion.area_sr`), so no implementation depends on a
        pixelization or a user-chosen resolution.
        """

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
        # A radius of 180 deg or more contains the whole sphere.
        return float(2.0 * np.pi * (1.0 - np.cos(min(_radians(self.radius), np.pi))))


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

    def area_sr(self) -> float:
        """Exact solid angle of the union in steradians.

        The members are grouped into connected components by a pairwise
        overlap test (exact for two cones and for two boxes, a conservative
        bounding-box test for a cone and a box). A component of one member
        contributes that member's closed-form :meth:`area_sr`, so a union of
        pairwise disjoint members is exactly the sum of their areas. Two
        overlapping cones contribute ``cap_1 + cap_2 - lens`` with the
        closed-form spherical lens (Gauss-Bonnet, evaluated through
        half-angle and L'Huilier formulas so small caps keep full relative
        precision). Any other component (overlapping boxes, a cone and a
        box, three or more members) is integrated exactly in ``sin(dec)``:
        its declination range is split at every member's extreme or
        pole-crossing declination, every box edge, and every crossing of two
        member boundaries, so within each band the union's cross-section is a
        fixed set of arcs whose ends are box meridians (constant RA) or cone
        boundaries; a cone boundary's contribution over a band is half the
        cone's area in that band, which is itself a closed-form cap-cap
        intersection. No step is approximate, so the result is deterministic,
        independent of any pixelization, and exact up to floating-point
        rounding.

        Accuracy: an overlapping component agrees with independent 30-digit
        oracles to better than ``1e-13`` relative (measured on hundreds of
        random cone/box unions from 0.1 deg to 60 deg, at the poles and
        across RA 0). An isolated member carries the rounding of its own
        closed form, which for a cone's ``2 pi (1 - cos r)`` is at most about
        ``2.3e-16 / r**2`` relative (``3e-10`` at ``r = 0.05 deg``). The
        relative error of the union is therefore below ``1e-9`` for members
        of 0.05 deg and larger.

        Cost: the band sweep grows roughly as the cube of the number of
        mutually overlapping members (measured on one osx-arm64 machine:
        about 5 ms for 10 overlapping sub-degree members, 60 ms for 30 and
        0.3 s for 60). Members proven disjoint from all others add only their
        closed forms.

        Returns
        -------
        float
            Solid angle in steradians, in ``(0, 4 pi]``.

        Raises
        ------
        TypeError
            If a member is neither a :class:`ConeRegion`, a :class:`BoxRegion`
            nor a union of them.
        """
        return _union_area_sr(self._area_members())

    def _area_members(self) -> list[_Cap | _Box]:
        """Flatten the members, nested unions included, for :meth:`area_sr`."""
        members: list[_Cap | _Box] = []
        for region in self._sub_regions:
            if isinstance(region, UnionRegion):
                members.extend(region._area_members())
            elif isinstance(region, ConeRegion):
                members.append(_Cap(region))
            elif isinstance(region, BoxRegion):
                members.append(_Box(region))
            else:
                raise TypeError(
                    "UnionRegion.area_sr supports cone, box and union members "
                    f"only; got {type(region).__name__}."
                )
        return members


# ---------------------------------------------------------------------------
# Exact solid angle of a union of cones and boxes
# ---------------------------------------------------------------------------

_TWO_PI = 2.0 * np.pi
_HALF_PI = 0.5 * np.pi


def _radians(angle: object) -> float:
    """``angle.rad`` as a float; astropy's angle attributes are untyped."""
    return float(cast(Any, angle).rad)


class _Cap:
    """A cone member in radians: centre ``(ra, dec)``, radius in ``(0, pi]``."""

    __slots__ = ("area", "cos_dec", "cos_r", "dec", "ra", "radius", "sin_dec")

    def __init__(self, region: ConeRegion) -> None:
        self.ra = _radians(region.center.ra)
        self.dec = _radians(region.center.dec)
        self.radius = min(_radians(region.radius), np.pi)
        self.area = float(region.area_sr())
        self.sin_dec = float(np.sin(self.dec))
        self.cos_dec = float(np.cos(self.dec))
        self.cos_r = float(np.cos(self.radius))

    def dec_breakpoints(self) -> list[float]:
        """Declinations where the cross-section appears, vanishes or closes.

        Below ``dec - radius`` (or, past the south pole, below the folded
        ``-pi - (dec - radius)``) the parallel misses the cap or lies wholly
        inside it, and likewise above ``dec + radius``.
        """
        low = self.dec - self.radius
        high = self.dec + self.radius
        low = low if low >= -_HALF_PI else -np.pi - low
        high = high if high <= _HALF_PI else np.pi - high
        return [
            float(np.clip(low, -_HALF_PI, _HALF_PI)),
            float(np.clip(high, -_HALF_PI, _HALF_PI)),
        ]

    def state(self, dec: float) -> tuple[str, float]:
        """``("empty"|"full"|"arc", half_width)`` of the parallel at ``dec``."""
        if abs(dec - self.dec) >= self.radius:
            return "empty", 0.0
        # Farthest point of the parallel from the centre: pi - |dec + dec_0|.
        if np.pi - abs(dec + self.dec) <= self.radius:
            return "full", np.pi
        ratio = (self.cos_r - np.sin(dec) * self.sin_dec) / (np.cos(dec) * self.cos_dec)
        return "arc", float(np.arccos(np.clip(ratio, -1.0, 1.0)))

    def band_areas(self, edges: np.ndarray) -> np.ndarray:
        """Solid angle of the cap inside each band ``[edges[i], edges[i + 1]]``.

        A band's area is a difference of two cap-cap intersections with a
        polar cap. The pole on the band's own side is used, so the polar cap
        stays the smaller of the two and the difference keeps its precision
        near either pole.
        """
        edges = np.asarray(edges, dtype=np.float64)
        north = _cap_intersection_area(
            self.radius, _HALF_PI - edges, _HALF_PI - self.dec
        )
        south = _cap_intersection_area(
            self.radius, _HALF_PI + edges, _HALF_PI + self.dec
        )
        mids = 0.5 * (edges[:-1] + edges[1:])
        return np.where(mids >= 0.0, north[:-1] - north[1:], south[1:] - south[:-1])


class _Box:
    """A box member in radians: RA arc ``[ra_lo, ra_lo + width]``, Dec band."""

    __slots__ = ("area", "dec_hi", "dec_lo", "ra_lo", "width")

    def __init__(self, region: BoxRegion) -> None:
        half_w = _radians(region.width) / 2.0
        half_h = _radians(region.height) / 2.0
        dec_c = _radians(region.center.dec)
        self.ra_lo = _radians(region.center.ra) - half_w
        self.width = min(2.0 * half_w, _TWO_PI)
        self.dec_lo = float(max(dec_c - half_h, -_HALF_PI))
        self.dec_hi = float(min(dec_c + half_h, _HALF_PI))
        self.area = float(region.area_sr())

    @property
    def full_ra(self) -> bool:
        return self.width >= _TWO_PI


def _cap_area(radius: np.ndarray | float) -> np.ndarray:
    """``2 pi (1 - cos r)`` in the cancellation-free form ``4 pi sin^2(r / 2)``."""
    return 4.0 * np.pi * np.sin(0.5 * np.minimum(radius, np.pi)) ** 2


def _cap_intersection_area(
    r1: np.ndarray | float, r2: np.ndarray | float, d: np.ndarray | float
) -> np.ndarray:
    """Solid angle of the intersection of two spherical caps.

    ``r1`` and ``r2`` are the angular radii (clipped to ``[0, pi]``) and ``d``
    the angular separation of the centres (clipped to ``[0, pi]``); all three
    broadcast. Four regimes: disjoint (``d >= r1 + r2``), nested
    (``d <= |r1 - r2|``), complements disjoint (``r1 + r2 + d >= 2 pi``, the
    union is the sphere), and the lens. For the lens, Gauss-Bonnet on its
    two-arc boundary gives

        ``A = 2 phi_1 (1 - cos r1) + 2 phi_2 (1 - cos r2) - 2 E``

    where ``phi_i`` is the angle at centre ``i`` of the triangle (centre 1,
    centre 2, vertex) with sides ``r1, r2, d``, and ``E`` is its spherical
    excess. ``phi_i`` come from the spherical half-angle formula and ``E``
    from L'Huilier's theorem, both in terms of ``s - side`` differences of
    the inputs, so the result keeps full relative precision for small caps.
    """
    r1 = np.clip(np.asarray(r1, dtype=np.float64), 0.0, np.pi)
    r2 = np.clip(np.asarray(r2, dtype=np.float64), 0.0, np.pi)
    d = np.clip(np.asarray(d, dtype=np.float64), 0.0, np.pi)
    r1, r2, d = np.broadcast_arrays(r1, r2, d)

    disjoint = d >= r1 + r2
    nested = d <= np.abs(r1 - r2)
    covers_sphere = (r1 + r2 + d >= _TWO_PI) & ~nested & ~disjoint
    lens = ~(disjoint | nested | covers_sphere)

    a1 = _cap_area(r1)
    a2 = _cap_area(r2)
    out = np.zeros(r1.shape, dtype=np.float64)
    out = np.where(nested, np.minimum(a1, a2), out)
    out = np.where(covers_sphere, a1 + a2 - 4.0 * np.pi, out)
    if np.any(lens):
        x1, x2, xd = r1[lens], r2[lens], d[lens]
        s = 0.5 * (x1 + x2 + xd)
        s_1 = 0.5 * (x2 + xd - x1)  # s - r1
        s_2 = 0.5 * (x1 + xd - x2)  # s - r2
        s_d = 0.5 * (x1 + x2 - xd)  # s - d
        sin_s, sin_1, sin_2, sin_d = np.sin(s), np.sin(s_1), np.sin(s_2), np.sin(s_d)
        phi_1 = 2.0 * np.arctan2(np.sqrt(sin_1 * sin_d), np.sqrt(sin_s * sin_2))
        phi_2 = 2.0 * np.arctan2(np.sqrt(sin_2 * sin_d), np.sqrt(sin_s * sin_1))
        excess = 4.0 * np.arctan(
            np.sqrt(
                np.tan(0.5 * s)
                * np.tan(0.5 * s_1)
                * np.tan(0.5 * s_2)
                * np.tan(0.5 * s_d)
            )
        )
        lens_area = (
            4.0 * phi_1 * np.sin(0.5 * x1) ** 2
            + 4.0 * phi_2 * np.sin(0.5 * x2) ** 2
            - 2.0 * excess
        )
        out = out.copy()
        out[lens] = np.clip(lens_area, 0.0, np.minimum(a1[lens], a2[lens]))
    return out


def _separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Angular distance (Vincenty form, accurate at every separation)."""
    d_ra = ra2 - ra1
    num_1 = np.cos(dec2) * np.sin(d_ra)
    num_2 = np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(d_ra)
    den = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(d_ra)
    return float(np.arctan2(np.hypot(num_1, num_2), den))


def _arcs_overlap(lo_1: float, width_1: float, lo_2: float, width_2: float) -> bool:
    """Whether two RA arcs ``[lo, lo + width]`` share an interior point."""
    if width_1 >= _TWO_PI or width_2 >= _TWO_PI:
        return True
    offset = float(np.mod(lo_2 - lo_1, _TWO_PI))
    return offset < width_1 or (_TWO_PI - offset) < width_2


def _may_overlap(a: _Cap | _Box, b: _Cap | _Box) -> bool:
    """``False`` only when ``a`` and ``b`` provably share no area."""
    if isinstance(a, _Box) and isinstance(b, _Cap):
        a, b = b, a
    if isinstance(a, _Cap) and isinstance(b, _Cap):
        return _separation(a.ra, a.dec, b.ra, b.dec) < a.radius + b.radius
    if isinstance(a, _Box) and isinstance(b, _Box):
        return max(a.dec_lo, b.dec_lo) < min(a.dec_hi, b.dec_hi) and _arcs_overlap(
            a.ra_lo, a.width, b.ra_lo, b.width
        )
    assert isinstance(a, _Cap) and isinstance(b, _Box)
    # Conservative: the cap's longitude/latitude bounding box against the box.
    cap_lo = max(a.dec - a.radius, -_HALF_PI)
    cap_hi = min(a.dec + a.radius, _HALF_PI)
    if not max(cap_lo, b.dec_lo) < min(cap_hi, b.dec_hi):
        return False
    if abs(a.dec) + a.radius >= _HALF_PI:  # the cap reaches a pole
        return True
    half_span = float(np.arcsin(min(np.sin(a.radius) / a.cos_dec, 1.0)))
    return _arcs_overlap(a.ra - half_span, 2.0 * half_span, b.ra_lo, b.width)


def _circle_crossing_decs(
    ra_1: float, dec_1: float, r_1: float, ra_2: float, dec_2: float, r_2: float
) -> list[float]:
    """Declinations of the (up to two) crossings of two circles on the sphere.

    A circle is the boundary of the cap of angular radius ``r`` about
    ``(ra, dec)``; a meridian is the circle of radius ``pi / 2`` about the
    equatorial point 90 deg east of it. A crossing lies at distance ``r_1``
    from centre 1, at bearing ``beta +/- phi_1`` where ``beta`` is the
    bearing of centre 2 and ``phi_1`` the angle at centre 1 of the triangle
    with sides ``r_1, r_2, d`` (spherical half-angle formula, which stays
    accurate for small and nearly concentric circles). Spurious extra
    breakpoints are harmless to the sweep, so no orientation filter is
    applied.
    """
    d = _separation(ra_1, dec_1, ra_2, dec_2)
    if not (abs(r_1 - r_2) < d < r_1 + r_2 and r_1 + r_2 + d < _TWO_PI):
        return []
    s = 0.5 * (r_1 + r_2 + d)
    sin_1 = np.sin(0.5 * (r_2 + d - r_1))
    sin_2 = np.sin(0.5 * (r_1 + d - r_2))
    sin_d = np.sin(0.5 * (r_1 + r_2 - d))
    phi_1 = 2.0 * np.arctan2(np.sqrt(sin_1 * sin_d), np.sqrt(np.sin(s) * sin_2))
    d_ra = ra_2 - ra_1
    bearing = np.arctan2(
        np.sin(d_ra) * np.cos(dec_2),
        np.cos(dec_1) * np.sin(dec_2) - np.sin(dec_1) * np.cos(dec_2) * np.cos(d_ra),
    )
    return [
        float(
            np.arcsin(
                np.clip(
                    np.sin(dec_1) * np.cos(r_1)
                    + np.cos(dec_1) * np.sin(r_1) * np.cos(bearing + sign * phi_1),
                    -1.0,
                    1.0,
                )
            )
        )
        for sign in (-1.0, 1.0)
    ]


def _union_arcs(
    arcs: list[tuple[float, float, int, int]],
) -> tuple[float, list[tuple[int, int]]] | None:
    """Union of RA arcs ``(raw_lo, width, lo_owner, hi_owner)`` on the circle.

    Returns ``None`` when the union is the whole circle, otherwise the union
    length and, for each union arc, the endpoint owners of its two ends.
    """
    ordered = sorted(
        (float(np.mod(lo, _TWO_PI)), width, lo_owner, hi_owner)
        for lo, width, lo_owner, hi_owner in arcs
    )
    merged: list[list[float | int]] = []
    for start, width, lo_owner, hi_owner in ordered:
        end = start + width
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
                merged[-1][3] = hi_owner
        else:
            merged.append([start, end, lo_owner, hi_owner])
    # The last arc may wrap past 2 pi onto the first ones.
    while len(merged) > 1 and float(merged[-1][1]) - _TWO_PI >= float(merged[0][0]):
        first = merged.pop(0)
        if float(first[1]) + _TWO_PI > float(merged[-1][1]):
            merged[-1][1] = float(first[1]) + _TWO_PI
            merged[-1][3] = first[3]
    if float(merged[-1][1]) - float(merged[-1][0]) >= _TWO_PI:
        return None
    length = sum(float(end) - float(start) for start, end, _, _ in merged)
    return length, [(int(lo), int(hi)) for _, _, lo, hi in merged]


def _union_area_sweep(members: list[_Cap | _Box]) -> float:
    """Exact union area of overlapping members by banding in declination."""
    breaks: list[float] = [-_HALF_PI, _HALF_PI]
    for m in members:
        if isinstance(m, _Cap):
            breaks.extend(m.dec_breakpoints())
        else:
            breaks.extend((m.dec_lo, m.dec_hi))
    for i, a in enumerate(members):
        for b in members[i + 1 :]:
            if isinstance(a, _Cap) and isinstance(b, _Cap):
                breaks.extend(
                    _circle_crossing_decs(a.ra, a.dec, a.radius, b.ra, b.dec, b.radius)
                )
                continue
            cap, box = (a, b) if isinstance(a, _Cap) else (b, a)
            if not (isinstance(cap, _Cap) and isinstance(box, _Box)) or box.full_ra:
                continue
            for edge in (box.ra_lo, box.ra_lo + box.width):
                breaks.extend(
                    _circle_crossing_decs(
                        cap.ra, cap.dec, cap.radius, edge + _HALF_PI, 0.0, _HALF_PI
                    )
                )
    edges = np.unique(
        np.clip(np.asarray(breaks, dtype=np.float64), -_HALF_PI, _HALF_PI)
    )
    lows, highs = edges[:-1], edges[1:]
    # sin(high) - sin(low) without cancellation.
    dz = 2.0 * np.cos(0.5 * (lows + highs)) * np.sin(0.5 * (highs - lows))
    # Half the cap's area in each band: the integral of its half-width.
    half_width_integrals = {
        k: 0.5 * m.band_areas(edges)
        for k, m in enumerate(members)
        if isinstance(m, _Cap)
    }

    terms: list[float] = []
    for band, (low, high) in enumerate(zip(lows, highs, strict=True)):
        mid = 0.5 * (low + high)
        # Endpoint owner ``2 k`` is member k's low RA end, ``2 k + 1`` its high end.
        arcs: list[tuple[float, float, int, int]] = []
        constants: dict[int, float] = {}
        half_widths: dict[int, float] = {}
        full = False
        for k, m in enumerate(members):
            if isinstance(m, _Cap):
                state, half = m.state(mid)
                if state == "empty":
                    continue
                if state == "full":
                    full = True
                    break
                arcs.append((m.ra - half, 2.0 * half, 2 * k, 2 * k + 1))
                constants[2 * k], constants[2 * k + 1] = m.ra, m.ra
                half_widths[k] = half
            else:
                if not m.dec_lo < mid < m.dec_hi:
                    continue
                if m.full_ra:
                    full = True
                    break
                arcs.append((m.ra_lo, m.width, 2 * k, 2 * k + 1))
                constants[2 * k], constants[2 * k + 1] = m.ra_lo, m.ra_lo + m.width
        if full:
            terms.append(_TWO_PI * float(dz[band]))
            continue
        if not arcs:
            continue
        union = _union_arcs(arcs)
        if union is None:
            terms.append(_TWO_PI * float(dz[band]))
            continue
        length_mid, owners = union
        # Within a band no two endpoints cross, so the union length is
        # sum(hi - lo) over its arcs plus a fixed multiple of 2 pi.
        constant = 0.0
        variable = 0.0
        variable_mid = 0.0
        for lo_owner, hi_owner in owners:
            constant += constants[hi_owner] - constants[lo_owner]
            for owner in (lo_owner, hi_owner):
                k = owner // 2
                if k in half_widths:
                    variable += float(half_width_integrals[k][band])
                    variable_mid += half_widths[k]
        wraps = round((length_mid - constant - variable_mid) / _TWO_PI)
        terms.append((constant + _TWO_PI * wraps) * float(dz[band]) + variable)
    return float(min(max(math.fsum(terms), 0.0), 4.0 * np.pi))


def _union_area_sr(members: list[_Cap | _Box]) -> float:
    """Solid angle of a union of cap and box members (see ``UnionRegion.area_sr``)."""
    parent = list(range(len(members)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(members):
        for j in range(i + 1, len(members)):
            if _may_overlap(a, members[j]):
                parent[find(i)] = find(j)
    components: dict[int, list[_Cap | _Box]] = {}
    for i, m in enumerate(members):
        components.setdefault(find(i), []).append(m)

    areas: list[float] = []
    for group in components.values():
        if len(group) == 1:
            areas.append(group[0].area)
        elif len(group) == 2 and all(isinstance(m, _Cap) for m in group):
            a, b = group
            assert isinstance(a, _Cap) and isinstance(b, _Cap)
            lens = float(
                _cap_intersection_area(
                    a.radius, b.radius, _separation(a.ra, a.dec, b.ra, b.dec)
                )
            )
            # Cancellation-free cap areas, so the lens path keeps full
            # relative precision for small cones.
            areas.append(float(_cap_area(a.radius)) + float(_cap_area(b.radius)) - lens)
        else:
            areas.append(_union_area_sweep(group))
    return float(min(math.fsum(areas), 4.0 * np.pi))
