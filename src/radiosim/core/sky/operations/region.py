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
from importlib import import_module
from typing import Any, NoReturn, cast

import numpy as np
from typing_extensions import override

from ..containers.footprint import (
    DEFAULT_COVERAGE_FOOTPRINT_COORDINATE_FRAME,
    DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    SkyFootprint,
    _normalize_coordinate_frame,
)
from ..support.healpy import lazy_healpy as hp

logger = logging.getLogger(__name__)

# astropy ships no type stubs: its coordinate classes enter as ``Any`` here.
_astropy_coordinates: Any = import_module("astropy.coordinates")
Angle: Any = _astropy_coordinates.Angle
SkyCoord: Any = _astropy_coordinates.SkyCoord


def _healpix_pixel_centers(
    nside: int,
    pixel_indices: np.ndarray,
    *,
    coordinate_frame: str,
    nest: bool = False,
) -> Any:
    theta, phi = hp.pix2ang(nside, pixel_indices, nest=nest)
    lat_rad = np.pi / 2 - theta
    if coordinate_frame == "galactic":
        return SkyCoord(l=phi, b=lat_rad, unit="rad", frame="galactic")
    return SkyCoord(ra=phi, dec=lat_rad, unit="rad", frame="icrs")


def _query_strip(
    nside: int, theta_min: float, theta_max: float, *, nest: bool
) -> np.ndarray:
    """Pixels whose centres have colatitude in ``[theta_min, theta_max]``.

    Always asks healpy in RING order and renumbers for NEST: healpy 1.18 ends
    the whole process (an uncaught C++ exception) on
    ``query_strip(..., nest=True)``, so it can be neither used nor caught.
    """
    ipix = np.asarray(hp.query_strip(nside, theta_min, theta_max), dtype=np.int64)
    if not nest or ipix.size == 0:
        return ipix
    return np.asarray(hp.ring2nest(nside, ipix), dtype=np.int64)


def _cover_margin_rad(nside: int) -> float:
    """Distance bound from a pixel centre to any point of that pixel.

    ``healpy.max_pixrad`` is the largest centre-to-corner distance on the
    grid; HEALPix itself dilates by it for inclusive queries. The relative
    pad absorbs rounding only.
    """
    return float(hp.max_pixrad(nside)) * (1.0 + 1e-6)


class SkyRegion(ABC):
    """Sky region filter: a sky circle, a coordinate range, a sky rectangle, or
    a union of them.

    Construct one with :meth:`sky_circle`, :meth:`coordinate_range`,
    :meth:`sky_rectangle` or :meth:`union`. The shape is always chosen by name;
    the retired ``box`` (whose ``width`` read either as a span of right
    ascension or as an angle on the sky) and ``cone`` are rejected with the
    names of their replacements.

    Examples
    --------
    >>> region = SkyRegion.sky_circle(ra_deg=83.6, dec_deg=22.0, radius_deg=5.0)
    >>> region = SkyRegion.coordinate_range(
    ...     ra_min_deg=170.0, ra_max_deg=190.0, dec_min_deg=-35.0, dec_max_deg=-25.0
    ... )
    >>> region = SkyRegion.sky_rectangle(
    ...     ra_deg=180.0, dec_deg=-30.0, width_deg=20.0, height_deg=10.0
    ... )
    >>> region = SkyRegion.union(
    ...     [
    ...         SkyRegion.sky_circle(83.6, 22.0, 5.0),
    ...         SkyRegion.coordinate_range(350.0, 10.0, -5.0, 5.0),
    ...     ]
    ... )
    """

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def sky_circle(
        cls, ra_deg: float, dec_deg: float, radius_deg: float
    ) -> SkyCircleRegion:
        """Every point within ``radius_deg`` of a centre, by great-circle distance.

        A point is inside when its great-circle separation from the centre,
        computed in float64, is at most the radius (``<=``). A point exactly on
        the boundary is decided by that computed separation, whose rounding can
        put it on either side. A radius of 180 deg is the whole sky.

        Parameters
        ----------
        ra_deg : float
            Right ascension of the centre (ICRS, degrees; wrapped into
            [0, 360)).
        dec_deg : float
            Declination of the centre (ICRS, degrees, in [-90, 90]).
        radius_deg : float
            Angular radius (degrees, in (0, 180]).
        """
        return SkyCircleRegion(ra_deg, dec_deg, radius_deg)

    @classmethod
    def coordinate_range(
        cls,
        ra_min_deg: float,
        ra_max_deg: float,
        dec_min_deg: float,
        dec_max_deg: float,
    ) -> CoordinateRangeRegion:
        """Every point whose coordinates lie within explicit bounds.

        Right ascension runs from ``ra_min_deg`` eastward to ``ra_max_deg``;
        a minimum greater than the maximum wraps through right ascension 0
        (``350`` to ``10`` is 20 deg wide), and ``0`` to ``360`` is every right
        ascension. Declination runs from ``dec_min_deg`` to ``dec_max_deg``,
        which may reach either pole exactly; a range that touches a pole holds
        that pole whatever its right ascension. A source's coordinates are
        compared in radians with ``np.radians`` of each bound (``<=`` and
        ``>=``), so a source placed with ``np.radians(bound)`` lies on the
        bound and is inside.

        Parameters
        ----------
        ra_min_deg, ra_max_deg : float
            Right-ascension bounds (ICRS, degrees, in [0, 360], not equal, and
            not ``360`` and ``0``, which name one right ascension).
        dec_min_deg, dec_max_deg : float
            Declination bounds (ICRS, degrees, ``-90 <= min < max <= 90``). A
            region that extends across a pole is a :meth:`sky_rectangle`.
        """
        return CoordinateRangeRegion(ra_min_deg, ra_max_deg, dec_min_deg, dec_max_deg)

    @classmethod
    def sky_rectangle(
        cls,
        ra_deg: float,
        dec_deg: float,
        width_deg: float,
        height_deg: float,
    ) -> SkyRectangleRegion:
        """A rectangle on the gnomonic (tangent) plane centred on a sky position.

        On the plane tangent to the sphere at the centre, the rectangle spans
        ``tan(width / 2)`` on either side along the east-west axis and
        ``tan(height / 2)`` along the north-south axis, so its full angular
        width and height, measured along those axes through the centre, are
        ``width_deg`` and ``height_deg``. Its edges are great-circle arcs and
        it may hold a celestial pole. A point is inside when each of four edge
        dot products, computed in float64, is not negative; a point exactly on
        an edge is decided by that computed value and can fall on either side.
        At a centre on
        a pole the axes follow the centre's right ascension: the width runs
        along the meridians ``ra_deg - 90`` and ``ra_deg + 90``, the height
        along ``ra_deg`` and ``ra_deg + 180`` (the limit of the axes at nearby
        centres of the same right ascension).

        Parameters
        ----------
        ra_deg, dec_deg : float
            The centre (ICRS, degrees, right ascension in [0, 360], declination
            in [-90, 90]).
        width_deg, height_deg : float
            Full angular width (east-west) and height (north-south), degrees,
            each in (0, 180): a gnomonic plane covers less than a hemisphere.
        """
        return SkyRectangleRegion(ra_deg, dec_deg, width_deg, height_deg)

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

    @classmethod
    def box(cls, *_args: object, **_kwargs: object) -> NoReturn:
        """Retired: raises, naming the two shapes that replace it."""
        raise ValueError(
            "SkyRegion.box is retired: its width read either as a span of right "
            "ascension or as an angle on the sky. Use "
            "SkyRegion.coordinate_range(ra_min_deg, ra_max_deg, dec_min_deg, "
            "dec_max_deg) for explicit right-ascension and declination bounds, or "
            "SkyRegion.sky_rectangle(ra_deg, dec_deg, width_deg, height_deg) for "
            "an angular rectangle centred on a sky position."
        )

    @classmethod
    def cone(cls, *_args: object, **_kwargs: object) -> NoReturn:
        """Retired: raises, naming the shape that replaces it."""
        raise ValueError(
            "SkyRegion.cone is retired: use SkyRegion.sky_circle(ra_deg, dec_deg, "
            "radius_deg), the same great-circle circle."
        )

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
        uses) of the region. For a sky circle that test is exact; for a
        coordinate range it is applied to the longitude/latitude bounding box
        of that disc, and for a sky rectangle to each of its four edge
        hemispheres, so both may add a few pixels that only come close. Callers that need exact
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

        Circles, coordinate ranges and rectangles use their closed forms; a
        union is computed exactly
        (see :meth:`UnionRegion.area_sr`), so no implementation depends on a
        pixelization or a user-chosen resolution.
        """

    # ------------------------------------------------------------------
    # Helpers used by subclasses / loaders
    # ------------------------------------------------------------------

    def _iter_atomic(self) -> list[SkyRegion]:
        """Return the list of non-union sub-regions."""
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


class SkyCircleRegion(SkyRegion):
    """Every point whose computed great-circle separation from a centre is at
    most a radius."""

    def __init__(self, ra_deg: float, dec_deg: float, radius_deg: float) -> None:
        _require_finite(ra_deg=ra_deg, dec_deg=dec_deg, radius_deg=radius_deg)
        _require_dec(dec_deg)
        if not 0.0 < radius_deg <= 180.0:
            raise ValueError(
                f"radius_deg must be in (0, 180] degrees, got {radius_deg}: a "
                "radius of 180 is the whole sky"
            )
        self.center = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
        self.radius = Angle(radius_deg, unit="deg")

    @override
    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        coords = SkyCoord(ra=ra_rad, dec=dec_rad, unit="rad", frame="icrs")
        return np.asarray(coords.separation(self.center) <= self.radius)

    @override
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

    @override
    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        # Every point of a pixel lies within the margin of its centre, so a
        # pixel meets the circle only if its centre lies within
        # ``radius + margin`` of the circle's centre: an exact centre-inside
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

    @override
    def __repr__(self) -> str:
        return (
            f"SkyRegion.sky_circle(ra={self.center.ra.deg:.4f}°, "
            f"dec={self.center.dec.deg:.4f}°, "
            f"radius={self.radius.deg:.4f}°)"
        )

    @override
    def area_sr(self) -> float:
        # A radius of 180 deg or more contains the whole sky.
        return float(2.0 * np.pi * (1.0 - np.cos(min(_radians(self.radius), np.pi))))


def _require_finite(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number, got {value!r}")


def _require_dec(dec_deg: float) -> None:
    """Refuse a centre declination outside [-90, 90]."""
    if not -90.0 <= dec_deg <= 90.0:
        raise ValueError(f"dec_deg must be in [-90, 90], got {dec_deg}")


def _require_ra_and_dec(ra_deg: float, dec_deg: float) -> None:
    """Refuse a centre outside right ascension [0, 360] or declination [-90, 90]."""
    if not 0.0 <= ra_deg <= 360.0:
        raise ValueError(f"ra_deg must be in [0, 360], got {ra_deg}")
    _require_dec(dec_deg)


class CoordinateRangeRegion(SkyRegion):
    """Every point with right ascension and declination within explicit bounds.

    See :meth:`SkyRegion.coordinate_range`. Right ascension runs eastward from
    ``ra_min`` to ``ra_max`` (wrapping through 0 when ``ra_min > ra_max``); a
    source whose radians equal ``np.radians`` of a bound is inside, and a
    declination bound at a pole holds that pole whatever its right ascension.
    """

    def __init__(
        self,
        ra_min_deg: float,
        ra_max_deg: float,
        dec_min_deg: float,
        dec_max_deg: float,
    ) -> None:
        _require_finite(
            ra_min_deg=ra_min_deg,
            ra_max_deg=ra_max_deg,
            dec_min_deg=dec_min_deg,
            dec_max_deg=dec_max_deg,
        )
        for name, value in (("ra_min_deg", ra_min_deg), ("ra_max_deg", ra_max_deg)):
            if not 0.0 <= value <= 360.0:
                raise ValueError(f"{name} must be in [0, 360], got {value}")
        if ra_min_deg == ra_max_deg:
            raise ValueError(
                f"ra_min_deg and ra_max_deg are equal ({ra_min_deg}): give 0 and "
                "360 for every right ascension, or two different bounds"
            )
        if ra_min_deg == 360.0 and ra_max_deg == 0.0:
            raise ValueError(
                "ra_min_deg 360 and ra_max_deg 0 are the same right ascension, a "
                "range of width 0: give 0 and 360 for every right ascension, or "
                "two different bounds"
            )
        for name, value in (("dec_min_deg", dec_min_deg), ("dec_max_deg", dec_max_deg)):
            if not -90.0 <= value <= 90.0:
                raise ValueError(
                    f"{name} must be in [-90, 90], got {value}: a coordinate range "
                    "cannot extend across a pole; use SkyRegion.sky_rectangle for a "
                    "region that does"
                )
        if not dec_min_deg < dec_max_deg:
            raise ValueError(
                f"dec_min_deg must be less than dec_max_deg, got {dec_min_deg} "
                f"and {dec_max_deg}"
            )
        self.ra_min_deg = float(ra_min_deg)
        self.ra_max_deg = float(ra_max_deg)
        self.dec_min_deg = float(dec_min_deg)
        self.dec_max_deg = float(dec_max_deg)

    @property
    def ra_span_deg(self) -> float:
        """Width of the right-ascension range, degrees, in (0, 360]."""
        if self.ra_min_deg < self.ra_max_deg:
            return self.ra_max_deg - self.ra_min_deg
        return self.ra_max_deg - self.ra_min_deg + 360.0

    @property
    def wraps(self) -> bool:
        """Whether the right-ascension range passes through 0."""
        return self.ra_min_deg > self.ra_max_deg

    @override
    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        # The source's own radians are compared with ``np.radians`` of each
        # bound, never converted back to degrees: a source placed with
        # ``np.radians(bound)`` ties the bound exactly and is inside, where
        # ``np.degrees(np.radians(60.0))`` is 59.99999999999999.
        ra = np.mod(np.asarray(ra_rad, dtype=np.float64), 2 * np.pi)
        dec = np.asarray(dec_rad, dtype=np.float64)
        ra_lo, ra_hi = self._ra_bounds_rad()
        dec_lo, dec_hi = self._dec_bounds_rad()
        dec_ok = (dec >= dec_lo) & (dec <= dec_hi)
        if self.ra_span_deg >= 360.0:
            ra_ok = np.ones(ra.shape, dtype=bool)
        elif self.wraps:
            ra_ok = (ra >= ra_lo) | (ra <= ra_hi)
        else:
            # A range ending at 360 holds right ascension 0 (= 360);
            # ``np.radians(360.0)`` is ``2 * np.pi`` exactly.
            ra_ok = ((ra >= ra_lo) & (ra <= ra_hi)) | (ra + 2 * np.pi <= ra_hi)
        at_pole = ((self.dec_max_deg == 90.0) & (dec == dec_hi)) | (
            (self.dec_min_deg == -90.0) & (dec == dec_lo)
        )
        return dec_ok & (ra_ok | at_pole)

    def _ra_bounds_rad(self) -> tuple[float, float]:
        return float(np.radians(self.ra_min_deg)), float(np.radians(self.ra_max_deg))

    def _dec_bounds_rad(self) -> tuple[float, float]:
        return float(np.radians(self.dec_min_deg)), float(np.radians(self.dec_max_deg))

    def _centre_and_half_span_rad(self) -> tuple[float, float]:
        half = float(np.radians(self.ra_span_deg)) / 2.0
        return float(np.radians(self.ra_min_deg)) + half, half

    @override
    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        frame = _normalize_coordinate_frame(coordinate_frame)
        npix = hp.nside2npix(nside)
        mask = np.zeros(npix, dtype=bool)
        if frame == "icrs":
            dec_lo, dec_hi = self._dec_bounds_rad()
            # Candidates: the ring strip widened by a hair, so no pixel whose
            # centre the exact test below accepts is left out.
            ipix = _query_strip(
                nside,
                max(np.pi / 2 - dec_hi - 1e-9, 0.0),
                min(np.pi / 2 - dec_lo + 1e-9, np.pi),
                nest=nest,
            )
            if ipix.size == 0:
                return mask
            centers = _healpix_pixel_centers(
                nside, ipix, coordinate_frame="icrs", nest=nest
            )
            keep = self.contains(centers.ra.rad, centers.dec.rad)
            mask[ipix[keep]] = True
            return mask
        galactic = _healpix_pixel_centers(
            nside,
            np.arange(npix, dtype=np.int64),
            coordinate_frame="galactic",
            nest=nest,
        )
        icrs = galactic.icrs
        mask[:] = self.contains(icrs.ra.rad, icrs.dec.rad)
        return mask

    def _near_range(
        self, ra_rad: np.ndarray, dec_rad: np.ndarray, margin_rad: float
    ) -> np.ndarray:
        """``True`` where the disc of ``margin_rad`` around a point may meet the range.

        The disc's longitude/latitude bounding box spans ``dec +/- margin``
        and ``ra +/- arcsin(sin(margin) / cos(dec))`` (every longitude when
        the disc reaches a pole). A disc that meets the range has a bounding
        box overlapping it in both coordinates, so this is a superset test.
        """
        ra_rad = np.asarray(ra_rad, dtype=np.float64)
        dec_rad = np.asarray(dec_rad, dtype=np.float64)
        dec_min, dec_max = self._dec_bounds_rad()
        dec_ok = (dec_rad - margin_rad <= dec_max) & (dec_rad + margin_rad >= dec_min)

        centre, half_w = self._centre_and_half_span_rad()
        cos_dec = np.cos(dec_rad)
        sin_margin = np.sin(margin_rad)
        reaches_pole = cos_dec <= sin_margin
        ratio = np.where(reaches_pole, 1.0, sin_margin / np.maximum(cos_dec, 1e-300))
        half_span = np.arcsin(np.clip(ratio, 0.0, 1.0))
        offset = np.abs(np.mod(ra_rad - centre + np.pi, 2 * np.pi) - np.pi)
        ra_ok = (
            reaches_pole
            | (half_w + half_span >= np.pi)
            | (offset <= half_w + half_span + 1e-12)
        )
        return dec_ok & ra_ok

    @override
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
            dec_lo, dec_hi = self._dec_bounds_rad()
            dec_min = max(dec_lo - margin, -np.pi / 2)
            dec_max = min(dec_hi + margin, np.pi / 2)
            ipix = _query_strip(
                nside, np.pi / 2 - dec_max, np.pi / 2 - dec_min, nest=nest
            )
            if ipix.size == 0:
                return mask
            centers = _healpix_pixel_centers(
                nside, ipix, coordinate_frame="icrs", nest=nest
            )
            keep = self._near_range(centers.ra.rad, centers.dec.rad, margin)
            mask[ipix[keep]] = True
            return mask

        galactic = _healpix_pixel_centers(
            nside,
            np.arange(npix, dtype=np.int64),
            coordinate_frame="galactic",
            nest=nest,
        )
        icrs = galactic.icrs
        mask[:] = self._near_range(icrs.ra.rad, icrs.dec.rad, margin)
        return mask

    @override
    def __repr__(self) -> str:
        return (
            f"SkyRegion.coordinate_range(ra_min={self.ra_min_deg:.4f}°, "
            f"ra_max={self.ra_max_deg:.4f}°, "
            f"dec_min={self.dec_min_deg:.4f}°, "
            f"dec_max={self.dec_max_deg:.4f}°)"
        )

    @override
    def area_sr(self) -> float:
        dec_lo, dec_hi = self._dec_bounds_rad()
        return float(np.radians(self.ra_span_deg) * (np.sin(dec_hi) - np.sin(dec_lo)))


def _unit_vector(ra_rad: float, dec_rad: float) -> np.ndarray:
    return np.array(
        [
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ],
        dtype=np.float64,
    )


class SkyRectangleRegion(SkyRegion):
    """A rectangle on the gnomonic plane tangent at a sky position.

    See :meth:`SkyRegion.sky_rectangle`. With ``c`` the centre's unit vector
    and ``e``, ``n`` the unit east and north vectors there, a point ``x`` on
    the near side (``x . c > 0``) has gnomonic coordinates
    ``xi = (x . e) / (x . c)`` and ``eta = (x . n) / (x . c)``, and is inside
    when ``|xi| <= tan(width / 2)`` and ``|eta| <= tan(height / 2)``. Each of
    the four conditions is the hemisphere ``x . u >= 0`` with
    ``u = c sin(a) -/+ e cos(a)`` (``a = width / 2``) or
    ``u = c sin(b) -/+ n cos(b)`` (``b = height / 2``); the two east-west
    hemispheres together already require ``x . c >= 0``, so the rectangle is
    exactly the intersection of the four, and its edges are great circles.
    """

    def __init__(
        self, ra_deg: float, dec_deg: float, width_deg: float, height_deg: float
    ) -> None:
        _require_finite(
            ra_deg=ra_deg, dec_deg=dec_deg, width_deg=width_deg, height_deg=height_deg
        )
        _require_ra_and_dec(ra_deg, dec_deg)
        for name, value in (("width_deg", width_deg), ("height_deg", height_deg)):
            if not 0.0 < value < 180.0:
                raise ValueError(
                    f"{name} must be in (0, 180) degrees, got {value}: a gnomonic "
                    "plane covers less than a hemisphere"
                )
        self.center = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
        self.width = Angle(width_deg, unit="deg")
        self.height = Angle(height_deg, unit="deg")
        ra0 = float(np.radians(ra_deg))
        dec0 = float(np.radians(dec_deg))
        c = _unit_vector(ra0, dec0)
        e = np.array([-np.sin(ra0), np.cos(ra0), 0.0], dtype=np.float64)
        n = np.array(
            [-np.sin(dec0) * np.cos(ra0), -np.sin(dec0) * np.sin(ra0), np.cos(dec0)],
            dtype=np.float64,
        )
        a = float(np.radians(width_deg)) / 2.0
        b = float(np.radians(height_deg)) / 2.0
        self._axes = (c, e, n)
        self._tan_half = (float(np.tan(a)), float(np.tan(b)))
        # Inward normals of the east, west, north and south edges.
        self.edge_normals: tuple[np.ndarray, ...] = (
            c * np.sin(a) - e * np.cos(a),
            c * np.sin(a) + e * np.cos(a),
            c * np.sin(b) - n * np.cos(b),
            c * np.sin(b) + n * np.cos(b),
        )

    @property
    def corner_vectors(self) -> tuple[np.ndarray, ...]:
        """Unit vectors of the four corners (NE, NW, SW, SE)."""
        c, e, n = self._axes
        ta, tb = self._tan_half
        corners: list[np.ndarray] = []
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            v = c + sx * ta * e + sy * tb * n
            corners.append(v / np.linalg.norm(v))
        return tuple(corners)

    @property
    def circumradius_rad(self) -> float:
        """Great-circle distance from the centre to a corner, the farthest point.

        The distance from the centre grows with the gnomonic radius
        ``sqrt(xi**2 + eta**2)``, which is largest at a corner:
        ``arctan(sqrt(tan(a)**2 + tan(b)**2))``.
        """
        ta, tb = self._tan_half
        return float(np.arctan(np.hypot(ta, tb)))

    def _contains_vectors(self, vectors: np.ndarray, margin_sin: float) -> np.ndarray:
        # Products and sums written out (not a matrix product, which may fuse
        # a multiply into the add), so a point whose products cancel exactly
        # gets the dot product 0 and is inside.
        inside = np.ones(vectors.shape[0], dtype=bool)
        for u in self.edge_normals:
            dot = vectors[:, 0] * u[0] + vectors[:, 1] * u[1] + vectors[:, 2] * u[2]
            inside &= dot >= -margin_sin
        return inside

    @override
    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        ra = np.asarray(ra_rad, dtype=np.float64)
        dec = np.asarray(dec_rad, dtype=np.float64)
        vectors = np.stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1
        ).reshape(-1, 3)
        return self._contains_vectors(vectors, 0.0).reshape(ra.shape)

    def _pixel_test(
        self,
        nside: int,
        coordinate_frame: str,
        nest: bool,
        margin_rad: float,
    ) -> np.ndarray:
        """Pixels whose centre passes the hemisphere test widened by ``margin``."""
        frame = _normalize_coordinate_frame(coordinate_frame)
        npix = hp.nside2npix(nside)
        mask = np.zeros(npix, dtype=bool)
        if frame == "icrs":
            # Candidates: centres within the circumradius plus the margin (and
            # a hair) of the centre, a superset of what the exact test keeps.
            c = self._axes[0]
            radius = min(self.circumradius_rad + margin_rad + 1e-9, np.pi)
            ipix = np.asarray(
                hp.query_disc(nside, c, radius, nest=nest), dtype=np.int64
            )
            if ipix.size == 0:
                return mask
        else:
            ipix = np.arange(npix, dtype=np.int64)
        centers = _healpix_pixel_centers(nside, ipix, coordinate_frame=frame, nest=nest)
        icrs = centers.icrs if frame == "galactic" else centers
        ra = np.asarray(icrs.ra.rad, dtype=np.float64)
        dec = np.asarray(icrs.dec.rad, dtype=np.float64)
        vectors = np.stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1
        )
        keep = self._contains_vectors(vectors, float(np.sin(margin_rad)))
        mask[ipix[keep]] = True
        return mask

    @override
    def healpix_mask(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        return self._pixel_test(nside, coordinate_frame, nest, 0.0)

    @override
    def healpix_cover(
        self,
        nside: int,
        coordinate_frame: str = "icrs",
        *,
        nest: bool = False,
    ) -> np.ndarray:
        # A point within ``margin`` of the rectangle is within ``margin`` of
        # each of its four hemispheres, so ``x . u >= -sin(margin)`` for each
        # inward normal ``u``: a superset of the pixels meeting the rectangle
        # (it may add a few near the corners).
        return self._pixel_test(nside, coordinate_frame, nest, _cover_margin_rad(nside))

    @override
    def __repr__(self) -> str:
        return (
            f"SkyRegion.sky_rectangle(ra={self.center.ra.deg:.4f}°, "
            f"dec={self.center.dec.deg:.4f}°, "
            f"width={self.width.deg:.4f}°, "
            f"height={self.height.deg:.4f}°)"
        )

    @override
    def area_sr(self) -> float:
        """Closed form: ``4 arctan(tan(a) tan(b) / sqrt(1 + tan(a)**2 + tan(b)**2))``.

        The integral of ``(1 + xi**2 + eta**2)**-1.5`` (the gnomonic area
        element) over ``|xi| <= tan(a)``, ``|eta| <= tan(b)``.
        """
        ta, tb = self._tan_half
        return float(4.0 * np.arctan(ta * tb / np.sqrt(1.0 + ta * ta + tb * tb)))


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

    @override
    def contains(self, ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(ra_rad), dtype=bool)
        for sub in self._sub_regions:
            mask |= sub.contains(ra_rad, dec_rad)
        return mask

    @override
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

    @override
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

    @override
    def _iter_atomic(self) -> list[SkyRegion]:
        return list(self._sub_regions)

    @override
    def __repr__(self) -> str:
        n = len(self._sub_regions)
        return f"SkyRegion.union({n} sub-regions)"

    @override
    def area_sr(self) -> float:
        """Exact solid angle of the union in steradians.

        The members are grouped into connected components by a pairwise
        overlap test (exact for two sky circles and for two coordinate ranges;
        a conservative bounding-box test for a circle and a range; a sky
        rectangle is tested by its circumscribing circle). A component of one
        member contributes that member's closed-form :meth:`area_sr`, so a
        union of pairwise disjoint members is exactly the sum of their areas.
        Two overlapping circles contribute ``cap_1 + cap_2 - lens`` with the
        closed-form spherical lens (Gauss-Bonnet, evaluated through
        half-angle and L'Huilier formulas so small caps keep full relative
        precision). Any other component is integrated in ``sin(dec)``: its
        declination range is split at every member's extreme or pole-crossing
        declination, every range edge, every rectangle corner and edge
        extreme, and every crossing of two member boundaries, so within each
        band the union's cross-section is a fixed set of arcs whose ends are
        range meridians (constant RA), circle boundaries or rectangle edges.
        A rectangle edge is the boundary of a hemisphere (a cap of radius
        ``pi / 2``), so it moves within a band as a cap's boundary does; a cap
        boundary's contribution over a band is half the cap's area in that
        band, itself a closed-form cap-cap intersection. No step is
        approximate, so the result is deterministic, independent of any
        pixelization, and exact up to floating-point rounding.

        Accuracy: a component of circles and ranges agrees with independent
        30-digit oracles to better than ``1e-13`` relative (measured on
        hundreds of random unions from 0.1 deg to 60 deg, at the poles and
        across RA 0); the five measured unions with rectangles (a rectangle
        with a circle, with a range across RA 0, two rectangles, one holding
        the pole, and a 120 x 80 deg rectangle with a range and a circle)
        agree to better than ``5e-13``. An isolated member carries the
        rounding of its own closed form, which for a circle's
        ``2 pi (1 - cos r)`` is at most about ``2.3e-16 / r**2`` relative
        (``3e-10`` at ``r = 0.05 deg``). The relative error of the union is
        therefore below ``1e-9`` for members of 0.05 deg and larger.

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
            If a member is not a :class:`SkyCircleRegion`,
            :class:`CoordinateRangeRegion`, :class:`SkyRectangleRegion` or a
            union of them.
        """
        return _union_area_sr(self._area_members())

    def _area_members(self) -> list[_Cap | _Box | _Rect]:
        """Flatten the members, nested unions included, for :meth:`area_sr`."""
        members: list[_Cap | _Box | _Rect] = []
        for region in self._sub_regions:
            if isinstance(region, UnionRegion):
                members.extend(region._area_members())
            elif isinstance(region, SkyCircleRegion):
                members.append(_Cap.from_region(region))
            elif isinstance(region, CoordinateRangeRegion):
                members.append(_Box(region))
            elif isinstance(region, SkyRectangleRegion):
                members.append(_Rect(region))
            else:
                raise TypeError(
                    "UnionRegion.area_sr supports sky_circle, coordinate_range, "
                    "sky_rectangle and union members only; got "
                    f"{type(region).__name__}."
                )
        return members


# ---------------------------------------------------------------------------
# Exact solid angle of a union of circles, coordinate ranges and rectangles
# ---------------------------------------------------------------------------

_TWO_PI = 2.0 * np.pi
_HALF_PI = 0.5 * np.pi


def _radians(angle: object) -> float:
    """``angle.rad`` as a float; astropy's angle attributes are untyped."""
    return float(cast(Any, angle).rad)


class _Cap:
    """A cap in radians: centre ``(ra, dec)``, radius in ``(0, pi]``.

    A sky-circle member, the circumscribing cap of a rectangle, or (radius
    ``pi / 2``) one of a rectangle's edge hemispheres.
    """

    __slots__ = ("area", "cos_dec", "cos_r", "dec", "ra", "radius", "sin_dec")

    def __init__(self, ra: float, dec: float, radius: float, area: float) -> None:
        self.ra = ra
        self.dec = dec
        self.radius = min(radius, np.pi)
        self.area = area
        self.sin_dec = float(np.sin(self.dec))
        self.cos_dec = float(np.cos(self.dec))
        self.cos_r = float(np.cos(self.radius))

    @classmethod
    def from_region(cls, region: SkyCircleRegion) -> _Cap:
        return cls(
            _radians(region.center.ra),
            _radians(region.center.dec),
            _radians(region.radius),
            float(region.area_sr()),
        )

    def circles(self) -> list[tuple[float, float, float]]:
        return [(self.ra, self.dec, self.radius)]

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
    """A coordinate-range member in radians: RA arc ``[ra_lo, ra_lo + width]``,
    Dec band ``[dec_lo, dec_hi]``."""

    __slots__ = ("area", "dec_hi", "dec_lo", "ra_lo", "width")

    def __init__(self, region: CoordinateRangeRegion) -> None:
        self.ra_lo = float(np.radians(region.ra_min_deg))
        self.width = min(float(np.radians(region.ra_span_deg)), _TWO_PI)
        self.dec_lo = float(np.radians(region.dec_min_deg))
        self.dec_hi = float(np.radians(region.dec_max_deg))
        self.area = float(region.area_sr())

    def circles(self) -> list[tuple[float, float, float]]:
        """The bounding meridians as circles of radius ``pi / 2``."""
        if self.full_ra:
            return []
        return [
            (edge + _HALF_PI, 0.0, _HALF_PI)
            for edge in (self.ra_lo, self.ra_lo + self.width)
        ]

    @property
    def full_ra(self) -> bool:
        return self.width >= _TWO_PI


class _Rect:
    """A sky-rectangle member: the intersection of four edge hemispheres.

    Each hemisphere ``x . u >= 0`` is the cap of radius ``pi / 2`` about the
    unit vector ``u``, so at a declination the rectangle's cross-section is
    the intersection of the four caps' RA arcs, whose ends move along the
    great-circle edges exactly as a cap's ends do (:meth:`_Cap.state`,
    :meth:`_Cap.band_areas`).
    """

    __slots__ = ("area", "bound", "corner_decs", "hemispheres")

    def __init__(self, region: SkyRectangleRegion) -> None:
        self.area = float(region.area_sr())
        self.hemispheres = [
            _Cap(
                float(np.arctan2(u[1], u[0])),
                float(np.arcsin(np.clip(u[2], -1.0, 1.0))),
                _HALF_PI,
                _TWO_PI,
            )
            for u in region.edge_normals
        ]
        self.bound = _Cap(
            _radians(region.center.ra),
            _radians(region.center.dec),
            region.circumradius_rad,
            float(_cap_area(region.circumradius_rad)),
        )
        self.corner_decs = [
            float(np.arcsin(np.clip(v[2], -1.0, 1.0))) for v in region.corner_vectors
        ]

    def circles(self) -> list[tuple[float, float, float]]:
        return [(h.ra, h.dec, h.radius) for h in self.hemispheres]

    def dec_breakpoints(self) -> list[float]:
        """Each edge's extreme declinations, the corners, and every crossing of
        two edge circles (the corners among them)."""
        breaks = list(self.corner_decs)
        for i, a in enumerate(self.hemispheres):
            breaks.extend(a.dec_breakpoints())
            for b in self.hemispheres[i + 1 :]:
                breaks.extend(
                    _circle_crossing_decs(a.ra, a.dec, a.radius, b.ra, b.dec, b.radius)
                )
        return breaks

    def cross_section(
        self, dec: float
    ) -> tuple[
        str,
        list[tuple[float, float, tuple[float, float, int], tuple[float, float, int]]],
        dict[int, float],
    ]:
        """The rectangle's arcs on the parallel at ``dec``.

        Returns ``("empty"|"full"|"arcs", arcs, half_widths)``: each arc is
        ``(start, width, low_end, high_end)``, an end ``(ra, sign, i)`` being
        the point ``ra + sign * half_i`` of hemisphere ``i``'s arc, and
        ``half_widths`` maps ``i`` to that half-width at ``dec``.
        """
        arcs: list[
            tuple[float, float, tuple[float, float, int], tuple[float, float, int]]
        ] = []
        halves: dict[int, float] = {}
        for i, h in enumerate(self.hemispheres):
            state, half = h.state(dec)
            if state == "empty":
                return "empty", [], {}
            if state == "full":
                continue
            halves[i] = half
            arcs.append((h.ra - half, 2.0 * half, (h.ra, -1.0, i), (h.ra, 1.0, i)))
        if not arcs:
            return "full", [], {}
        start, width, low, high = arcs[0]
        pieces = [(start, start + width, low, high)]
        for start, width, low, high in arcs[1:]:
            clipped: list[
                tuple[float, float, tuple[float, float, int], tuple[float, float, int]]
            ] = []
            for piece_lo, piece_hi, piece_low, piece_high in pieces:
                for shift in (-_TWO_PI, 0.0, _TWO_PI):
                    arc_lo = start + shift
                    arc_hi = arc_lo + width
                    lo = max(piece_lo, arc_lo)
                    hi = min(piece_hi, arc_hi)
                    if hi > lo:
                        clipped.append(
                            (
                                lo,
                                hi,
                                piece_low if piece_lo >= arc_lo else low,
                                piece_high if piece_hi <= arc_hi else high,
                            )
                        )
            pieces = clipped
        if not pieces:
            return "empty", [], {}
        return (
            "arcs",
            [(lo, hi - lo, low, high) for lo, hi, low, high in pieces],
            halves,
        )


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


def _may_overlap(a: _Cap | _Box | _Rect, b: _Cap | _Box | _Rect) -> bool:
    """``False`` only when ``a`` and ``b`` provably share no area.

    A rectangle is tested by its circumscribing cap, which holds it.
    """
    if isinstance(a, _Rect):
        a = a.bound
    if isinstance(b, _Rect):
        b = b.bound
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


_End = tuple[float, float, Any]
"""An arc end: ``(constant, sign, circle)``, at RA ``constant + sign * half``
where ``half`` is that circle's half-width at the declination (``sign`` 0 and
``circle`` ``None`` for a fixed meridian)."""


def _union_area_sweep(members: list[_Cap | _Box | _Rect]) -> float:
    """Exact union area of overlapping members by banding in declination."""
    breaks: list[float] = [-_HALF_PI, _HALF_PI]
    for m in members:
        if isinstance(m, _Box):
            breaks.extend((m.dec_lo, m.dec_hi))
        else:
            breaks.extend(m.dec_breakpoints())
    for i, a in enumerate(members):
        for b in members[i + 1 :]:
            if isinstance(a, _Cap) and isinstance(b, _Cap):
                breaks.extend(
                    _circle_crossing_decs(a.ra, a.dec, a.radius, b.ra, b.dec, b.radius)
                )
                continue
            if isinstance(a, _Box) and isinstance(b, _Box):
                # Meridians cross only at the poles, already breakpoints.
                continue
            if isinstance(a, _Cap) != isinstance(b, _Cap) and not (
                isinstance(a, _Rect) or isinstance(b, _Rect)
            ):
                cap, box = (a, b) if isinstance(a, _Cap) else (b, a)
                assert isinstance(cap, _Cap) and isinstance(box, _Box)
                for circle in box.circles():
                    breaks.extend(
                        _circle_crossing_decs(cap.ra, cap.dec, cap.radius, *circle)
                    )
                continue
            for c1 in a.circles():
                for c2 in b.circles():
                    breaks.extend(_circle_crossing_decs(*c1, *c2))
    edges = np.unique(
        np.clip(np.asarray(breaks, dtype=np.float64), -_HALF_PI, _HALF_PI)
    )
    lows, highs = edges[:-1], edges[1:]
    # sin(high) - sin(low) without cancellation.
    dz = 2.0 * np.cos(0.5 * (lows + highs)) * np.sin(0.5 * (highs - lows))
    # Half the circle's cap area in each band: the integral of its half-width.
    half_width_integrals: dict[Any, np.ndarray] = {}
    for k, m in enumerate(members):
        if isinstance(m, _Cap):
            half_width_integrals[k] = 0.5 * m.band_areas(edges)
        elif isinstance(m, _Rect):
            for h_index, h in enumerate(m.hemispheres):
                half_width_integrals[(k, h_index)] = 0.5 * h.band_areas(edges)

    terms: list[float] = []
    for band, (low, high) in enumerate(zip(lows, highs, strict=True)):
        mid = 0.5 * (low + high)
        arcs: list[tuple[float, float, int, int]] = []
        ends: list[_End] = []
        half_widths: dict[Any, float] = {}
        full = False
        for k, m in enumerate(members):
            if isinstance(m, _Cap):
                state, half = m.state(mid)
                if state == "empty":
                    continue
                if state == "full":
                    full = True
                    break
                arcs.append((m.ra - half, 2.0 * half, len(ends), len(ends) + 1))
                ends.extend(((m.ra, -1.0, k), (m.ra, 1.0, k)))
                half_widths[k] = half
            elif isinstance(m, _Box):
                if not m.dec_lo < mid < m.dec_hi:
                    continue
                if m.full_ra:
                    full = True
                    break
                arcs.append((m.ra_lo, m.width, len(ends), len(ends) + 1))
                ends.extend(((m.ra_lo, 0.0, None), (m.ra_lo + m.width, 0.0, None)))
            else:
                state, pieces, halves = m.cross_section(mid)
                if state == "empty":
                    continue
                if state == "full":
                    full = True
                    break
                for start, width, (c_lo, s_lo, i_lo), (c_hi, s_hi, i_hi) in pieces:
                    arcs.append((start, width, len(ends), len(ends) + 1))
                    ends.extend(((c_lo, s_lo, (k, i_lo)), (c_hi, s_hi, (k, i_hi))))
                for h_index, half in halves.items():
                    half_widths[(k, h_index)] = half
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
        # sum(hi - lo) over its arcs plus a fixed multiple of 2 pi; a moving
        # end contributes its sign times its circle's half-width integral.
        constant = 0.0
        variable = 0.0
        variable_mid = 0.0
        for lo_owner, hi_owner in owners:
            c_lo, s_lo, key_lo = ends[lo_owner]
            c_hi, s_hi, key_hi = ends[hi_owner]
            constant += c_hi - c_lo
            for sign, key in ((-s_lo, key_lo), (s_hi, key_hi)):
                if key is not None:
                    variable += sign * float(half_width_integrals[key][band])
                    variable_mid += sign * half_widths[key]
        wraps = round((length_mid - constant - variable_mid) / _TWO_PI)
        terms.append((constant + _TWO_PI * wraps) * float(dz[band]) + variable)
    return float(min(max(math.fsum(terms), 0.0), 4.0 * np.pi))


def _union_area_sr(members: list[_Cap | _Box | _Rect]) -> float:
    """Solid angle of a union of members (see ``UnionRegion.area_sr``)."""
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
    components: dict[int, list[_Cap | _Box | _Rect]] = {}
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
