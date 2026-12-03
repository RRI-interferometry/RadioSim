"""Server queries that contain a region, for the network catalogue loaders.

A network catalogue (VizieR, CASDA TAP for RACS) is asked for a region
**guaranteed to contain** the requested one, and RadioSim's exact client-side
trim (:func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`)
alone decides membership. The answer therefore never depends on how a server
defines a box, a circle or the right-ascension wrap at 0/360 degrees.

- :func:`enclosing_cone` gives one cone around a cone or box region, for
  VizieR. VizieR's own box (``-c.bd``) is not a coordinate box: its edges
  away from the equator lie inside a constant-declination line, and a load
  through it lost rows that the box contains (NVSS, a 20 x 4 deg box at
  declination +30: 99 of 3,017 rows, CfA, 2026-12-02).
- :func:`coordinate_bounds` gives declination and right-ascension ranges
  around a cone or box region, for a TAP query written as plain column
  predicates on the same columns RadioSim trims on.

Both add :data:`SERVER_QUERY_PAD_DEG` on every side. The pad covers the
difference between the position a server tests and the position the loader
parses from the same row, and the rounding of the numbers sent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..operations.region import SkyRegion

# One arcminute on every side of a server query. The largest separation found
# between VizieR's own J2000 position of a row (``_RAJ2000``/``_DEJ2000``, what
# its cone search compares) and the position the loader parses from that row
# was 0.27 arcsec (3C, whose rows give B1950 positions; measured in review);
# VLSSr 0.08 arcsec (37 rows), WENSS, SUMSS and NVSS below 0.001 arcsec (CfA,
# 2026-12-02 and -03). The pad only widens the query; membership is decided by
# the exact trim, so the result does not depend on its size.
SERVER_QUERY_PAD_DEG = 1.0 / 60.0


@dataclass(frozen=True)
class EnclosingCone:
    """A cone, in ICRS degrees, that contains a region and the pad around it."""

    ra_deg: float
    dec_deg: float
    radius_deg: float


@dataclass(frozen=True)
class CoordinateBounds:
    """Declination and right-ascension ranges, in degrees, around a region.

    ``ra_ranges`` is ``None`` when every right ascension is included;
    otherwise it holds one or two closed ranges within ``[0, 360]``, two when
    the region crosses right ascension 0.
    """

    dec_min_deg: float
    dec_max_deg: float
    ra_ranges: tuple[tuple[float, float], ...] | None


def _box_max_separation_rad(
    dec_c: float, half_width: float, dec_lo: float, dec_hi: float
) -> float:
    """Largest great-circle distance from a box's centre to a point of the box.

    The box is every point with declination in ``[dec_lo, dec_hi]`` and right
    ascension within ``half_width`` of the centre's; the centre is at
    declination ``dec_c``. For a fixed declination ``d``,
    ``cos(s) = sin(d) sin(dec_c) + cos(d) cos(dec_c) cos(dra)`` is smallest at
    the largest ``|dra|`` (both cosines of a declination are non-negative).
    Along that edge it is ``R cos(d - phi)``, smallest at an end of the
    declination range or, when the range holds it, at ``phi +/- pi``.
    """
    cos_dra = math.cos(min(half_width, math.pi))
    a = math.sin(dec_c)
    b = math.cos(dec_c) * cos_dra

    def cos_sep(d: float) -> float:
        return math.sin(d) * a + math.cos(d) * b

    smallest = min(cos_sep(dec_lo), cos_sep(dec_hi))
    r = math.hypot(a, b)
    if r > 0.0:
        phi = math.atan2(a, b)
        for d in (phi - math.pi, phi + math.pi):
            if dec_lo <= d <= dec_hi:
                smallest = min(smallest, -r)
    return math.acos(max(-1.0, min(1.0, smallest)))


def _float(value: Any) -> float:
    """An astropy scalar (an ``Angle`` attribute such as ``.rad``) as a float."""
    return float(value)


def enclosing_cone(region: SkyRegion) -> EnclosingCone:
    """One cone that contains a cone or box ``region``, plus the pad.

    The cone is centred on the region's centre. For a cone region its radius
    is the region's; for a box region it is the largest distance from the
    centre to a point of the box (:func:`_box_max_separation_rad`). The pad is
    then added and the radius capped at 180 degrees (the whole sky).
    """
    from ..operations.region import BoxRegion, ConeRegion

    shape: Any = region
    if isinstance(region, ConeRegion):
        radius = _float(shape.radius.rad)
    elif isinstance(region, BoxRegion):
        half_h = _float(shape.height.rad) / 2.0
        dec_c = _float(shape.center.dec.rad)
        radius = _box_max_separation_rad(
            dec_c,
            _float(shape.width.rad) / 2.0,
            max(dec_c - half_h, -math.pi / 2),
            min(dec_c + half_h, math.pi / 2),
        )
    else:
        raise TypeError(f"server queries take cone or box regions, not {region!r}")
    radius_deg = min(math.degrees(radius) + SERVER_QUERY_PAD_DEG, 180.0)
    return EnclosingCone(
        ra_deg=_float(shape.center.ra.deg),
        dec_deg=_float(shape.center.dec.deg),
        radius_deg=radius_deg,
    )


def _ra_ranges(
    ra_centre_deg: float, half_span_deg: float
) -> tuple[tuple[float, float], ...] | None:
    """Right-ascension ranges within ``[0, 360]`` for centre +/- half span."""
    if half_span_deg >= 180.0:
        return None
    centre = ra_centre_deg % 360.0
    lo, hi = centre - half_span_deg, centre + half_span_deg
    if lo < 0.0:
        return ((lo + 360.0, 360.0), (0.0, hi))
    if hi > 360.0:
        return ((lo, 360.0), (0.0, hi - 360.0))
    return ((lo, hi),)


def coordinate_bounds(region: SkyRegion) -> CoordinateBounds:
    """Declination and right-ascension ranges that contain ``region``, plus the pad.

    A box region is already a coordinate range; the pad is added to each side
    of it (as declination and as right-ascension coordinate). A cone region
    gets the smallest coordinate ranges of the cone of radius ``radius + pad``:
    every right ascension when that cone reaches a pole, otherwise
    ``centre +/- arcsin(sin(radius) / cos(dec_centre))``.
    """
    from ..operations.region import BoxRegion, ConeRegion

    pad = SERVER_QUERY_PAD_DEG
    shape: Any = region
    if not isinstance(region, (BoxRegion, ConeRegion)):
        raise TypeError(f"server queries take cone or box regions, not {region!r}")
    ra_c = _float(shape.center.ra.deg)
    dec_c = _float(shape.center.dec.deg)
    if isinstance(region, BoxRegion):
        half_h = _float(shape.height.deg) / 2.0
        return CoordinateBounds(
            dec_min_deg=max(dec_c - half_h - pad, -90.0),
            dec_max_deg=min(dec_c + half_h + pad, 90.0),
            ra_ranges=_ra_ranges(ra_c, _float(shape.width.deg) / 2.0 + pad),
        )
    radius = _float(shape.radius.deg) + pad
    dec_min, dec_max = dec_c - radius, dec_c + radius
    if dec_min <= -90.0 or dec_max >= 90.0:
        ra_ranges = None
    else:
        ratio = math.sin(math.radians(radius)) / math.cos(math.radians(dec_c))
        ra_ranges = _ra_ranges(ra_c, math.degrees(math.asin(min(ratio, 1.0))))
    return CoordinateBounds(
        dec_min_deg=max(dec_min, -90.0),
        dec_max_deg=min(dec_max, 90.0),
        ra_ranges=ra_ranges,
    )
