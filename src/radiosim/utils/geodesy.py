"""The one site-height rule every RadioSim location path applies.

A RadioSim site height is a WGS84 *ellipsoidal* height in metres: the height
astropy's ``EarthLocation.from_geodetic`` takes and ``EarthLocation.height``
returns.  It is not an orthometric height above mean sea level.  The two differ
by the geoid undulation ``N``, which EGM2008 puts between about ``-106 m``
(Indian Ocean low) and ``+85 m`` (New Guinea high), so an ellipsoidal height
of zero or below is ordinary: a coastal site where the geoid lies below the
ellipsoid, or a site below sea level (the Dead Sea shore is about ``-430 m``
orthometric), has a negative ellipsoidal height.

The accepted range is the closed interval
``[MINIMUM_SITE_HEIGHT_M, MAXIMUM_SITE_HEIGHT_M]``:

* The lower bound, ``-12 000 m``, lies below every point of the solid Earth's
  surface.  The deepest point, the Challenger Deep, is about ``10 935 m`` below
  mean sea level, and no geoid undulation is more negative than about
  ``-106 m``, so no surface point has an ellipsoidal height below about
  ``-11 041 m``.  The bound adds margin for rounding and for survey datums.
* The upper bound, ``100 000 m``, is the Karman line.  It admits every ground,
  airborne (SOFIA flew near ``14 km``) and stratospheric-balloon site (the
  balloon altitude record is about ``53 km``); a receiver above it is a
  spacecraft, which RadioSim's ground-site models (troposphere, ionosphere
  thin shell, horizon) do not describe.

NaN and infinities are always rejected.

The configured height is checked exactly against this range.  A height that has
been through astropy's geodetic -> geocentric -> geodetic round trip (every
resolved instrument location has) differs from the configured value by up to
about ``1e-9 m``, and ``0.0`` routinely comes back as ``-3e-10 m``; such
derived heights are checked with :data:`SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M`
so the round trip can never turn an accepted configuration into a rejection.
"""

from __future__ import annotations

import math
from numbers import Real

__all__ = [
    "MAXIMUM_SITE_HEIGHT_M",
    "MINIMUM_SITE_HEIGHT_M",
    "SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M",
    "SiteHeightError",
    "validate_site_height_m",
]

#: Lowest accepted WGS84 ellipsoidal site height, in metres.
MINIMUM_SITE_HEIGHT_M = -12_000.0

#: Highest accepted WGS84 ellipsoidal site height, in metres (the Karman line).
MAXIMUM_SITE_HEIGHT_M = 100_000.0

#: Allowance for a height derived through a float64 geodetic round trip.
#: One micrometre: three orders of magnitude above the round-trip error
#: (about ``1e-9 m``) and physically meaningless as a site offset.
SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M = 1e-6


class SiteHeightError(ValueError):
    """A site height is non-finite or outside the accepted physical range."""


def validate_site_height_m(
    value: object,
    *,
    field_name: str = "height_m",
    round_trip_tolerance_m: float = 0.0,
) -> float:
    """Return ``value`` as a float after applying the site-height rule.

    Parameters
    ----------
    value
        A real WGS84 ellipsoidal height in metres.  Booleans are rejected.
    field_name
        Name used in the error message.
    round_trip_tolerance_m
        Extra allowance on both bounds.  ``0.0`` (the default) for a
        user-configured height; :data:`SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M` for a
        height derived through a geodetic round trip.

    Returns
    -------
    float
        The unchanged height.  The value is never clamped or rounded.

    Raises
    ------
    SiteHeightError
        If ``value`` is not a real number, is NaN or infinite, or lies outside
        ``[MINIMUM_SITE_HEIGHT_M, MAXIMUM_SITE_HEIGHT_M]`` widened by
        ``round_trip_tolerance_m``.

    Examples
    --------
    >>> validate_site_height_m(0.0)
    0.0
    >>> validate_site_height_m(-430.0)
    -430.0
    >>> validate_site_height_m(-3.4e-10, round_trip_tolerance_m=1e-6)
    -3.4e-10
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SiteHeightError(
            f"{field_name} must be a real number of metres, got {value!r}"
        )
    height = float(value)
    if not math.isfinite(height):
        raise SiteHeightError(f"{field_name} must be finite, got {height!r}")
    tolerance = float(round_trip_tolerance_m)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("round_trip_tolerance_m must be finite and non-negative")
    if not (
        MINIMUM_SITE_HEIGHT_M - tolerance <= height <= MAXIMUM_SITE_HEIGHT_M + tolerance
    ):
        raise SiteHeightError(
            f"{field_name} = {height!r} m is outside the accepted WGS84 "
            f"ellipsoidal site-height range [{MINIMUM_SITE_HEIGHT_M:g}, "
            f"{MAXIMUM_SITE_HEIGHT_M:g}] m (below the deepest point of the solid "
            "Earth's surface up to the Karman line); zero and negative heights "
            "inside the range are valid"
        )
    return height
