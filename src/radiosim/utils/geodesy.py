"""The site-coordinate rules every RadioSim location path applies.

Site height
-----------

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

The configured height is checked exactly against this range, and a resolved
instrument location keeps it exactly.  A height read back from geocentric
coordinates, as the location embedded in a dataset or in the telescope registry
is, differs from the geodetic value it came from by up to about ``2e-9 m``, and
``0.0`` routinely comes back as ``-3e-10 m``; such
derived heights are checked with :data:`SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M`
so the round trip can never turn an accepted configuration into a rejection.

Site latitude and longitude
---------------------------

A site latitude is a geodetic latitude in decimal degrees in the closed
interval ``[-90, 90]``.

A site longitude is an east-positive geodetic longitude in decimal degrees in
the half-open interval ``[-180, 360)``.  That interval is exactly the union of
the two east-positive conventions in use: ``[-180, 180]`` (astropy, pyuvdata
and every known-telescope table) and ``[0, 360)``.  Every accepted value names
one meridian, and the resolved location
(:class:`radiosim.core.instrument.ResolvedEarthLocation`) folds it onto the
canonical ``[-180, 180)`` interval by an exact subtraction of 360: ``190`` and
``-170`` are the same site, and ``180`` is stored as ``-180``.  A value outside
``[-180, 360)`` is *rejected*, never wrapped: no correctly written longitude
lies there, while a mistyped one does -- an unquoted YAML 1.1 sexagesimal
``21:25`` used to arrive as the integer ``1285``, which a wrap silently moved
to ``-155`` degrees, on the other side of the Earth.  RadioSim does not parse
sexagesimal angles; write decimal degrees.

NaN and infinities are rejected for both coordinates, and booleans are not
numbers here.
"""

from __future__ import annotations

import math
from numbers import Real

__all__ = [
    "MAXIMUM_SITE_HEIGHT_M",
    "MAXIMUM_SITE_LATITUDE_DEG",
    "MINIMUM_SITE_HEIGHT_M",
    "MINIMUM_SITE_LATITUDE_DEG",
    "MINIMUM_SITE_LONGITUDE_DEG",
    "SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M",
    "SITE_LONGITUDE_UPPER_BOUND_DEG",
    "SiteCoordinateError",
    "SiteHeightError",
    "validate_site_height_m",
    "validate_site_latitude_deg",
    "validate_site_longitude_deg",
]

#: Lowest accepted WGS84 ellipsoidal site height, in metres.
MINIMUM_SITE_HEIGHT_M = -12_000.0

#: Highest accepted WGS84 ellipsoidal site height, in metres (the Karman line).
MAXIMUM_SITE_HEIGHT_M = 100_000.0

#: Allowance for a height derived through a float64 geodetic round trip.
#: One micrometre: hundreds of times the round-trip error
#: (about ``2e-9 m``) and physically meaningless as a site offset.
SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M = 1e-6


#: Lowest accepted geodetic site latitude, in degrees (the south pole).
MINIMUM_SITE_LATITUDE_DEG = -90.0

#: Highest accepted geodetic site latitude, in degrees (the north pole).
MAXIMUM_SITE_LATITUDE_DEG = 90.0

#: Lowest accepted east-positive site longitude, in degrees (inclusive).
MINIMUM_SITE_LONGITUDE_DEG = -180.0

#: Exclusive upper bound of an accepted east-positive site longitude, in degrees.
SITE_LONGITUDE_UPPER_BOUND_DEG = 360.0

_DECIMAL_DEGREES_HINT = (
    "RadioSim does not parse sexagesimal angles such as 21:25 or -30:43:17.5; "
    "write decimal degrees (21:25 is 21 + 25/60 = 21.416667)"
)


def _sexagesimal_suffix(degrees: float) -> str:
    # A base-60 reading of a degrees:minutes value lands beyond one full turn
    # (21:25 -> 1285); an ordinary range typo such as 91 does not need the hint.
    if abs(degrees) > SITE_LONGITUDE_UPPER_BOUND_DEG:
        return f"; {_DECIMAL_DEGREES_HINT}"
    return ""


_LATITUDE_RANGE_TEXT = f"[{MINIMUM_SITE_LATITUDE_DEG:g}, {MAXIMUM_SITE_LATITUDE_DEG:g}]"
_LONGITUDE_RANGE_TEXT = (
    f"[{MINIMUM_SITE_LONGITUDE_DEG:g}, {SITE_LONGITUDE_UPPER_BOUND_DEG:g})"
)


class SiteHeightError(ValueError):
    """A site height is non-finite or outside the accepted physical range."""


class SiteCoordinateError(ValueError):
    """A site latitude or longitude is non-finite or outside its accepted range."""


def _real_degrees(value: object, *, field_name: str, accepted: str) -> float:
    if isinstance(value, str):
        raise SiteCoordinateError(
            f"{field_name} must be a number of decimal degrees in {accepted}, "
            f"got the string {value!r}; {_DECIMAL_DEGREES_HINT}"
        )
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SiteCoordinateError(
            f"{field_name} must be a real number of decimal degrees in "
            f"{accepted}, got {value!r}; {_DECIMAL_DEGREES_HINT}"
        )
    degrees = float(value)
    if not math.isfinite(degrees):
        raise SiteCoordinateError(
            f"{field_name} must be a finite number of decimal degrees in "
            f"{accepted}, got {degrees!r}"
        )
    return degrees


def validate_site_latitude_deg(
    value: object,
    *,
    field_name: str = "latitude_deg",
) -> float:
    """Return ``value`` as a float after applying the site-latitude rule.

    Parameters
    ----------
    value
        A real geodetic latitude in decimal degrees.  Booleans are rejected.
    field_name
        Name used in the error message.

    Returns
    -------
    float
        The unchanged latitude.  The value is never clamped.

    Raises
    ------
    SiteCoordinateError
        If ``value`` is not a real number, is NaN or infinite, or lies outside
        ``[MINIMUM_SITE_LATITUDE_DEG, MAXIMUM_SITE_LATITUDE_DEG]``.

    Examples
    --------
    >>> validate_site_latitude_deg(-30.72152)
    -30.72152
    >>> validate_site_latitude_deg(90.0)
    90.0
    """
    latitude = _real_degrees(
        value, field_name=field_name, accepted=_LATITUDE_RANGE_TEXT
    )
    if not MINIMUM_SITE_LATITUDE_DEG <= latitude <= MAXIMUM_SITE_LATITUDE_DEG:
        raise SiteCoordinateError(
            f"{field_name} = {latitude!r} degrees is outside the accepted geodetic "
            f"latitude range [{MINIMUM_SITE_LATITUDE_DEG:g}, "
            f"{MAXIMUM_SITE_LATITUDE_DEG:g}] degrees{_sexagesimal_suffix(latitude)}"
        )
    return latitude


def validate_site_longitude_deg(
    value: object,
    *,
    field_name: str = "longitude_deg",
) -> float:
    """Return ``value`` as a float after applying the site-longitude rule.

    Parameters
    ----------
    value
        A real east-positive longitude in decimal degrees.  Booleans are
        rejected.
    field_name
        Name used in the error message.

    Returns
    -------
    float
        The unchanged longitude.  It is not folded here; resolved locations
        carry it folded onto ``[-180, 180)``.

    Raises
    ------
    SiteCoordinateError
        If ``value`` is not a real number, is NaN or infinite, or lies outside
        ``[MINIMUM_SITE_LONGITUDE_DEG, SITE_LONGITUDE_UPPER_BOUND_DEG)``.

    Examples
    --------
    >>> validate_site_longitude_deg(21.4283)
    21.4283
    >>> validate_site_longitude_deg(359.5)
    359.5
    """
    longitude = _real_degrees(
        value, field_name=field_name, accepted=_LONGITUDE_RANGE_TEXT
    )
    if not MINIMUM_SITE_LONGITUDE_DEG <= longitude < SITE_LONGITUDE_UPPER_BOUND_DEG:
        raise SiteCoordinateError(
            f"{field_name} = {longitude!r} degrees is outside the accepted "
            f"east-positive longitude range [{MINIMUM_SITE_LONGITUDE_DEG:g}, "
            f"{SITE_LONGITUDE_UPPER_BOUND_DEG:g}) degrees (values are rejected, "
            f"not wrapped){_sexagesimal_suffix(longitude)}"
        )
    return longitude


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
