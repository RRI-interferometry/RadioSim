# radiosim/core/observation.py
"""Observation location and time utilities."""

import logging
from importlib import import_module
from typing import Any

from radiosim.utils.geodesy import (
    SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M,
    validate_site_height_m,
    validate_site_latitude_deg,
    validate_site_longitude_deg,
)

# astropy ships no type information; the same objects, taken as ``Any``.
u: Any = import_module("astropy.units")
EarthLocation: Any = import_module("astropy.coordinates").EarthLocation
Time: Any = import_module("astropy.time").Time

logger = logging.getLogger(__name__)


def get_location_and_time(
    lat: float | None = None,
    lon: float | None = None,
    height: float | None = None,
    starttime: str | None = None,
) -> tuple[Any, Any]:
    """Return the observation location and UTC start time.

    Parameters
    ----------
    lat : float or None, optional
        Geodetic latitude in decimal degrees, in [-90, 90]. Defaults to the
        HERA latitude, -30.72152612068925. Validated by
        :func:`radiosim.utils.geodesy.validate_site_latitude_deg`.
    lon : float or None, optional
        East-positive longitude in decimal degrees, in [-180, 360). Defaults
        to the HERA longitude, 21.42830382686301. Validated by
        :func:`radiosim.utils.geodesy.validate_site_longitude_deg`.
    height : float or None, optional
        WGS84 ellipsoidal height in meters. Defaults to the HERA height,
        1051.69.
        Zero and negative heights are valid; the accepted range is the one
        :func:`radiosim.utils.geodesy.validate_site_height_m` applies, widened
        by the geodetic round-trip tolerance because a resolved instrument
        height may come from a dataset's geocentric coordinates.
    starttime : str or None, optional
        Observation start time in ISO format. Defaults to the current UTC
        time when ``None`` or an empty string is supplied.

    Returns
    -------
    location : astropy.coordinates.EarthLocation
        Geodetic observation location.
    obstime_start : astropy.time.Time
        Observation start time in UTC.

    Raises
    ------
    ValueError
        If latitude, longitude, or height is out of range, or if the start
        time is invalid.
        An invalid height raises :class:`radiosim.utils.geodesy.SiteHeightError`
        and an invalid latitude or longitude raises
        :class:`radiosim.utils.geodesy.SiteCoordinateError`, both ``ValueError``
        subclasses.
    """
    # Default HERA coordinates if not provided: the site pyuvdata's registry
    # holds for "HERA", which cites the hera_mc geo.py script.
    default_lat = -30.72152612068925
    default_lon = 21.42830382686301
    default_height = 1051.69

    # Validate latitude and longitude with the one site-coordinate rule
    # (radiosim.utils.geodesy): latitude in [-90, 90], east-positive longitude
    # in [-180, 360), both finite; out-of-range values are rejected, not wrapped.
    if lat is not None:
        lat = validate_site_latitude_deg(lat, field_name="lat")
    else:
        lat = default_lat

    if lon is not None:
        lon = validate_site_longitude_deg(lon, field_name="lon")
    else:
        lon = default_lon

    # Validate height
    if height is not None:
        height = validate_site_height_m(
            height,
            field_name="height",
            round_trip_tolerance_m=SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M,
        )
    else:
        height = default_height

    # Validate and parse starttime
    try:
        obstime_start = (
            Time(starttime, format="isot", scale="utc") if starttime else Time.now()
        )
    except ValueError as e:
        raise ValueError(
            f"Invalid start time: {starttime}. Expected ISO format (e.g., '2025-01-01T00:00:00')."
        ) from e

    # Create EarthLocation object
    location = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=height * u.m)

    # Log observation parameters
    logger.debug(
        f"Observation Location: Latitude={lat}, Longitude={lon}, Height={height} meters"
    )
    logger.debug(f"Observation Start Time: {obstime_start.isot}")

    return location, obstime_start
