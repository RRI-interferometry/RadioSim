# radiosim/core/observation.py
"""Observation location and time utilities."""

import logging

import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

from radiosim.utils.geodesy import (
    SITE_HEIGHT_ROUND_TRIP_TOLERANCE_M,
    validate_site_height_m,
    validate_site_latitude_deg,
    validate_site_longitude_deg,
)

logger = logging.getLogger(__name__)


def get_location_and_time(
    lat: float | None = None,
    lon: float | None = None,
    height: float | None = None,
    starttime: str | None = None,
):
    """
    Returns the observation location and start time.

    Parameters:
    lat (float): Geodetic latitude in decimal degrees, in [-90, 90]. Defaults to
        HERA latitude.
    lon (float): East-positive longitude in decimal degrees, in [-180, 360).
        Defaults to HERA longitude. Both follow
        :func:`radiosim.utils.geodesy.validate_site_latitude_deg` and
        :func:`radiosim.utils.geodesy.validate_site_longitude_deg`.
    height (float): WGS84 ellipsoidal height in meters. Defaults to HERA height.
        Zero and negative heights are valid; the accepted range is the one
        :func:`radiosim.utils.geodesy.validate_site_height_m` applies, widened
        by the geodetic round-trip tolerance because callers pass resolved
        (round-tripped) instrument heights.
    starttime (str): Observation start time in ISO format. Defaults to the current UTC time.

    Returns:
    tuple: EarthLocation object and Time object for observation start time.

    Raises:
    ValueError: If latitude, longitude, or height are out of valid range, or if starttime is invalid.
        An invalid height raises :class:`radiosim.utils.geodesy.SiteHeightError`
        and an invalid latitude or longitude raises
        :class:`radiosim.utils.geodesy.SiteCoordinateError`, both ``ValueError``
        subclasses.
    """
    # Default HERA coordinates if not provided
    default_lat = -30.72152777777791
    default_lon = 21.428305555555557
    default_height = 1073.0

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
