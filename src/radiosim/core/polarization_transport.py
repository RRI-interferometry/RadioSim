"""Transport polarization between celestial and apparent tangent bases."""

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from astropy import units as u
from astropy.coordinates import (
    AltAz,
    CartesianRepresentation,
    EarthLocation,
    SkyCoord,
    UnitSphericalRepresentation,
)
from astropy.time import Time

from radiosim.core.jones.directions import equatorial_from_horizontal


def icrs_to_galactic_tangent_angle(
    ra_rad: npt.NDArray[np.float64], dec_rad: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return ICRS North's position angle in each source's Galactic basis.

    The angle is measured North through East at the source direction, without
    moving it to a HEALPix pixel centre. Transform a Cartesian tangent vector
    rather than taking the position angle towards a pole: the latter is
    undefined for sources exactly at an ICRS pole. The supplied RA still
    defines the ICRS tangent basis at such a pole.

    Parameters
    ----------
    ra_rad, dec_rad : ndarray
        ICRS source coordinates in radians, each with shape ``(N,)``.

    Returns
    -------
    ndarray
        Basis angles in radians, as host float64 with shape ``(N,)``.
    """
    ra_rad = np.asarray(ra_rad, dtype=np.float64)
    dec_rad = np.asarray(dec_rad, dtype=np.float64)
    coordinates = SkyCoord(ra=ra_rad, dec=dec_rad, unit="rad", frame="icrs")
    galactic = cast(SkyCoord, coordinates.galactic)
    north = SkyCoord(
        x=-np.sin(dec_rad) * np.cos(ra_rad),
        y=-np.sin(dec_rad) * np.sin(ra_rad),
        z=np.cos(dec_rad),
        representation_type="cartesian",
        frame="icrs",
    )
    galactic_north = cast(
        CartesianRepresentation, cast(SkyCoord, north.galactic).cartesian
    )
    transformed_north = np.asarray(galactic_north.xyz.value, dtype=np.float64).T
    # Astropy's frame-dependent angle attributes have incomplete type hints.
    longitude = np.asarray(cast(Any, galactic.l).rad, dtype=np.float64)
    latitude = np.asarray(cast(Any, galactic.b).rad, dtype=np.float64)
    target_north = np.stack(
        (
            -np.sin(latitude) * np.cos(longitude),
            -np.sin(latitude) * np.sin(longitude),
            np.cos(latitude),
        ),
        axis=-1,
    )
    target_east = np.stack(
        (-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)), axis=-1
    )
    return np.asarray(
        np.arctan2(
            np.sum(transformed_north * target_east, axis=-1),
            np.sum(transformed_north * target_north, axis=-1),
        ),
        dtype=np.float64,
    )


# ``astropy.coordinates.offset_by`` treats every start point whose
# ``cos(lat)`` is below this value as lying exactly at its pole. There it takes
# the longitude change from the position angle alone and ignores the sign of
# the distance, so offsets of ``+step`` and ``-step`` along position angle 0
# return one and the same point.
_OFFSET_BY_POLE_COSINE = 1e-12


def _horizontal_xyz(coordinates: Any, frame: AltAz) -> npt.NDArray[np.float64]:
    """Return the AltAz unit vectors of ``coordinates`` with shape ``(..., 3)``."""
    # C order, so that a reshape to ``(-1, 3)`` is a view that can be assigned.
    return np.ascontiguousarray(
        coordinates.transform_to(frame).cartesian.xyz.value.T, dtype=np.float64
    )


def _meridian_offset_xyz(
    coordinates: Any,
    lon_rad: npt.NDArray[np.float64],
    lat_rad: npt.NDArray[np.float64],
    step: float,
    frame: AltAz,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Transform the points ``step`` north and south along each source meridian.

    The meridian is the one the supplied longitude names, also for a source
    at a pole; moving past a pole continues on the opposite meridian. These
    are the points ``offset_by`` returns away from its pole branch.
    """
    points: list[npt.NDArray[np.float64]] = []
    for signed_step in (step, -step):
        moved = lat_rad + signed_step
        crossed = np.abs(moved) > np.pi / 2
        offset = UnitSphericalRepresentation(
            lon=u.Quantity(np.where(crossed, lon_rad + np.pi, lon_rad), "rad"),
            lat=u.Quantity(
                np.where(crossed, np.copysign(np.pi, moved) - moved, moved), "rad"
            ),
        )
        points.append(
            _horizontal_xyz(SkyCoord(coordinates.frame.realize_frame(offset)), frame)
        )
    return points[0], points[1]


def tangent_basis_angle(
    coordinates: SkyCoord,
    obstime: Time,
    location: EarthLocation,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return source-north position angles in the operational North/East basis.

    Differentiate the public, pressure-zero Astropy transform along catalogue
    north. Central differences at two angular steps are Richardson-extrapolated.
    This transports the local tangent, rather than a distant zenith position
    angle or a single rotation fitted to the whole sky. The result is host-side
    float64, evaluated once per time step before backend arithmetic.

    Catalogue north is the direction of increasing latitude, in the frame of
    ``coordinates``, along the meridian of the supplied longitude. That
    longitude still defines it for a source exactly at a pole, so the angle
    there is the limit of the angle along that meridian. Sources within
    ``offset_by``'s pole branch are offset along their meridian directly.
    """
    if mask is not None:
        coordinates = coordinates[mask]
    frame = AltAz(obstime=obstime, location=location, pressure=0 * u.hPa)
    horizontal = coordinates.transform_to(frame)
    centre = horizontal.cartesian.xyz.value.T
    # The same expression ``offset_by`` tests, on the same latitudes.
    spherical = cast(Any, coordinates).represent_as(UnitSphericalRepresentation)
    pole_rows = np.flatnonzero(
        np.asarray(np.cos(spherical.lat) < _OFFSET_BY_POLE_COSINE)
    )
    pole_coordinates = cast(Any, coordinates).reshape(-1)[pole_rows]
    pole_lon = np.asarray(spherical.lon.rad, dtype=np.float64).reshape(-1)[pole_rows]
    pole_lat = np.asarray(spherical.lat.rad, dtype=np.float64).reshape(-1)[pole_rows]
    derivatives = []
    for step in (2.0**-12, 2.0**-13):
        plus = coordinates.directional_offset_by(0 * u.rad, step * u.rad)
        minus = coordinates.directional_offset_by(0 * u.rad, -step * u.rad)
        plus_xyz = _horizontal_xyz(plus, frame)
        minus_xyz = _horizontal_xyz(minus, frame)
        if pole_rows.size:
            (
                plus_xyz.reshape(-1, 3)[pole_rows],
                minus_xyz.reshape(-1, 3)[pole_rows],
            ) = _meridian_offset_xyz(pole_coordinates, pole_lon, pole_lat, step, frame)
        derivatives.append((plus_xyz - minus_xyz) / (2 * np.sin(step)))
    north = (4 * derivatives[1] - derivatives[0]) / 3
    north -= np.sum(north * centre, axis=-1, keepdims=True) * centre
    hour, dec = equatorial_from_horizontal(
        alt_rad=horizontal.alt.rad,
        az_rad=horizontal.az.rad,
        latitude_rad=location.lat.rad,
    )
    lat = location.lat.rad
    operational_north = np.stack(
        (
            np.cos(lat) * np.cos(dec) + np.sin(lat) * np.sin(dec) * np.cos(hour),
            np.sin(dec) * np.sin(hour),
            np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(hour),
        ),
        axis=-1,
    )
    operational_east = np.stack(
        (-np.sin(lat) * np.sin(hour), np.cos(hour), np.cos(lat) * np.sin(hour)), axis=-1
    )
    return np.arctan2(
        np.sum(north * operational_east, axis=-1),
        np.sum(north * operational_north, axis=-1),
    )


def transport_linear_stokes(
    q: Any, u_stokes: Any, angle: Any, *, xp: Any
) -> tuple[Any, Any]:
    """Express Q/U in a target tangent basis (spin two).

    ``angle`` is the position angle of the source frame's North direction,
    measured North through East in the target basis. Thus ``Q + i U`` gains
    ``exp(2j*angle)``.
    """
    cosine, sine = xp.cos(2 * angle), xp.sin(2 * angle)
    return q * cosine - u_stokes * sine, q * sine + u_stokes * cosine


def icrs_tangent_basis_angle(
    ra_rad: np.ndarray, dec_rad: np.ndarray, obstime: Time, location: EarthLocation
) -> np.ndarray:
    """Transport the point solver's catalogue RA/Dec arrays."""
    return tangent_basis_angle(
        SkyCoord(ra=ra_rad * u.rad, dec=dec_rad * u.rad, frame="icrs"),
        obstime,
        location,
    )
