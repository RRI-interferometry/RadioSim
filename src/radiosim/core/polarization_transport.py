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
    """
    if mask is not None:
        coordinates = coordinates[mask]
    frame = AltAz(obstime=obstime, location=location, pressure=0 * u.hPa)
    horizontal = coordinates.transform_to(frame)
    centre = horizontal.cartesian.xyz.value.T
    derivatives = []
    for step in (2.0**-12, 2.0**-13):
        plus = coordinates.directional_offset_by(0 * u.rad, step * u.rad)
        minus = coordinates.directional_offset_by(0 * u.rad, -step * u.rad)
        derivatives.append(
            (
                plus.transform_to(frame).cartesian.xyz.value.T
                - minus.transform_to(frame).cartesian.xyz.value.T
            )
            / (2 * np.sin(step))
        )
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
