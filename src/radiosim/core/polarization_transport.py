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

from radiosim.core.apparent_tangents import (
    apparent_enu_tangents,
    cirs_tangent_images,
    icrs_unit_vectors,
    single_time,
    spherical_tangent_basis,
)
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

    Catalogue North is pushed through the exact derivative of the pressure-zero
    Astropy transform at each source (:mod:`radiosim.core.apparent_tangents`).
    This transports the local tangent, rather than a distant zenith position
    angle or a single rotation fitted to the whole sky. The result is host-side
    float64 with the shape of ``coordinates`` (after ``mask``), evaluated once
    per time step before backend arithmetic. ``obstime`` is one time, a scalar or an array of length one.

    Catalogue North is the direction of increasing latitude, in the frame of
    ``coordinates``, along the meridian of the supplied longitude. That
    longitude still defines it for a source exactly at a pole, so the angle
    there is the limit of the angle along that meridian. The frame's map to
    ICRS must be a rotation, as for ICRS, Galactic and FK5.

    Notes
    -----
    The angle is that of the image of catalogue North alone. Light deflection
    by the Sun shears the map, so the images of North and East are not exactly
    perpendicular. The rotation read from East would differ by that skew: up to
    2e-8 rad at 90 degrees from the Sun and 2.6e-6 rad at 10 degrees, growing
    towards it as the inverse square of the angle.
    """
    if mask is not None:
        coordinates = coordinates[mask]
    frame = AltAz(obstime=single_time(obstime), location=location, pressure=0 * u.hPa)
    horizontal = coordinates.transform_to(frame)
    position, _, catalogue_north = icrs_unit_vectors(coordinates)
    (north,) = apparent_enu_tangents(position, (catalogue_north,), frame)
    hour, dec = equatorial_from_horizontal(
        alt_rad=horizontal.alt.rad,
        az_rad=horizontal.az.rad,
        latitude_rad=location.lat.rad,
    )
    lat = location.lat.rad
    # Both in East, North, Up axes.
    operational_north = np.stack(
        (
            np.sin(dec) * np.sin(hour),
            np.cos(lat) * np.cos(dec) + np.sin(lat) * np.sin(dec) * np.cos(hour),
            np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(hour),
        ),
        axis=-1,
    )
    operational_east = np.stack(
        (np.cos(hour), -np.sin(lat) * np.sin(hour), np.cos(lat) * np.sin(hour)), axis=-1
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


def icrs_to_cirs_tangent_angle(
    ra_rad: npt.ArrayLike, dec_rad: npt.ArrayLike, cirs_frame: Any
) -> npt.NDArray[np.float64]:
    """Return ICRS North's position angle in each source's CIRS basis.

    The m-mode solver expands the sky once in the Celestial Intermediate
    Reference System frozen at the run's start, so a catalogue's ICRS Stokes
    Q and U are carried into that basis before the spin expansion.  Catalogue
    North is pushed through the exact derivative of Astropy's ICRS to CIRS map
    at each source (:func:`~radiosim.core.apparent_tangents.cirs_tangent_images`),
    the same derivative, and the same image-of-North rule, that
    :func:`tangent_basis_angle` applies for the direct solver's apparent
    basis.  The angle is measured North through East in the CIRS basis, whose
    North points toward the CIRS pole, so ``Q + i U`` gains ``exp(2j*angle)``
    (:func:`transport_linear_stokes`).

    Parameters
    ----------
    ra_rad, dec_rad : array_like
        ICRS source coordinates in radians, each of shape ``(N,)``.  The right
        ascension names the tangent basis of a source exactly at an ICRS pole.
    cirs_frame : astropy.coordinates.CIRS
        The target frame, with one time.

    Returns
    -------
    ndarray
        Basis angles in radians, host ``float64`` of shape ``(N,)``.  A source
        exactly at the CIRS pole, where that basis has no North, gives ``0``.

    Notes
    -----
    Like :func:`tangent_basis_angle`, this is the angle of the image of North
    alone; light deflection shears the map, so the image of East can differ
    from perpendicular by up to 2e-8 rad at 90 degrees from the Sun.
    """
    ra = np.atleast_1d(np.asarray(ra_rad, dtype=np.float64))
    dec = np.atleast_1d(np.asarray(dec_rad, dtype=np.float64))
    position, _east, north = spherical_tangent_basis(ra, dec)
    (image,) = cirs_tangent_images(position, (north,), cirs_frame)
    target = cast(
        Any,
        SkyCoord(
            CartesianRepresentation(
                position[:, 0], position[:, 1], position[:, 2], copy=True
            ),
            frame="icrs",
        ),
    ).transform_to(cirs_frame)
    cartesian = cast(CartesianRepresentation, target.cartesian)
    centre = np.asarray(cartesian.xyz.value, dtype=np.float64).T
    centre = centre / np.linalg.norm(centre, axis=-1, keepdims=True)
    # CIRS North is ``z - (z.c) c`` and East ``z x c``, both scaled by the same
    # positive ``sin(colatitude)``.
    pole = np.array([0.0, 0.0, 1.0])
    north_cirs = pole - centre[:, 2:3] * centre
    east_cirs = np.cross(pole, centre)
    return np.asarray(
        np.arctan2(
            np.sum(east_cirs * image, axis=-1), np.sum(north_cirs * image, axis=-1)
        ),
        dtype=np.float64,
    )
