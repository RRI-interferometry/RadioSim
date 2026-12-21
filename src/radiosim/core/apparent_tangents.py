"""Exact local derivative of Astropy's pressure-zero ICRS to AltAz map.

At zero pressure that map is three closed-form steps applied to the unit
vector of a direction: light deflection by the Sun, aberration, and one rigid
rotation (bias-precession-nutation, Earth rotation, polar motion and the site
latitude). Differentiating the steps analytically gives the image of a tangent
vector without a finite-difference step, without a distant offset point and
without a special case at a coordinate pole.

The numerical parameters of the steps come from Astropy's public astrometry
provider, ``astropy.coordinates.erfa_astrom``, for the same frame object, so
the derivative belongs to the transform that gives the source positions.
"""

from fractions import Fraction
from importlib import import_module
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from astropy.coordinates import (
    CIRS,
    ICRS,
    AltAz,
    CartesianRepresentation,
    SkyCoord,
    UnitSphericalRepresentation,
    erfa_astrom,
)

# erfa and astropy.units ship no type information; the same modules, as ``Any``.
erfa: Any = import_module("erfa")
u: Any = import_module("astropy.units")

__all__ = [
    "apparent_enu_tangents",
    "apparent_solid_angle_ratio",
    "cirs_tangent_images",
    "icrs_unit_vectors",
    "single_time",
    "spherical_tangent_basis",
]

FloatArray = npt.NDArray[np.float64]

# Astropy passes this deflection limiter to ``erfa.ld``: the deflection is held
# at the strength it has where ``1 + cos(angle to the anti-solar point)`` is
# 1e-6, which is inside the Sun's disc.
_DEFLECTION_LIMITER = 1e-6

# Largest departure from a rotation accepted in a catalogue frame's map to ICRS.
_ROTATION_TOLERANCE = 1e-12


def spherical_tangent_basis(
    lon_rad: npt.ArrayLike, lat_rad: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the unit position, East and North vectors of spherical angles.

    Each has shape ``(..., 3)``. The longitude names the tangent basis also at
    a pole, where East and North are the limits along that meridian.
    """
    lon = np.asarray(lon_rad, dtype=np.float64)
    lat = np.asarray(lat_rad, dtype=np.float64)
    cos_lon, sin_lon = np.cos(lon), np.sin(lon)
    cos_lat, sin_lat = np.cos(lat), np.sin(lat)
    position = np.stack((cos_lat * cos_lon, cos_lat * sin_lon, sin_lat), axis=-1)
    east = np.stack((-sin_lon, cos_lon, np.zeros_like(lon)), axis=-1)
    north = np.stack((-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat), axis=-1)
    return position, east, north


def icrs_unit_vectors(
    coordinates: SkyCoord,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return catalogue position, East and North as Cartesian ICRS vectors.

    The tangent basis is that of the coordinates' own frame, whose map to ICRS
    must be a rotation (ICRS, Galactic and FK5 are; FK4 and the apparent
    frames are not and raise ``ValueError``).
    """
    frame: Any = cast(Any, coordinates).frame
    spherical = frame.represent_as(UnitSphericalRepresentation)
    vectors = spherical_tangent_basis(spherical.lon.rad, spherical.lat.rad)
    if isinstance(frame, ICRS):
        return vectors
    axes = SkyCoord(
        frame.replicate_without_data().realize_frame(CartesianRepresentation(np.eye(3)))
    )
    icrs_axes: Any = cast(Any, axes).transform_to(ICRS()).cartesian
    # Column k is the image of the catalogue frame's axis k.
    rotation = np.asarray(icrs_axes.xyz.to_value(u.one), dtype=np.float64)
    if np.max(np.abs(rotation.T @ rotation - np.eye(3))) > _ROTATION_TOLERANCE:
        raise ValueError(
            f"The map from frame {frame.name!r} to ICRS is not a rotation, so its "
            "tangent basis cannot be transported exactly."
        )
    position, east, north = vectors
    return position @ rotation.T, east @ rotation.T, north @ rotation.T


def _dot(first: FloatArray, second: FloatArray) -> FloatArray:
    """Return the last-axis dot product, keeping the axis."""
    return np.sum(first * second, axis=-1, keepdims=True)


def _cirs_to_enu(astrom: Any) -> FloatArray:
    """Return the rotation from CIRS to local East, North, Up.

    These are the rotations of ``erfa.atioq``. The diurnal aberration is not
    among them: ``erfa.apco`` includes the observer's velocity in the
    aberration step and sets ``diurab`` to zero.
    """
    cos_era, sin_era = np.cos(astrom["eral"]), np.sin(astrom["eral"])
    earth_rotation = np.array(
        [[cos_era, sin_era, 0.0], [-sin_era, cos_era, 0.0], [0.0, 0.0, 1.0]]
    )
    sin_x, cos_x = np.sin(astrom["xpl"]), np.cos(astrom["xpl"])
    sin_y, cos_y = np.sin(astrom["ypl"]), np.cos(astrom["ypl"])
    polar_motion = np.array(
        [
            [cos_x, 0.0, sin_x],
            [sin_x * sin_y, cos_y, -cos_x * sin_y],
            [-sin_x * cos_y, sin_y, cos_x * cos_y],
        ]
    )
    sin_lat, cos_lat = float(astrom["sphi"]), float(astrom["cphi"])
    horizon = np.array(
        [[0.0, 1.0, 0.0], [-sin_lat, 0.0, cos_lat], [cos_lat, 0.0, sin_lat]]
    )
    return horizon @ polar_motion @ earth_rotation


def single_time(obstime: Any) -> Any:
    """Return the one time of ``obstime`` as a scalar ``Time``.

    A ``Time`` array of length one is that time; more than one time raises
    ``ValueError``.
    """
    if np.size(obstime) != 1:
        raise ValueError("The horizontal frame must have one time.")
    return obstime.reshape(())


def apparent_enu_tangents(
    position_icrs: FloatArray, tangents_icrs: tuple[FloatArray, ...], frame: AltAz
) -> tuple[FloatArray, ...]:
    """Push ICRS tangent vectors through the ICRS to AltAz map.

    Parameters
    ----------
    position_icrs : ndarray
        Unit ICRS directions, shape ``(..., 3)``.
    tangents_icrs : tuple of ndarray
        Tangent vectors at those directions, each of shape ``(..., 3)``.
    frame : AltAz
        The horizontal frame, with one time and one location (each a scalar
        or an array of length one) and zero pressure.

    Returns
    -------
    tuple of ndarray
        The images in local East, North, Up axes, each of shape ``(..., 3)``.
        They are derivatives of the apparent unit vector and are not
        normalized, so they keep the local angular scale.
    """
    frame_attributes: Any = frame
    if np.size(frame_attributes.obstime) != 1:
        raise ValueError("The horizontal frame must have one time.")
    if np.size(frame_attributes.location) != 1:
        raise ValueError("The horizontal frame must have one location.")
    if np.any(frame_attributes.pressure.to_value("hPa") != 0.0):
        raise ValueError("The horizontal frame must have zero pressure.")
    astrometry: Any = erfa_astrom
    astrom: Any = np.asarray(astrometry.erfa_astrom.get().apco(frame)).reshape(-1)[0]
    rotation = _cirs_to_enu(astrom) @ np.asarray(astrom["bpn"], dtype=np.float64)
    return _push_tangents(position_icrs, tangents_icrs, astrom, rotation)


def apparent_solid_angle_ratio(
    coordinates: SkyCoord, obstime: Any, location: Any
) -> FloatArray:
    r"""Return ``dOmega_apparent / dOmega_catalogue`` at each direction.

    The Jacobian determinant of the pressure-zero ICRS to AltAz map: the area
    of the parallelogram spanned by the images of catalogue East and North
    (:func:`apparent_enu_tangents`).  Rotations leave it alone, so only
    aberration and light deflection enter.  For an observer moving with
    velocity ``beta`` (in units of ``c``) and a Schwarzschild parameter
    ``k = 2 G M_sun / (c^2 r)`` it is

    .. math::

        \frac{1 - k}{\gamma^2 (1 + \hat n \cdot \vec\beta)^2}

    up to terms of second order in the deflection, which matter only within a
    few degrees of the Sun.  The aberration factor averages to exactly one over
    the sphere; annual aberration makes it depart from one by at most
    ``2 |beta|``, about 2.1e-4.

    Parameters
    ----------
    coordinates : SkyCoord
        Catalogue directions in a frame whose map to ICRS is a rotation.
    obstime : Time
        One time, scalar or an array of length one.
    location : EarthLocation
        The observer.

    Returns
    -------
    ndarray
        Host ``float64``, one value per direction.
    """
    units: Any = u
    frame = AltAz(
        obstime=single_time(obstime), location=location, pressure=0 * units.hPa
    )
    position, east, north = icrs_unit_vectors(coordinates)
    east_image, north_image = apparent_enu_tangents(position, (east, north), frame)
    normal = np.cross(east_image, north_image)
    return np.asarray(np.sqrt(np.sum(normal**2, axis=-1)), dtype=np.float64)


def cirs_tangent_images(
    position_icrs: FloatArray, tangents_icrs: tuple[FloatArray, ...], frame: CIRS
) -> tuple[FloatArray, ...]:
    """Push ICRS tangent vectors through Astropy's ICRS to CIRS map.

    The map is the one ``SkyCoord.transform_to(CIRS(...))`` applies to a
    direction without distance (``erfa.atciqz``): light deflection by the Sun,
    aberration, then the bias-precession-nutation rotation ``bpn`` into the
    Celestial Intermediate Reference System of the frame's time.  The steps
    and their numerical parameters are those of :func:`apparent_enu_tangents`,
    whose final rotation also carries the Earth rotation, polar motion and the
    site; here it stops at ``bpn``.

    Parameters
    ----------
    position_icrs : ndarray
        Unit ICRS directions, shape ``(..., 3)``.
    tangents_icrs : tuple of ndarray
        Tangent vectors at those directions, each of shape ``(..., 3)``.
    frame : CIRS
        The target frame, with one time.  Its location (the geocentre when
        unset) is the observer whose velocity enters the aberration.

    Returns
    -------
    tuple of ndarray
        The images in CIRS Cartesian axes, each of shape ``(..., 3)``,
        unnormalized derivatives of the CIRS unit vector.
    """
    frame_attributes: Any = frame
    if np.size(frame_attributes.obstime) != 1:
        raise ValueError("The CIRS frame must have one time.")
    astrometry: Any = erfa_astrom
    astrom: Any = np.asarray(astrometry.erfa_astrom.get().apco(frame)).reshape(-1)[0]
    rotation = np.asarray(astrom["bpn"], dtype=np.float64)
    return _push_tangents(position_icrs, tangents_icrs, astrom, rotation)


def _push_tangents(
    position_icrs: FloatArray,
    tangents_icrs: tuple[FloatArray, ...],
    astrom: Any,
    rotation: FloatArray,
) -> tuple[FloatArray, ...]:
    """Differentiate light deflection and aberration, then apply ``rotation``.

    ``astrom`` is one ERFA astrometry record from ``apco`` and ``rotation`` the
    rigid rotation the transform applies after aberration.
    """
    to_sun_distance = float(astrom["em"])
    sun_to_observer = np.asarray(astrom["eh"], dtype=np.float64)
    velocity = np.asarray(astrom["v"], dtype=np.float64)
    inverse_gamma = float(astrom["bm1"])
    solar_potential = float(erfa.SRS) / to_sun_distance
    # ERFA's unit vector e is unit only to rounding. 1 - |e|^2, exact in
    # rational arithmetic and rounded once, carries that into 1 + p.e below.
    unit_defect = float(
        1 - sum(Fraction(float(component)) ** 2 for component in sun_to_observer)
    )

    # Light deflection by the Sun, ``erfa.ld`` for a source at infinity:
    # p + w (e - p (p.e)) with w = solar_potential / max(1 + p.e, limiter).
    # 1 + p.e cancels near the Sun. For a unit p it equals
    # (|p + e|^2 + 1 - |e|^2) / 2, where p + e is exact next to the Sun.
    sum_vector = position_icrs + sun_to_observer
    separation = 0.5 * (_dot(sum_vector, sum_vector) + unit_defect)
    along_sun = _dot(position_icrs, sun_to_observer)
    strength = solar_potential / np.maximum(separation, _DEFLECTION_LIMITER)
    strength_slope = np.where(
        separation > _DEFLECTION_LIMITER, -strength / separation, 0.0
    )
    towards = sun_to_observer - along_sun * position_icrs
    natural = position_icrs + strength * towards

    # Aberration, ``erfa.ab``, including its solar-potential term.
    along_velocity = _dot(natural, velocity)
    proper = (
        inverse_gamma * natural
        + (1.0 + along_velocity / (1.0 + inverse_gamma)) * velocity
        + solar_potential * (velocity - along_velocity * natural)
    )
    length = np.sqrt(_dot(proper, proper))
    proper = proper / length

    images: list[FloatArray] = []
    for tangent in tangents_icrs:
        d_along_sun = _dot(tangent, sun_to_observer)
        d_natural = (
            tangent
            + strength_slope * d_along_sun * towards
            - strength * (d_along_sun * position_icrs + along_sun * tangent)
        )
        d_along_velocity = _dot(d_natural, velocity)
        d_proper = (
            inverse_gamma * d_natural
            + d_along_velocity / (1.0 + inverse_gamma) * velocity
            - solar_potential
            * (d_along_velocity * natural + along_velocity * d_natural)
        )
        d_proper = (d_proper - _dot(d_proper, proper) * proper) / length
        images.append(np.asarray(d_proper @ rotation.T, dtype=np.float64))
    return tuple(images)
