"""Source-centred small-Gaussian geometry for the direct RIME solver."""

from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time


def icrs_tangent_axes_enu(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    obstime: Time,
    location: EarthLocation,
) -> tuple[np.ndarray, np.ndarray]:
    """Push catalogue East/North angular tangents into apparent ENU.

    Differentiate the pressure-zero Astropy transform at each source. Two
    central differences and Richardson extrapolation retain the local angular
    scale (including aberration), rather than normalizing it away. Applying
    the catalogue Gaussian covariance to these tangents transports both its
    position angle and widths. This is a local small-source approximation;
    curvature and Jones variation across an extended source are not integrated.
    """
    coordinates = SkyCoord(ra=ra_rad * u.rad, dec=dec_rad * u.rad, frame="icrs")
    frame = AltAz(obstime=obstime, location=location, pressure=0 * u.hPa)
    axes = []
    for position_angle in (np.pi / 2, 0.0):
        derivatives = []
        for step in (2.0**-12, 2.0**-13):
            plus = coordinates.directional_offset_by(
                position_angle * u.rad, step * u.rad
            )
            minus = coordinates.directional_offset_by(
                position_angle * u.rad, -step * u.rad
            )
            # Astropy AltAz Cartesian axes are North, East, Up.
            derivatives.append(
                (
                    plus.transform_to(frame).cartesian.xyz.value.T
                    - minus.transform_to(frame).cartesian.xyz.value.T
                )
                / (2 * np.sin(step))
            )
        tangent = (4 * derivatives[1] - derivatives[0]) / 3
        axes.append(tangent[:, [1, 0, 2]])
    return axes[0], axes[1]


def source_tangent_uv(
    uvw_wavelengths: Any, east_enu: Any, north_enu: Any, *, xp: Any
) -> tuple[Any, Any]:
    """Project full ENU baselines onto each transported catalogue tangent."""
    return (
        xp.einsum("bi,si->bs", uvw_wavelengths, east_enu),
        xp.einsum("bi,si->bs", uvw_wavelengths, north_enu),
    )
