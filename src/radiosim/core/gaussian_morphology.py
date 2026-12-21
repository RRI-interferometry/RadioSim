"""Source-centred small-Gaussian geometry for the direct RIME solver."""

from importlib import import_module
from typing import Any

import numpy as np
from astropy.coordinates import AltAz, EarthLocation
from astropy.time import Time

from radiosim.core.apparent_tangents import (
    apparent_enu_tangents,
    single_time,
    spherical_tangent_basis,
)

# astropy.units ships no type information; the same module, taken as ``Any``.
u: Any = import_module("astropy.units")


def icrs_tangent_axes_enu(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    obstime: Time,
    location: EarthLocation,
) -> tuple[np.ndarray, np.ndarray]:
    """Push catalogue East/North angular tangents into apparent ENU.

    Apply the exact derivative of the pressure-zero Astropy transform at each
    source. The tangents keep the local angular scale (including aberration
    and light deflection) rather than normalizing it away. Applying the
    catalogue Gaussian covariance to these tangents transports both its
    position angle and widths. The supplied right ascension also names the
    tangent basis of a source exactly at a celestial pole. This is a local
    small-source approximation; curvature and Jones variation across an
    extended source are not integrated.
    """
    position, east, north = spherical_tangent_basis(ra_rad, dec_rad)
    frame = AltAz(obstime=single_time(obstime), location=location, pressure=0 * u.hPa)
    east_enu, north_enu = apparent_enu_tangents(position, (east, north), frame)
    return east_enu, north_enu


def source_tangent_uv(
    uvw_wavelengths: Any, east_enu: Any, north_enu: Any, *, xp: Any
) -> tuple[Any, Any]:
    """Project full ENU baselines onto each transported catalogue tangent."""
    return (
        xp.einsum("bi,si->bs", uvw_wavelengths, east_enu),
        xp.einsum("bi,si->bs", uvw_wavelengths, north_enu),
    )
