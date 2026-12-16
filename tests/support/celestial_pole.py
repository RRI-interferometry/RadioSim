"""The celestial pole of apparent coordinates of date, for test oracles.

Taken from Astropy's own CIRS-to-ITRS rotation, whose third column is the
Celestial Intermediate Pole in Earth-fixed axes, and the site's geodetic
latitude and longitude.  No RadioSim code is involved.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def celestial_pole_enu(time: Any, location: Any) -> np.ndarray:
    """Return the pole's unit vector in the site's ``(East, North, Up)`` axes."""
    from astropy.coordinates.builtin_frames.intermediate_rotation_transforms import (
        cirs_to_itrs_mat,
    )

    pole = np.asarray(cirs_to_itrs_mat(time), dtype=np.float64)[..., :, 2].reshape(3)
    latitude, longitude = float(location.lat.rad), float(location.lon.rad)
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    axes = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ]
    )
    return axes @ pole
