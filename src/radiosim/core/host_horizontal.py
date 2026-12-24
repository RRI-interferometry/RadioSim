# radiosim/core/host_horizontal.py
"""The host ``ICRS`` -> ``AltAz`` stage of the direct-sum solvers.

Both ``rime`` solvers and the preflights that refuse a run before it starts
turn source or pixel directions into horizontal coordinates through this one
module.  It is the boundary below which the solvers run on the host whatever
backend is selected, because astropy's transform has no backend-agnostic form.
The transform depends on UT1-UTC and polar motion, so it is only ever reached
inside a solver entry point's pinned Earth-orientation context
(:func:`radiosim.core.iers.pinned_earth_orientation`).

:func:`horizontal_angles` is the single astropy call; the one-step stage and
the several-step :class:`HostHorizontalRange` both go through it.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Final

import numpy as np

__all__ = [
    "HORIZONTAL_CHUNK_PAIRS",
    "HostHorizontalRange",
    "horizontal_angles",
    "host_preprocess_time_step",
]

# astropy ships no type information; the same class, taken as ``Any``.
AltAz: Any = import_module("astropy.coordinates").AltAz

#: At most this many (time, source) pairs go through one astropy transform.
#: Large enough that a run of up to about 500 steps of 1000 sources is one
#: transform, small enough that astropy's intermediates stay near 100 MB.
HORIZONTAL_CHUNK_PAIRS: Final = 1 << 19


def horizontal_angles(coords: Any, obstime: Any, location: Any) -> tuple[Any, Any]:
    """Return ``(altitude_rad, azimuth_rad)`` of ``coords`` at ``obstime``.

    The one ``ICRS`` -> ``AltAz`` call of the solvers.  ``obstime`` may be one
    instant or a ``(steps, 1)`` column that broadcasts against the coordinates.
    """
    altaz = coords.transform_to(AltAz(obstime=obstime, location=location))
    return altaz.alt.rad, altaz.az.rad


def host_preprocess_time_step(
    coords: Any,
    obstime: Any,
    location: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Named host-preprocessing stage for one time step.

    Its outputs -- the horizon mask and the two visible-direction angle arrays
    -- are host ``float64`` arrays.

    Returns
    -------
    tuple of ndarray
        ``(above_horizon, altitude_rad_visible, azimuth_rad_visible)``.
    """
    alt_rad, az_rad = horizontal_angles(coords, obstime, location)
    above_horizon = alt_rad > 0
    return above_horizon, alt_rad[above_horizon], az_rad[above_horizon]


class HostHorizontalRange:
    """:func:`host_preprocess_time_step` for consecutive time steps at once.

    A solver worker asks for its time indices in increasing order.  The
    transform is made for several of them in one astropy call (the steps x
    sources grid, at most :data:`HORIZONTAL_CHUNK_PAIRS` pairs), which costs
    about as much as one step's call.  Each value is the same ERFA arithmetic
    on the same inputs as the one-step call, element by element, so the result
    is the same to the bit; the solver tests compare the cubes byte for byte.
    A request outside the held chunk recomputes the chunk from that index, so
    a share resumed in the middle gets the same values.
    """

    __slots__ = (
        "_alt",
        "_az",
        "_chunk",
        "_coords",
        "_lo",
        "_location",
        "_stop",
        "_times",
    )

    def __init__(
        self,
        coords: Any,
        sample_times: Any,
        location: Any,
        *,
        stop: int,
        n_sources: int,
    ) -> None:
        self._coords = coords
        self._times = sample_times
        self._location = location
        self._stop = stop
        self._chunk = max(1, HORIZONTAL_CHUNK_PAIRS // max(1, n_sources))
        self._lo = 0
        self._alt: np.ndarray | None = None
        self._az: np.ndarray | None = None

    def at(self, time_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(above_horizon, altitude_rad_visible, azimuth_rad_visible)``."""
        if (
            self._alt is None
            or self._az is None
            or not (self._lo <= time_idx < self._lo + self._alt.shape[0])
        ):
            stop = min(self._stop, time_idx + self._chunk)
            # A (steps, 1) obstime broadcasts against the (sources,) coordinates.
            alt_any, az_any = horizontal_angles(
                self._coords, self._times[time_idx:stop, None], self._location
            )
            steps = stop - time_idx
            alt = np.asarray(alt_any)
            az = np.asarray(az_any)
            # A one-dimensional answer is the same for every step (a coordinate
            # object that does not broadcast over obstime).
            self._lo = time_idx
            self._alt = (
                alt if alt.ndim == 2 else np.broadcast_to(alt, (steps, alt.size))
            )
            self._az = az if az.ndim == 2 else np.broadcast_to(az, (steps, az.size))
        alt_rad = self._alt[time_idx - self._lo]
        az_rad = self._az[time_idx - self._lo]
        above_horizon = alt_rad > 0
        return above_horizon, alt_rad[above_horizon], az_rad[above_horizon]
