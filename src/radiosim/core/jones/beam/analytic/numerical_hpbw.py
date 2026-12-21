"""Diagnostic HPBW finder for beam pattern visualization.

This is a **diagnostic/visualization utility** — it is NOT used in RIME
simulation computations. The RIME evaluates the full beam pattern directly
at each source position; HPBW is never used as an intermediate quantity.

Given any beam voltage pattern function, this module numerically evaluates
the pattern on a fine angular grid and interpolates to find the half-power
beam width (HPBW). This is useful for annotating beam plots and inspecting
beam patterns that lack a closed-form HPBW expression (e.g., tapered
aperture patterns, measured beams).

The algorithm works by:

1. Sampling the voltage pattern E(theta) over a fine grid.
2. Taking |E(theta)| to handle patterns with negative sidelobes.
3. Finding the first angle where |E| drops to 1/sqrt(2) of its peak, the
   voltage half-power point; the peak must be on boresight.
4. Returning the full width HPBW = 2 * theta_half_power.

A pattern whose largest sample is off boresight, or which never falls to half
power inside ``search_range_rad``, raises ``ValueError`` instead of returning
a width (before row 62 it silently returned ``2 * search_range_rad``).

Examples
--------
>>> import numpy as np
>>> from radiosim.core.jones.beam.analytic.taper import uniform_taper
>>> from radiosim.core.jones.beam.analytic.numerical_hpbw import (
...     compute_hpbw_numerical,
... )
>>> hpbw = compute_hpbw_numerical(uniform_taper, 150e6, 14.0)
>>> hpbw.shape
(1,)
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

_C: float = 299_792_458.0
"""Speed of light in m/s."""


def compute_hpbw_numerical(
    beam_func: Callable[..., npt.ArrayLike],
    freq_hz: float | np.ndarray,
    diameter: float,
    search_range_rad: float = 0.5,
    n_samples: int = 10000,
    **beam_kwargs: object,
) -> np.ndarray:
    """Find HPBW by evaluating beam pattern and interpolating to half-power.

    This function is for diagnostics and plot annotations only. The RIME
    simulation evaluates the full beam pattern directly at each source
    position — HPBW is never used as an intermediate computational quantity.

    Parameters
    ----------
    beam_func : callable
        Beam pattern function that takes u_beam as first argument and
        returns voltage pattern. May accept additional kwargs (e.g., edge_taper_dB).
    freq_hz : float or array_like
        Frequency(ies) in Hz.
    diameter : float
        Antenna diameter in meters.
    search_range_rad : float
        Maximum angle to search in radians.
    n_samples : int
        Number of sample points in the theta grid.
    **beam_kwargs
        Additional keyword arguments passed to beam_func (e.g., edge_taper_dB).

    Returns
    -------
    ndarray
        HPBW in radians (full width), one per frequency.

    Raises
    ------
    ValueError
        If a frequency's pattern peaks off boresight or never falls to half
        power within ``search_range_rad``.

    Algorithm
    ---------
    1. Create theta grid from 0 to search_range_rad
    2. For each frequency, compute u_beam = D * sin(theta) * nu / c
    3. Evaluate beam_func(u_beam, **beam_kwargs) to get voltage pattern
    4. Find theta where ``|E(theta)| = |E|_max / sqrt(2)`` by linear
       interpolation on the bracketing segment, or raise if there is none
    5. HPBW = 2 * that theta
    """
    freqs = np.atleast_1d(np.asarray(freq_hz, dtype=np.float64))
    theta = np.linspace(0.0, search_range_rad, n_samples)
    sin_theta = np.sin(theta)

    hpbw_values = np.empty(freqs.shape[0], dtype=np.float64)

    for i, nu in enumerate(freqs):
        u_beam = diameter * sin_theta * nu / _C
        voltage_abs = np.abs(beam_func(u_beam, **beam_kwargs))
        peak_index = int(np.argmax(voltage_abs))
        peak = float(voltage_abs[peak_index])
        if peak_index != 0 or not peak > 0.0:
            raise ValueError(
                f"compute_hpbw_numerical: at {float(nu)!r} Hz the pattern's largest "
                f"sample is at theta = {theta[peak_index]!r} rad, not on "
                "boresight, so it has no main lobe centred on axis to measure."
            )
        # Half power relative to the pattern's own peak, the convention of
        # ``detect_beam_features`` (core/jones/beam/analysis.py).
        half_power_level = peak / np.sqrt(2.0)
        below = np.flatnonzero(voltage_abs < half_power_level)
        if below.size == 0:
            raise ValueError(
                f"compute_hpbw_numerical: at {float(nu)!r} Hz the pattern never falls to "
                f"half power within search_range_rad={search_range_rad!r}; "
                "widen the search range."
            )
        first_below = int(below[0])
        # Linear interpolation on the one segment that brackets the crossing.
        upper_theta = theta[first_below]
        lower_theta = theta[first_below - 1]
        upper_v = voltage_abs[first_below]
        lower_v = voltage_abs[first_below - 1]
        fraction = (lower_v - half_power_level) / (lower_v - upper_v)
        theta_half = lower_theta + fraction * (upper_theta - lower_theta)
        hpbw_values[i] = 2.0 * theta_half

    return hpbw_values


__all__ = [
    "compute_hpbw_numerical",
]
