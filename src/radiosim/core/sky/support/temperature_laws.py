"""Temperature laws at the skyh5 file boundary.

pyradiosky defines the kelvin of a skyh5 file as Rayleigh-Jeans brightness
temperature, ``T_RJ = c^2 I / (2 k nu^2)``. RadioSim keeps that meaning at
the file boundary and converts between it and the two other laws a map can be
written in, always at the same specific intensity ``I``:

* **Planck** (thermodynamic) temperature, ``I = B_nu(T)``, for Stokes I only.
  Q, U and V are signed differences and the Planck law is neither linear nor
  defined for ``T <= 0``, so they stay Rayleigh-Jeans everywhere in RadioSim.
* **K_CMB**, the linearised CMB-anisotropy unit: a temperature fluctuation
  ``dT`` about the CMB temperature ``T_0`` with ``I = (dB_nu/dT)|_{T_0} dT``.
  It is one linear factor per frequency, applied to all four Stokes
  parameters alike. The CMB monopole ``T_0`` itself is not part of the map.

The functions work in float64 with the exact SI (2019) values of ``h``, ``k``
and ``c``. Every conversion between Rayleigh-Jeans and Planck requires finite
``T > 0``; a pixel outside that domain is refused, never clipped or zeroed.
"""

from __future__ import annotations

import math

import numpy as np

from ..containers.constants import H_PLANCK, K_BOLTZMANN

#: ``h / k`` in K s, rounded once from the exact SI values.
_H_OVER_K = H_PLANCK / K_BOLTZMANN


def _frequency_column(freq_hz: np.ndarray | float, ndim: int) -> np.ndarray:
    """Return ``freq_hz`` shaped to broadcast against a leading channel axis."""
    freq = np.asarray(freq_hz, dtype=np.float64)
    if freq.ndim == 0:
        return freq
    if freq.ndim != 1:
        raise ValueError("frequencies must be a scalar or a 1-D channel axis")
    return freq.reshape((freq.size,) + (1,) * (ndim - 1))


def _require_positive(values: np.ndarray, *, law: str, context: str) -> None:
    finite = np.isfinite(values)
    bad = ~(finite & (values > 0))
    n_bad = int(np.count_nonzero(bad))
    if n_bad == 0:
        return
    finite_bad = values[bad & finite]
    minimum = (
        f"; minimum finite offending value {float(finite_bad.min()):.6g} K"
        if finite_bad.size
        else ""
    )
    raise ValueError(
        f"{context}: {law} is defined only for a finite temperature T > 0 K, and "
        f"{n_bad} of {values.size} Stokes-I value(s) are T <= 0 K or not finite "
        f"({int(np.count_nonzero(~finite))} not finite{minimum}). They are not "
        "converted, clipped or zeroed."
    )


def rayleigh_jeans_to_planck_temperature(
    t_rj: np.ndarray, freq_hz: np.ndarray | float, *, context: str
) -> np.ndarray:
    """Planck temperature of the intensity a Rayleigh-Jeans temperature holds.

    ``T_P = (h nu / k) / log1p(h nu / (k T_RJ))``, which follows from
    ``2 k nu^2 T_RJ / c^2 = B_nu(T_P)``.

    Parameters
    ----------
    t_rj : np.ndarray
        Rayleigh-Jeans temperatures in K; the leading axis is the channel axis
        when ``freq_hz`` is an array.
    freq_hz : float or np.ndarray
        Frequency in Hz, or one per channel.
    context : str
        Caller label for error messages.

    Raises
    ------
    ValueError
        If any temperature is ``<= 0`` or not finite.
    """
    values = np.asarray(t_rj, dtype=np.float64)
    _require_positive(values, law="the Planck temperature", context=context)
    x0 = _H_OVER_K * _frequency_column(freq_hz, values.ndim)
    return x0 / np.log1p(x0 / values)


def planck_to_rayleigh_jeans_temperature(
    t_planck: np.ndarray, freq_hz: np.ndarray | float, *, context: str
) -> np.ndarray:
    """Rayleigh-Jeans temperature of the intensity a Planck temperature holds.

    ``T_RJ = (h nu / k) / expm1(h nu / (k T_P))``, the inverse of
    :func:`rayleigh_jeans_to_planck_temperature`.

    Raises
    ------
    ValueError
        If any temperature is ``<= 0`` or not finite.
    """
    values = np.asarray(t_planck, dtype=np.float64)
    _require_positive(values, law="the Planck law", context=context)
    x0 = _H_OVER_K * _frequency_column(freq_hz, values.ndim)
    return x0 / np.expm1(x0 / values)


def cmb_rayleigh_jeans_per_kelvin(
    freq_hz: np.ndarray | float, cmb_temperature_k: float
) -> np.ndarray:
    """Rayleigh-Jeans kelvin per K_CMB at each frequency.

    ``g(nu) = x^2 e^x / (e^x - 1)^2`` with ``x = h nu / (k T_0)``: the slope of
    the Planck law at the CMB temperature ``T_0``, divided by the
    Rayleigh-Jeans slope ``2 k nu^2 / c^2``. A K_CMB fluctuation ``dT`` holds
    the intensity of the Rayleigh-Jeans temperature ``g(nu) dT``. It is
    written as ``x^2 / (4 sinh^2(x/2))``, which keeps full precision as
    ``x -> 0``.

    Parameters
    ----------
    freq_hz : float or np.ndarray
        Frequency in Hz.
    cmb_temperature_k : float
        The CMB temperature ``T_0`` in K. RadioSim never assumes a value.

    Raises
    ------
    ValueError
        If ``cmb_temperature_k`` is not finite and positive, or a frequency is
        not finite and positive.
    """
    t0 = float(cmb_temperature_k)
    if not math.isfinite(t0) or t0 <= 0:
        raise ValueError(
            f"cmb_temperature_k must be a finite temperature > 0 K, got {t0!r}."
        )
    freq = np.asarray(freq_hz, dtype=np.float64)
    if not bool(np.all(np.isfinite(freq) & (freq > 0))):
        raise ValueError("frequencies must be finite and > 0 Hz.")
    half_x = 0.5 * _H_OVER_K * freq / t0
    return (half_x / np.sinh(half_x)) ** 2
