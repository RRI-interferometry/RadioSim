"""Illumination taper functions for circular aperture beam modeling.

This module provides voltage (E-field) pattern functions for circular apertures
with various illumination tapers applied. Each function takes the normalized
aperture coordinate ``u_beam = D * sin(theta) / lambda`` and returns the
far-field voltage pattern, normalized to 1.0 at ``u_beam = 0``.

Every pattern is the exact far-field transform of a documented radial voltage
illumination ``f(rho)``, ``rho = 2 r / D`` in ``[0, 1]``::

    E(u) = int_0^1 f(rho) J_0(pi u rho) rho drho / int_0^1 f(rho) rho drho

and, for the tapers that accept ``edge_taper_dB``, the realized edge
illumination is exactly ``f(1) / f(0) = 10^(-edge_taper_dB / 20)``. The
transforms are evaluated through Sonine's finite integrals in the lambda
functions ``Lambda_n(x) = n! (2/x)^n J_n(x)`` (``Lambda_n(0) = 1``)::

    int_0^1 (1 - rho^2)^k J_0(x rho) rho drho = Lambda_{k+1}(x) / (2 (k + 1))

so the pedestal-on-taper illumination ``C + (1 - C)(1 - rho^2)^n`` radiates::

    E(u) = [C Lambda_1(pi u) + (1 - C)/(n + 1) Lambda_{n+1}(pi u)]
           / [C + (1 - C)/(n + 1)]

with ``Lambda_1(x) = 2 J_1(x)/x``, ``Lambda_2(x) = 8 J_2(x)/x^2`` and
``Lambda_3(x) = 48 J_3(x)/x^3``. These functions delegate to the canonical
runtime evaluator, so they are the beam a simulation uses, in binary64.

References
----------
.. [1] Balanis, C.A. "Antenna Theory: Analysis and Design" (4th ed., 2016)
       Chapter 12: Aperture Antennas
.. [2] Stutzman, W.L. & Thiele, G.A. "Antenna Theory and Design" (3rd ed., 2012)
       Chapter 9: Aperture Antennas
.. [3] Watson, G.N. "A Treatise on the Theory of Bessel Functions"
       (2nd ed., 1944), Section 12.11: Sonine's first finite integral

Examples
--------
>>> import numpy as np
>>> from radiosim.core.jones.beam.analytic.taper import (
...     parabolic_taper,
...     uniform_taper,
... )

Uniform illumination (Airy pattern):

>>> u = np.array([0.0, 0.5, 1.0])
>>> response = uniform_taper(u)
>>> float(response[0])
1.0

Parabolic taper with 10 dB edge illumination:

>>> response = parabolic_taper(u, edge_taper_dB=10.0)
>>> float(response[0])
1.0
"""

from typing import Any

import numpy as np

from radiosim.core.beam import analytic as _analytic

_FLOAT64: np.dtype[Any] = np.dtype(np.float64)


def _coordinate(u_beam: np.ndarray | float) -> np.ndarray:
    return np.atleast_1d(np.asarray(u_beam, dtype=np.float64))


def _shaped(values: np.ndarray, u_beam: np.ndarray | float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(np.shape(u_beam))


def uniform_taper(u_beam: np.ndarray | float) -> np.ndarray:
    """Uniform illumination pattern (Airy pattern) for a circular aperture.

    This is the far-field voltage pattern of a uniformly illuminated circular
    aperture, ``f(rho) = 1``, also known as the Airy pattern:

        E(u) = 2 J_1(pi u) / (pi u)

    Parameters
    ----------
    u_beam : float or array_like
        Normalized aperture coordinate: ``D * sin(theta) / lambda``.

    Returns
    -------
    ndarray
        Voltage pattern normalized to 1.0 at ``u_beam = 0``.

    Notes
    -----
    At ``u_beam = 0`` the function returns 1.0 (the limiting value of
    ``2 J_1(x) / x`` as ``x -> 0``).
    """
    values = _analytic._uniform_taper(  # pyright: ignore[reportPrivateUsage]
        _coordinate(u_beam),
        real_dtype=_FLOAT64,
    )
    return _shaped(values, u_beam)


def gaussian_taper_pattern(
    u_beam: np.ndarray | float,
    edge_taper_dB: float = 10.0,
) -> np.ndarray:
    """Far-field voltage pattern for a Gaussian-tapered circular aperture.

    The aperture illumination is the truncated Gaussian::

        f(rho) = exp(-alpha * rho^2),   alpha = edge_taper_dB * ln(10) / 20,

    whose edge illumination ``f(1) = 10^(-edge_taper_dB / 20)`` is exactly
    the requested taper. Its exact transform is the zero-truncated
    Poisson(alpha) mixture of lambda functions::

        E(u) = sum_{j>=1} alpha^j / (j! (e^alpha - 1)) * Lambda_j(pi u)

    Parameters
    ----------
    u_beam : float or array_like
        Normalized aperture coordinate: ``D * sin(theta) / lambda``.
    edge_taper_dB : float, optional
        Edge illumination taper in dB (default 10.0). Higher values produce
        wider main lobes with lower sidelobes.

    Returns
    -------
    ndarray
        Voltage pattern normalized to 1.0 at ``u_beam = 0``.
    """
    values = _analytic._gaussian_taper(  # pyright: ignore[reportPrivateUsage]
        _coordinate(u_beam),
        float(edge_taper_dB),
        real_dtype=_FLOAT64,
    )
    return _shaped(values, u_beam)


def parabolic_taper(
    u_beam: np.ndarray | float,
    edge_taper_dB: float = 10.0,
) -> np.ndarray:
    """Far-field voltage pattern for a parabolic-tapered circular aperture.

    The illumination is ``f(rho) = C + (1 - C)(1 - rho^2)`` with
    ``C = 10^(-edge_taper_dB / 20)``, the realized edge illumination. Its exact
    transform is::

        E(u) = [C * 2 J_1(pi u)/(pi u) + (1 - C)/2 * 8 J_2(pi u)/(pi u)^2]
               / [C + (1 - C)/2]

    Parameters
    ----------
    u_beam : float or array_like
        Normalized aperture coordinate: ``D * sin(theta) / lambda``.
    edge_taper_dB : float, optional
        Edge illumination taper in dB (default 10.0).

    Returns
    -------
    ndarray
        Voltage pattern normalized to 1.0 at ``u_beam = 0``.
    """
    values = _analytic._parabolic_taper(  # pyright: ignore[reportPrivateUsage]
        _coordinate(u_beam),
        float(edge_taper_dB),
        squared=False,
        real_dtype=_FLOAT64,
    )
    return _shaped(values, u_beam)


def parabolic_squared_taper(
    u_beam: np.ndarray | float,
    edge_taper_dB: float = 10.0,
) -> np.ndarray:
    """Far-field voltage pattern for a parabolic-squared-tapered circular aperture.

    The illumination is ``f(rho) = C + (1 - C)(1 - rho^2)^2`` with
    ``C = 10^(-edge_taper_dB / 20)``, the realized edge illumination. Its exact
    transform is::

        E(u) = [C * 2 J_1(pi u)/(pi u) + (1 - C)/3 * 48 J_3(pi u)/(pi u)^3]
               / [C + (1 - C)/3]

    Parameters
    ----------
    u_beam : float or array_like
        Normalized aperture coordinate: ``D * sin(theta) / lambda``.
    edge_taper_dB : float, optional
        Edge illumination taper in dB (default 10.0).

    Returns
    -------
    ndarray
        Voltage pattern normalized to 1.0 at ``u_beam = 0``.
    """
    values = _analytic._parabolic_taper(  # pyright: ignore[reportPrivateUsage]
        _coordinate(u_beam),
        float(edge_taper_dB),
        squared=True,
        real_dtype=_FLOAT64,
    )
    return _shaped(values, u_beam)


def cosine_taper(u_beam: np.ndarray | float) -> np.ndarray:
    """Far-field voltage pattern for a cosine-tapered circular aperture.

    The illumination is ``f(rho) = cos(pi rho / 2)`` over the circular
    aperture. Its edge illumination is exactly zero, so the profile is fixed
    and takes no edge taper. The pattern is its exact Hankel transform,
    evaluated through the expansion of ``cos(pi sqrt(1 - s) / 2)`` in powers
    of ``s = 1 - rho^2`` (half-power beam width ``1.2968 lambda / D``).

    This is *not* ``cos(pi u / 2) / (1 - u^2)``, which is the pattern of a
    one-dimensional cosine line source, not of a circular aperture.

    Parameters
    ----------
    u_beam : float or array_like
        Normalized aperture coordinate: ``D * sin(theta) / lambda``.

    Returns
    -------
    ndarray
        Voltage pattern normalized to 1.0 at ``u_beam = 0``.
    """
    values = _analytic._cosine_taper(  # pyright: ignore[reportPrivateUsage]
        _coordinate(u_beam),
        real_dtype=_FLOAT64,
    )
    return _shaped(values, u_beam)


__all__ = [
    "uniform_taper",
    "gaussian_taper_pattern",
    "parabolic_taper",
    "parabolic_squared_taper",
    "cosine_taper",
]
