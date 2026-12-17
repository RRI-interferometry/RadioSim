"""Angular clustering support for synthetic source populations.

Implements the 2-point angular correlation function (2PACF) machinery of
Mittal et al. 2024 (MNRAS 534, 1317, their eqs. 7-9): a power-law 2PACF

    C(chi) = A * (chi / 1 degree)^-gamma

(default parameters from Rana & Bagla 2019, MNRAS 485, 5891, fitted to
TGSS ADR1 at 150 MHz) is converted to an angular power spectrum ``C_ell``
by quadrature of

    C_ell = 2 pi * integral_0^pi C(chi) P_ell(cos chi) sin(chi) d chi,

realized as a Gaussian overdensity map ``delta`` from explicitly seeded
spherical-harmonic coefficients, and turned into per-pixel Poisson rates
``lambda_p = nbar * (1 + delta_p)``.

Deviations from the ``epspy`` reference implementation, by design:

* ``C_ell`` is computed by quadrature in the separation, with the
  ``chi**-gamma`` singularity at zero separation integrated exactly, up to a
  caller-chosen
  ``lmax`` (typically ``3 * nside - 1``) instead of ``transformcl`` with a
  fixed 200-point grid, so the clustering realization is not silently
  band-limited to ``ell <= 199`` at high resolution. The 200-point grid also
  makes ``epspy``'s ``C_ell`` low well below that limit: its own transform
  (``transformcl.corrtocl`` of the 2PACF on ``transformcl.theta(200)``, no
  random draws) is 13.9 % below a 6000-node quadrature of Mittal et al.
  eq. 8 at ``ell = 100`` and 21.3 % below at ``ell = 127`` (epspy 1.0.1,
  its default 2PACF).
* The monopole ``C_0`` is zeroed by default: the mean source density is
  fixed by the source-count normalization, and the power-law 2PACF is a
  fitted form whose extrapolation to all angles would otherwise inject a
  random total-count offset on top of the Poisson fluctuation.
* Spherical-harmonic coefficients are drawn from the caller's
  :class:`numpy.random.Generator` (``epspy`` uses healpy's global RNG).
* Pixels with ``1 + delta < 0`` are clipped to zero rate with a logged
  warning (``epspy`` terminates the process), and the remaining rates are
  scaled down so that the total expected count is the one before clipping; an
  error is raised only when the clipped fraction is large enough to invalidate
  the Gaussian model.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

import numpy as np
import numpy.typing as npt

from .healpy import lazy_healpy as hp

logger = logging.getLogger(__name__)

#: Fraction of sky allowed to fall below zero rate (and be clipped) before
#: the Gaussian overdensity model is declared invalid for the requested
#: 2PACF parameters.
DEFAULT_CLIP_ERROR_FRACTION = 0.25

#: Relative tolerance (vs. the spectrum maximum) for negative quadrature
#: residuals in the ACF -> C_ell transform. Larger negatives indicate the
#: requested 2PACF is not realizable as a nonnegative spectrum at lmax.
_NEGATIVE_CL_RTOL = 1e-4


#: Largest phase ``lmax * chi`` (rad) one quadrature panel spans. Both rules
#: below integrate a polynomial times a cosine of this range to rounding.
_PANEL_PHASE_RAD = 16.0
_SINGULAR_PANEL_NODES = 48
_PANEL_NODES = 32


def _separation_quadrature(
    gamma: float, lmax: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Nodes ``chi`` (rad) and weights for ``chi**-gamma sin(chi) f(chi)``.

    ``f`` may oscillate as fast as ``cos(lmax * chi)`` over ``[0, pi]``. The
    first panel, which touches zero separation, uses the Gauss-Jacobi rule of
    the weight ``chi**(1 - gamma)``, so the singularity is part of the rule and
    the rest of the integrand is smooth. The others are Gauss-Legendre panels
    that double in length away from it until one spans the phase limit.
    """
    special: Any = importlib.import_module("scipy.special")

    step = _PANEL_PHASE_RAD / lmax
    first = min(np.pi, step)
    t, w = special.roots_jacobi(_SINGULAR_PANEL_NODES, 0.0, 1.0 - gamma)
    chi = 0.5 * first * (1.0 + t)
    # sin(chi) = chi * sinc, and chi**(1 - gamma) is the rule's own weight.
    nodes: list[npt.NDArray[np.float64]] = [chi]
    weights: list[npt.NDArray[np.float64]] = [
        (0.5 * first) ** (2.0 - gamma) * w * np.sinc(chi / np.pi)
    ]

    edges = [first]
    while edges[-1] < np.pi:
        edges.append(min(np.pi, edges[-1] + min(step, edges[-1])))
    if len(edges) > 1:
        t, w = np.polynomial.legendre.leggauss(_PANEL_NODES)
        starts = np.asarray(edges[:-1])[:, None]
        half = 0.5 * np.diff(edges)[:, None]
        chi = (starts + half * (1.0 + t)).ravel()
        nodes.append(chi)
        weights.append((half * w).ravel() * chi**-gamma * np.sin(chi))
    return np.concatenate(nodes), np.concatenate(weights)


def power_law_acf_to_cl(
    amplitude: float,
    gamma: float,
    lmax: int,
    *,
    zero_monopole: bool = True,
) -> np.ndarray:
    """Transform the power-law 2PACF into an angular power spectrum.

    Parameters
    ----------
    amplitude
        2PACF amplitude ``A`` at 1 degree separation. Must be positive.
    gamma
        Power-law exponent; requires ``0 < gamma < 2`` so the quadrature
        integrand stays integrable at zero separation.
    lmax
        Highest multipole to compute (inclusive).
    zero_monopole
        Zero out ``C_0`` (default). See the module docstring.

    Returns
    -------
    numpy.ndarray
        ``C_ell`` for ``ell = 0..lmax`` (float64, nonnegative).
    """
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"2PACF amplitude must be positive, got {amplitude!r}.")
    if not np.isfinite(gamma) or not 0.0 < gamma < 2.0:
        raise ValueError(
            f"2PACF exponent gamma must satisfy 0 < gamma < 2, got {gamma!r}."
        )
    if lmax < 1:
        raise ValueError(f"lmax must be at least 1, got {lmax!r}.")

    chi, weights = _separation_quadrature(float(gamma), int(lmax))
    x = np.cos(chi)
    # The amplitude is quoted at 1 degree of separation.
    weighted_acf = weights * amplitude * np.degrees(1.0) ** -gamma

    cl = np.empty(lmax + 1, dtype=np.float64)
    p_prev = np.ones_like(x)
    cl[0] = 2.0 * np.pi * np.sum(weighted_acf * p_prev)
    p_cur = x
    if lmax >= 1:
        cl[1] = 2.0 * np.pi * np.sum(weighted_acf * p_cur)
    for ell in range(1, lmax):
        p_next = ((2 * ell + 1) * x * p_cur - ell * p_prev) / (ell + 1)
        cl[ell + 1] = 2.0 * np.pi * np.sum(weighted_acf * p_next)
        p_prev, p_cur = p_cur, p_next

    negative = cl < 0.0
    if np.any(negative):
        worst = float(-cl[negative].max())
        ceiling = float(cl.max())
        if ceiling <= 0.0 or worst > _NEGATIVE_CL_RTOL * ceiling:
            raise ValueError(
                "The requested power-law 2PACF does not transform into a "
                f"nonnegative angular power spectrum at lmax={lmax} "
                f"(most negative C_ell = {-worst:.3e}). Reduce lmax or "
                "revisit the 2PACF parameters."
            )
        cl[negative] = 0.0

    if zero_monopole:
        cl[0] = 0.0
    return cl


def gaussian_overdensity_map(
    cl: np.ndarray,
    nside: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a Gaussian overdensity map from an angular power spectrum.

    Equivalent to ``healpy.synfast`` but with every random draw taken from
    the supplied :class:`numpy.random.Generator`, so realizations are fully
    reproducible from a recorded seed. The draw order (m = 0, then
    ascending m with ascending ell) is part of the reproducibility
    contract.

    Returns the RING-ordered ``delta`` map (float64, zero mean in
    expectation).
    """
    cl = np.asarray(cl, dtype=np.float64)
    if cl.ndim != 1 or cl.size < 2:
        raise ValueError(f"cl must be a 1-D spectrum with lmax >= 1, got {cl.shape}.")
    if np.any(cl < 0.0) or not np.all(np.isfinite(cl)):
        raise ValueError("cl must be finite and nonnegative.")
    lmax = cl.size - 1

    alm = np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
    ells = np.arange(lmax + 1)
    alm[hp.Alm.getidx(lmax, ells, 0)] = rng.normal(size=lmax + 1) * np.sqrt(cl)
    for m in range(1, lmax + 1):
        ells_m = np.arange(m, lmax + 1)
        idx = hp.Alm.getidx(lmax, ells_m, m)
        scale = np.sqrt(cl[ells_m] / 2.0)
        alm[idx] = (
            rng.normal(size=ells_m.size) + 1j * rng.normal(size=ells_m.size)
        ) * scale

    delta = hp.alm2map(alm, nside, lmax=lmax)
    return np.asarray(delta, dtype=np.float64)


def clustered_pixel_rates(
    nbar_per_pixel: float,
    delta: np.ndarray,
    *,
    clip_error_fraction: float = DEFAULT_CLIP_ERROR_FRACTION,
) -> np.ndarray:
    """Per-pixel Poisson rates ``nbar * (1 + delta)`` with clip handling.

    Pixels where ``1 + delta < 0`` are clipped to zero rate with a logged
    warning. Clipping alone would raise the expected total count (by
    ``sigma phi(1/sigma) + Phi(1/sigma) - 1`` for a Gaussian ``delta`` of
    standard deviation ``sigma``, 8 % at ``sigma = 1``), so the rates that remain are
    scaled by one factor that restores the total ``nbar * sum(1 + delta)``. The
    source density is then the source counts' own; the contrast of the clipped
    field is not that of ``delta``. When the clipped fraction exceeds ``clip_error_fraction`` the
    Gaussian overdensity model itself is invalid for the requested 2PACF
    parameters and a ``ValueError`` is raised instead.
    """
    if not np.isfinite(nbar_per_pixel) or nbar_per_pixel < 0.0:
        raise ValueError(
            f"nbar_per_pixel must be finite and nonnegative, got {nbar_per_pixel!r}."
        )
    delta = np.asarray(delta, dtype=np.float64)
    rates = nbar_per_pixel * (1.0 + delta)
    negative = rates < 0.0
    n_negative = int(np.count_nonzero(negative))
    if n_negative:
        fraction = n_negative / rates.size
        if fraction > clip_error_fraction:
            raise ValueError(
                f"{fraction:.1%} of pixels have negative source rates for the "
                "requested 2PACF parameters; the Gaussian overdensity model "
                "is not valid this deep into the nonlinear regime. Reduce "
                "the 2PACF amplitude or increase the pixel scale."
            )
        logger.warning(
            "Clustered source rates clipped to zero on %d/%d pixels (%.2f%%).",
            n_negative,
            rates.size,
            100.0 * fraction,
        )
        total = float(np.sum(rates))
        rates[negative] = 0.0
        kept = float(np.sum(rates))
        if total <= 0.0:
            raise ValueError(
                "The clustered source rates sum to no sources over the map; the "
                "Gaussian overdensity model is not valid for the requested 2PACF "
                "parameters. Reduce the 2PACF amplitude."
            )
        rates *= total / kept
    return rates


def dither_positions_in_pixels(
    pixels_ring: np.ndarray,
    nside: int,
    rng: np.random.Generator,
    *,
    subdivision_levels: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw near-uniform positions inside RING-ordered HEALPix pixels.

    Each source assigned to a pixel is placed at the center of a random
    NESTED child pixel ``subdivision_levels`` deeper (a factor
    ``2**subdivision_levels`` finer per side, i.e. 1/256 of the pixel scale
    by default), which samples the parent pixel area uniformly at child
    granularity. Returns ``(ra_rad, dec_rad)``.
    """
    pixels_ring = np.asarray(pixels_ring)
    if pixels_ring.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    if subdivision_levels < 0:
        raise ValueError(
            f"subdivision_levels must be nonnegative, got {subdivision_levels!r}."
        )

    children_per_pixel = 4**subdivision_levels
    nest = hp.ring2nest(nside, pixels_ring).astype(np.int64)
    child = nest * children_per_pixel + rng.integers(
        0, children_per_pixel, size=nest.size, dtype=np.int64
    )
    theta, phi = hp.pix2ang(nside * 2**subdivision_levels, child, nest=True)
    ra_rad = np.asarray(phi, dtype=np.float64)
    dec_rad = np.pi / 2.0 - np.asarray(theta, dtype=np.float64)
    return ra_rad, dec_rad


__all__ = [
    "DEFAULT_CLIP_ERROR_FRACTION",
    "clustered_pixel_rates",
    "dither_positions_in_pixels",
    "gaussian_overdensity_map",
    "power_law_acf_to_cl",
]
