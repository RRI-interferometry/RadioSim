"""Hole filling for :func:`~radiosim.core.sky.subtract_bright_sources`.

A *hole* is one connected set of masked pixels of one channel of a RING-ordered
HEALPix map (pixels sharing an edge or a corner, as
:func:`healpy.get_all_neighbours` defines it). Three fills are offered
(:class:`~radiosim.core.sky.InpaintMethod`):

``minimum_curvature``
    A thin-plate spline, the minimum-curvature surface of Remazeilles,
    Dickinson & Banday (2015) §3.4.2 (citing Franke 1982), fitted to the known
    pixels around each hole on the plane tangent to the sphere at the hole's
    centre and evaluated at the hole's pixels. The spline carries a linear
    term, so a background that is a uniform slope on that plane is returned to
    rounding. The paper offers the spline as an alternative to Gaussian fitting
    for sources the fit handles badly; here it fills the core left after the
    fitted Gaussian is subtracted, so only the surface is taken from the paper.
``harmonic``
    Repeated band limiting: each hole is seeded with the mean of the known
    pixels bordering it, then the channel is taken to spherical harmonics up to
    ``lmax`` and back and the hole pixels are replaced by the result, until the
    change converges (see :func:`fill_harmonic`). A map band-limited at
    ``lmax`` is a fixed point.
``fitted_background``
    The planar (tilted flat) background of each source's own Gaussian fit,
    evaluated on the source's masked pixels. Computed by the subtraction and
    handed to :func:`fill_from_values`.

A pixel is *known* when it is outside the mask and finite (a partial-sky map
densified with ``fill=np.nan`` has NaN outside its footprint). Under every
method a hole with no known pixel around it is an error; the harmonic fill also
needs every pixel outside the holes finite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..support.healpix_geometry import gnomonic_rotate
from ..support.healpy import lazy_healpy as hp

#: Known pixels used by the thin-plate spline: the unmasked pixels within this
#: many neighbour steps of the hole.
MINIMUM_CURVATURE_RING_LAYERS: int = 3

#: Default stop criteria of the harmonic fill.
DEFAULT_HARMONIC_RTOL: float = 1e-6
DEFAULT_HARMONIC_MAX_ITERATIONS: int = 1000

#: Jacobi iterations of :func:`healpy.map2alm` inside the harmonic fill.
_MAP2ALM_ITERATIONS: int = 3

#: Steps of the harmonic fill smaller than this many float64 epsilons of the
#: scale count as converged: the iteration cannot resolve less.
_HARMONIC_STEP_FLOOR_EPS: float = 100.0


class InpaintError(ValueError):
    """A hole cannot be filled, or the fill did not converge."""


@dataclass(frozen=True)
class HarmonicFill:
    """Outcome of :func:`fill_harmonic` for one channel."""

    values: np.ndarray
    iterations: int


def hole_components(nside: int, mask: np.ndarray) -> list[np.ndarray]:
    """Split the masked pixels (boolean, RING) into connected holes."""
    pixels = np.flatnonzero(mask)
    if pixels.size == 0:
        return []
    neighbours = np.asarray(hp.get_all_neighbours(nside, pixels))  # (8, n)
    position = np.full(mask.size, -1, dtype=np.int64)
    position[pixels] = np.arange(pixels.size)
    target = np.where(
        neighbours >= 0, position[np.where(neighbours >= 0, neighbours, 0)], -1
    )
    edge_from = np.broadcast_to(np.arange(pixels.size), target.shape)[target >= 0]
    edge_to = target[target >= 0]
    # Label each hole by its lowest member: propagate the minimum along edges and
    # jump pointers until nothing changes.
    label = np.arange(pixels.size)
    while True:
        lower = label.copy()
        np.minimum.at(lower, edge_from, label[edge_to])
        lower = lower[lower]
        if np.array_equal(lower, label):
            break
        label = lower
    order = np.argsort(label, kind="stable")
    starts = np.flatnonzero(np.diff(label[order], prepend=-1))
    return [pixels[part] for part in np.split(order, starts[1:])]


def known_neighbours(
    nside: int, hole: np.ndarray, unknown: np.ndarray, layers: int = 1
) -> np.ndarray:
    """Known pixels (``~unknown``) within ``layers`` neighbour steps of ``hole``."""
    reached = hole
    seen = np.zeros(unknown.size, dtype=bool)
    seen[hole] = True
    for _ in range(layers):
        step = hp.get_all_neighbours(nside, reached).ravel()
        step = np.unique(step[step >= 0])
        step = step[~seen[step]]
        seen[step] = True
        reached = step
        if reached.size == 0:
            break
    return np.flatnonzero(seen & ~unknown)


def require_known_neighbours(
    nside: int, holes: list[np.ndarray], unknown: np.ndarray, *, context: str
) -> list[np.ndarray]:
    """Return each hole's bordering known pixels; raise if a hole has none."""
    rings: list[np.ndarray] = []
    for hole in holes:
        ring = known_neighbours(nside, hole, unknown, layers=1)
        if ring.size == 0:
            raise InpaintError(
                f"{context}: a hole of {hole.size} masked pixel(s) has no known "
                "pixel around it, so there is nothing to fill it from. Lower "
                "inpaint_mask_sigma or subtract fewer sources."
            )
        rings.append(ring)
    return rings


def _tangent_coordinates(
    nside: int, hole: np.ndarray, pixels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic coordinates, in units of the pixel size, about the hole centre.

    The tangent point is the normalized mean of the hole's pixel vectors.
    """
    centre = np.asarray(hp.pix2vec(nside, hole)).sum(axis=1)
    norm = float(np.linalg.norm(centre))
    if norm == 0.0:
        raise InpaintError(
            "minimum-curvature fill: a hole has no defined centre (its pixels "
            "average to the origin)."
        )
    theta0, phi0 = hp.vec2ang(centre / norm)
    theta, phi = hp.pix2ang(nside, pixels)
    x, y = gnomonic_rotate(
        phi, np.pi / 2.0 - theta, float(phi0[0]), np.pi / 2.0 - float(theta0[0])
    )
    scale = hp.nside2resol(nside)
    return x / scale, y / scale


def minimum_curvature_surface(
    channel: np.ndarray,
    nside: int,
    hole: np.ndarray,
    unknown: np.ndarray,
    *,
    context: str,
) -> np.ndarray:
    """The thin-plate spline through the known pixels around one hole.

    The data are the known pixels (``~unknown``) within
    :data:`MINIMUM_CURVATURE_RING_LAYERS` neighbour steps of ``hole``; the
    spline (with its linear term, no smoothing) is solved on the plane tangent
    at the hole's centre and evaluated at the hole's pixels, in float64.
    """
    from scipy.interpolate import (  # pyright: ignore[reportMissingTypeStubs]
        RBFInterpolator,
    )

    ring = known_neighbours(nside, hole, unknown, layers=MINIMUM_CURVATURE_RING_LAYERS)
    xr, yr = _tangent_coordinates(nside, hole, ring)
    design = np.column_stack([np.ones(ring.size), xr, yr])
    if ring.size < 3 or np.linalg.matrix_rank(design) < 3:
        raise InpaintError(
            f"{context}: the known pixels around a hole of {hole.size} "
            f"pixel(s) ({ring.size}) do not span a plane, so the "
            "minimum-curvature surface is undefined."
        )
    xh, yh = _tangent_coordinates(nside, hole, hole)
    spline = RBFInterpolator(
        np.column_stack([xr, yr]),
        np.asarray(channel[ring], dtype=np.float64),
        kernel="thin_plate_spline",
        degree=1,
        smoothing=0.0,
    )
    return np.asarray(spline(np.column_stack([xh, yh])), dtype=np.float64)


def fill_minimum_curvature(
    channel: np.ndarray, nside: int, mask: np.ndarray, *, context: str
) -> np.ndarray:
    """Fill every hole of ``channel`` with a thin-plate spline.

    For each hole the known pixels within :data:`MINIMUM_CURVATURE_RING_LAYERS`
    neighbour steps are the data; the spline (with its linear term, no
    smoothing) is solved on the plane tangent at the hole's centre and evaluated
    at the hole's pixels (:func:`minimum_curvature_surface`). Returns a float64
    copy.
    """
    out = np.array(channel, dtype=np.float64, copy=True)
    unknown = mask | ~np.isfinite(out)
    holes = hole_components(nside, mask)
    _ = require_known_neighbours(nside, holes, unknown, context=context)
    for hole in holes:
        out[hole] = minimum_curvature_surface(
            out, nside, hole, unknown, context=context
        )
    return out


def fill_harmonic(
    channel: np.ndarray,
    nside: int,
    mask: np.ndarray,
    *,
    lmax: int,
    rtol: float,
    max_iterations: int,
    context: str,
) -> HarmonicFill:
    """Fill the holes by repeated band limiting at ``lmax``.

    Each hole starts at the mean of the known pixels bordering it. One
    iteration takes the whole channel to harmonics up to ``lmax``
    (:func:`healpy.map2alm`, 3 Jacobi iterations) and back, and replaces the
    hole pixels by the result; known pixels never change. With ``d_k`` the
    largest change of a hole pixel in iteration ``k`` and ``rho = d_k /
    d_{k-1}``, the fill has converged when ``d_k · rho / (1 - rho)`` -- the
    remaining change if the steps keep shrinking geometrically -- is at most
    ``rtol`` times the largest absolute value among the known pixels bordering
    the holes, or when ``d_k`` is below 100 float64 epsilons of that scale.
    Otherwise, after ``max_iterations``, :class:`InpaintError` is raised.

    The remaining change is estimated from two steps, so it assumes the steps
    shrink geometrically and can stop early: the review measured a fill 4.1e-5 K
    from its fixed point after 2 iterations against a target of about 6e-6 K
    (map band-limited at 8, 13-pixel hole, lmax 8, NSIDE 32). It can also fail
    to converge where the transform's own error exceeds the target, as on an
    exactly constant map at a high ``lmax``.
    """
    out = np.array(channel, dtype=np.float64, copy=True)
    n_bad = int(np.count_nonzero(~np.isfinite(out[~mask])))
    if n_bad:
        raise InpaintError(
            f"{context}: {n_bad} pixel(s) outside the holes are not finite; the "
            "harmonic fill transforms the whole channel and needs it finite. "
            "Use 'minimum_curvature' or 'fitted_background' on a partial-sky map."
        )
    holes = hole_components(nside, mask)
    rings = require_known_neighbours(nside, holes, mask, context=context)
    if not holes:
        return HarmonicFill(values=out, iterations=0)
    for hole, ring in zip(holes, rings, strict=True):
        out[hole] = float(np.mean(out[ring]))
    scale = max(float(np.max(np.abs(out[np.concatenate(rings)]))), 1e-300)
    floor = _HARMONIC_STEP_FLOOR_EPS * np.finfo(np.float64).eps * scale
    target = rtol * scale
    masked = np.flatnonzero(mask)
    previous: float | None = None
    step = math.inf
    for iteration in range(1, max_iterations + 1):
        alm = hp.map2alm(out, lmax=lmax, iter=_MAP2ALM_ITERATIONS)
        smoothed = hp.alm2map(alm, nside=nside, lmax=lmax)
        step = float(np.max(np.abs(smoothed[masked] - out[masked])))
        out[masked] = smoothed[masked]
        if step <= floor:
            return HarmonicFill(values=out, iterations=iteration)
        if previous is not None and step < previous:
            rho = step / previous
            if step * rho / (1.0 - rho) <= target:
                return HarmonicFill(values=out, iterations=iteration)
        previous = step
    raise InpaintError(
        f"{context}: the harmonic fill did not converge in {max_iterations} "
        f"iteration(s) at lmax={lmax} (last change {step:.3g}, target "
        f"{target:.3g} = rtol x {scale:.3g}). Either the hole is wider than the "
        "band limit resolves, so the change shrinks slowly, or the transform's "
        "own error at this band limit is above the target, so it stops "
        "shrinking (an exactly constant map at a high lmax does this): lower "
        "inpaint_lmax, raise inpaint_max_iterations or inpaint_rtol, or use "
        "another inpaint_method."
    )


def fill_from_values(
    channel: np.ndarray,
    nside: int,
    mask: np.ndarray,
    values: np.ndarray,
    *,
    context: str,
) -> np.ndarray:
    """Set the masked pixels of ``channel`` to ``values`` (same length as the map)."""
    out = np.array(channel, dtype=np.float64, copy=True)
    holes = hole_components(nside, mask)
    _ = require_known_neighbours(
        nside, holes, mask | ~np.isfinite(out), context=context
    )
    filled = values[mask]
    if not np.all(np.isfinite(filled)):
        raise InpaintError(f"{context}: the fitted background is not finite.")
    out[mask] = filled
    return out
