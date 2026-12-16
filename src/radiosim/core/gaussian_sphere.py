r"""Gaussian sources integrated on the sphere for the direct point solver.

``visibility.gaussian_source_model: sphere_exact`` replaces every Gaussian row
of the point catalogue by the nodes of a quadrature, each a delta source at its
own ICRS direction.  The solver then evaluates the transform to the apparent
frame, the fringe with its ``w`` term, the Jones chain and the horizon at each
node, so nothing is frozen at the source centre.

The source is the one the m-mode solver integrates
(:func:`radiosim.core.mmode.solver.gaussian_cloud`): with ``(l, m)`` the
orthographic coordinates of the centre's ICRS tangent plane, ``l`` East and
``m`` North,

.. math::

    \hat n(l, m) = \sqrt{1 - l^2 - m^2}\,\hat s_0 + l\,\hat E_0 + m\,\hat N_0,
    \qquad dS = S\,G(l, m)\,dl\,dm,

``G`` the unit-integral elliptical Gaussian with the catalogue FWHMs and the
major axis at the position angle (North through East).  Linear polarization is
the centre's, carried to each node by parallel transport along the great
circle.  No closed form exists with a beam, a horizon and the exact square
root, so the integral is a tensor quadrature over the two principal axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.apparent_tangents import spherical_tangent_basis
from radiosim.core.sky.containers.constants import C_LIGHT

if TYPE_CHECKING:
    from radiosim.core.sky.containers.point import SourceArrays

__all__ = [
    "GAUSSIAN_SOURCE_MODELS",
    "GaussianNodes",
    "GaussianSourceExtentError",
    "axis_rule",
    "carries_gaussians",
    "expand_gaussian_sources",
    "gaussian_nodes",
    "run_wavenumber",
]

FloatArray = npt.NDArray[np.float64]

#: ``flat_envelope``: the Fourier transform of the Gaussian on the tangent
#: plane, with the Jones response of the centre.  ``sphere_exact``: the
#: integral over the sphere of this module.
GAUSSIAN_SOURCE_MODELS: Final = ("flat_envelope", "sphere_exact")

#: Target of the per-axis quadrature error bound, relative to the source flux.
#: It is below float64 rounding, so rounding of the fringe phase dominates.
QUADRATURE_TOLERANCE: Final[float] = 2.0**-60

#: Largest Gauss-Hermite order considered; beyond it the trapezoidal rule is
#: the smaller one.
_MAX_HERMITE_ORDER: Final[int] = 48

_FWHM_TO_SIGMA: Final[float] = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_ARCSEC_TO_RAD: Final[float] = math.pi / (180.0 * 3600.0)


class GaussianSourceExtentError(ValueError):
    """A Gaussian too extended for its orthographic tangent plane."""


def _hermite_order(phase_scale: float, chirp: float) -> int | None:
    r"""Least Gauss-Hermite order whose error bound meets the tolerance.

    For ``f(x) = exp(i (k x + q x^2))`` with ``|k| sigma <= phase_scale`` and
    ``2 |q| sigma^2 <= chirp``, substitute ``x = sqrt(2) sigma t``.  The Taylor
    coefficients of ``f`` in ``t`` are bounded by those of ``exp(a t + c t^2)``,
    ``a = sqrt(2) phase_scale`` and ``c = chirp``.  The rule of order ``n`` is
    exact below degree ``2 n``, and for an even monomial of higher degree it
    lies between zero and the exact moment ``(2j)! / (4^j j!)``, so the error is
    at most the sum over ``j >= n`` of coefficient times moment.
    """
    if phase_scale > 6.0 or chirp > 0.25:
        return None
    linear = math.sqrt(2.0) * phase_scale
    terms = 4 * _MAX_HERMITE_ORDER
    coefficients = [1.0, linear]
    for degree in range(2, 2 * terms):
        coefficients.append(
            (linear * coefficients[-1] + 2.0 * chirp * coefficients[-2]) / degree
        )
    tail = 0.0
    for half_degree in range(terms - 1, -1, -1):
        coefficient = coefficients[2 * half_degree]
        if coefficient > 0.0:
            tail += math.exp(
                math.log(coefficient)
                + math.lgamma(2.0 * half_degree + 1.0)
                - 2.0 * half_degree * math.log(2.0)
                - math.lgamma(half_degree + 1.0)
            )
        if tail > QUADRATURE_TOLERANCE:
            order = half_degree + 1
            return order if order <= _MAX_HERMITE_ORDER else None
    return 1


def axis_rule(sigma: float, wavenumber: float) -> tuple[FloatArray, FloatArray]:
    r"""Return the nodes and weights of one principal axis.

    Integrates any factor of angular wavenumber at most ``wavenumber``
    (radians per radian) against a unit Gaussian of standard deviation
    ``sigma`` (radians).  Two rules are sized and the smaller one is used:

    * Gauss-Hermite, from :func:`_hermite_order`;
    * the trapezoidal rule of step ``h``.  By Poisson summation its error on
      ``exp(i k x)`` is ``2 sum_{j>=1} exp(-(2 pi j / h - k)^2 sigma^2 / 2)``,
      so ``h = 2 pi sigma / (k sigma + z)`` with ``2 exp(-z^2 / 2)`` at half the
      tolerance, and nodes to ``z sigma``.  The quadratic phase of the ``w``
      term, at most ``k sigma^2 = c`` per squared standard deviation, widens
      the transform by ``sqrt(1 + c^2)``, which multiplies ``z`` in ``h``.

    The trapezoidal node count grows as ``k sigma``, the Gauss-Hermite order as
    its square, so the second rule serves small sources and the first large.
    """
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError("a Gaussian axis must be finite and nonnegative")
    if not (math.isfinite(wavenumber) and wavenumber >= 0.0):
        raise ValueError("the wavenumber must be finite and nonnegative")
    if sigma == 0.0:
        return np.zeros(1), np.ones(1)
    phase_scale = wavenumber * sigma
    chirp = phase_scale * sigma
    reach = math.sqrt(2.0 * math.log(4.0 / QUADRATURE_TOLERANCE))
    step = 2.0 * math.pi / (phase_scale + reach * math.hypot(1.0, chirp))
    half_count = math.ceil(reach / step)
    order = _hermite_order(phase_scale, chirp)
    if order is not None and order < 2 * half_count + 1:
        roots, weights = np.polynomial.hermite.hermgauss(order)
        offsets = math.sqrt(2.0) * np.asarray(roots, dtype=np.float64)
    else:
        offsets = step * np.arange(-half_count, half_count + 1, dtype=np.float64)
        weights = np.exp(-0.5 * offsets**2)
    weights = np.asarray(weights, dtype=np.float64)
    return sigma * offsets, weights / np.sum(weights)


@dataclass(frozen=True, slots=True)
class GaussianNodes:
    """The quadrature nodes of one Gaussian source, in ICRS.

    ``weights`` sum to one to rounding. ``polarization_angles`` is the position
    angle, at each node and in the node's own ICRS basis, of the centre's North
    after parallel transport (North through East).
    """

    ra_rad: FloatArray
    dec_rad: FloatArray
    weights: FloatArray
    polarization_angles: FloatArray


def gaussian_nodes(
    *,
    ra_rad: float,
    dec_rad: float,
    major_fwhm_rad: float,
    minor_fwhm_rad: float,
    position_angle_rad: float,
    wavenumber: float,
) -> GaussianNodes:
    """Return the nodes that integrate one Gaussian source.

    The tensor product of two :func:`axis_rule` rules, without the lightest
    nodes, whose weights together are below :data:`QUADRATURE_TOLERANCE`.

    Raises
    ------
    GaussianSourceExtentError
        A node would lie outside the hemisphere of the tangent plane. With the
        trapezoidal rule that is a FWHM of about 14 degrees.
    """
    major, major_weights = axis_rule(major_fwhm_rad * _FWHM_TO_SIGMA, wavenumber)
    minor, minor_weights = axis_rule(minor_fwhm_rad * _FWHM_TO_SIGMA, wavenumber)
    weights = np.outer(major_weights, minor_weights).ravel()
    along_major = np.repeat(major, minor.size)
    along_minor = np.tile(minor, major.size)
    ascending = np.argsort(weights, kind="stable")
    light = np.cumsum(weights[ascending]) <= QUADRATURE_TOLERANCE
    keep = np.ones(weights.size, dtype=bool)
    keep[ascending[light]] = False
    along_major, along_minor = along_major[keep], along_minor[keep]
    cosine, sine = math.cos(position_angle_rad), math.sin(position_angle_rad)
    east_offset = along_major * sine + along_minor * cosine
    north_offset = along_major * cosine - along_minor * sine
    radial = east_offset**2 + north_offset**2
    if bool(np.any(radial >= 1.0)):
        raise GaussianSourceExtentError(
            "a Gaussian source of FWHM "
            f"{math.degrees(major_fwhm_rad):.6g} x {math.degrees(minor_fwhm_rad):.6g} "
            "degrees reaches beyond the hemisphere of its orthographic tangent "
            "plane, where 'sphere_exact' defines it"
        )
    centre, east, north = spherical_tangent_basis(
        np.array([ra_rad]), np.array([dec_rad])
    )
    directions = (
        np.sqrt(1.0 - radial)[:, None] * centre
        + east_offset[:, None] * east
        + north_offset[:, None] * north
    )
    node_ra = np.arctan2(directions[:, 1], directions[:, 0])
    node_dec = np.arctan2(
        directions[:, 2], np.hypot(directions[:, 0], directions[:, 1])
    )
    # Parallel transport along the great circle from the centre c to the node n:
    # v' = v - (n.v) / (1 + c.n) (c + n) for v tangent at c.
    along_north = directions @ north[0]
    alignment = directions @ centre[0]
    transported = north[0] - (along_north / (1.0 + alignment))[:, None] * (
        centre[0] + directions
    )
    _, node_east, node_north = spherical_tangent_basis(node_ra, node_dec)
    angles = np.arctan2(
        np.sum(transported * node_east, axis=-1),
        np.sum(transported * node_north, axis=-1),
    )
    return GaussianNodes(
        ra_rad=np.mod(node_ra, 2.0 * math.pi),
        dec_rad=np.asarray(node_dec, dtype=np.float64),
        weights=np.asarray(weights[keep], dtype=np.float64),
        polarization_angles=np.asarray(angles, dtype=np.float64),
    )


def run_wavenumber(
    *,
    baseline_vectors_m: npt.ArrayLike,
    diameters_m: npt.ArrayLike,
    frequencies_hz: npt.ArrayLike,
) -> float:
    """Angular wavenumber of the fringe and of both beams over a run.

    ``2 pi (max |b| + max D) / lambda_min``: the fringe contributes the full
    baseline length, the product of two aperture-limited voltage patterns the
    larger diameter.  One part in a thousand covers the local scale of
    aberration (1e-4).
    """
    baselines = np.atleast_2d(np.asarray(baseline_vectors_m, dtype=np.float64))
    longest = float(np.max(np.linalg.norm(baselines, axis=-1)))
    diameter = float(np.max(np.asarray(diameters_m, dtype=np.float64)))
    shortest = float(C_LIGHT) / float(np.max(np.asarray(frequencies_hz)))
    return 1.001 * 2.0 * math.pi * (longest + diameter) / shortest


def carries_gaussians(source_arrays: Any) -> bool:
    """Whether any row of a ``SourceArrays`` has a positive major axis."""
    major = None if source_arrays is None else source_arrays.get("major_arcsec")
    return major is not None and bool(np.any(np.asarray(major) > 0.0))


def _stokes_planes(
    source_arrays: SourceArrays, frequencies: FloatArray
) -> list[FloatArray]:
    """Stokes I, Q, U and V of every row at every channel, host ``float64``.

    The solver's own evaluator, so a node inherits the spectrum, rotation
    measure and polarization table of its source whatever their form.
    """
    from radiosim.core.sky.containers.spectral import evaluate_point_flux_at_freq

    planes = [
        evaluate_point_flux_at_freq(
            source_arrays["flux"],
            source_arrays["stokes_q"],
            source_arrays["stokes_u"],
            source_arrays["stokes_v"],
            source_arrays["spectral_index"],
            source_arrays["spectral_coeffs"],
            source_arrays["ref_freq"],
            source_arrays["rotation_measure"],
            source_arrays["per_channel_flux"],
            source_arrays["per_channel_stokes_q"],
            source_arrays["per_channel_stokes_u"],
            source_arrays["per_channel_stokes_v"],
            source_arrays["channel_frequencies"],
            float(frequency),
            ordinary_polynomial_mask=source_arrays.get("ordinary_polynomial_mask"),
            fixed_polarization_mask=source_arrays.get("fixed_polarization_mask"),
            piecewise=source_arrays.get("piecewise"),
            polarization_table=source_arrays.get("polarization_table"),
        )
        for frequency in frequencies
    ]
    return [
        np.stack([np.asarray(plane[index], dtype=np.float64) for plane in planes])
        for index in range(4)
    ]


def expand_gaussian_sources(
    source_arrays: SourceArrays, frequencies_hz: npt.ArrayLike, wavenumber: float
) -> SourceArrays:
    """Replace every Gaussian row by its quadrature nodes.

    A row with a zero major axis stays one row at its exact catalogue angles.
    The result has no morphology; its spectra are tables on
    ``frequencies_hz``, evaluated here per catalogue source and weighted per
    node, with Q and U in each node's own ICRS basis.
    """
    from radiosim.core.polarization_transport import transport_linear_stokes

    ra = np.asarray(source_arrays["ra_rad"], dtype=np.float64)
    dec = np.asarray(source_arrays["dec_rad"], dtype=np.float64)

    def axis(value: Any) -> FloatArray:
        if value is None:
            return np.zeros(ra.size, dtype=np.float64)
        return np.asarray(value, dtype=np.float64)

    major = axis(source_arrays["major_arcsec"])
    minor = axis(source_arrays["minor_arcsec"])
    position_angle = axis(source_arrays["pa_deg"])
    if bool(np.any((minor > 0.0) & ~(major > 0.0))):
        raise ValueError(
            "a source with a positive minor axis and no major axis is neither a "
            "point nor a Gaussian"
        )
    rows: list[GaussianNodes] = []
    for source in range(ra.size):
        if major[source] > 0.0:
            rows.append(
                gaussian_nodes(
                    ra_rad=float(ra[source]),
                    dec_rad=float(dec[source]),
                    major_fwhm_rad=float(major[source]) * _ARCSEC_TO_RAD,
                    minor_fwhm_rad=float(minor[source]) * _ARCSEC_TO_RAD,
                    position_angle_rad=math.radians(float(position_angle[source])),
                    wavenumber=wavenumber,
                )
            )
        else:
            rows.append(
                GaussianNodes(
                    ra_rad=ra[source : source + 1],
                    dec_rad=dec[source : source + 1],
                    weights=np.ones(1),
                    polarization_angles=np.zeros(1),
                )
            )
    parent = np.repeat(np.arange(ra.size), [row.weights.size for row in rows])
    weights = np.concatenate([row.weights for row in rows])
    angles = np.concatenate([row.polarization_angles for row in rows])
    frequencies = np.unique(np.asarray(frequencies_hz, dtype=np.float64))
    stokes_i, stokes_q, stokes_u, stokes_v = (
        plane[:, parent] * weights
        for plane in _stokes_planes(source_arrays, frequencies)
    )
    stokes_q, stokes_u = transport_linear_stokes(stokes_q, stokes_u, angles, xp=np)
    zeros = np.zeros(weights.size, dtype=np.float64)
    return cast(
        "SourceArrays",
        {
            "ra_rad": np.concatenate([row.ra_rad for row in rows]),
            "dec_rad": np.concatenate([row.dec_rad for row in rows]),
            "flux": stokes_i[0],
            "spectral_index": zeros,
            "stokes_q": zeros,
            "stokes_u": zeros,
            "stokes_v": zeros,
            "ref_freq": np.full(weights.size, frequencies[0]),
            "rotation_measure": None,
            "major_arcsec": None,
            "minor_arcsec": None,
            "pa_deg": None,
            "spectral_coeffs": None,
            "ordinary_polynomial_mask": None,
            "fixed_polarization_mask": None,
            "per_channel_flux": stokes_i,
            "per_channel_stokes_q": stokes_q,
            "per_channel_stokes_u": stokes_u,
            "per_channel_stokes_v": stokes_v,
            "channel_frequencies": frequencies,
            "piecewise": None,
            "polarization_table": None,
        },
    )
