"""Geometrical-optics aperture field of an offset dual reflector (D17, row 30).

A feed at the second focus of an ellipsoid (Gregorian) or hyperboloid
(Cassegrain) lights it, the subreflector lights an offset paraboloid, and the
paraboloid sends a plane wave along the boresight.  This module traces that
path exactly in geometrical optics, for the conic pair and for a *shaped* pair
whose two surfaces are solved so that the aperture power distribution is a
prescribed one, and transforms the aperture field into the voltage pattern.

Reflector frame.  ``z`` is the boresight, ``x`` points from the main axis toward
the aperture centre, the main focus ``O`` is the origin and the main reflector
is ``z = (x^2 + y^2)/(4F) - F``.  The feed sits at
``2c (-sin beta, 0, -cos beta)`` and its axis points along
``(sin(beta - alpha), 0, cos(beta - alpha))``: ``beta`` is the tilt of the
subreflector axis from the main axis and ``alpha`` the angle from the
subreflector axis to the feed axis.

Rays.  With ``w = tan(psi/2) exp(i chi)`` the stereographic coordinate of a ray
about the feed axis and ``tau = (w + T)/(1 - T w)``, ``T = tan((beta-alpha)/2)``,
the same about ``z``, write the subreflector as ``r = exp(L) (1 + |tau|^2)``.
Snell's law and the equal-path condition of a plane aperture wave give the
aperture point (complex, relative to the feed) as::

    Z    = E tau + K zeta,   E = 2 exp(L),   K = H - E |tau|^2,
    zeta = B / (1 + conj(tau) B),            B = dL/d(conj(tau)),

``H`` being the constant path.  This is the Westcott-Brickell-Marder complex
formulation (equations 3 to 10 of A. R. Assis, F. J. S. Moreira and J. R.
Bergmann, J. Microw. Optoelectron. Electromagn. Appl. 19, 177, 2020) written in
the chart that is regular at the sky.  For any subreflector surface the main
reflector that follows from the path condition reflects every ray into ``z``, so
the aperture phase is exactly uniform.  Energy conservation in the ray tube is
``I(psi) dOmega = G dA``; imposing a prescribed ``G`` makes it the Monge-Ampere
equation the shaped pair solves.

Polarization.  A balanced (Huygens) feed's field reaches the aperture as its own
polarization turned by one angle ``t``, whichever of its two polarizations is
excited; each reflection is ``e' = 2 (n.e) n - e``, and the two together give::

    t = arg[ (1 - conj(tau) zeta)^2 / (1 - T w)^2 ]   (up to a constant pi).

For the conic pair the map ``w -> Z`` is conformal and is that of an equivalent
paraboloid of focal length ``F |1 - e^2| / |1 + e^2 - 2 e cos(beta)|``
(W. V. T. Rusch et al., IEEE Trans. Antennas Propag. 38, 1141, 1990, not read;
derived here and checked by ray tracing).  Its axis is the feed axis, and ``t``
vanishes over the whole aperture, when::

    tan(alpha/2) = (1 + e)/(1 - e) tan(beta/2)

(Mizuguchi, Akagawa and Yokoi 1976 and Dragone 1978, as printed with half
angles in arXiv:1311.1879, equation 2.1).

Response.  In the aperture pair the two feed ports respond with
``cos t I + sin t [[0, 1], [-1, 0]]``; in ``(North, East)``, whose handedness is
opposite, ``E = a I - c [[0, 1], [-1, 0]]`` with ``a`` and ``c`` the transforms
``int A cos t exp(+i k s.u) dA`` and ``int A sin t exp(+i k s.u) dA`` over
``int A dA``.  ``E`` commutes with every rotation of the tangent pair, so, as for
:mod:`radiosim.core.beam.offset_reflector`, it needs no receptor input and no
mount restriction.

Left out: everything that is not a ray.  Diffraction at either rim, power that
misses the subreflector, struts, panel gaps, and feed-subreflector interaction
need physical optics or a full-wave solver and enter as a BeamFITS file.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from radiosim.core.beam.aperture import (
    _gauss_legendre,  # pyright: ignore[reportPrivateUsage]
)
from radiosim.core.beam.errors import (
    BeamAngularDomainError,
    BeamFrequencyDomainError,
    BeamSamplingDerivationError,
    DualReflectorError,
    NonFiniteBeamResponseError,
)
from radiosim.core.beam.models import (
    ResolvedCosinePowerFeed,
    ResolvedOffsetDualReflectorBeamModel,
    ResolvedUniformAperture,
    ResolvedUniformGaussianAperture,
)
from radiosim.core.precision import real_power

#: Array annotations.  The working width follows the resolved beam dtype; the
#: names say only real or complex.
_Real: TypeAlias = NDArray[np.float64]
_Complex: TypeAlias = NDArray[np.complex128]
_Sums: TypeAlias = tuple[_Real, _Complex, _Complex, _Real]
_Potential: TypeAlias = tuple[_Complex, _Complex, _Real, _Complex, _Complex, _Real]

_C_M_PER_S = 299_792_458.0

#: The convention literal every handler of this model binds.
DUAL_REFLECTOR_CONTRACT = "radiosim.offset_dual_reflector.geometrical_optics.v1"

#: Basis sizes ``(azimuthal orders, radial terms)`` tried for a shaped pair.
_BASIS_LADDER: tuple[tuple[int, int], ...] = ((6, 8), (8, 12), (12, 18), (14, 26))
#: A shaped pair is accepted when the aperture power density of the solved
#: surfaces departs from the prescribed one by at most this much, as a
#: power-weighted RMS on points the solver did not use ...
SHAPING_DENSITY_TOLERANCE = 1e-3
#: ... and its rim from the circle by at most this fraction of the radius.
SHAPING_RIM_TOLERANCE = 1e-4
#: The ladder stops early at this density error.
_SHAPING_TARGET = 1e-7
_NEWTON_STEPS = 40
_CONTINUATION_STEPS = 8

_MAX_REFINEMENTS = 8
#: Directions of one group the quadrature convergence is measured on.
_PROBES = 16
_BLOCK_ELEMENTS = 1 << 21
#: Agreement required of two successive quadrature levels, in units of eps of
#: the boresight-normalized response.
_TRANSFORM_TOLERANCE_EPS = 4096.0


def _phasor(angle: _Real) -> _Complex:
    """Return ``exp(i angle)`` at the width of ``angle``."""
    return cast(_Complex, np.exp(1j * angle))


def _jacobi(terms: int, alpha: int, beta: int, x: _Real) -> _Real:
    """Return ``P_k^(alpha, beta)(x)`` for ``k < terms``, stacked last."""
    out = np.zeros((*x.shape, terms), dtype=x.dtype)
    if terms == 0:
        return out
    out[..., 0] = 1
    if terms > 1:
        out[..., 1] = (alpha + 1) + (alpha + beta + 2) * (x - 1) / 2
    for k in range(2, terms):
        s = 2 * k + alpha + beta
        a1 = 2 * k * (k + alpha + beta) * (s - 2)
        a2 = (s - 1) * (alpha * alpha - beta * beta)
        a3 = (s - 2) * (s - 1) * s
        a4 = 2 * (k + alpha - 1) * (k + beta - 1) * s
        out[..., k] = ((a2 + a3 * x) * out[..., k - 1] - a4 * out[..., k - 2]) / a1
    return out


def _radial_terms(arg: _Real, m: int, terms: int) -> tuple[_Real, _Real, _Real]:
    """Return ``P_k^(0,m)(2u - 1)`` and its two derivatives in ``u``."""
    # d/dx P_k^(a,b) = (k + a + b + 1)/2 P_(k-1)^(a+1,b+1); d(2u - 1)/du = 2.
    k = np.arange(terms)
    value = _jacobi(terms, 0, m, arg)
    first = np.zeros_like(value)
    second = np.zeros_like(value)
    if terms > 1:
        first[..., 1:] = _jacobi(terms - 1, 1, m + 1, arg) * (k[1:] + m + 1)
    if terms > 2:
        second[..., 2:] = (
            _jacobi(terms - 2, 2, m + 2, arg) * (k[2:] + m + 1) * (k[2:] + m + 2)
        )
    return value, first, second


@dataclass(frozen=True, slots=True)
class _Basis:
    """The perturbation basis ``Re(x^m) P_k(2|x|^2 - 1)`` and its derivatives.

    ``x = w / W`` fills the unit disk.  The functions are even in ``y``, as the
    plane of symmetry requires.  Each field has shape ``(points, functions)``;
    the bars are derivatives with respect to ``conj(x)``.
    """

    value: _Real
    bar: _Complex
    bar_bar: _Complex
    mixed: _Real


def _basis(x: _Complex, azimuthal: int, radial: int) -> _Basis:
    u = x.real**2 + x.imag**2
    arg = 2 * u - 1
    values: list[_Real] = []
    bars: list[_Complex] = []
    bar_bars: list[_Complex] = []
    mixeds: list[_Real] = []
    conj = np.conj(x)
    for m in range(azimuthal + 1):
        g, first, second = _radial_terms(arg, m, radial)
        power = x**m
        real = power.real[:, None]
        half = (conj ** (m - 1) * m / 2)[:, None] if m >= 1 else 0.0
        half2 = (conj ** (m - 2) * (m * (m - 1)) / 2)[:, None] if m >= 2 else 0.0
        xc = x[:, None]
        values.append(real * g)
        bars.append(half * g + real * first * xc)
        bar_bars.append(half2 * g + 2 * half * first * xc + real * second * xc**2)
        mixeds.append(real * ((m + 1) * first + u[:, None] * second))
    return _Basis(
        np.concatenate(values, axis=1),
        np.concatenate(bars, axis=1).astype(x.dtype),
        np.concatenate(bar_bars, axis=1).astype(x.dtype),
        np.concatenate(mixeds, axis=1),
    )


def _polar_sums(rho: _Real, chi: _Real, coefficients: _Real) -> _Sums:
    """Return the four :class:`_Basis` sums over the grid ``rho x chi``.

    ``coefficients`` has shape ``(azimuthal orders, radial terms)``.  The basis
    separates in polar coordinates, so the radial sums are taken once per
    radius; the result equals ``basis(points) @ coefficients``, flattened with
    the radius slowest.
    """
    u = rho * rho
    arg = 2 * u - 1
    x = rho[:, None] * _phasor(chi)[None, :]
    conj = np.conj(x)
    c = coefficients.astype(rho.dtype)
    value = np.zeros(x.shape, dtype=rho.dtype)
    mixed = np.zeros_like(value)
    bar = np.zeros_like(x)
    bar_bar = np.zeros_like(x)
    for m in range(c.shape[0]):
        g, first, second = (part @ c[m] for part in _radial_terms(arg, m, c.shape[1]))
        real = (x**m).real
        value += real * g[:, None]
        mixed += real * ((m + 1) * first + u * second)[:, None]
        bar += real * first[:, None] * x
        bar_bar += real * second[:, None] * x**2
        if m >= 1:
            half = conj ** (m - 1) * m / 2
            bar += half * g[:, None]
            bar_bar += 2 * half * first[:, None] * x
        if m >= 2:
            bar_bar += conj ** (m - 2) * (m * (m - 1)) / 2 * g[:, None]
    return (
        value.reshape(-1),
        bar.reshape(-1),
        bar_bar.reshape(-1),
        mixed.reshape(-1),
    )


@dataclass(frozen=True, slots=True)
class _Rays:
    """The traced rays of one set of feed directions ``w``."""

    aperture: _Complex  #: complex ``x + i y`` of the aperture point, from ``O``
    z_w: _Complex  #: ``dZ/dw``
    z_wbar: _Complex  #: ``dZ/d(conj(w))``
    rotation: _Complex  #: unit complex ``exp(i t)``
    subreflector: _Real  #: ``(n, 3)`` subreflector points, from ``O``
    main_distance: _Real  #: subreflector-to-main ray length


class DualReflectorOptics:
    """The traced pair of one resolved model on one antenna diameter.

    Building it checks the geometry, solves the surfaces when a shaping
    prescription asks for them, and keeps only frequency-independent state.
    """

    def __init__(
        self,
        model: ResolvedOffsetDualReflectorBeamModel,
        *,
        diameter_m: float,
        identity: str,
    ) -> None:
        self.model = model
        self.diameter_m = diameter_m
        self._identity = identity
        e = model.subreflector_eccentricity
        beta = math.radians(model.subreflector_axis_angle_deg)
        alpha = math.radians(model.feed_axis_angle_deg)
        self._turn = math.tan(0.5 * (beta - alpha))
        self._cone = math.tan(0.5 * math.radians(model.subreflector_half_angle_deg))
        two_c = model.interfocal_distance_m
        two_a = two_c / e
        self._feed_xz = (-two_c * math.sin(beta), -two_c * math.cos(beta))
        # r = p / (1 + s.F2/(2a)); with r = exp(L)(1 + |tau|^2) this is
        # exp(L) = p / (A |tau|^2 + G (tau + conj tau) + C).
        self._latus = (two_a * two_a - two_c * two_c) / (2.0 * two_a)
        fx, fz = self._feed_xz
        self._quadric = (1.0 - fz / two_a, fx / two_a, 1.0 + fz / two_a)
        # r + |PM| - z_M = 2a + 2F for both conics, z_M from the main focus; the
        # map measures it from the feed.
        self._path = two_a + 2.0 * model.main_focal_length_m + fz
        self._coefficients: _Real | None = None
        self._order = (0, 0)
        self.shaping_density_error = 0.0
        self.shaping_rim_error = 0.0

        self.magnification = (1.0 + e) / (1.0 - e)
        self.equivalent_focal_length_m = (
            model.main_focal_length_m
            * abs(1.0 - e * e)
            / abs(1.0 + e * e - 2.0 * e * math.cos(beta))
        )
        self.compensating_feed_angle_deg = math.degrees(
            2.0 * math.atan(self.magnification * math.tan(0.5 * beta))
        )
        difference = math.radians(
            self.compensating_feed_angle_deg - model.feed_axis_angle_deg
        )
        self.equivalent_tilt_deg = math.degrees(
            math.atan2(math.sin(difference), math.cos(difference))
        )
        self._check_compensation()
        if type(model.shaping) in (
            ResolvedUniformAperture,
            ResolvedUniformGaussianAperture,
        ):
            self._solve_surfaces()
        self._check_geometry()

    # -- checks ---------------------------------------------------------

    def _fail(self, message: str) -> DualReflectorError:
        return DualReflectorError(
            f"{self._identity}: beams.model (offset_dual_reflector): {message}"
        )

    def _check_compensation(self) -> None:
        limit = self.model.compensation.max_equivalent_tilt_deg
        if limit is None or abs(self.equivalent_tilt_deg) <= limit:
            return
        raise self._fail(
            "compensation claims the Mizuguchi-Dragone condition, but the feed "
            f"axis is {abs(self.equivalent_tilt_deg):.6g} degrees from the axis of "
            f"the equivalent paraboloid, above max_equivalent_tilt_deg={limit!r}. "
            "The condition tan(alpha/2) = (1 + e)/(1 - e) tan(beta/2) needs "
            f"feed_axis_angle_deg={self.compensating_feed_angle_deg!r}; correct it, "
            "or write compensation: {kind: not_claimed} to keep the offset pair's "
            "cross-polarization."
        )

    def _check_geometry(self) -> None:
        model = self.model
        angle = 2.0 * math.pi * np.arange(256) / 256
        rim = np.concatenate(
            [f * self._cone * _phasor(angle) for f in (1.0, 0.75, 0.5, 0.25, 0.0)]
        )
        rays = self.trace(rim)
        finite = np.all(np.isfinite(rays.subreflector)) and np.all(
            np.isfinite(rays.aperture)
        )
        if not finite or not np.all(rays.main_distance > 0.0):
            raise self._fail(
                "some ray of the feed cone does not reach the main reflector "
                "through the subreflector; check the angles and "
                "subreflector_half_angle_deg."
            )
        radius = 0.5 * self.diameter_m
        centre = model.aperture_centre_offset_m
        points = np.concatenate(
            (rays.subreflector, [[self._feed_xz[0], 0.0, self._feed_xz[1]]])
        )
        x, y, z = points.T
        above = z > (x * x + y * y) / (4.0 * model.main_focal_length_m) - (
            model.main_focal_length_m
        )
        shadowing = above & (np.hypot(x - centre, y) < radius * (1.0 - 1e-12))
        if bool(np.any(shadowing)):
            part = "feed" if shadowing[-1] else "subreflector"
            raise self._fail(
                f"the {part} stands in front of the main aperture (a disk of "
                f"diameter {self.diameter_m!r} m centred {centre!r} m from the main "
                "axis). This model is for unblocked offset pairs; for an on-axis "
                "pair use numerical_illumination with reflector.kind: cassegrain, "
                "and for a partly blocked one a full-efield beam file."
            )
        if not bool(abs(rays.aperture[-1] - centre) < radius):
            raise self._fail(
                "the feed axis does not reach the main reflector inside its rim: "
                f"it lands {float(abs(rays.aperture[-1] - centre))!r} m from the "
                f"aperture centre, and the aperture radius is {radius!r} m."
            )
        edge = self.trace(self._lit_radius(angle) * _phasor(angle))
        outside = float(np.max(np.abs(edge.aperture - centre))) / radius - 1.0
        if not outside <= 2.0 * SHAPING_RIM_TOLERANCE:
            raise self._fail("the main rim has no closed image in the feed cone.")

    # -- rays -----------------------------------------------------------

    def _potential(self, w: _Complex, sums: _Sums | None) -> _Potential:
        """Return ``tau, dtau/dw, exp(L), B, dB/d(conj tau), dB/dtau``.

        ``sums`` is the shaping perturbation of ``L`` and its derivatives with
        respect to ``conj(tau)``, or ``None`` for the conic.
        """
        t = self._turn
        tau = (w + t) / (1 - t * w)
        tau_w = (1 + t * t) / (1 - t * w) ** 2
        quad, lin, const = self._quadric
        q = quad * (tau.real**2 + tau.imag**2) + 2 * lin * tau.real + const
        slope = quad * tau + lin
        exp_l = self._latus / q
        b = -slope / q
        b_bar = b * b
        b_mix = -quad / q + (slope.real**2 + slope.imag**2) / q**2
        if sums is not None:
            value, bar, bar_bar, mixed = sums
            exp_l = exp_l * np.exp(value)
            b = b + bar
            b_bar = b_bar + bar_bar
            b_mix = b_mix + mixed
        return tau, tau_w, exp_l, b, b_bar, b_mix

    def _chart_factors(self, tau: _Complex) -> tuple[_Real, _Real]:
        """Return ``conj(dx/dtau)`` and ``conj(d2x/dtau2)`` of ``x = w/W``."""
        t = self._turn
        return (
            np.conj((1 + t * t) / (1 + t * tau) ** 2) / self._cone,
            np.conj(-2 * t * (1 + t * t) / (1 + t * tau) ** 3) / self._cone,
        )

    def _chart_sums(self, w: _Complex, sums: _Sums) -> _Sums:
        """Carry summed basis derivatives from ``x`` to ``conj(tau)``."""
        value, bar, bar_bar, mixed = sums
        first, second = self._chart_factors((w + self._turn) / (1 - self._turn * w))
        return (
            value,
            first * bar,
            first**2 * bar_bar + second * bar,
            (first.real**2 + first.imag**2) * mixed,
        )

    def _chart(self, tau: _Complex, basis: _Basis) -> _Sums:
        """Carry every basis function's derivatives from ``x`` to ``conj(tau)``."""
        first, second = self._chart_factors(tau)
        return (
            basis.value,
            first[:, None] * basis.bar,
            first[:, None] ** 2 * basis.bar_bar + second[:, None] * basis.bar,
            (first.real**2 + first.imag**2)[:, None] * basis.mixed,
        )

    def trace(self, w: _Complex, sums: _Sums | None = None) -> _Rays:
        """Trace the rays leaving the feed at ``w = tan(psi/2) exp(i chi)``.

        ``sums`` hands in the shaped pair's basis sums when the caller has them.
        """
        if self._coefficients is not None:
            if sums is None:
                basis = _basis(w / self._cone, *self._order)
                c = self._coefficients
                sums = (
                    basis.value @ c,
                    basis.bar @ c,
                    basis.bar_bar @ c,
                    basis.mixed @ c,
                )
            sums = self._chart_sums(w, sums)
        tau, tau_w, exp_l, b, b_bar, b_mix = self._potential(w, sums)
        z, z_t, z_tbar, zeta, e, k = _map(tau, exp_l, b, b_bar, b_mix, self._path)
        turn = (1 - np.conj(tau) * zeta) ** 2 / (1 - self._turn * w) ** 2
        rotation = turn / np.abs(turn)
        square = tau.real**2 + tau.imag**2
        fx, fz = self._feed_xz
        subreflector = np.stack(
            (
                fx + e * tau.real,
                e * tau.imag,
                fz + 0.5 * e * (1 - square),
            ),
            axis=-1,
        )
        # The path condition is t (1 - d_z) = K for a reflected ray d of length
        # t, and 1 - d_z = 2/(1 + |zeta|^2).
        return _Rays(
            aperture=fx + z,
            z_w=z_t * tau_w,
            z_wbar=z_tbar * np.conj(tau_w),
            rotation=rotation,
            subreflector=subreflector,
            main_distance=0.5 * k * (1 + zeta.real**2 + zeta.imag**2),
        )

    # -- feed and prescription ------------------------------------------

    def feed_voltage(self, psi: _Real) -> _Real:
        """Return the balanced feed's voltage pattern, ``1`` on its axis."""
        feed = self.model.feed
        if isinstance(feed, ResolvedCosinePowerFeed):
            return real_power(np.cos(psi), feed.exponent)
        edge = math.radians(self.model.subreflector_half_angle_deg)
        return np.exp(-math.log(10.0) / 20.0 * feed.edge_taper_db * (psi / edge) ** 2)

    def prescribed_log_power(self, q: _Real) -> _Real:
        """Return ``ln G`` of the prescription at fractional radius ``q``."""
        shaping = self.model.shaping
        if type(shaping) is ResolvedUniformGaussianAperture:
            inner = shaping.uniform_radius_fraction
            exponent = math.log(10.0) / 10.0 * shaping.edge_taper_db
            scaled = np.maximum(q - inner, 0.0) / (1.0 - inner)
            return -exponent * scaled**2
        return np.zeros_like(q)

    # -- shaping --------------------------------------------------------

    def _solve_surfaces(self) -> None:
        """Solve the two surfaces for the prescribed aperture distribution.

        The unknown is ``ln r`` of the subreflector relative to the generating
        conic, zero on the feed axis.  Newton steps on the collocated ray-tube
        energy equation, with the rim mapped onto the circle, follow the
        prescription from the conic's own distribution; the basis grows until
        the density error on separate points reaches its target or the ladder
        ends.
        """
        best: tuple[float, float, _Real, tuple[int, int]] | None = None
        start: _Real | None = None
        for order in _BASIS_LADDER:
            coefficients = self._newton(order, start)
            if coefficients is None:
                continue
            start = coefficients.reshape(order[0] + 1, order[1])
            density, rim = self._prescription_errors(coefficients, order)
            if best is None or density < best[0]:
                best = (density, rim, coefficients, order)
            if density <= _SHAPING_TARGET:
                break
        if best is None or not (
            best[0] <= SHAPING_DENSITY_TOLERANCE and best[1] <= SHAPING_RIM_TOLERANCE
        ):
            found = (
                "no surface pair was found"
                if best is None
                else f"the best pair found misses the power density by {best[0]:.3g} "
                f"(RMS, bound {SHAPING_DENSITY_TOLERANCE}) and the rim by "
                f"{best[1]:.3g} of the radius (bound {SHAPING_RIM_TOLERANCE})"
            )
            raise self._fail(
                f"the shaping prescription could not be met: {found}. A milder "
                "redistribution (a feed edge taper closer to the aperture's) or a "
                "generating pair whose feed cone fills the main rim helps; "
                "otherwise use a full-efield beam file."
            )
        self.shaping_density_error, self.shaping_rim_error = best[0], best[1]
        self._coefficients, self._order = best[2], best[3]

    def _blend(self, q: _Real, share: float) -> _Real:
        """``ln`` power between the concentric conic's distribution and ``G``."""
        w = q * self._cone
        conic = 2.0 * np.log(self.feed_voltage(2.0 * np.arctan(w))) - 2.0 * np.log1p(
            w * w
        )
        return (1.0 - share) * conic + share * self.prescribed_log_power(q)

    def _power_constant(self, share: float) -> float:
        """Feed power inside the cone over the aperture integral of the target."""
        nodes, weights = _gauss_legendre(64, np.dtype(np.float64))
        edge = 2.0 * math.atan(self._cone)
        psi = 0.5 * edge * (nodes + 1.0)
        feed = float(
            np.sum(0.5 * edge * weights * self.feed_voltage(psi) ** 2 * np.sin(psi))
        )
        inner = 0.0
        if type(self.model.shaping) is ResolvedUniformGaussianAperture:
            inner = self.model.shaping.uniform_radius_fraction
        total = 0.0
        for low, high in ((0.0, inner), (inner, 1.0)):
            if high > low:
                q = 0.5 * (high - low) * (nodes + 1.0) + low
                total += float(
                    np.sum(
                        0.5 * (high - low) * weights * np.exp(self._blend(q, share)) * q
                    )
                )
        return feed / (total * (0.5 * self.diameter_m) ** 2)

    def _collocation(
        self, radial: int, azimuthal: int
    ) -> tuple[_Complex, _Real, _Complex]:
        """Return ``(w, weight, rim w)``; the half disk is enough by symmetry."""
        nodes, weights = _gauss_legendre(radial, np.dtype(np.float64))
        rho = 0.5 * (nodes + 1.0)
        chi = math.pi * (np.arange(azimuthal) + 0.5) / azimuthal
        w = (rho[:, None] * _phasor(chi)[None, :]).reshape(-1) * self._cone
        weight = np.repeat(weights * rho / azimuthal, azimuthal)
        return w, weight, self._cone * _phasor(chi)

    def _density_terms(self, w: _Complex) -> _Real:
        """Feed power per unit ``dA_w``: ``I(psi) 4/(1 + |w|^2)^2``."""
        square = w.real**2 + w.imag**2
        psi = 2.0 * np.arctan(np.sqrt(square))
        return self.feed_voltage(psi) ** 2 * 4.0 / (1.0 + square) ** 2

    def _newton(self, order: tuple[int, int], start: _Real | None) -> _Real | None:
        """Solve on one basis, from a smaller basis's solution when there is one.

        Without a start the prescription is approached from the conic's own
        distribution in steps, which keeps the ray map from folding.
        """
        azimuthal, radial = order
        w, weight, rim = self._collocation(2 * radial + 6, 2 * azimuthal + 6)
        everything = np.concatenate((w, rim))
        interior = w.size
        basis = _basis(everything / self._cone, azimuthal, radial)
        tau = (everything + self._turn) / (1 - self._turn * everything)
        value, bar, bar_bar, mixed = self._chart(tau, basis)
        feed = self._density_terms(w)
        tau_w = np.abs((1 + self._turn**2) / (1 - self._turn * w) ** 2) ** 2
        root = np.sqrt(weight)
        radius = 0.5 * self.diameter_m
        centre = self.model.aperture_centre_offset_m - self._feed_xz[0]
        rim_weight = 10.0 / math.sqrt(rim.size)
        sign = 0.0

        def system(
            c: _Real, share: float, constant: float, *, jacobian: bool
        ) -> tuple[_Real, _Real | None]:
            nonlocal sign
            _, _, exp_l, b, b_bar, b_mix = self._potential(
                everything, (value @ c, bar @ c, bar_bar @ c, mixed @ c)
            )
            z, z_t, z_tbar, zeta, e, k = _map(tau, exp_l, b, b_bar, b_mix, self._path)
            det = np.abs(z_t) ** 2 - np.abs(z_tbar) ** 2
            if sign == 0.0:
                sign = float(np.sign(det[0]))
            offset = z - centre
            distance = np.abs(offset)
            q = distance / radius
            log_g = self._blend(q[:interior], share)
            ratio = sign * det[:interior] * tau_w * constant * np.exp(log_g) / feed
            residual = np.concatenate(
                (root * (ratio - 1.0), rim_weight * (q[interior:] - 1.0))
            )
            if not jacobian:
                return residual, None
            d = 1 + np.conj(tau) * b
            de = e[:, None] * value
            dzeta = bar / d[:, None] ** 2
            dk = -(tau.real**2 + tau.imag**2)[:, None] * de
            dz = de * tau[:, None] + dk * zeta[:, None] + k[:, None] * dzeta
            db2 = bar_bar - 2 * b[:, None] * bar
            ddi = -2 * np.conj(tau)[:, None] * bar / d[:, None] ** 3
            dz_tbar = (
                dk * ((b_bar - b * b) / d**2)[:, None]
                + (k / d**2)[:, None] * db2
                + (k * (b_bar - b * b))[:, None] * ddi
            )
            dbar = np.conj(d)
            dz_t = (
                de * (dbar / d)[:, None]
                + e[:, None]
                * (
                    tau[:, None] * np.conj(bar) / d[:, None]
                    - (dbar / d**2)[:, None] * np.conj(tau)[:, None] * bar
                )
                + dk * (b_mix / d**2)[:, None]
                + (k / d**2)[:, None] * mixed
                + (k * b_mix)[:, None] * ddi
            )
            ddet = (
                2
                * (
                    np.conj(z_t)[:, None] * dz_t - np.conj(z_tbar)[:, None] * dz_tbar
                ).real
            )
            dq = (np.conj(offset)[:, None] * dz).real / (distance * radius)[:, None]
            step = 1e-6
            slope = (
                self._blend(q[:interior] + step, share)
                - self._blend(np.maximum(q[:interior] - step, 0.0), share)
            ) / (q[:interior] + step - np.maximum(q[:interior] - step, 0.0))
            scale = sign * tau_w * constant * np.exp(log_g) / feed
            top = (root * scale)[:, None] * (
                ddet[:interior] + (det[:interior] * slope)[:, None] * dq[:interior]
            )
            return residual, np.concatenate((top, rim_weight * dq[interior:]))

        c = np.zeros(value.shape[1])
        # ln r is fixed on the feed axis: the basis there is Re(x^0) P_k(-1).
        pin = np.zeros((1, c.size))
        pin[0, :radial] = _jacobi(radial, 0, 0, np.array([-1.0]))[0]
        shares = np.arange(1, _CONTINUATION_STEPS + 1) / _CONTINUATION_STEPS
        if start is not None:
            grown = np.zeros((azimuthal + 1, radial))
            grown[: start.shape[0], : start.shape[1]] = start
            c = grown.reshape(-1)
            shares = shares[-1:]
        for share in shares:
            constant = self._power_constant(float(share))
            last = share == 1.0
            norm = math.inf
            for _ in range(_NEWTON_STEPS if last else 4):
                residual, matrix = system(c, float(share), constant, jacobian=True)
                norm = float(np.linalg.norm(residual))
                if not math.isfinite(norm) or matrix is None:
                    return None
                step_c = np.linalg.lstsq(
                    np.concatenate((matrix, pin)),
                    np.concatenate((-residual, -pin @ c)),
                    rcond=None,
                )[0]
                damping = 1.0
                while damping > 1e-3:
                    trial, _ = system(
                        c + damping * step_c, float(share), constant, jacobian=False
                    )
                    trial_norm = float(np.linalg.norm(trial))
                    if math.isfinite(trial_norm) and trial_norm < norm:
                        break
                    damping *= 0.5
                else:
                    break
                c = c + damping * step_c
                if norm - trial_norm <= 1e-6 * norm + 1e-13:
                    break
        return c

    def _prescription_errors(
        self, coefficients: _Real, order: tuple[int, int]
    ) -> tuple[float, float]:
        """Return the density RMS and rim errors on points not collocated."""
        w, weight, rim = self._collocation(2 * order[1] + 17, 2 * order[0] + 15)
        saved = (self._coefficients, self._order)
        self._coefficients, self._order = coefficients, order
        try:
            rays = self.trace(w)
            edge = self.trace(rim)
        finally:
            self._coefficients, self._order = saved
        centre = self.model.aperture_centre_offset_m
        radius = 0.5 * self.diameter_m
        det = np.abs(rays.z_w) ** 2 - np.abs(rays.z_wbar) ** 2
        if not (np.all(np.isfinite(det)) and (np.all(det > 0) or np.all(det < 0))):
            return math.inf, math.inf
        feed = self._density_terms(w)
        target = self._power_constant(1.0) * np.exp(
            self.prescribed_log_power(np.abs(rays.aperture - centre) / radius)
        )
        ratio = target * np.abs(det) / feed
        power = weight * feed
        density = math.sqrt(float(np.sum(power * (ratio - 1.0) ** 2) / np.sum(power)))
        rim_error = float(np.max(np.abs(np.abs(edge.aperture - centre) / radius - 1.0)))
        return density, rim_error

    # -- aperture quadrature --------------------------------------------

    def _lit_radius(self, chi: _Real) -> _Real:
        """Return ``|w|`` at the edge of the lit aperture along each azimuth.

        Light reaches the aperture inside the feed cone and inside the main
        rim.  The conic map is a Moebius map, so the rim's preimage is a circle
        in ``w``; a shaped pair maps the cone onto the rim by construction.
        """
        cone = np.full_like(chi, self._cone)
        if self._coefficients is not None:
            return cone
        centre, radius = self._rim_circle()
        half = centre * np.cos(chi)
        # The larger root of |w exp(i chi) - centre| = radius; the feed axis is
        # inside the rim, so exactly one root is positive.
        reach = half + np.sqrt(radius * radius - centre * centre + half * half)
        return np.minimum(cone, reach)

    def _rim_circle(self) -> tuple[float, float]:
        """Return the centre (real) and radius in ``w`` of the main rim."""
        centre = self.model.aperture_centre_offset_m
        radius = 0.5 * self.diameter_m
        # Invert the Moebius map Z(w) = (a w + b)/(c w + 1) from its values at 0
        # and its first derivative and one more point.
        points = np.array([0.0, 0.5 * self._cone], dtype=np.complex128)
        rays = self.trace(points)
        b = float(rays.aperture[0].real)
        slope = float(rays.z_w[0].real)
        far = float(rays.aperture[1].real)
        x = float(points[1].real)
        # a = slope + b c; far (c x + 1) = (slope + b c) x + b.
        c = (slope * x + b - far) / (x * (far - b))
        a = slope + b * c
        ends = [(v - b) / (a - c * v) for v in (centre - radius, centre + radius)]
        return 0.5 * (ends[0] + ends[1]), 0.5 * abs(ends[1] - ends[0])

    def _azimuth_breaks(self) -> list[float]:
        breaks = [0.0, math.pi]
        if self._coefficients is None:
            centre, radius = self._rim_circle()
            if centre != 0.0:
                cosine = (self._cone**2 + centre**2 - radius**2) / (
                    2.0 * self._cone * centre
                )
                if -1.0 < cosine < 1.0:
                    breaks.insert(1, math.acos(cosine))
        return breaks

    def aperture_nodes(
        self, radial: int, azimuthal: int, real_dtype: np.dtype[Any]
    ) -> tuple[_Real, _Real, _Real, _Real, _Real]:
        """Return ``x, y, A cos t dA, A sin t dA, A dA`` over the half aperture.

        ``x`` and ``y`` are measured from the aperture centre.  The half with
        ``Im w >= 0`` carries the whole integral: ``A cos t`` is even and
        ``A sin t`` odd across the plane of symmetry.  ``radial`` Gauss-Legendre
        nodes run from the feed axis to the lit edge; in azimuth a smooth lit
        edge takes the periodic midpoint rule and an edge with corners one
        Gauss-Legendre rule per arc.
        """
        half = real_dtype.type(0.5)
        one = real_dtype.type(1.0)
        pi = real_dtype.type(np.pi)
        nodes, weights = _gauss_legendre(radial, real_dtype)
        rho = half * (nodes + one)
        rho_weight = half * weights
        breaks = self._azimuth_breaks()
        if len(breaks) == 2:
            count = real_dtype.type(azimuthal)
            chi = (np.arange(azimuthal, dtype=real_dtype) + half) * pi / count
            chi_weight = np.full(azimuthal, pi / count, dtype=real_dtype)
        else:
            arcs: list[_Real] = []
            arc_weights: list[_Real] = []
            for low, high in pairwise(breaks):
                width = real_dtype.type(high) - real_dtype.type(low)
                order = max(24, math.ceil(1.6 * azimuthal * (high - low) / math.pi))
                nodes, weights = _gauss_legendre(order, real_dtype)
                arcs.append(real_dtype.type(low) + half * width * (nodes + one))
                arc_weights.append(half * width * weights)
            chi = np.concatenate(arcs)
            chi_weight = np.concatenate(arc_weights)
        reach = self._lit_radius(chi)
        modulus = (rho[:, None] * reach[None, :]).reshape(-1)
        direction = np.broadcast_to(
            _phasor(chi),
            (rho.size, chi.size),
        ).reshape(-1)
        w = modulus * direction
        area_w = (
            (rho_weight * rho)[:, None] * (chi_weight * reach * reach)[None, :]
        ).reshape(-1)
        sums = None
        if self._coefficients is not None:
            # The cone is the rim, so ``reach`` is constant and x = rho exp(i chi).
            azimuthal_orders, radial_terms = self._order
            sums = _polar_sums(
                rho,
                chi,
                self._coefficients.reshape(azimuthal_orders + 1, radial_terms),
            )
        rays = self.trace(w, sums)
        det = np.abs(np.abs(rays.z_w) ** 2 - np.abs(rays.z_wbar) ** 2)
        # A dA = sqrt(P_feed(w)/det) det dA_w.
        amplitude = np.sqrt(self._density_terms(w) * det) * area_w
        rotation = rays.rotation
        # The constant pi: the feed axis ray fixes the sign.
        if rotation.real[np.argmin(modulus)] < 0:
            rotation = -rotation
        return (
            (rays.aperture.real - self.model.aperture_centre_offset_m).astype(
                real_dtype
            ),
            rays.aperture.imag.astype(real_dtype),
            (amplitude * rotation.real).astype(real_dtype),
            (amplitude * rotation.imag).astype(real_dtype),
            amplitude.astype(real_dtype),
        )

    # -- published numbers ----------------------------------------------

    def summary(self) -> DualReflectorSummary:
        """Return the traced pair's frequency-independent numbers."""
        float64 = np.dtype(np.float64)
        _, _, co, cross, total = self.aperture_nodes(96, 96, float64)
        angle = 2.0 * math.pi * np.arange(720) / 720
        rim = self.trace(self._cone * _phasor(angle))
        return DualReflectorSummary(
            equivalent_focal_length_m=self.equivalent_focal_length_m,
            equivalent_tilt_deg=self.equivalent_tilt_deg,
            compensating_feed_angle_deg=self.compensating_feed_angle_deg,
            max_polarization_rotation_deg=math.degrees(
                float(np.max(np.abs(np.arctan2(cross, co))))
            ),
            polarization_sum_loss=1.0 - float(np.sum(co) / np.sum(total)),
            subreflector_width_m=float(np.ptp(rim.subreflector[:, 1])),
            shaping_density_error=self.shaping_density_error,
            shaping_rim_error=self.shaping_rim_error,
        )


@dataclass(frozen=True, slots=True)
class DualReflectorSummary:
    """What the ray trace of one offset pair found, independent of frequency.

    ``equivalent_tilt_deg`` is the angle from the feed axis to the axis of the
    generating conics' equivalent paraboloid, zero for a compensated pair;
    ``max_polarization_rotation_deg`` the largest turn of the aperture field
    over the lit aperture; ``polarization_sum_loss`` the boresight voltage lost
    to it; ``subreflector_width_m`` the subreflector's extent perpendicular to
    the plane of symmetry; the two shaping errors are zero for conic surfaces.
    """

    equivalent_focal_length_m: float
    equivalent_tilt_deg: float
    compensating_feed_angle_deg: float
    max_polarization_rotation_deg: float
    polarization_sum_loss: float
    subreflector_width_m: float
    shaping_density_error: float
    shaping_rim_error: float


def _map(
    tau: _Complex,
    exp_l: _Real,
    b: _Complex,
    b_bar: _Complex,
    b_mix: _Real,
    path: float,
) -> tuple[_Complex, _Complex, _Complex, _Complex, _Real, _Real]:
    """Return ``Z, dZ/dtau, dZ/d(conj tau), zeta, E, K`` (module docstring)."""
    d = 1 + np.conj(tau) * b
    zeta = b / d
    e = 2 * exp_l
    k = path - e * (tau.real**2 + tau.imag**2)
    z = e * tau + k * zeta
    z_t = e * np.conj(d) / d + k * b_mix / d**2
    z_tbar = k * (b_bar - b * b) / d**2
    return z, z_t, z_tbar, zeta, e, k


class OffsetDualReflectorEvaluator:
    """``E = a I - c [[0, 1], [-1, 0]]`` from the traced aperture field.

    The two transforms run over the aperture in feed-ray coordinates.
    Directions are grouped by ``ceil(log2(D sin(theta)/lambda))``; a group's node
    counts grow by a quarter until two successive levels agree within
    ``4096 eps`` of the aperture sum on its 16 directions farthest from the
    boresight, and an unconverged group raises.  Both transforms are divided by
    ``int A dA``, so ``a`` is 1 on boresight for an aperture field of one
    polarization and no singular value of ``E`` exceeds 1.
    """

    __slots__ = (
        "_direction_rad",
        "_identity",
        "_nodes",
        "_optics",
        "_real_dtype",
        "_result_dtype",
    )

    def __init__(
        self,
        optics: DualReflectorOptics,
        *,
        identity: str,
        real_dtype: np.dtype[Any],
        result_dtype: np.dtype[Any],
    ) -> None:
        self._optics = optics
        self._identity = identity
        self._real_dtype = real_dtype
        self._result_dtype = result_dtype
        self._direction_rad = math.radians(
            optics.model.offset_direction_position_angle_deg
        )
        self._nodes: dict[
            tuple[int, int], tuple[_Real, _Real, _Real, _Real, _Real]
        ] = {}

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        self._require_frequency(frequency_hz)
        return _C_M_PER_S / frequency_hz / self._optics.diameter_m

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return ``1``: no singular value of ``E`` exceeds it, at any frequency.

        Proof, for the sums :meth:`_level` actually evaluates.  Write ``m_j``
        for the node weights ``A dA`` of :meth:`DualReflectorOptics.aperture_nodes`
        mirrored onto the whole aperture, ``t_j`` for the rotation angle and
        ``phi_j = k . u_j``.  Each ``m_j = sqrt(P_feed det) dA_w`` is
        non-negative: ``P_feed`` is a squared voltage, ``det`` an absolute
        value and ``dA_w`` a product of positive Gauss-Legendre or midpoint
        weights with ``rho > 0``; the rotation ``turn / |turn|`` has modulus
        ``1``.  Then ``a = sum m cos t exp(i phi) / sum m`` and
        ``c = sum m sin t exp(i phi) / sum m``.  ``E = a I - c J`` with
        ``J = [[0, 1], [-1, 0]]`` is normal, because ``J`` is orthogonal and
        commutes with ``I``; ``J`` has eigenvalues ``+-i`` on an orthonormal
        pair, so the singular values of ``E`` are ``|a -+ i c|``, which is
        ``|sum m exp(i (phi -+ t))| / sum m <= sum m / sum m = 1`` by the
        triangle inequality.  The bound does not use the quadrature's
        convergence, so it holds at every refinement level, and in exact
        arithmetic; a rounded evaluation can exceed it by that rounding.  A
        compensated pair attains it on boresight (``t = 0``, ``phi = 0``).
        """
        self._require_frequency(frequency_hz)
        return 1.0

    def _require_frequency(self, frequency_hz: float) -> None:
        if type(frequency_hz) is not float or not math.isfinite(frequency_hz):
            raise NonFiniteBeamResponseError(
                "frequency_hz must be an exact finite Python float."
            )
        if frequency_hz <= 0.0:
            raise BeamFrequencyDomainError(
                f"{self._identity}: frequency_hz must be positive."
            )

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        for name, value in (
            ("altitude_rad", altitude_rad),
            ("azimuth_rad", azimuth_rad),
        ):
            if type(value) is not np.ndarray or value.ndim != 1:
                raise BeamAngularDomainError(f"{name} must be a one-dimensional array.")
            if value.dtype.kind not in "fiu":
                raise BeamAngularDomainError(f"{name} must contain real values.")
            if not np.all(np.isfinite(value)):
                raise NonFiniteBeamResponseError(f"{name} must contain finite values.")
        if altitude_rad.shape != azimuth_rad.shape:
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must have identical shapes."
            )
        altitude = np.asarray(altitude_rad, dtype=self._real_dtype)
        azimuth = np.asarray(azimuth_rad, dtype=self._real_dtype)
        if np.any(np.abs(altitude) > self._real_dtype.type(math.pi) / 2):
            raise BeamAngularDomainError(
                "altitude_rad values must lie in [-pi/2, pi/2]."
            )
        self._require_frequency(frequency_hz)
        if type(time_mjd) is not float or not math.isfinite(time_mjd):
            raise NonFiniteBeamResponseError(
                "time_mjd must be an exact finite Python float."
            )
        output = np.zeros((altitude.size, 2, 2), dtype=self._result_dtype)
        visible = altitude >= 0
        if np.any(visible):
            sine = np.cos(altitude[visible])
            from_offset = azimuth[visible] - self._real_dtype.type(self._direction_rad)
            # y = z x x lies 90 degrees from the offset direction, toward
            # decreasing position angle.
            co, cross = self._transforms(
                sine * np.cos(from_offset), -sine * np.sin(from_offset), frequency_hz
            )
            output[visible, 0, 0] = co
            output[visible, 1, 1] = co
            output[visible, 0, 1] = -cross
            output[visible, 1, 0] = cross
        if not np.all(np.isfinite(output)):
            raise NonFiniteBeamResponseError(
                f"{self._identity}: the aperture transform produced non-finite values."
            )
        output.setflags(write=False)
        return output

    def _transforms(
        self, s_x: np.ndarray, s_y: np.ndarray, frequency_hz: float
    ) -> tuple[np.ndarray, np.ndarray]:
        real = self._real_dtype
        wavenumber = (
            real.type(2.0) * real.type(np.pi) * real.type(frequency_hz)
        ) / real.type(_C_M_PER_S)
        k_x = wavenumber * s_x
        k_y = wavenumber * s_y
        u = np.hypot(k_x, k_y).astype(np.float64) * self._optics.diameter_m / np.pi
        groups = np.ceil(np.log2(np.maximum(u, 1.0))).astype(np.int64)
        co = np.empty(u.shape, dtype=self._result_dtype)
        cross = np.empty(u.shape, dtype=self._result_dtype)
        tolerance = _TRANSFORM_TOLERANCE_EPS * float(np.finfo(real).eps)
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            bandwidth = max(1.0, float(np.max(u[members])))
            # The aperture phase spans pi D sin(theta)/lambda along a diameter.
            radial = 36 + math.ceil(0.5 * math.pi * bandwidth)
            azimuthal = 36 + math.ceil(1.1 * math.pi * bandwidth)
            probes = members[np.argsort(-u[members], kind="stable")[:_PROBES]]
            previous = self._level(k_x[probes], k_y[probes], radial, azimuthal)
            for _ in range(_MAX_REFINEMENTS):
                radial = math.ceil(1.25 * radial)
                azimuthal = math.ceil(1.25 * azimuthal)
                current = self._level(k_x[probes], k_y[probes], radial, azimuthal)
                change = max(
                    float(np.max(np.abs(now - then)))
                    for now, then in zip(current, previous, strict=True)
                )
                previous = current
                if change <= tolerance:
                    break
            else:
                raise BeamSamplingDerivationError(
                    f"{self._identity}: the offset dual-reflector aperture "
                    f"transform did not converge to {tolerance:.3g} within "
                    f"{_MAX_REFINEMENTS} refinements for D sin(theta)/lambda up to "
                    f"{bandwidth:g}."
                )
            co[members], cross[members] = self._level(
                k_x[members], k_y[members], radial, azimuthal
            )
        return co, cross

    def _level(
        self, k_x: np.ndarray, k_y: np.ndarray, radial: int, azimuthal: int
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (radial, azimuthal)
        found = self._nodes.get(key)
        if found is None:
            found = self._optics.aperture_nodes(radial, azimuthal, self._real_dtype)
            self._nodes[key] = found
        x, y, even, odd, total = found
        norm = np.sum(total)
        co: _Complex = np.empty(k_x.shape, dtype=self._result_dtype)
        cross: _Complex = np.empty(k_x.shape, dtype=self._result_dtype)
        block = max(1, _BLOCK_ELEMENTS // x.size)
        for start in range(0, k_x.size, block):
            part = slice(start, start + block)
            phase_x = k_x[part, None] * x[None, :]
            phase_y = k_y[part, None] * y[None, :]
            cosine = np.cos(phase_x)
            sine = np.sin(phase_x)
            even_y = np.cos(phase_y)
            odd_y = np.sin(phase_y)
            # exp(i k.u) summed over y and -y: 2 cos(k_y y) against the even
            # part, 2 i sin(k_y y) against the odd one.
            co.real[part] = (cosine * even_y) @ even / norm
            co.imag[part] = (sine * even_y) @ even / norm
            cross.real[part] = -((sine * odd_y) @ odd) / norm
            cross.imag[part] = (cosine * odd_y) @ odd / norm
        return co, cross


def dual_reflector_optics(
    model: ResolvedOffsetDualReflectorBeamModel, *, diameter_m: float, identity: str
) -> DualReflectorOptics:
    """Return the traced pair, cached on the model and diameter.

    The document check and the handler load ask for the same pair, and a shaped
    one costs a solve.
    """
    key = (model, diameter_m)
    with _CACHE_LOCK:
        found = _CACHE.get(key)
    if found is not None:
        return found
    traced = DualReflectorOptics(model, diameter_m=diameter_m, identity=identity)
    # Two threads (two simulations set up at once) could both pick the same
    # oldest key and the second ``del`` raised KeyError; the lock makes the
    # look-up, eviction and insertion one step.  The trace itself runs outside
    # it, and the first pair stored for a key is the one every caller gets.
    with _CACHE_LOCK:
        found = _CACHE.get(key)
        if found is None:
            while len(_CACHE) >= _CACHE_SIZE:
                del _CACHE[next(iter(_CACHE))]
            _CACHE[key] = found = traced
    return found


_CACHE_LOCK = threading.Lock()
_CACHE_SIZE = 16
_CACHE: dict[
    tuple[ResolvedOffsetDualReflectorBeamModel, float], DualReflectorOptics
] = {}


def describe_offset_dual_reflector(
    model: ResolvedOffsetDualReflectorBeamModel, *, diameter_m: float
) -> DualReflectorSummary:
    """Trace one resolved offset pair on one dish and return its numbers."""
    return dual_reflector_optics(
        model, diameter_m=diameter_m, identity="offset_dual_reflector"
    ).summary()
