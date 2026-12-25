"""Private canonical scalar analytic-beam evaluators."""

from __future__ import annotations

import importlib
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from scipy.special import j0, j1, jv  # pyright: ignore[reportMissingTypeStubs]

from radiosim.core.beam.aperture import (
    ApertureSpecification,
    _gauss_legendre,  # pyright: ignore[reportPrivateUsage]
    build_aperture_specification,
    evaluate_aperture_response,
)
from radiosim.core.beam.dual_reflector import (
    DUAL_REFLECTOR_CONTRACT,
    OffsetDualReflectorEvaluator,
    dual_reflector_optics,
)
from radiosim.core.beam.errors import (
    BeamAngularDomainError,
    BeamFrequencyDomainError,
    BeamSamplingDerivationError,
    InvalidBeamGeometryError,
    NonFiniteBeamResponseError,
    UnsupportedBeamPrecisionError,
)
from radiosim.core.beam.models import (
    ANALYTICAL_ILLUMINATION_GAP_METHOD,
    DIPOLE_FORM_BOR1,
    WAVEGUIDE_FORM_BOR1,
    AnalyticalIlluminationGap,
    LoadedBeamHandlerState,
    ResolvedAnalyticalIlluminationBeamModel,
    ResolvedAnalyticBeamDefinition,
    ResolvedAperturePhysics,
    ResolvedCassegrainReflector,
    ResolvedCircularApertureBeamModel,
    ResolvedCorrugatedHornIllumination,
    ResolvedCosineTaper,
    ResolvedDerivedGaussianTaper,
    ResolvedDerivedParabolicSquaredTaper,
    ResolvedDerivedParabolicTaper,
    ResolvedDipoleGroundPlaneIllumination,
    ResolvedEllipticalApertureBeamModel,
    ResolvedGaussianTaper,
    ResolvedNumericalIlluminationBeamModel,
    ResolvedOffsetDualReflectorBeamModel,
    ResolvedOpenWaveguideIllumination,
    ResolvedParabolicSquaredTaper,
    ResolvedParabolicTaper,
    ResolvedRectangularApertureBeamModel,
    ResolvedShortDipoleBeamModel,
    ResolvedUniformTaper,
    _aperture_physics_payload,  # pyright: ignore[reportPrivateUsage]
    _canonical_digest,  # pyright: ignore[reportPrivateUsage]
    _effective_assignment_dimensions,  # pyright: ignore[reportPrivateUsage]
    pattern_adds_space_attenuation,
)
from radiosim.core.beam.offset_reflector import (
    OffsetReflectorEvaluator,
    check_offset_reflector,
)
from radiosim.core.precision import (
    COMPLEX256_AVAILABLE,
    FLOAT128_AVAILABLE,
    PrecisionConfig,
    real_power,
)

_C_M_PER_S = 299_792_458.0
_ANALYTIC_CONTRACT = "tier3-scalar-v1"
#: The exact circular-taper transform convention.  It joins the scientific
#: fingerprint of exactly the handlers whose response it defines (tapered
#: circular apertures and illumination-derived tapers), so the identity of every
#: uniform, rectangular, elliptical and numerical handler is unchanged.
_TAPER_TRANSFORM = "radiosim.circular_taper_exact_hankel.v1"

#: The dish-field convention of both illumination models: the formula is
#: normalized to its on-axis value, and the radiated reading adds the paraboloid
#: space attenuation ``(1 + cos psi)/2`` (owner decision D17).  It joins the
#: scientific fingerprint of exactly the illumination handlers.
_ILLUMINATION_FIELD = "radiosim.illumination_dish_field.v1"

#: The Cassegrain second-mirror shadow: the lit primary is the ring
#: ``[epsilon R, R]``, normalized by the unblocked aperture integral.  It joins
#: the scientific fingerprint of exactly the Cassegrain handlers.
_SECONDARY_SHADOW = "radiosim.cassegrain_secondary_shadow.v1"

#: The short dipole's response contract: the crossed-dipole field components of
#: ``pyuvdata.analytic_beam.ShortDipoleBeam`` in the UVBeam ``az_za`` basis,
#: converted to the full-efield chain tangent pair.
_SHORT_DIPOLE_CONTRACT = "radiosim.short_dipole_full_efield.v1"

#: The angular scale on which a short dipole's voltage pattern varies.  Its
#: components are ``cos(za)``, ``sin(az)`` and ``cos(az)`` -- unit-frequency
#: trigonometric functions -- so one radian is their feature scale at every
#: frequency.
_SHORT_DIPOLE_FEATURE_SCALE_RAD = 1.0


def _extended_math_module() -> Any:
    try:
        return importlib.import_module("mpmath")
    except (ImportError, ModuleNotFoundError) as exc:
        raise UnsupportedBeamPrecisionError(
            "Analytic float128 evaluation requires mpmath for extended-precision "
            "constants and Bessel functions."
        ) from exc


#: Held around every mpmath evaluation below.  Private contexts keep each
#: evaluation's precision its own, but mpmath caches its constants (pi, ln 2,
#: ...) in module-level memos that every context shares and that grow without a
#: lock: a thread reading a memo while another enlarges it can take a value of
#: one precision with the precision of another.  mpmath is pure Python, so under
#: the GIL these evaluations take turns anyway and the lock costs little.
_EXTENDED_MATH_LOCK = threading.Lock()


def _extended_context(decimal_digits: int) -> Any:
    """Return a private mpmath context working at ``decimal_digits``.

    Never ``mpmath.workdps``: that sets the precision of mpmath's one
    process-wide context and restores it on exit, so two solver workers
    evaluating a beam at once restore each other's saved precision, and one of
    them goes on at mpmath's default 15 digits -- a binary64-sized error in a
    float128 beam that changed from run to run.  A context of its own per call
    gives the same digits as the global one at the same precision.
    """
    context = _extended_math_module().MPContext()
    context.dps = decimal_digits
    return context


def _pi(real_dtype: np.dtype[Any]) -> Any:
    if real_dtype.itemsize <= np.dtype(np.float64).itemsize:
        return real_dtype.type(np.pi)
    decimal_digits = np.finfo(real_dtype).precision
    with _EXTENDED_MATH_LOCK:
        mp = _extended_context(decimal_digits + 8)
        return real_dtype.type(mp.nstr(mp.pi, n=decimal_digits + 2))


def _sinc(values: np.ndarray, *, real_dtype: np.dtype[Any]) -> np.ndarray:
    arguments = _pi(real_dtype) * np.asarray(values, dtype=real_dtype)
    result = np.ones_like(arguments)
    nonzero = arguments != real_dtype.type(0.0)
    result[nonzero] = np.sin(arguments[nonzero]) / arguments[nonzero]
    return result


def _bessel_j_integer(
    order: int,
    values: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Evaluate integer-order Bessel J without silently narrowing precision."""
    arguments = np.asarray(values, dtype=real_dtype)
    if real_dtype.itemsize <= np.dtype(np.float64).itemsize:
        if order == 0:
            evaluated = j0(arguments)
        elif order == 1:
            evaluated = j1(arguments)
        else:
            evaluated = jv(order, arguments)
        return np.asarray(evaluated, dtype=real_dtype)

    decimal_digits = np.finfo(real_dtype).precision
    evaluated = np.empty(arguments.shape, dtype=real_dtype)
    with _EXTENDED_MATH_LOCK:
        mp = _extended_context(decimal_digits + 8)
        for index, argument in np.ndenumerate(arguments):
            argument_text = np.format_float_scientific(
                argument,
                precision=decimal_digits,
                unique=False,
                trim="k",
            )
            value = mp.besselj(order, mp.mpf(argument_text))
            evaluated[index] = real_dtype.type(mp.nstr(value, n=decimal_digits + 2))
    return evaluated


def _uniform_taper(
    u_beam: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    u = np.asarray(u_beam, dtype=real_dtype)
    argument = _pi(real_dtype) * u
    result = np.ones_like(argument)
    nonzero = argument != real_dtype.type(0.0)
    result[nonzero] = (
        real_dtype.type(2.0)
        * _bessel_j_integer(1, argument[nonzero], real_dtype=real_dtype)
        / argument[nonzero]
    )
    return result


# --- exact circular-aperture taper transforms ---------------------------------
#
# A circular aperture of diameter D with radial voltage illumination f(rho),
# rho = 2r/D in [0, 1], radiates the normalized far-field voltage
#
#     E(u) = int_0^1 f(rho) J_0(pi u rho) rho drho / int_0^1 f(rho) rho drho,
#
# u = D sin(theta) / lambda.  Every tapered profile below is expanded exactly in
# powers of (1 - rho^2), whose transforms are Sonine's finite integrals
#
#     int_0^1 (1 - rho^2)^k J_0(x rho) rho drho = Lambda_{k+1}(x) / (2 (k + 1)),
#     Lambda_n(x) = n! (2/x)^n J_n(x) = 0F1(; n + 1; -x^2/4),  Lambda_n(0) = 1,
#
# so each taper is one normalized weight vector w_1..w_K with sum_j w_j = 1 and
# E(u) = sum_j w_j Lambda_j(pi u).  |Lambda_n(x)| <= 1 for real x, so a
# truncated tail bounds the absolute error directly.

#: The largest lambda-function order the evaluator supports, the range over
#: which the binary64 recurrences below were verified against mpmath; a taper
#: whose exact expansion needs more orders is rejected rather than truncated.
_LAMBDA_MAX_ORDER = 160


def _series_dtype(real_dtype: np.dtype[Any]) -> np.dtype[Any]:
    """Return the width the expansion weights and recurrences are computed in.

    Requests up to binary64 are evaluated in binary64 and rounded once to the
    requested width; wider requests keep their own width.
    """
    if real_dtype.itemsize <= np.dtype(np.float64).itemsize:
        return np.dtype(np.float64)
    return real_dtype


def _lambda_tail_tolerance(real_dtype: np.dtype[Any]) -> float:
    """Return the absolute truncation tolerance of one weight expansion."""
    if real_dtype.itemsize <= np.dtype(np.float64).itemsize:
        return 1e-18
    return float(np.finfo(real_dtype).eps) * 1e-3


def _checked_lambda_weights(
    weights: list[Any],
    *,
    real_dtype: np.dtype[Any],
    label: str,
) -> np.ndarray:
    if len(weights) > _LAMBDA_MAX_ORDER:
        raise BeamSamplingDerivationError(
            f"The exact {label} far-field expansion needs {len(weights)} "
            f"lambda-function orders, more than the supported "
            f"{_LAMBDA_MAX_ORDER}; this edge taper is outside the supported range."
        )
    result = np.asarray(weights, dtype=real_dtype)
    if not np.all(np.isfinite(result)):
        raise BeamSamplingDerivationError(
            f"The exact {label} far-field expansion produced non-finite weights."
        )
    return result


def _edge_voltage_ratio(edge_taper_db: float, real_dtype: np.dtype[Any]) -> Any:
    """Return the realized edge illumination ``f(1)/f(0) = 10^(-T/20)``."""
    return real_power(
        real_dtype.type(10.0),
        -real_dtype.type(edge_taper_db) / real_dtype.type(20.0),
    )


def _gaussian_lambda_weights(
    edge_taper_db: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Weights of the truncated Gaussian ``f(rho) = exp(-alpha rho^2)``.

    ``alpha = T ln(10) / 20`` makes the realized edge illumination exactly
    ``f(1)/f(0) = 10^(-T/20)``.  Writing ``f = e^-alpha exp(alpha (1 - rho^2))``
    gives the positive, absolutely convergent expansion

        E(u) = sum_{j>=1} alpha^j / (j! (e^alpha - 1)) Lambda_j(pi u),

    the zero-truncated Poisson(alpha) weights, so no cancellation occurs.
    """
    if edge_taper_db < 0.0:
        raise BeamSamplingDerivationError(
            f"A Gaussian edge taper must be non-negative, got {edge_taper_db} dB."
        )
    real_dtype = _series_dtype(real_dtype)
    alpha = (
        real_dtype.type(edge_taper_db)
        * np.log(real_dtype.type(10.0))
        / real_dtype.type(20.0)
    )
    if alpha == real_dtype.type(0.0):
        return np.ones(1, dtype=real_dtype)
    tolerance = _lambda_tail_tolerance(real_dtype)
    weight = alpha / np.expm1(alpha)
    weights: list[Any] = [weight]
    order = 1
    while True:
        following = weight * alpha / real_dtype.type(order + 1)
        ratio = alpha / real_dtype.type(order + 2)
        if (
            ratio < real_dtype.type(1.0)
            and following / (real_dtype.type(1.0) - ratio) < tolerance
        ):
            break
        weights.append(following)
        weight = following
        order += 1
        if order > _LAMBDA_MAX_ORDER:
            break
    return _checked_lambda_weights(weights, real_dtype=real_dtype, label="gaussian")


def _pedestal_lambda_weights(
    edge_taper_db: float,
    *,
    power: int,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Weights of ``f(rho) = C + (1 - C)(1 - rho^2)^n`` with ``C = 10^(-T/20)``.

    ``f(1)/f(0) = C`` is the requested edge taper, and

        E(u) = [C Lambda_1 + (1 - C)/(n + 1) Lambda_{n+1}]
               / [C + (1 - C)/(n + 1)].
    """
    real_dtype = _series_dtype(real_dtype)
    pedestal = _edge_voltage_ratio(edge_taper_db, real_dtype)
    one = real_dtype.type(1.0)
    tapered = (one - pedestal) / real_dtype.type(power + 1)
    normalization = pedestal + tapered
    weights = np.zeros(power + 1, dtype=real_dtype)
    weights[0] = pedestal / normalization
    weights[power] = tapered / normalization
    return weights


def _cosine_lambda_weights(*, real_dtype: np.dtype[Any]) -> np.ndarray:
    """Weights of the circular cosine illumination ``f(rho) = cos(pi rho / 2)``.

    The profile is fixed (its edge illumination is exactly zero), so it takes
    no edge taper.  ``cos(a sqrt(1 - s))`` with ``a = pi/2`` and
    ``s = 1 - rho^2`` is entire in ``s``; its Taylor coefficients are

        c_k = a^(k+1) j_{k-1}(a) / (2^k k!)
            = a^(2k) / (2^k k!) sum_m (-a^2/2)^m / (m! (2k + 2m - 1)!!),

    all positive (``c_0 = cos a = 0``), so ``E = sum_k c_k Lambda_{k+1} / (k+1)``
    normalized by ``sum_k c_k / (k + 1) = 2 (2/pi - 4/pi^2)``.
    """
    real_dtype = _series_dtype(real_dtype)
    a = _pi(real_dtype) / real_dtype.type(2.0)
    half_a_squared = a * a / real_dtype.type(2.0)
    tolerance = _lambda_tail_tolerance(real_dtype)
    raw: list[Any] = []
    leading = real_dtype.type(1.0)
    order = 1
    while True:
        # leading = a^(2k) / (2^k k!)
        leading = leading * half_a_squared / real_dtype.type(order)
        double_factorial = real_dtype.type(1.0)
        for factor in range(2 * order - 1, 0, -2):
            double_factorial = double_factorial * real_dtype.type(factor)
        term = real_dtype.type(1.0) / double_factorial
        total = term
        index = 0
        while abs(term) > tolerance * abs(total) * real_dtype.type(1e-6):
            index += 1
            term = (
                term
                * (-half_a_squared)
                / (real_dtype.type(index) * real_dtype.type(2 * order + 2 * index - 1))
            )
            total = total + term
        coefficient = leading * total
        raw.append(coefficient / real_dtype.type(order + 1))
        if raw[-1] < tolerance * raw[0] and order > 2:
            break
        order += 1
    # Lambda_1 carries c_0 = 0.
    weights = [real_dtype.type(0.0), *raw]
    normalization = sum(raw[::-1], real_dtype.type(0.0))
    return _checked_lambda_weights(
        [weight / normalization for weight in weights],
        real_dtype=real_dtype,
        label="cosine",
    )


def _miller_extra_orders(order_count: int) -> int:
    """Return how far above ``K`` the Miller recurrence starts.

    Its start lies at least ``24 + (K + 2)/2`` orders beyond every argument it
    serves (``x <= K + 2``), where the ratio of the minimal to the dominant
    solution has fallen far below binary64 resolution; measured against mpmath
    the result is within ``5e-15`` for every ``K`` up to the supported maximum.
    """
    return 24 + (order_count + 2) // 2


def _lambda_sum_float64(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return ``sum_j w_j Lambda_j(x)`` in binary64 for nonnegative ``x``.

    Where ``x > K + 2`` every order lies below the argument, so the forward
    Bessel recurrence from ``J_0`` and ``J_1`` is stable.  Elsewhere Miller's
    algorithm runs the ``Lambda`` recurrence

        Lambda_{n-1} = Lambda_n - x^2 / (4 n (n + 1)) Lambda_{n+1}

    downward from arbitrary start values far above ``K``: it is the scaled
    Bessel recurrence in its stable (minimal-solution) direction, so the
    sequence converges to a multiple of ``Lambda_n``, and the multiple is fixed
    by least squares against ``Lambda_0 = J_0(x)`` and ``Lambda_1 = 2 J_1(x)/x``
    (which never vanish together).
    """
    order_count = int(weights.size)
    w = np.asarray(weights, dtype=np.float64)
    result = np.zeros(x.shape, dtype=np.float64)
    forward = x > float(order_count + 2)
    if np.any(forward):
        xf = x[forward]
        previous = np.asarray(j0(xf), dtype=np.float64)
        current = np.asarray(j1(xf), dtype=np.float64)
        scale = 2.0 / xf
        accumulated = w[0] * current * scale
        for order in range(1, order_count):
            following = (2.0 * order / xf) * current - previous
            previous, current = current, following
            scale = scale * (2.0 * (order + 1) / xf)
            if w[order] != 0.0:
                accumulated = accumulated + w[order] * current * scale
        result[forward] = accumulated
    backward = ~forward
    if np.any(backward):
        xb = x[backward]
        yb = 0.25 * xb * xb
        higher = np.zeros_like(xb)
        current = np.ones_like(xb)
        accumulated = np.zeros_like(xb)
        first = current
        for order in range(order_count + _miller_extra_orders(order_count), 0, -1):
            # ``current`` becomes the unnormalized Lambda_{order - 1}.
            lower = current - (yb / float(order * (order + 1))) * higher
            higher, current = current, lower
            index = order - 1
            if 1 <= index <= order_count and w[index - 1] != 0.0:
                accumulated = accumulated + w[index - 1] * current
            if index == 1:
                first = current
        zeroth = current
        lambda_zero = np.asarray(j0(xb), dtype=np.float64)
        lambda_one = np.ones_like(xb)
        nonzero = xb != 0.0
        lambda_one[nonzero] = (
            2.0 * np.asarray(j1(xb[nonzero]), dtype=np.float64) / xb[nonzero]
        )
        scale = (zeroth * lambda_zero + first * lambda_one) / (
            zeroth * zeroth + first * first
        )
        result[backward] = accumulated * scale
    return result


def _lambda_sum_extended(
    x: np.ndarray,
    weights: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return ``sum_j w_j Lambda_j(x)`` beyond binary64.

    The two start values come from mpmath at the dtype's precision, and the
    backward recurrence runs in ``real_dtype``.
    """
    order_count = int(weights.size)
    decimal_digits = np.finfo(real_dtype).precision
    higher = np.empty(x.shape, dtype=real_dtype)
    current = np.empty(x.shape, dtype=real_dtype)
    with _EXTENDED_MATH_LOCK:
        mp = _extended_context(decimal_digits + 12)
        for index, argument in np.ndenumerate(x):
            argument_text = np.format_float_scientific(
                argument,
                precision=decimal_digits,
                unique=False,
                trim="k",
            )
            value = mp.mpf(argument_text)
            for target, order in ((higher, order_count + 1), (current, order_count)):
                if value == 0:
                    target[index] = real_dtype.type(1.0)
                    continue
                evaluated = (
                    mp.factorial(order)
                    * (2 / value) ** order
                    * mp.besselj(order, value)
                )
                target[index] = real_dtype.type(
                    mp.nstr(evaluated, n=decimal_digits + 2)
                )
    y = x * x / real_dtype.type(4.0)
    accumulated = weights[order_count - 1] * current
    for order in range(order_count, 1, -1):
        lower = current - (y / real_dtype.type(order * (order + 1))) * higher
        higher, current = current, lower
        accumulated = accumulated + weights[order - 2] * current
    return np.asarray(accumulated, dtype=real_dtype)


def _lambda_series_voltage(
    u_beam: np.ndarray,
    weights: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Evaluate ``E(u) = sum_j w_j Lambda_j(pi u)`` in the requested width.

    Widths up to binary64 are evaluated in binary64 and rounded once to the
    requested dtype, so a float32 request is never computed with narrower
    intermediates than its own result.
    """
    u = np.abs(np.asarray(u_beam, dtype=real_dtype))
    if real_dtype.itemsize <= np.dtype(np.float64).itemsize:
        x = np.pi * np.asarray(u, dtype=np.float64)
        evaluated = _lambda_sum_float64(x, np.asarray(weights, dtype=np.float64))
    else:
        x = _pi(real_dtype) * u
        evaluated = _lambda_sum_extended(
            x,
            np.asarray(weights, dtype=real_dtype),
            real_dtype=real_dtype,
        )
    result = np.asarray(evaluated, dtype=real_dtype)
    result[u == real_dtype.type(0.0)] = real_dtype.type(1.0)
    return result


def gaussian_taper(
    u_beam: np.ndarray,
    edge_taper_db: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Exact transform of the truncated Gaussian with edge ``10^(-T/20)``."""
    return _lambda_series_voltage(
        u_beam,
        _gaussian_lambda_weights(edge_taper_db, real_dtype=real_dtype),
        real_dtype=real_dtype,
    )


def parabolic_taper(
    u_beam: np.ndarray,
    edge_taper_db: float,
    *,
    squared: bool,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Exact transform of ``C + (1 - C)(1 - rho^2)^n``, ``n`` = 1 or 2."""
    return _lambda_series_voltage(
        u_beam,
        _pedestal_lambda_weights(
            edge_taper_db,
            power=2 if squared else 1,
            real_dtype=real_dtype,
        ),
        real_dtype=real_dtype,
    )


def cosine_taper(
    u_beam: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Exact transform of the circular ``cos(pi rho / 2)`` illumination."""
    return _lambda_series_voltage(
        u_beam,
        _cosine_lambda_weights(real_dtype=real_dtype),
        real_dtype=real_dtype,
    )


def _corrugated_horn(
    theta_illumination: np.ndarray,
    q: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    return real_power(
        np.cos(np.asarray(theta_illumination, dtype=real_dtype)), real_dtype.type(q)
    )


def _te10_h_plane_factor(x: np.ndarray, *, real_dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``cos(pi x) / (1 - 4 x^2)`` with no singular point.

    With ``t = 1 - 2x``, ``cos(pi x) = sin(pi t / 2)`` and
    ``1 - 4 x^2 = t (1 + 2x)``, so the factor is exactly
    ``(pi/2) sinc(t/2) / (1 + 2x)`` (``sinc(z) = sin(pi z)/(pi z)``): the
    removable singularity at ``x = 1/2`` (value ``pi/4``) disappears instead of
    being patched inside a tolerance band.
    """
    # The factor is even in x, so |x| keeps 1 + 2x away from zero.
    values = np.abs(np.asarray(x, dtype=real_dtype))
    one = real_dtype.type(1.0)
    two = real_dtype.type(2.0)
    t = one - two * values
    half_t = t / two
    pi = _pi(real_dtype)
    argument = pi * half_t
    sinc = np.ones_like(argument)
    nonzero = argument != real_dtype.type(0.0)
    sinc[nonzero] = np.sin(argument[nonzero]) / argument[nonzero]
    return (pi / two) * sinc / (one + two * values)


def _open_waveguide(
    theta_illumination: np.ndarray,
    b_over_lambda: float,
    *,
    real_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``geometric_mean_te10_v1`` waveguide planes ``(E, H)``.

    E-plane ``cos(psi)``, H-plane ``cos(pi x)/(1 - 4x^2)`` with
    ``x = (b/lambda) sin(psi)``: the form this project used before the
    published form was added, kept under its own literal.
    """
    theta = np.asarray(theta_illumination, dtype=real_dtype)
    e_plane = np.cos(theta)
    x = real_dtype.type(b_over_lambda) * np.sin(theta)
    return e_plane, _te10_h_plane_factor(x, real_dtype=real_dtype)


def _open_waveguide_te10_ground_plane(
    theta_illumination: np.ndarray,
    b_over_lambda: float,
    narrow_wall_over_lambda: float,
    *,
    real_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the TE10 aperture-on-ground-plane planes ``(E, H)``, 1 on axis.

    Balanis, *Antenna Theory* (4th ed.), section 12.5.2: a TE10 aperture of
    broad wall ``a`` (here ``b_over_lambda``, the H-plane dimension) and narrow
    wall ``b`` (``narrow_wall_over_lambda``) radiates

        E-plane:  sin(Y)/Y,                          Y = (k b / 2) sin(psi),
        H-plane:  cos(psi) cos(X) / (1 - (2X/pi)^2), X = (k a / 2) sin(psi),

    each normalized to its on-axis value.  ``X = pi x`` with
    ``x = (a/lambda) sin(psi)``, so the H-plane is ``cos(psi)`` times
    :func:`_te10_h_plane_factor`.
    """
    theta = np.asarray(theta_illumination, dtype=real_dtype)
    sin_theta = np.sin(theta)
    e_plane = _sinc(
        real_dtype.type(narrow_wall_over_lambda) * sin_theta, real_dtype=real_dtype
    )
    x = real_dtype.type(b_over_lambda) * sin_theta
    h_plane = np.cos(theta) * _te10_h_plane_factor(x, real_dtype=real_dtype)
    return e_plane, h_plane


def _dipole_ground_plane(
    theta_illumination: np.ndarray,
    height_wavelengths: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Dipole over a ground plane, normalized to its on-axis value.

    ``cos(theta) sin(2 pi h cos(theta)) / sin(2 pi h)``: the ground-plane array
    factor is measured against its boresight value, as WODEN does
    (``primary_beam_cpu.c``), so ``h = 1/4`` is unchanged and every other
    height in ``(0, 1/2)`` is 1 on axis.  This is ``e_plane_element_v1``: the
    dipole's E-plane element factor ``cos(theta)`` applied in every plane.
    """
    theta = np.asarray(theta_illumination, dtype=real_dtype)
    phase = real_dtype.type(2.0) * _pi(real_dtype) * real_dtype.type(height_wavelengths)
    return np.cos(theta) * np.sin(phase * np.cos(theta)) / np.sin(phase)


def _ground_plane_array_factor(
    theta: np.ndarray,
    height_wavelengths: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return the image-pair factor ``sin(2 pi h cos theta) / sin(2 pi h)``."""
    phase = real_dtype.type(2.0) * _pi(real_dtype) * real_dtype.type(height_wavelengths)
    return np.sin(phase * np.cos(theta)) / np.sin(phase)


def _bor1_co_polar(e_plane: np.ndarray, h_plane: np.ndarray) -> np.ndarray:
    """Return the BOR1 co-polar 45-degree pattern ``(E + H)/2``.

    For a BOR1 radiator (one azimuthal variation, Kildal and Sipus 1995, IEEE
    Antennas Propag. Mag. 37(6) 114) the Ludwig-3 co-polar field is
    ``G_co(psi, phi) = G_co45(psi) - G_xp45(psi) cos(2 phi)`` with
    ``G_co45 = (G_E + G_H)/2`` (Kildal, 2009 IVS tutorial, Wettzell, "the BOR1
    relations").  The azimuthal average of the co-polar dish field is therefore
    ``(E + H)/2``, signed; the ``cos(2 phi)`` part radiates nothing on axis and
    has no circularly symmetric share.
    """
    return (e_plane + h_plane) / e_plane.dtype.type(2.0)


@dataclass(frozen=True, slots=True)
class _AnalyticScience:
    diameter_max_m: float
    derived_edge_taper_db: float | None
    #: The converged Hankel quadrature literal of a numerical illumination.
    hankel_quadrature: str | None
    #: ``secondary_diameter_m / D`` of a Cassegrain pair, ``None`` for prime focus.
    blockage_ratio: float | None = None
    illumination_gap: AnalyticalIlluminationGap | None = None


def _result_dtype(precision: PrecisionConfig) -> np.dtype[Any]:
    requested = precision.default
    if requested == "float32":
        return np.dtype(np.complex64)
    if requested == "float64":
        return np.dtype(np.complex128)
    if requested == "float128" and FLOAT128_AVAILABLE and COMPLEX256_AVAILABLE:
        return np.dtype(np.complex256)
    raise UnsupportedBeamPrecisionError(
        "Analytic beam evaluation requested float128 beam precision, but this "
        "NumPy runtime does not provide a distinct complex256 dtype."
    )


def _real_dtype(result_dtype: np.dtype[Any]) -> np.dtype[Any]:
    if result_dtype == np.dtype(np.complex64):
        return np.dtype(np.float32)
    if result_dtype == np.dtype(np.complex128):
        return np.dtype(np.float64)
    if (
        FLOAT128_AVAILABLE
        and COMPLEX256_AVAILABLE
        and result_dtype == np.dtype(np.complex256)
    ):
        return np.dtype(np.float128)
    raise UnsupportedBeamPrecisionError(
        f"Analytic beam result dtype {result_dtype!s} has no supported real width."
    )


def _observation_frequencies(
    value: tuple[float, ...],
) -> tuple[float, ...]:
    if type(value) is not tuple or not value:
        raise BeamFrequencyDomainError(
            "observation_frequencies_hz must be a nonempty exact tuple."
        )
    copied: list[float] = []
    previous: float | None = None
    for frequency in value:
        if type(frequency) is not float or not math.isfinite(frequency):
            raise NonFiniteBeamResponseError(
                "observation_frequencies_hz must contain exact finite Python floats."
            )
        if frequency <= 0.0:
            raise BeamFrequencyDomainError(
                "observation_frequencies_hz must contain positive frequencies."
            )
        if previous is not None and frequency <= previous:
            raise BeamFrequencyDomainError(
                "observation_frequencies_hz must be strictly increasing."
            )
        copied.append(frequency)
        previous = frequency
    return tuple(copied)


def _illumination_response(
    illumination: object,
    theta_illumination: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return the illumination formula ``P(psi)``, normalized to ``P(0) = 1``."""
    if type(illumination) is ResolvedCorrugatedHornIllumination:
        return _corrugated_horn(
            theta_illumination,
            q=illumination.q,
            real_dtype=real_dtype,
        )
    if type(illumination) is ResolvedOpenWaveguideIllumination:
        if illumination.form == WAVEGUIDE_FORM_BOR1:
            e_plane, h_plane = _open_waveguide_te10_ground_plane(
                theta_illumination,
                b_over_lambda=illumination.b_over_lambda,
                narrow_wall_over_lambda=cast(
                    float, illumination.narrow_wall_over_lambda
                ),
                real_dtype=real_dtype,
            )
            return _bor1_co_polar(e_plane, h_plane)
        e_plane, h_plane = _open_waveguide(
            theta_illumination,
            b_over_lambda=illumination.b_over_lambda,
            real_dtype=real_dtype,
        )
        return np.sqrt(np.abs(e_plane) * np.abs(h_plane))
    if type(illumination) is ResolvedDipoleGroundPlaneIllumination:
        if illumination.form == DIPOLE_FORM_BOR1:
            # A short dipole's E-plane element factor is cos(theta), its
            # H-plane factor 1 (Balanis 4th ed. section 4.7: horizontal dipole
            # above a ground plane, |E| ~ sqrt(1 - sin^2 theta sin^2 phi) times
            # the image-pair factor); the image pair multiplies both planes.
            theta = np.asarray(theta_illumination, dtype=real_dtype)
            factor = _ground_plane_array_factor(
                theta, illumination.height_wavelengths, real_dtype=real_dtype
            )
            return _bor1_co_polar(np.cos(theta) * factor, factor)
        return _dipole_ground_plane(
            theta_illumination,
            height_wavelengths=illumination.height_wavelengths,
            real_dtype=real_dtype,
        )
    raise TypeError("analytic definition contains an unsupported illumination")


def _space_attenuation(
    theta_illumination: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return the paraboloid space attenuation ``(1 + cos psi) / 2``.

    A ray leaving the focus at ``psi`` travels ``r = 2F / (1 + cos psi)`` to a
    paraboloid of focal length ``F``, so the spherical-wave ``1/r`` spreading
    gives the dish field ``P(psi) (1 + cos psi)/2`` relative to the axis
    (Balanis ch. 15; Ulich 1976).  For a Cassegrain pair ``psi`` is the angle
    at the second focus and ``F`` the equivalent focal length ``M F``.
    """
    theta = np.asarray(theta_illumination, dtype=real_dtype)
    return (real_dtype.type(1.0) + np.cos(theta)) / real_dtype.type(2.0)


def _dish_field(
    illumination: (
        ResolvedCorrugatedHornIllumination
        | ResolvedOpenWaveguideIllumination
        | ResolvedDipoleGroundPlaneIllumination
    ),
    theta_illumination: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return the field on the dish ``A(psi) / A(0)`` for one illumination.

    The radiated reading takes the formula as the pattern radiated from the focus
    and multiplies in the space attenuation; ``pattern: aperture`` reads it as
    the dish field itself.  Both are 1 on axis.
    """
    response = _illumination_response(
        illumination, theta_illumination, real_dtype=real_dtype
    )
    if pattern_adds_space_attenuation(illumination.pattern):
        return response * _space_attenuation(theta_illumination, real_dtype=real_dtype)
    return response


def _effective_focal_ratio(
    model: (
        ResolvedAnalyticalIlluminationBeamModel | ResolvedNumericalIlluminationBeamModel
    ),
) -> float:
    """Return ``M f/D`` (``M = 1`` for prime focus), the equivalent paraboloid's."""
    if type(model.reflector) is ResolvedCassegrainReflector:
        return model.reflector.magnification * model.illumination.focal_ratio
    return model.illumination.focal_ratio


def _illumination_edge_angles(
    model: (
        ResolvedAnalyticalIlluminationBeamModel | ResolvedNumericalIlluminationBeamModel
    ),
    rho_m: np.ndarray,
    diameter_m: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    focal_length_m = real_dtype.type(model.illumination.focal_ratio) * real_dtype.type(
        diameter_m
    )
    if type(model.reflector) is ResolvedCassegrainReflector:
        return real_dtype.type(2.0) * np.arctan(
            rho_m
            / (
                real_dtype.type(2.0)
                * real_dtype.type(model.reflector.magnification)
                * focal_length_m
            )
        )
    return real_dtype.type(2.0) * np.arctan(
        rho_m / (real_dtype.type(2.0) * focal_length_m)
    )


def _blockage_ratio(
    model: (
        ResolvedAnalyticalIlluminationBeamModel | ResolvedNumericalIlluminationBeamModel
    ),
    diameter_m: float,
) -> float | None:
    """Return ``secondary_diameter_m / D`` for a Cassegrain pair, else ``None``.

    Beam-assignment resolution already rejects a second mirror at least as wide
    as the antenna; reaching one here is an internal inconsistency.
    """
    if type(model.reflector) is not ResolvedCassegrainReflector:
        return None
    ratio = model.reflector.secondary_diameter_m / diameter_m
    if not 0.0 < ratio < 1.0:
        raise InvalidBeamGeometryError(
            "beams.model.reflector.secondary_diameter_m="
            f"{model.reflector.secondary_diameter_m} is not smaller than the "
            f"antenna diameter {diameter_m} m; the second mirror would shadow "
            "the whole dish."
        )
    return ratio


def _derived_edge_taper_db(
    model: ResolvedAnalyticalIlluminationBeamModel,
    diameter_m: float,
) -> float:
    """Return ``T = -20 log10(A(psi_e)/A(0))`` of the dish field at the rim.

    The analytical model needs a rim dimmer than the centre (``T > 0``): its
    standard profiles fall monotonically from the centre, so a rim at least as
    bright cannot be represented and is rejected, naming the numerical model,
    which integrates the dish field itself.
    """
    real_dtype = np.dtype(np.float64)
    edge_angle = _illumination_edge_angles(
        model,
        np.array([diameter_m / 2.0], dtype=np.float64),
        diameter_m,
        real_dtype=real_dtype,
    )
    edge_response = float(
        _dish_field(
            model.illumination,
            edge_angle,
            real_dtype=real_dtype,
        )[0]
    )
    if not math.isfinite(edge_response) or edge_response <= 0.0:
        raise BeamSamplingDerivationError(
            "Analytic illumination has no finite positive voltage at the "
            "reflector edge, so an edge taper cannot be derived."
        )
    if edge_response >= 1.0:
        raise BeamSamplingDerivationError(
            "analytical_illumination needs a dish rim dimmer than the centre, but "
            f"this {model.illumination.kind} illumination (pattern: "
            f"{model.illumination.pattern}) gives a rim field of {edge_response!r} "
            "times the on-axis field; its standard taper profiles cannot represent "
            "that. Use kind: numerical_illumination, which integrates the dish "
            "field itself."
        )
    result = float(-20.0 * np.log10(edge_response))
    if not math.isfinite(result):
        raise BeamSamplingDerivationError(
            "Analytic illumination produced a non-finite derived edge taper."
        )
    return result


def _science(
    definition: ResolvedAnalyticBeamDefinition,
    antenna_diameter_m: float,
) -> _AnalyticScience:
    model = definition.model
    if type(model) is ResolvedShortDipoleBeamModel:
        raise TypeError("the short dipole has no aperture science")
    if type(model) is ResolvedCircularApertureBeamModel:
        return _AnalyticScience(antenna_diameter_m, None, None)
    if type(model) is ResolvedRectangularApertureBeamModel:
        return _AnalyticScience(
            max(model.north_length_m, model.east_length_m),
            None,
            None,
        )
    if type(model) is ResolvedEllipticalApertureBeamModel:
        return _AnalyticScience(
            max(model.north_diameter_m, model.east_diameter_m),
            None,
            None,
        )
    if type(model) is ResolvedAnalyticalIlluminationBeamModel:
        edge_taper_db = _derived_edge_taper_db(model, antenna_diameter_m)
        blockage_ratio = _blockage_ratio(model, antenna_diameter_m)
        return _AnalyticScience(
            antenna_diameter_m,
            edge_taper_db,
            None,
            blockage_ratio,
            _analytical_illumination_gap(model, edge_taper_db, blockage_ratio),
        )
    if type(model) is ResolvedNumericalIlluminationBeamModel:
        return _AnalyticScience(
            antenna_diameter_m,
            None,
            _HANKEL_QUADRATURE,
            _blockage_ratio(model, antenna_diameter_m),
        )
    raise TypeError("analytic definition contains an unsupported beam model")


# --- the analytical model's gap to the true dish field ------------------------
#
# The analytical model keeps one number from the illumination formula, the dish
# field at the rim, and assumes a standard profile in between.  For the same
# inputs it reports how far that is from the formula's own dish field, in the
# field and in the half-power width of the resulting beam.

_GAP_FIELD_GRID = 4097
_GAP_QUADRATURE_NODES = 256
_GAP_SCAN_STEP_U = 1.0 / 512.0
_GAP_SCAN_LIMIT_U = 8.0


def _assumed_profile(
    profile_kind: str,
    edge_taper_db: float,
    radius: np.ndarray,
) -> np.ndarray:
    """Return the assumed profile ``f(r)``, ``f(0) = 1``, ``f(1) = 10^(-T/20)``."""
    if profile_kind == "gaussian":
        alpha = edge_taper_db * math.log(10.0) / 20.0
        return np.exp(-alpha * radius * radius)
    pedestal = 10.0 ** (-edge_taper_db / 20.0)
    power = 1 if profile_kind == "parabolic" else 2
    return pedestal + (1.0 - pedestal) * (1.0 - radius * radius) ** power


def _derived_profile_kind(model: ResolvedAnalyticalIlluminationBeamModel) -> str:
    taper = model.taper_profile
    if type(taper) is ResolvedDerivedGaussianTaper:
        return "gaussian"
    if type(taper) is ResolvedDerivedParabolicTaper:
        return "parabolic"
    if type(taper) is ResolvedDerivedParabolicSquaredTaper:
        return "parabolic_squared"
    raise TypeError("analytic definition contains an unsupported taper")


def _half_power_width(voltage: Any) -> float:
    """Return ``2 u_h`` where ``|E(u_h)|^2 = |E(0)|^2 / 2`` first holds.

    A scan brackets the first crossing and bisection narrows it until the
    bracket stops shrinking in binary64.
    """
    boresight_power = float(voltage(np.zeros(1))[0]) ** 2

    def excess(u: float) -> float:
        return float(voltage(np.array([u]))[0]) ** 2 - 0.5 * boresight_power

    grid = np.arange(0.0, _GAP_SCAN_LIMIT_U, _GAP_SCAN_STEP_U)
    values = voltage(grid) ** 2 - 0.5 * boresight_power
    below = np.flatnonzero(values < 0.0)
    if below.size == 0 or below[0] == 0:
        raise BeamSamplingDerivationError(
            "The analytical illumination gap found no half-power point."
        )
    upper = int(below[0])
    low = float(grid[upper - 1])
    high = float(grid[upper])
    while True:
        middle = 0.5 * (low + high)
        if middle <= low or middle >= high:
            break
        if excess(middle) > 0.0:
            low = middle
        else:
            high = middle
    return low + high


def _analytical_illumination_gap(
    model: ResolvedAnalyticalIlluminationBeamModel,
    edge_taper_db: float,
    blockage_ratio: float | None,
) -> AnalyticalIlluminationGap:
    """Return the analytical model's gap to the formula's own dish field.

    Evaluated in binary64.  The field difference is the maximum over a uniform
    grid of 4097 lit radii; the true beam is the Hankel transform of the dish
    field by 256-node Gauss-Legendre quadrature over the lit ring, normalized,
    like the assumed beam, by the unblocked aperture integral.
    """
    real_dtype = np.dtype(np.float64)
    profile_kind = _derived_profile_kind(model)
    inner = 0.0 if blockage_ratio is None else blockage_ratio
    effective_focal_ratio = _effective_focal_ratio(model)

    def true_field(radius: np.ndarray) -> np.ndarray:
        angle = 2.0 * np.arctan(radius / (4.0 * effective_focal_ratio))
        return _dish_field(model.illumination, angle, real_dtype=real_dtype)

    radius = np.linspace(inner, 1.0, _GAP_FIELD_GRID)
    max_difference = float(
        np.max(
            np.abs(
                true_field(radius)
                - _assumed_profile(profile_kind, edge_taper_db, radius)
            )
        )
    )

    nodes, weights = np.polynomial.legendre.leggauss(_GAP_QUADRATURE_NODES)
    ring_r = inner + (1.0 - inner) * (nodes + 1.0) / 2.0
    ring_w = weights * (1.0 - inner) / 2.0 * true_field(ring_r) * ring_r
    disk_r = (nodes + 1.0) / 2.0
    normalization = float(np.sum(weights / 2.0 * true_field(disk_r) * disk_r))

    def true_voltage(u: np.ndarray) -> np.ndarray:
        argument = np.pi * np.asarray(u, dtype=np.float64)[:, None] * ring_r[None, :]
        return np.asarray(
            _bessel_j_integer(0, argument, real_dtype=real_dtype)
            @ ring_w
            / normalization,
            dtype=np.float64,
        )

    transform = _taper_transform_for(
        profile_kind, edge_taper_db, blockage_ratio, real_dtype=real_dtype
    )

    def assumed_voltage(u: np.ndarray) -> np.ndarray:
        return _evaluate_taper(transform, u, real_dtype=real_dtype)

    assumed = _half_power_width(assumed_voltage)
    true = _half_power_width(true_voltage)
    return AnalyticalIlluminationGap(
        method=ANALYTICAL_ILLUMINATION_GAP_METHOD,
        max_dish_field_difference=max_difference,
        half_power_width_assumed=assumed,
        half_power_width_true=true,
        half_power_width_relative_difference=assumed / true - 1.0,
    )


def _aperture_payload(
    aperture_physics: ResolvedAperturePhysics | None,
) -> dict[str, Any] | None:
    """Return the canonical aperture-physics payload, or ``None`` when absent.

    Aperture physics changes the *evaluator*, not a factor applied
    around it, so it joins the preload key and the handler's scientific
    fingerprint.  An absent block contributes no key at all, which is what keeps
    every handler identity without aperture physics byte-identical.
    """
    if aperture_physics is None:
        return None
    return _aperture_physics_payload(aperture_physics)


def _analytic_preload_key(  # pyright: ignore[reportUnusedFunction]
    definition: ResolvedAnalyticBeamDefinition,
    antenna_diameter_m: float,
    aperture_physics: ResolvedAperturePhysics | None = None,
) -> str:
    payload: dict[str, Any] = {
        "kind": "analytic_preload",
        "definition_fingerprint": definition.definition_fingerprint,
        "effective_dimensions": _effective_assignment_dimensions(
            definition,
            antenna_diameter_m,
        ),
        "contract": _ANALYTIC_CONTRACT,
    }
    aperture = _aperture_payload(aperture_physics)
    if aperture is not None:
        payload["aperture_physics"] = aperture
    return _canonical_digest(payload)


def _scientific_fingerprint(
    definition: ResolvedAnalyticBeamDefinition,
    antenna_diameter_m: float,
    science: _AnalyticScience,
    frequencies: tuple[float, ...],
    feature_scales: tuple[tuple[float, float], ...],
    aperture_physics: ResolvedAperturePhysics | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": "tier3-beam-v1",
        "kind": "analytic_handler",
        "contract": _ANALYTIC_CONTRACT,
        "model": definition.model,
        "effective_dimensions": _effective_assignment_dimensions(
            definition,
            antenna_diameter_m,
        ),
        "derived_edge_taper_db": science.derived_edge_taper_db,
        # The retired fixed-node count: always None now, kept so a handler
        # without numerical illumination keeps its identity.
        "n_radial": None,
        "observation_frequencies_hz": frequencies,
        "voltage_feature_scale_by_frequency": feature_scales,
    }
    if _uses_taper_transform(definition):
        payload["taper_transform"] = _TAPER_TRANSFORM
    model = definition.model
    if type(model) in (
        ResolvedAnalyticalIlluminationBeamModel,
        ResolvedNumericalIlluminationBeamModel,
    ):
        payload["illumination_field"] = _ILLUMINATION_FIELD
        if science.hankel_quadrature is not None:
            payload["hankel_quadrature"] = science.hankel_quadrature
        if science.blockage_ratio is not None:
            payload["secondary_shadow"] = _SECONDARY_SHADOW
    aperture = _aperture_payload(aperture_physics)
    if aperture is not None:
        payload["aperture_physics"] = aperture
    return _canonical_digest(payload)


def _uses_taper_transform(definition: ResolvedAnalyticBeamDefinition) -> bool:
    """Return whether the exact tapered-aperture transform defines this response."""
    model = definition.model
    if type(model) is ResolvedCircularApertureBeamModel:
        return type(model.taper) is not ResolvedUniformTaper
    return type(model) is ResolvedAnalyticalIlluminationBeamModel


@dataclass(frozen=True, slots=True)
class _TaperTransform:
    """One tapered circular pupil, resolved once while its handler loads.

    ``edge_taper_db`` is the realized edge illumination (``None`` for the fixed
    cosine profile) and ``weights`` the exact lambda-function expansion of its
    far field, ``E(u) = sum_j weights[j-1] Lambda_j(pi u)``.

    A Cassegrain second mirror shadows the central disk of radius
    ``epsilon = blockage_ratio``.  The profile restricted to that disk,
    ``g(s) = f(epsilon s)``, is again exactly expandable, so the lit ring
    radiates exactly

        E(u) = sum_j w_j Lambda_j(pi u)
               - inner_scale sum_j w'_j Lambda_j(pi epsilon u),

    with ``inner_scale = epsilon^2 N_inner / N`` and ``N``, ``N_inner`` the
    unnormalized integrals ``int_0^1 f rho drho``, ``int_0^1 g s ds``.  The
    normalization is the unblocked aperture, as for ``aperture_physics``
    blockage, so the boresight response is ``1 - inner_scale``.
    """

    kind: str
    edge_taper_db: float | None
    weights: np.ndarray
    blockage_ratio: float | None = None
    inner_weights: np.ndarray | None = None
    inner_scale: float | None = None


def _profile_expansion(
    profile_kind: str,
    edge_taper_db: float,
    scale: float,
    *,
    real_dtype: np.dtype[Any],
) -> tuple[np.ndarray, Any]:
    """Return ``(w, N)`` for ``g(s) = f(scale s)`` on the unit disk.

    ``w`` are the normalized lambda weights of ``g`` and ``N = int_0^1 g s ds``
    its unnormalized integral.  For the Gaussian, ``g`` is the Gaussian of
    edge taper ``T scale^2`` and ``N = (1 - e^-a) / (2 a)``.  For the pedestal
    ``C + (1 - C)(1 - rho^2)^n``, ``1 - scale^2 s^2 = (1 - scale^2) +
    scale^2 (1 - s^2)`` expands it in powers ``(1 - s^2)^k`` with coefficients

        c_0 = C + (1 - C)(1 - scale^2)^n,
        c_k = (1 - C) binom(n, k) (1 - scale^2)^(n - k) scale^(2k),

    all non-negative, each contributing ``c_k / (2 (k + 1))`` to
    ``Lambda_{k+1}``.
    """
    real_dtype = _series_dtype(real_dtype)
    one = real_dtype.type(1.0)
    scale_squared = real_dtype.type(scale) * real_dtype.type(scale)
    if profile_kind == "gaussian":
        weights = _gaussian_lambda_weights(
            float(real_dtype.type(edge_taper_db) * scale_squared),
            real_dtype=real_dtype,
        )
        alpha = (
            real_dtype.type(edge_taper_db)
            * scale_squared
            * np.log(real_dtype.type(10.0))
            / real_dtype.type(20.0)
        )
        if alpha == real_dtype.type(0.0):
            return weights, real_dtype.type(0.5)
        return weights, -np.expm1(-alpha) / (real_dtype.type(2.0) * alpha)
    power = 1 if profile_kind == "parabolic" else 2
    pedestal = _edge_voltage_ratio(edge_taper_db, real_dtype)
    outer = one - scale_squared
    raw = np.zeros(power + 1, dtype=real_dtype)
    raw[0] = (pedestal + (one - pedestal) * real_power(outer, power)) / real_dtype.type(
        2.0
    )
    for order in range(1, power + 1):
        raw[order] = (
            (one - pedestal)
            * real_dtype.type(math.comb(power, order))
            * real_power(outer, power - order)
            * real_power(scale_squared, order)
            / real_dtype.type(2 * (order + 1))
        )
    normalization = raw.sum(dtype=real_dtype)
    return raw / normalization, normalization


def _taper_transform_for(
    profile_kind: str,
    edge_taper_db: float,
    blockage_ratio: float | None,
    *,
    real_dtype: np.dtype[Any],
) -> _TaperTransform:
    """Return the exact transform of one Gaussian or pedestal pupil, maybe a ring."""
    if profile_kind == "gaussian":
        weights = _gaussian_lambda_weights(edge_taper_db, real_dtype=real_dtype)
    else:
        weights = _pedestal_lambda_weights(
            edge_taper_db,
            power=1 if profile_kind == "parabolic" else 2,
            real_dtype=real_dtype,
        )
    if blockage_ratio is None:
        return _TaperTransform(profile_kind, edge_taper_db, weights)
    _full_weights, full_integral = _profile_expansion(
        profile_kind, edge_taper_db, 1.0, real_dtype=real_dtype
    )
    inner_weights, inner_integral = _profile_expansion(
        profile_kind, edge_taper_db, blockage_ratio, real_dtype=real_dtype
    )
    series = _series_dtype(real_dtype)
    inner_scale = (
        series.type(blockage_ratio)
        * series.type(blockage_ratio)
        * inner_integral
        / full_integral
    )
    return _TaperTransform(
        profile_kind,
        edge_taper_db,
        weights,
        blockage_ratio,
        inner_weights,
        float(inner_scale) if series == np.dtype(np.float64) else inner_scale,
    )


def _resolve_taper_transform(
    definition: ResolvedAnalyticBeamDefinition,
    science: _AnalyticScience,
    *,
    real_dtype: np.dtype[Any],
) -> _TaperTransform | None:
    """Return the exact transform of one tapered model, or ``None`` if untapered.

    Called once while a handler loads, so an edge taper whose exact expansion
    lies outside the supported order range fails before any evaluation.
    """
    model = definition.model
    taper: object
    edge_taper_db: float
    if type(model) is ResolvedCircularApertureBeamModel:
        taper = model.taper
        if type(taper) is ResolvedUniformTaper:
            return None
        if type(taper) is ResolvedCosineTaper:
            return _TaperTransform(
                "cosine",
                None,
                _cosine_lambda_weights(real_dtype=real_dtype),
            )
        edge_taper_db = cast(
            ResolvedGaussianTaper
            | ResolvedParabolicTaper
            | ResolvedParabolicSquaredTaper,
            taper,
        ).edge_taper_db
    elif type(model) is ResolvedAnalyticalIlluminationBeamModel:
        return _taper_transform_for(
            _derived_profile_kind(model),
            cast(float, science.derived_edge_taper_db),
            science.blockage_ratio,
            real_dtype=real_dtype,
        )
    else:
        return None
    if type(taper) is ResolvedGaussianTaper:
        return _taper_transform_for(
            "gaussian", edge_taper_db, None, real_dtype=real_dtype
        )
    if type(taper) is ResolvedParabolicTaper:
        return _taper_transform_for(
            "parabolic", edge_taper_db, None, real_dtype=real_dtype
        )
    if type(taper) is ResolvedParabolicSquaredTaper:
        return _taper_transform_for(
            "parabolic_squared", edge_taper_db, None, real_dtype=real_dtype
        )
    raise TypeError("analytic definition contains an unsupported taper")


def _evaluate_taper(
    transform: _TaperTransform,
    u_beam: np.ndarray,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Evaluate one resolved tapered pupil's far-field voltage.

    A ring subtracts its shadowed disk in at least binary64 and rounds once.
    """
    if transform.inner_weights is None:
        return _lambda_series_voltage(u_beam, transform.weights, real_dtype=real_dtype)
    work = _series_dtype(real_dtype)
    u = np.asarray(u_beam, dtype=work)
    full = _lambda_series_voltage(u, transform.weights, real_dtype=work)
    shadow = _lambda_series_voltage(
        work.type(cast(float, transform.blockage_ratio)) * u,
        transform.inner_weights,
        real_dtype=work,
    )
    ring = full - work.type(cast(float, transform.inner_scale)) * shadow
    return np.asarray(ring, dtype=real_dtype)


#: Gauss-Legendre order of one radial panel of the illumination Hankel
#: transform, and the most panel doublings before the quadrature gives up.
_HANKEL_PANEL_ORDER = 24
_HANKEL_MAX_DOUBLINGS = 8
#: Two successive panel doublings must agree within this many units of the
#: working precision, absolute on the boresight-normalized response.
_HANKEL_TOLERANCE_EPS = 256
#: Largest ``directions x nodes`` block evaluated at once.
_HANKEL_BLOCK_ELEMENTS = 1 << 21

#: The convention literal of the converged illumination quadrature; it joins
#: the scientific fingerprint of exactly the numerical-illumination handlers.
_HANKEL_QUADRATURE = "radiosim.illumination_hankel_gauss_legendre_converged.v1"


def _hankel_tolerance(real_dtype: np.dtype[Any]) -> float:
    return float(_HANKEL_TOLERANCE_EPS * np.finfo(real_dtype).eps)


def _panel_nodes(
    lower: float,
    panels: int,
    *,
    real_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``panels`` equal Gauss-Legendre panels on ``[lower, 1]``."""
    nodes, weights = _gauss_legendre(_HANKEL_PANEL_ORDER, real_dtype)
    edges = np.linspace(
        real_dtype.type(lower), real_dtype.type(1.0), panels + 1, dtype=real_dtype
    )
    half = (edges[1:] - edges[:-1]) / real_dtype.type(2.0)
    centre = (edges[1:] + edges[:-1]) / real_dtype.type(2.0)
    radii = (centre[:, None] + half[:, None] * nodes[None, :]).reshape(-1)
    jacobian = (half[:, None] * weights[None, :]).reshape(-1)
    return radii, jacobian


def _hankel_level(
    field: Any,
    u_beam: np.ndarray,
    lower: float,
    panels: int,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return ``int_lower^1 f(r) J0(pi u r) r dr`` on one panel set."""
    radii, jacobian = _panel_nodes(lower, panels, real_dtype=real_dtype)
    weighted = np.asarray(field(radii), dtype=real_dtype) * radii * jacobian
    result = np.empty(u_beam.shape, dtype=real_dtype)
    block = max(1, _HANKEL_BLOCK_ELEMENTS // radii.size)
    pi = _pi(real_dtype)
    for start in range(0, u_beam.size, block):
        chunk = u_beam[start : start + block]
        bessel = _bessel_j_integer(
            0, pi * chunk[:, None] * radii[None, :], real_dtype=real_dtype
        )
        result[start : start + block] = bessel @ weighted
    return result


def _converged_hankel(
    field: Any,
    u_beam: np.ndarray,
    lower: float,
    *,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return ``int_lower^1 f(r) J0(pi u r) r dr``, converged per direction group.

    ``r`` is the aperture radius in units of ``D/2`` and ``u = D sin(theta) /
    lambda``.  Directions are grouped by ``ceil(log2 u)``; a group starts with
    one 24-node Gauss-Legendre panel per unit of ``u (1 - lower)`` (about two
    periods of ``J0``, at least two panels) and doubles the panel count until
    two successive levels agree within ``256 eps`` absolute, the finer level
    being returned.  A group that has not converged after eight doublings
    raises rather than return an unconverged value.
    """
    u = np.asarray(u_beam, dtype=real_dtype)
    result = np.empty(u.shape, dtype=real_dtype)
    if u.size == 0:
        return result
    tolerance = _hankel_tolerance(real_dtype)
    magnitude = np.abs(u).astype(np.float64)
    groups = np.where(
        magnitude <= 1.0, 0, np.ceil(np.log2(np.maximum(magnitude, 1.0)))
    ).astype(np.int64)
    span = 1.0 - float(lower)
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        bandwidth = float(2.0 ** int(group))
        panels = max(2, math.ceil(bandwidth * span))
        values = u[members]
        previous = _hankel_level(field, values, lower, panels, real_dtype=real_dtype)
        for _ in range(_HANKEL_MAX_DOUBLINGS):
            panels *= 2
            current = _hankel_level(field, values, lower, panels, real_dtype=real_dtype)
            if float(np.max(np.abs(current - previous))) <= tolerance:
                result[members] = current
                break
            previous = current
        else:
            raise BeamSamplingDerivationError(
                "The numerical illumination Hankel transform did not converge "
                f"to {tolerance:.3g} within {_HANKEL_MAX_DOUBLINGS} panel "
                f"doublings for u up to {bandwidth:g}."
            )
    return result


def _numerical_dish_field(
    model: ResolvedNumericalIlluminationBeamModel,
    diameter_m: float,
    *,
    real_dtype: np.dtype[Any],
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the dish field as a function of the radius in units of ``D/2``."""
    radius_m = real_dtype.type(diameter_m) / real_dtype.type(2.0)

    def field(radii: np.ndarray) -> np.ndarray:
        return _dish_field(
            model.illumination,
            _illumination_edge_angles(
                model,
                radii * radius_m,
                diameter_m,
                real_dtype=real_dtype,
            ),
            real_dtype=real_dtype,
        )

    return field


#: Radial panels per unit of waveguide wall (in wavelengths) over which the
#: magnitude integral of a sign-changing dish field is bounded.
_MAGNITUDE_PANELS_PER_WALL = 64


def _numerical_voltage_ceiling(
    model: ResolvedNumericalIlluminationBeamModel,
    diameter_m: float,
    blockage_ratio: float | None,
) -> float:
    """Return a bound on ``|E|`` of a numerically integrated dish field.

    ``E(u) = int_eps^1 f J0(pi u r) r dr / int_0^1 f r dr`` and ``|J0| <= 1``, so
    ``|E| <= int_eps^1 |f| r dr / |int_0^1 f r dr|``, which is at most ``1`` for
    a field of one sign.  The effective edge angle ``psi_e`` is below 90
    degrees, where every illumination formula but one is nonnegative; the TE10
    ground-plane waveguide ``(E + H)/2`` changes sign once a wall is wide
    enough.  It is proved nonnegative by ``(b/lambda) sin(psi_e) <= 1`` for the
    narrow wall (the first zero of the E-plane ``sinc``) and
    ``(a/lambda) sin(psi_e) <= 3/2`` for the broad one (the H-plane's).

    Otherwise ``int |f| r dr`` is bounded panel by panel with Cauchy-Schwarz,
    ``sqrt(int f^2 r dr int r dr)``.  That needs no zero of ``f``, its
    integrands are smooth, and it exceeds the integral by the square of the
    panel width.
    """
    illumination = model.illumination
    if (
        type(illumination) is not ResolvedOpenWaveguideIllumination
        or illumination.form != WAVEGUIDE_FORM_BOR1
    ):
        return 1.0
    narrow = cast(float, illumination.narrow_wall_over_lambda)
    broad = illumination.b_over_lambda
    real_dtype = np.dtype(np.float64)
    edge_angle = _illumination_edge_angles(
        model,
        np.array([diameter_m / 2.0], dtype=np.float64),
        diameter_m,
        real_dtype=real_dtype,
    )
    sin_edge = float(np.sin(edge_angle[0]))
    if narrow * sin_edge <= 1.0 and broad * sin_edge <= 1.5:
        return 1.0
    field = _numerical_dish_field(model, diameter_m, real_dtype=real_dtype)
    # First: a wall too wide for the evaluator's quadrature raises here too.
    normalization = abs(
        float(
            _converged_hankel(
                field, np.zeros(1, dtype=np.float64), 0.0, real_dtype=real_dtype
            )[0]
        )
    )
    if normalization <= np.finfo(np.float64).tiny:
        raise BeamSamplingDerivationError(
            "Numerical illumination has a zero or non-finite Hankel normalization."
        )
    lower = 0.0 if blockage_ratio is None else float(blockage_ratio)
    panels = _MAGNITUDE_PANELS_PER_WALL * math.ceil(max(narrow, broad, 1.0))
    radii, jacobian = _panel_nodes(lower, panels, real_dtype=real_dtype)
    power = (np.asarray(field(radii)) ** 2 * radii * jacobian).reshape(panels, -1)
    area = (radii * jacobian).reshape(panels, -1)
    magnitude = np.sum(np.sqrt(np.sum(power, axis=1) * np.sum(area, axis=1)))
    return float(magnitude) / normalization


def _numerical_voltage(
    model: ResolvedNumericalIlluminationBeamModel,
    sin_theta: np.ndarray,
    diameter_m: float,
    frequency_hz: float,
    *,
    blockage_ratio: float | None = None,
    real_dtype: np.dtype[Any],
) -> np.ndarray:
    """Return the converged Hankel transform of the dish field.

    The normalization is the unblocked aperture integral ``int_0^1 f r dr``.
    A Cassegrain second mirror shadows ``[0, epsilon]`` and the transform then
    integrates the lit ring ``[epsilon, 1]``, so the boresight response carries
    the blockage loss.  Both integrals use :func:`_converged_hankel`.
    """
    field = _numerical_dish_field(model, diameter_m, real_dtype=real_dtype)
    normalization = _converged_hankel(
        field, np.zeros(1, dtype=real_dtype), 0.0, real_dtype=real_dtype
    )[0]
    if (
        not np.isfinite(normalization)
        or abs(normalization) <= np.finfo(real_dtype).tiny
    ):
        raise BeamSamplingDerivationError(
            "Numerical illumination has a zero or non-finite Hankel normalization."
        )
    u_beam = (
        real_dtype.type(diameter_m)
        * np.asarray(sin_theta, dtype=real_dtype)
        * real_dtype.type(frequency_hz)
        / real_dtype.type(_C_M_PER_S)
    )
    lower = 0.0 if blockage_ratio is None else float(blockage_ratio)
    transform = _converged_hankel(field, u_beam, lower, real_dtype=real_dtype)
    return np.asarray(transform / normalization, dtype=real_dtype)


class _AnalyticScalarEvaluator:
    __slots__ = (
        "_antenna_diameter_m",
        "_aperture",
        "_ceiling",
        "_definition",
        "_identity",
        "_real_dtype",
        "_result_dtype",
        "_science",
        "_taper",
    )

    def __init__(
        self,
        *,
        definition: ResolvedAnalyticBeamDefinition,
        antenna_diameter_m: float,
        identity: str,
        real_dtype: np.dtype[Any],
        result_dtype: np.dtype[Any],
        science: _AnalyticScience,
        taper: _TaperTransform | None = None,
        aperture: ApertureSpecification | None = None,
    ) -> None:
        self._definition = definition
        self._antenna_diameter_m = antenna_diameter_m
        self._identity = identity
        self._real_dtype = real_dtype
        self._result_dtype = result_dtype
        self._science = science
        self._taper = taper
        self._aperture = aperture
        self._ceiling: float | None = None

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        if type(frequency_hz) is not float or not math.isfinite(frequency_hz):
            raise NonFiniteBeamResponseError(
                "frequency_hz must be an exact finite Python float."
            )
        if frequency_hz <= 0.0:
            raise BeamFrequencyDomainError(
                f"{self._identity}: frequency_hz must be positive."
            )
        return _C_M_PER_S / frequency_hz / self._science.diameter_max_m

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return a bound on ``|e|`` at every direction and frequency.

        Every tapered, sinc and Airy response is the transform of a nonnegative
        pupil over its own integral, and a mask, a surface phase or a second
        mirror's shadow only lowers the integrand's magnitude, so ``1`` bounds
        them.  A numerically integrated dish field may change sign
        (:func:`_numerical_voltage_ceiling`); its shape is fixed in wavelengths,
        so its bound does not depend on frequency either.
        """
        _ = self.voltage_feature_scale_rad(frequency_hz)
        model = self._definition.model
        if type(model) is not ResolvedNumericalIlluminationBeamModel:
            return 1.0
        if self._ceiling is None:
            self._ceiling = _numerical_voltage_ceiling(
                model, self._antenna_diameter_m, self._science.blockage_ratio
            )
        return self._ceiling

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        if type(altitude_rad) is not np.ndarray or altitude_rad.ndim != 1:
            raise BeamAngularDomainError(
                "altitude_rad must be a one-dimensional array."
            )
        if type(azimuth_rad) is not np.ndarray or azimuth_rad.ndim != 1:
            raise BeamAngularDomainError("azimuth_rad must be a one-dimensional array.")
        if altitude_rad.shape != azimuth_rad.shape:
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must have identical shapes."
            )
        try:
            if (
                altitude_rad.dtype.kind not in "fiu"
                or azimuth_rad.dtype.kind not in "fiu"
            ):
                raise TypeError("direction arrays must have real numeric dtypes")
            altitude = np.asarray(altitude_rad, dtype=self._real_dtype)
            azimuth = np.asarray(azimuth_rad, dtype=self._real_dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must contain real numeric values."
            ) from exc
        if not np.all(np.isfinite(altitude)) or not np.all(np.isfinite(azimuth)):
            raise NonFiniteBeamResponseError(
                "altitude_rad and azimuth_rad must contain finite values."
            )
        half_pi = _pi(self._real_dtype) / self._real_dtype.type(2.0)
        if np.any(altitude < -half_pi) or np.any(altitude > half_pi):
            raise BeamAngularDomainError(
                "altitude_rad values must lie in [-pi/2, pi/2]."
            )
        if type(frequency_hz) is not float or not math.isfinite(frequency_hz):
            raise NonFiniteBeamResponseError(
                "frequency_hz must be an exact finite Python float."
            )
        if frequency_hz <= 0.0:
            raise BeamFrequencyDomainError(
                f"{self._identity}: frequency_hz must be positive."
            )
        if type(time_mjd) is not float or not math.isfinite(time_mjd):
            raise NonFiniteBeamResponseError(
                "time_mjd must be an exact finite Python float."
            )

        if self._aperture is not None:
            return self._evaluate_aperture(altitude, azimuth, frequency_hz)

        voltage = np.zeros(altitude.shape, dtype=self._real_dtype)
        visible = altitude >= self._real_dtype.type(0.0)
        if np.any(visible):
            # sin(theta) = cos(alt), formed from the altitude itself: the
            # subtraction fl(pi/2) - alt would carry fl(pi/2)'s 6e-17 offset
            # and the subtraction's own rounding into u = D sin(theta)/lambda.
            sin_theta = np.cos(altitude[visible])
            visible_azimuth = azimuth[visible]
            wavelength_m = self._real_dtype.type(_C_M_PER_S) / self._real_dtype.type(
                frequency_hz
            )
            model = self._definition.model
            if type(model) is ResolvedCircularApertureBeamModel:
                u_beam = (
                    self._real_dtype.type(self._antenna_diameter_m)
                    * sin_theta
                    / wavelength_m
                )
                if self._taper is None:
                    evaluated = _uniform_taper(u_beam, real_dtype=self._real_dtype)
                else:
                    evaluated = _evaluate_taper(
                        self._taper,
                        u_beam,
                        real_dtype=self._real_dtype,
                    )
            elif type(model) is ResolvedRectangularApertureBeamModel:
                direction_radius = sin_theta
                north_u = (
                    self._real_dtype.type(model.north_length_m)
                    * direction_radius
                    * np.cos(visible_azimuth)
                    / wavelength_m
                )
                east_u = (
                    self._real_dtype.type(model.east_length_m)
                    * direction_radius
                    * np.sin(visible_azimuth)
                    / wavelength_m
                )
                evaluated = np.asarray(
                    _sinc(north_u, real_dtype=self._real_dtype)
                    * _sinc(east_u, real_dtype=self._real_dtype),
                    dtype=self._real_dtype,
                )
            elif type(model) is ResolvedEllipticalApertureBeamModel:
                # Mapping the pupil onto the unit disk (x_N = D_N u / 2,
                # x_E = D_E v / 2) turns its transform into the Airy pattern of
                # the projected diameter sqrt(D_N^2 cos^2 az + D_E^2 sin^2 az),
                # not the ellipse's own polar radius.
                effective_diameter = np.sqrt(
                    (
                        self._real_dtype.type(model.north_diameter_m)
                        * np.cos(visible_azimuth)
                    )
                    ** 2
                    + (
                        self._real_dtype.type(model.east_diameter_m)
                        * np.sin(visible_azimuth)
                    )
                    ** 2
                )
                evaluated = _uniform_taper(
                    effective_diameter * sin_theta / wavelength_m,
                    real_dtype=self._real_dtype,
                )
            elif type(model) is ResolvedAnalyticalIlluminationBeamModel:
                u_beam = (
                    self._real_dtype.type(self._antenna_diameter_m)
                    * sin_theta
                    / wavelength_m
                )
                evaluated = _evaluate_taper(
                    cast(_TaperTransform, self._taper),
                    u_beam,
                    real_dtype=self._real_dtype,
                )
            elif type(model) is ResolvedNumericalIlluminationBeamModel:
                evaluated = _numerical_voltage(
                    model,
                    sin_theta,
                    self._antenna_diameter_m,
                    frequency_hz,
                    blockage_ratio=self._science.blockage_ratio,
                    real_dtype=self._real_dtype,
                )
            else:
                raise TypeError("analytic definition contains an unsupported model")
            evaluated = np.asarray(evaluated, dtype=self._real_dtype)
            if self._science.blockage_ratio is None:
                # A shadowed centre's boresight is the ring's own exact value,
                # 1 - inner_scale, not 1.
                evaluated[altitude[visible] == half_pi] = self._real_dtype.type(1.0)
            voltage[visible] = evaluated

        if not np.all(np.isfinite(voltage)):
            raise NonFiniteBeamResponseError(
                f"{self._identity}: analytic evaluation produced non-finite values."
            )
        result = np.zeros(
            (altitude.size, 2, 2),
            dtype=self._result_dtype,
            order="C",
        )
        result[:, 0, 0] = voltage
        result[:, 1, 1] = voltage
        result.setflags(write=False)
        return result

    def _evaluate_aperture(
        self,
        altitude: np.ndarray,
        azimuth: np.ndarray,
        frequency_hz: float,
    ) -> np.ndarray:
        """Evaluate the one normalized aperture transform.

        The mask and the deterministic surface phase live *inside* one integral whose
        normalization is the unmodified ideal aperture, so the response is
        complex, is not re-peak-normalized, and its boresight carries the
        blockage and aberration loss exactly once.  The horizon gate is
        unchanged: below-horizon directions stay exactly zero.
        """
        aperture = cast(ApertureSpecification, self._aperture)
        wavelength_m = _C_M_PER_S / frequency_hz
        voltage = np.zeros(altitude.shape, dtype=self._result_dtype)
        visible = altitude >= self._real_dtype.type(0.0)
        if np.any(visible):
            voltage[visible] = evaluate_aperture_response(
                aperture,
                altitude[visible],
                azimuth[visible],
                wavelength_m=wavelength_m,
                real_dtype=self._real_dtype,
                complex_dtype=self._result_dtype,
            )
        if not np.all(np.isfinite(voltage)):
            raise NonFiniteBeamResponseError(
                f"{self._identity}: aperture evaluation produced non-finite values."
            )
        result = np.zeros(
            (altitude.size, 2, 2),
            dtype=self._result_dtype,
            order="C",
        )
        result[:, 0, 0] = voltage
        result[:, 1, 1] = voltage
        result.setflags(write=False)
        return result


class _ShortDipoleEfieldEvaluator:
    """The analytic crossed short dipole, published as ``J_native``.

    For a direction at zenith angle ``za`` and UVBeam azimuth
    ``az_uv = pi/2 - az`` (East through North), the ``az_za`` field components
    of the east (``x``) and north (``y``) dipoles are those of
    ``pyuvdata.analytic_beam.ShortDipoleBeam``::

        az  component:  x: -sin(az_uv)            y:  cos(az_uv)
        za  component:  x:  cos(za) cos(az_uv)    y:  cos(za) sin(az_uv)

    -- the projection of each dipole axis onto the direction's ``(phi, theta)``
    unit vectors.  The constant chain conversion ``M`` carries them into the
    full-efield tangent pair ``(-e_theta, +e_az_uv)``, so
    ``J_native[f] = (-za_component[f], +az_component[f])``, written out here
    in the beam's own real width rather than through a ``complex128``
    intermediate.  The beam runtime composes ``E = C^dagger Rot(chi) J_native
    R(psi(s))``, ``Rot(chi)`` turning the dipole pair by the antenna's
    orientation angle ``chi``.  Below the horizon the response is exactly zero.  The pattern is
    achromatic.
    """

    __slots__ = ("_identity", "_real_dtype", "_result_dtype")

    def __init__(
        self,
        *,
        identity: str,
        real_dtype: np.dtype[Any],
        result_dtype: np.dtype[Any],
    ) -> None:
        self._identity = identity
        self._real_dtype = real_dtype
        self._result_dtype = result_dtype

    def voltage_feature_scale_rad(self, frequency_hz: float) -> float:
        if type(frequency_hz) is not float or not math.isfinite(frequency_hz):
            raise NonFiniteBeamResponseError(
                "frequency_hz must be an exact finite Python float."
            )
        if frequency_hz <= 0.0:
            raise BeamFrequencyDomainError(
                f"{self._identity}: frequency_hz must be positive."
            )
        return _SHORT_DIPOLE_FEATURE_SCALE_RAD

    def native_operator_ceiling(self, frequency_hz: float) -> float:
        """Return ``1``: ``J_native`` projects an orthonormal pair of axes."""
        _ = self.voltage_feature_scale_rad(frequency_hz)
        return 1.0

    def evaluate_numpy(
        self,
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
    ) -> np.ndarray:
        if type(altitude_rad) is not np.ndarray or altitude_rad.ndim != 1:
            raise BeamAngularDomainError(
                "altitude_rad must be a one-dimensional array."
            )
        if type(azimuth_rad) is not np.ndarray or azimuth_rad.ndim != 1:
            raise BeamAngularDomainError("azimuth_rad must be a one-dimensional array.")
        if altitude_rad.shape != azimuth_rad.shape:
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must have identical shapes."
            )
        if altitude_rad.dtype.kind not in "fiu" or azimuth_rad.dtype.kind not in "fiu":
            raise BeamAngularDomainError(
                "altitude_rad and azimuth_rad must contain real numeric values."
            )
        altitude = np.asarray(altitude_rad, dtype=self._real_dtype)
        azimuth = np.asarray(azimuth_rad, dtype=self._real_dtype)
        if not np.all(np.isfinite(altitude)) or not np.all(np.isfinite(azimuth)):
            raise NonFiniteBeamResponseError(
                "altitude_rad and azimuth_rad must contain finite values."
            )
        half_pi = _pi(self._real_dtype) / self._real_dtype.type(2.0)
        if np.any(altitude < -half_pi) or np.any(altitude > half_pi):
            raise BeamAngularDomainError(
                "altitude_rad values must lie in [-pi/2, pi/2]."
            )
        if type(frequency_hz) is not float or not math.isfinite(frequency_hz):
            raise NonFiniteBeamResponseError(
                "frequency_hz must be an exact finite Python float."
            )
        if frequency_hz <= 0.0:
            raise BeamFrequencyDomainError(
                f"{self._identity}: frequency_hz must be positive."
            )
        if type(time_mjd) is not float or not math.isfinite(time_mjd):
            raise NonFiniteBeamResponseError(
                "time_mjd must be an exact finite Python float."
            )

        output = np.zeros(altitude.shape + (2, 2), dtype=self._result_dtype)
        visible = altitude >= self._real_dtype.type(0.0)
        if np.any(visible):
            # ``cos(za) = sin(alt)``; ``az_uv = pi/2 - az`` gives
            # ``sin(az_uv) = cos(az)`` and ``cos(az_uv) = sin(az)`` exactly.
            cos_za = np.sin(altitude[visible])
            sin_az_uv = np.cos(azimuth[visible])
            cos_az_uv = np.sin(azimuth[visible])
            output[visible, 0, 0] = -cos_za * cos_az_uv
            output[visible, 0, 1] = -sin_az_uv
            output[visible, 1, 0] = -cos_za * sin_az_uv
            output[visible, 1, 1] = cos_az_uv
        output.setflags(write=False)
        return output


def _short_dipole_fingerprint(
    definition: ResolvedAnalyticBeamDefinition,
    frequencies: tuple[float, ...],
    feature_scales: tuple[tuple[float, float], ...],
) -> str:
    return _canonical_digest(
        {
            "schema_version": "tier3-beam-v1",
            "kind": "analytic_handler",
            "contract": _SHORT_DIPOLE_CONTRACT,
            "model": definition.model,
            "observation_frequencies_hz": frequencies,
            "voltage_feature_scale_by_frequency": feature_scales,
        }
    )


@dataclass(frozen=True, slots=True)
class _LoadedAnalyticHandler:
    state: LoadedBeamHandlerState
    evaluator: (
        _AnalyticScalarEvaluator
        | _ShortDipoleEfieldEvaluator
        | OffsetReflectorEvaluator
        | OffsetDualReflectorEvaluator
    )


_STAGE1_DIRECT_PROFILES: dict[type, str] = {
    ResolvedUniformTaper: "uniform",
    ResolvedParabolicTaper: "parabolic",
    ResolvedParabolicSquaredTaper: "parabolic_squared",
}
_STAGE1_DERIVED_PROFILES: dict[type, str] = {
    ResolvedDerivedParabolicTaper: "parabolic",
    ResolvedDerivedParabolicSquaredTaper: "parabolic_squared",
}


def _stage1_profile(
    definition: ResolvedAnalyticBeamDefinition,
    science: _AnalyticScience,
) -> tuple[str, float]:
    """Return the exact ``(profile kind, edge taper)`` for one model.

    The edge taper ``T`` is the realized edge illumination of the pupil,
    ``A(1)/A(0) = 10^(-T/20)``, exactly as in the scalar transform, so the
    unmodified profile's normalized Hankel transform *is* the accepted scalar
    response.  Every excluded model was already rejected during
    configuration resolution, so reaching one here is an internal inconsistency.
    """
    model = definition.model
    if type(model) is ResolvedCircularApertureBeamModel:
        taper = model.taper
        kind = _STAGE1_DIRECT_PROFILES.get(type(taper))
        if kind is not None:
            taper_db = (
                float(taper.edge_taper_db)
                if isinstance(
                    taper, ResolvedParabolicTaper | ResolvedParabolicSquaredTaper
                )
                else 0.0
            )
            return kind, taper_db
    elif type(model) is ResolvedAnalyticalIlluminationBeamModel:
        kind = _STAGE1_DERIVED_PROFILES.get(type(model.taper_profile))
        if kind is not None:
            derived = science.derived_edge_taper_db
            if derived is None or not math.isfinite(derived) or derived < 0.0:
                raise BeamSamplingDerivationError(
                    "Aperture physics requires a finite non-negative "
                    "derived edge taper; this illumination produced "
                    f"{derived!r}."
                )
            return kind, float(derived)
    raise BeamSamplingDerivationError(
        "Aperture physics reached an excluded pupil profile; "
        "configuration resolution should already have rejected it."
    )


def _diagnostic_aperture_specification(  # pyright: ignore[reportUnusedFunction]
    definition: ResolvedAnalyticBeamDefinition,
    *,
    antenna_diameter_m: float,
    aperture_physics: ResolvedAperturePhysics | None,
) -> ApertureSpecification:
    """Resolve the pupil one antenna's Ruze power diagnostic integrates over.

    The diagnostic needs the same profile the coherent transform
    uses, whether or not the antenna also authored an ``aperture_physics``
    block: an antenna with no block simply has the unobstructed, unaberrated
    pupil.
    """
    science = _science(definition, antenna_diameter_m)
    profile_kind, edge_taper_db = _stage1_profile(definition, science)
    return _with_secondary_shadow(
        build_aperture_specification(
            aperture_physics,
            diameter_m=antenna_diameter_m,
            profile_kind=cast(Any, profile_kind),
            edge_taper_db=edge_taper_db,
        ),
        science,
    )


def _with_secondary_shadow(
    specification: ApertureSpecification,
    science: _AnalyticScience,
) -> ApertureSpecification:
    """Add a Cassegrain second mirror's shadow to one aperture specification.

    The shadow is a central disk, so with an authored
    ``aperture_physics.blockage.central_diameter_ratio`` the two combine by set
    union, as every mask does: the larger disk is the central shadow, and the
    support legs run from its edge.
    """
    if science.blockage_ratio is None:
        return specification
    authored = 0.0 if specification.epsilon is None else specification.epsilon
    return replace(specification, epsilon=max(authored, science.blockage_ratio))


def _load_dual_reflector(
    definition: ResolvedAnalyticBeamDefinition,
    model: ResolvedOffsetDualReflectorBeamModel,
    *,
    antenna_diameter_m: float,
    frequencies: tuple[float, ...],
    real_dtype: np.dtype[Any],
    result_dtype: np.dtype[Any],
    handler_ordinal: int,
) -> _LoadedAnalyticHandler:
    """Load one traced offset pair; the model and its contract are the identity."""
    scales = tuple(
        (frequency, _C_M_PER_S / frequency / antenna_diameter_m)
        for frequency in frequencies
    )
    fingerprint = _canonical_digest(
        {
            "schema_version": "tier3-beam-v1",
            "kind": "analytic_handler",
            "contract": DUAL_REFLECTOR_CONTRACT,
            "model": model,
            "effective_dimensions": _effective_assignment_dimensions(
                definition, antenna_diameter_m
            ),
            "observation_frequencies_hz": frequencies,
            "voltage_feature_scale_by_frequency": scales,
        }
    )
    handler_id = f"beam-{handler_ordinal:04d}-{fingerprint[:12]}"
    optics = dual_reflector_optics(
        model, diameter_m=antenna_diameter_m, identity=handler_id
    )
    return _LoadedAnalyticHandler(
        state=LoadedBeamHandlerState(
            handler_id=handler_id,
            kind="analytic",
            definition_fingerprint=definition.definition_fingerprint,
            scientific_fingerprint=fingerprint,
            file=None,
            voltage_feature_scale_by_frequency=scales,
        ),
        evaluator=OffsetDualReflectorEvaluator(
            optics,
            identity=handler_id,
            real_dtype=real_dtype,
            result_dtype=result_dtype,
        ),
    )


def _load_analytic_handler(  # pyright: ignore[reportUnusedFunction]
    definition: ResolvedAnalyticBeamDefinition,
    *,
    antenna_diameter_m: float,
    observation_frequencies_hz: tuple[float, ...],
    precision: PrecisionConfig,
    handler_ordinal: int,
    aperture_physics: ResolvedAperturePhysics | None = None,
) -> _LoadedAnalyticHandler:
    if type(definition) is not ResolvedAnalyticBeamDefinition:
        raise TypeError("definition must be an exact ResolvedAnalyticBeamDefinition")
    definition.__post_init__()
    if type(antenna_diameter_m) is not float or not math.isfinite(antenna_diameter_m):
        raise ValueError("antenna_diameter_m must be an exact finite float")
    if antenna_diameter_m <= 0.0:
        raise ValueError("antenna_diameter_m must be positive")
    if type(precision) is not PrecisionConfig:
        raise TypeError("precision must be an exact PrecisionConfig")
    if (
        type(handler_ordinal) is not int
        or handler_ordinal < 0
        or handler_ordinal > 9999
    ):
        raise ValueError("handler_ordinal must be an exact integer in [0, 9999]")

    frequencies = _observation_frequencies(observation_frequencies_hz)
    result_dtype = _result_dtype(precision)
    real_dtype = _real_dtype(result_dtype)
    if type(definition.model) is ResolvedShortDipoleBeamModel:
        if aperture_physics is not None:
            raise TypeError(
                "the short dipole carries no aperture physics; configuration "
                "validation should already have rejected it"
            )
        dipole_scales = tuple(
            (frequency, _SHORT_DIPOLE_FEATURE_SCALE_RAD) for frequency in frequencies
        )
        dipole_fingerprint = _short_dipole_fingerprint(
            definition, frequencies, dipole_scales
        )
        dipole_id = f"beam-{handler_ordinal:04d}-{dipole_fingerprint[:12]}"
        return _LoadedAnalyticHandler(
            state=LoadedBeamHandlerState(
                handler_id=dipole_id,
                kind="analytic",
                definition_fingerprint=definition.definition_fingerprint,
                scientific_fingerprint=dipole_fingerprint,
                file=None,
                voltage_feature_scale_by_frequency=dipole_scales,
            ),
            evaluator=_ShortDipoleEfieldEvaluator(
                identity=dipole_id,
                real_dtype=real_dtype,
                result_dtype=result_dtype,
            ),
        )
    if type(definition.model) is ResolvedOffsetDualReflectorBeamModel:
        if aperture_physics is not None:
            raise TypeError(
                "the offset dual reflector carries no aperture physics; "
                "configuration validation should already have rejected it"
            )
        return _load_dual_reflector(
            definition,
            definition.model,
            antenna_diameter_m=antenna_diameter_m,
            frequencies=frequencies,
            real_dtype=real_dtype,
            result_dtype=result_dtype,
            handler_ordinal=handler_ordinal,
        )
    science = _science(definition, antenna_diameter_m)
    taper = _resolve_taper_transform(definition, science, real_dtype=real_dtype)
    feature_scales = tuple(
        (
            frequency,
            _C_M_PER_S / frequency / science.diameter_max_m,
        )
        for frequency in frequencies
    )
    scientific_fingerprint = _scientific_fingerprint(
        definition,
        antenna_diameter_m,
        science,
        frequencies,
        feature_scales,
        aperture_physics,
    )
    aperture: ApertureSpecification | None = None
    if aperture_physics is not None:
        profile_kind, edge_taper_db = _stage1_profile(definition, science)
        aperture = _with_secondary_shadow(
            build_aperture_specification(
                aperture_physics,
                diameter_m=antenna_diameter_m,
                profile_kind=cast(Any, profile_kind),
                edge_taper_db=edge_taper_db,
            ),
            science,
        )
    handler_id = f"beam-{handler_ordinal:04d}-{scientific_fingerprint[:12]}"
    state = LoadedBeamHandlerState(
        handler_id=handler_id,
        kind="analytic",
        definition_fingerprint=definition.definition_fingerprint,
        scientific_fingerprint=scientific_fingerprint,
        file=None,
        voltage_feature_scale_by_frequency=feature_scales,
        illumination_gap=science.illumination_gap,
    )
    evaluator = _AnalyticScalarEvaluator(
        definition=definition,
        antenna_diameter_m=antenna_diameter_m,
        identity=handler_id,
        real_dtype=real_dtype,
        result_dtype=result_dtype,
        science=science,
        taper=taper,
        aperture=aperture,
    )
    model = definition.model
    if (
        type(model) is ResolvedCircularApertureBeamModel
        and model.offset_reflector is not None
    ):
        # D18 L3: the offset paraboloid's cross-polarization composed around
        # the authored scalar pattern; the block is part of ``model`` and so
        # of the scientific fingerprint and the handler id.
        check_offset_reflector(
            model.offset_reflector,
            diameter_m=antenna_diameter_m,
            observation_frequencies_hz=frequencies,
            identity=handler_id,
        )
        return _LoadedAnalyticHandler(
            state=state,
            evaluator=OffsetReflectorEvaluator(evaluator, model.offset_reflector),
        )
    return _LoadedAnalyticHandler(state=state, evaluator=evaluator)


__all__: list[str] = []
